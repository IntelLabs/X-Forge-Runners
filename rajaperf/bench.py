"""Host benchmark for RAJAPerf kernels: X-Forge's ``--external-benchmark`` contract.

Builds RAJAPerf with a trial's files in place (out of tree with CMake, one build per distinct
tree, cached by content), checks the trial's ``Base_OpenMP`` checksum against
the unmodified suite's ``Base_Seq`` checksum, and times baseline and trial in interleaved
process runs on the node the run prefix places them on.

    python rajaperf/bench.py --repo ~/RAJAPerf --kernel VOL3D \\
        --baseline {baseline} --trial {trial} --spec {spec} --variant {variant}

A trial is a directory of RAJAPerf files at their repository paths; only the kernel's own
``src/apps/<KERNEL>-OMP.cpp`` and ``src/apps/<KERNEL>*.hpp`` may be in it, so the setup, the
checksum and every other variant stay the suite's. ``--survey`` times the unmodified suite
alone (no trial) and prints one line per variant.

Environment: ``XF_RUN_PREFIX`` (e.g. ``srun --jobid=123 --overlap -N1 -n1 -c256``) runs
every timed and checking process under it; ``XF_CPUS`` (default ``0-63``, the first
socket's physical cores of a 2x64-core node) and ``XF_MEMNODE`` (default ``0``) pin it with
numactl (empty ``XF_CPUS``: no pinning); ``XF_THREADS`` (default 64), ``XF_ROUNDS``
(default 5), ``XF_BUILD_ROOT`` and ``XF_CMAKE_ARGS`` override the defaults below.
Both arms are built with the first of icpx (Intel's LLVM compiler), clang++ and g++ that
builds OpenMP code here, with ``-march=$XF_MARCH`` (default ``sapphirerapids``)
``-mprefer-vector-width=512 -ffast-math``; ``XF_CXX`` (and ``XF_CC``) force a compiler.
Correctness runs one rep (``--checkrun 1``, no warmup), so the checksum of a kernel that
accumulates across reps is compared at the same rep count on both sides.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


class BuildError(RuntimeError):
    """RAJAPerf could not be configured or built."""


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def _files_digest(root: Path) -> list[str]:
    return [
        f"{p.relative_to(root)}:{hashlib.sha256(p.read_bytes()).hexdigest()}"
        for p in sorted(root.rglob("*"))
        if p.is_file()
    ]


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def assemble_tree(source_dir: Path, overlay: Path | None, dest: Path) -> Path:
    """``source_dir`` with ``overlay``'s files in place of its own, at ``dest``: the
    project's files hard-linked where possible, each overlaid file a copy of its own."""
    if not dest.is_dir():
        staging = dest.with_name(dest.name + f".{os.getpid()}")
        shutil.rmtree(staging, ignore_errors=True)
        shutil.copytree(source_dir, staging, ignore=shutil.ignore_patterns(".git"),
                        copy_function=_link_or_copy, symlinks=True)  # fmt: skip
        if overlay is not None:
            for f in sorted(p for p in overlay.rglob("*") if p.is_file()):
                target = staging / f.relative_to(overlay)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.unlink(missing_ok=True)  # a hard link must not write through
                shutil.copy2(f, target)
        os.replace(staging, dest)
    return dest


def _cmake(cmd: list[str], what: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise BuildError(f"cmake {what} failed ({' '.join(cmd)}):\n{(r.stdout + r.stderr)[-4000:]}")


def configure_and_build(tree: Path, build_dir: Path, target: str, cmake_args: list[str]) -> Path:
    """Configure (once) and build ``tree`` in ``build_dir``; the built executable's path."""
    cmake = shutil.which("cmake")
    if cmake is None:
        raise BuildError("cmake not found on PATH")
    # A configure killed midway leaves a cache without a build system: configure again.
    configured = (build_dir / "CMakeCache.txt").is_file() and any(
        (build_dir / f).is_file() for f in ("build.ninja", "Makefile")
    )
    if not configured:
        cmd = [cmake, "-S", str(tree), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
        if shutil.which("ninja"):
            cmd += ["-G", "Ninja"]
        if shutil.which("ccache"):
            cmd += [f"-DCMAKE_{lang}_COMPILER_LAUNCHER=ccache" for lang in ("C", "CXX", "Fortran")]
        _cmake(cmd + cmake_args, "configure")
    _cmake([cmake, "--build", str(build_dir), "--parallel", "--target", target], "build")
    found = sorted((p for p in build_dir.rglob(target) if p.is_file() and os.access(p, os.X_OK)),
                   key=lambda p: len(p.parts))  # fmt: skip
    if not found:
        raise BuildError(f"no executable {target} under {build_dir}")
    return found[0]

DEFAULT_CMAKE_ARGS = [
    "-DENABLE_OPENMP=On",
    "-DENABLE_TESTS=Off",
    "-DRAJA_ENABLE_TESTS=Off",
    "-DRAJA_ENABLE_EXAMPLES=Off",
    "-DRAJA_ENABLE_EXERCISES=Off",
]
# C++ compiler -> its C compiler, in order of preference.
COMPILERS = {"icpx": "icx", "clang++": "clang", "g++": "gcc"}


def _builds_openmp(cxx: str) -> bool:
    src = "#include <omp.h>\nint main() { return omp_get_max_threads() < 0; }\n"
    try:
        r = subprocess.run([cxx, "-fopenmp", "-x", "c++", "-", "-o", os.devnull], input=src,
                           capture_output=True, text=True, timeout=120)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def compilers() -> tuple[str, str]:
    """(C, C++) compilers: ``XF_CXX`` if set, else the first of COMPILERS that builds OpenMP."""
    forced = os.environ.get("XF_CXX")
    for cxx in [forced] if forced else COMPILERS:
        if forced or (shutil.which(cxx) and _builds_openmp(cxx)):
            return os.environ.get("XF_CC", COMPILERS.get(Path(cxx).name, cxx)), cxx
    raise BuildError(f"no C++ compiler that builds OpenMP code (tried {', '.join(COMPILERS)})")


def cmake_args() -> tuple[list[str], str]:
    """CMake arguments for both arms, and the compiler and flags they name."""
    cc, cxx = compilers()
    flags = f"-march={os.environ.get('XF_MARCH', 'sapphirerapids')} -mprefer-vector-width=512 -ffast-math"
    args = [f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}", *DEFAULT_CMAKE_ARGS,
            f"-DCMAKE_CXX_FLAGS={flags}"]  # fmt: skip
    return args + shlex.split(os.environ.get("XF_CMAKE_ARGS", "")), f"{cxx} {flags}"


TARGET = "raja-perf.exe"
VARIANT = "Base_OpenMP"
REFERENCE = "Base_Seq"
TUNING = "default"


def say(**fields) -> None:
    for key, value in fields.items():
        if value is not None:
            print(f"{key.upper()}: {value}")


def finish(code: int = 0) -> int:
    print("DONE")
    return code


def allowed(kernel: str, rel: str) -> bool:
    return rel == f"src/apps/{kernel}-OMP.cpp" or (
        rel.startswith(f"src/apps/{kernel}") and rel.endswith(".hpp") and "/" not in rel[9:]
    )


def overlay_files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def check_overlay(kernel: str, root: Path) -> str | None:
    bad = [f for f in overlay_files(root) if not allowed(kernel, f)]
    if bad:
        return (f"{', '.join(bad)}: a trial may hold only src/apps/{kernel}-OMP.cpp and "
                f"src/apps/{kernel}*.hpp")  # fmt: skip
    return None


def check_baseline(repo: Path, kernel: str, baseline: Path) -> str | None:
    """A baseline directory must be copies of the repository's own files."""
    for rel in overlay_files(baseline):
        if not allowed(kernel, rel):
            return f"{rel} is not one of {kernel}'s files"
        ours = repo / rel
        if not ours.is_file():
            return f"{rel} is not a file of {repo}"
        if ours.read_bytes() != (baseline / rel).read_bytes():
            return f"{rel} differs from {repo}"
    return None


def build(repo: Path, overlay: Path | None, root: Path, cmake_args: list[str]) -> Path:
    files = _files_digest(overlay) if overlay else []
    key = _digest(str(repo), TARGET, *cmake_args, *files)
    tree = repo if overlay is None else assemble_tree(repo, overlay, root / key / "src")
    return configure_and_build(tree, root / key / "build", TARGET, cmake_args)


def size_args(spec: Path | None, variant: str | None) -> tuple[list[str], str]:
    """RAJAPerf arguments of a spec variant: dims SIZE (bytes allocated per rep, 0 for the
    suite's default size) and REPFACT."""
    dims = {}
    if spec and spec.is_file():
        import yaml

        data = yaml.safe_load(spec.read_text()) or {}
        name = variant or data.get("default_variant")
        entries = data.get(name) if name else None
        if isinstance(entries, list) and entries:
            dims = entries[0].get("dims", {}) or {}
        variant = name
    args = ["--repfact", str(dims.get("REPFACT", 1.0))]
    if int(dims.get("SIZE", 0) or 0) > 0:
        args += ["--memory-allocated", str(int(dims["SIZE"]))]
    return args, variant or "default"


def env(threads: int) -> dict:
    e = dict(os.environ)
    e.update(OMP_NUM_THREADS=str(threads), OMP_PLACES="cores", OMP_PROC_BIND="close")
    return e


def pinning() -> list[str]:
    cpus = os.environ.get("XF_CPUS", "0-63")
    if not cpus:
        return []
    return ["numactl", f"--physcpubind={cpus}", f"--membind={os.environ.get('XF_MEMNODE', '0')}"]


def check_args(extra: list[str]) -> list[str]:
    """``extra`` with one rep and no warmup in place of the rep factor."""
    out, skip = [], False
    for arg in extra:
        if skip:
            skip = False
        elif arg == "--repfact":
            skip = True
        else:
            out.append(arg)
    return [*out, "--checkrun", "1", "--warmup-disable"]


def run(exe: Path, kernel: str, variant: str, extra: list[str], threads: int,
        check: bool = False) -> dict:  # fmt: skip
    """One process run of one variant: its mean time per rep (us), checksum and tolerance."""
    prefix = shlex.split(os.environ.get("XF_RUN_PREFIX", "")) + pinning()
    if check:
        extra = check_args(extra)
    # On the shared build root: a run placed on another node writes where this one reads.
    shared = exe.parents[2] / "runs"
    shared.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xf_rajaperf_", dir=shared) as out:
        cmd = [*prefix, str(exe), "-k", kernel, "-v", variant, "-t", TUNING, *extra,
               "--outdir", out]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True, env=env(threads))
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} exited {r.returncode}:\n{(r.stdout + r.stderr)[-3000:]}")
        return {**parse_run_data(Path(out), kernel, variant), **parse_checksum(Path(out), kernel, variant)}


def parse_run_data(out: Path, kernel: str, variant: str) -> dict:
    lines = (out / "RAJAPerf-kernel-run-data.csv").read_text().splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("Kernel") and "Variant" in line)
    rows = list(csv.reader(lines[head:]))
    hdr = [h.strip() for h in rows[0]]
    for row in rows[1:]:
        d = dict(zip(hdr, (c.strip() for c in row), strict=False))
        if d.get("Kernel") == f"Apps_{kernel}" and d.get("Variant") == variant and d.get("Tuning") == TUNING:
            t = float(d["Mean time per rep (sec.)"])
            if not t > 0 or t == float("inf"):
                raise RuntimeError(f"no time for {kernel} {variant}: did it run any reps?")
            return {"us": t * 1e6, "size": d.get("Problem size")}
    raise RuntimeError(f"Apps_{kernel} {variant} {TUNING} not in the run data")


def parse_checksum(out: Path, kernel: str, variant: str) -> dict:
    text = (out / "RAJAPerf-checksum.txt").read_text()
    block = text.split(f"Apps_{kernel}", 1)[1].split("-------", 1)[0]
    m = re.search(rf"^{variant}-{TUNING}\s+(\S+)\s+(\S+)\s+(\S+)", block, re.M)
    if not m:
        raise RuntimeError(f"no checksum for Apps_{kernel} {variant}-{TUNING}")
    return {"checksum": float(m.group(3)), "tolerance": float(m.group(2))}


def reference(exe: Path, kernel: str, extra: list[str], cache: Path, threads: int) -> dict:
    """The unmodified suite's Base_Seq checksum at these arguments, measured once."""
    key = cache / f"ref_{kernel}_{_digest(str(exe), *check_args(extra))}.json"
    if key.is_file():
        return json.loads(key.read_text())
    got = run(exe, kernel, REFERENCE, extra, threads, check=True)
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(got))
    return got


def interleaved(a: Path, b: Path, kernel: str, extra: list[str], threads: int, rounds: int):
    """Times of a and b per rep, in ABBA order so drift lands on both."""
    ta, tb = [], []
    for i in range(rounds):
        order = [(a, ta), (b, tb)] if i % 2 == 0 else [(b, tb), (a, ta)]
        for exe, times in order:
            times.append(run(exe, kernel, VARIANT, extra, threads)["us"])
    return ta, tb


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--kernel", required=True, help="e.g. VOL3D (without Apps_)")
    p.add_argument("--baseline", type=Path, help="baseline directory (copies of repo files)")
    p.add_argument("--trial", type=Path, help="trial directory of files at repo paths")
    p.add_argument("--spec", type=Path)
    p.add_argument("--variant")
    p.add_argument("--survey", action="store_true", help="time the unmodified suite only")
    p.add_argument("--threads", type=int, default=int(os.environ.get("XF_THREADS", 64)))
    p.add_argument("--rounds", type=int, default=int(os.environ.get("XF_ROUNDS", 5)))
    a = p.parse_args(argv)
    repo = a.repo.resolve()
    root = Path(os.environ.get("XF_BUILD_ROOT", repo.parent / "rajaperf-builds" / "xf"))
    try:
        cmake, built_with = cmake_args()
    except BuildError as exc:
        say(correctness="fail", verdict="HARNESS_ERROR")
        print(f"Error: {exc}")
        return finish(1)
    extra, variant = size_args(a.spec, a.variant)
    noise = float(os.environ.get("BENCHMARK_MIN_EFFECT", "0.02"))
    say(timer=f"RAJAPerf mean time per rep of {VARIANT}-{TUNING}, {a.rounds} interleaved "
              f"process runs per arm (ABBA), OMP_NUM_THREADS={a.threads} OMP_PLACES=cores "
              f"OMP_PROC_BIND=close {' '.join(pinning()) or 'unpinned'}, variant {variant} "
              f"({' '.join(extra)}), built with {built_with}")  # fmt: skip
    try:
        base_exe = build(repo, None, root, cmake)
        if a.survey:
            ref = reference(base_exe, a.kernel, extra, root, a.threads)
            own = run(base_exe, a.kernel, VARIANT, extra, a.threads, check=True)
            times = [run(base_exe, a.kernel, VARIANT, extra, a.threads) for _ in range(a.rounds)]
            us = statistics.median(t["us"] for t in times)
            rel = abs(own["checksum"] - ref["checksum"]) / max(abs(ref["checksum"]), 1e-300)
            say(correctness="pass" if rel <= ref["tolerance"] else "fail", baseline_us=f"{us:.3f}",
                verdict="SURVEY")  # fmt: skip
            print(f"SEQ_US: {ref['us']:.3f}\nPROBLEM_SIZE: {times[0]['size']}\nCHECKSUM_REL_DIFF: {rel:.3e}")
            return finish()
        if a.trial is None or a.baseline is None:
            say(correctness="fail", verdict="BAD_ARGUMENTS")
            print("Error: --baseline and --trial are required without --survey")
            return finish(2)
        for why, verdict in ((check_baseline(repo, a.kernel, a.baseline), "BASELINE_NOT_REPOSITORY"),
                             (check_overlay(a.kernel, a.trial), "OVERLAY_NOT_ALLOWED")):  # fmt: skip
            if why:
                say(correctness="fail", verdict=verdict)
                print(f"Error: {why}")
                return finish(1)
        try:
            trial_exe = build(repo, a.trial.resolve(), root, cmake)
        except BuildError as exc:
            say(correctness="fail", verdict="BUILD_FAILED")
            print(str(exc)[-4000:])
            return finish(1)
        ref = reference(base_exe, a.kernel, extra, root, a.threads)
        check = run(trial_exe, a.kernel, VARIANT, extra, a.threads, check=True)
        rel = abs(check["checksum"] - ref["checksum"]) / max(abs(ref["checksum"]), 1e-300)
        print(f"CHECKSUM: trial {check['checksum']!r} reference {ref['checksum']!r} "
              f"rel_diff {rel:.3e} tolerance {ref['tolerance']:.1e}")  # fmt: skip
        if not rel <= ref["tolerance"]:
            say(correctness="fail", verdict="CHECKSUM_MISMATCH")
            return finish(1)
        ta, tb = interleaved(base_exe, trial_exe, a.kernel, extra, a.threads, a.rounds)
    except (RuntimeError, BuildError, OSError) as exc:
        say(correctness="fail", verdict="HARNESS_ERROR")
        print(f"Error: {exc}"[-4000:])
        return finish(1)
    base, trial = statistics.median(ta), statistics.median(tb)
    ratios = [x / y for x, y in zip(ta, tb, strict=True)]
    speedup = base / trial
    agree = min(ratios) > 1 or max(ratios) < 1
    print(f"ROUNDS_BASELINE_US: {' '.join(f'{t:.2f}' for t in ta)}")
    print(f"ROUNDS_TRIAL_US: {' '.join(f'{t:.2f}' for t in tb)}")
    gated = abs(speedup - 1) < noise or not agree
    say(correctness="pass", baseline_us=f"{base:.3f}", trial_us=f"{trial:.3f}",
        speedup=None if gated else f"{speedup:.4f}",
        verdict="INDISTINGUISHABLE" if gated else ("FASTER" if speedup > 1 else "SLOWER"))  # fmt: skip
    return finish()


if __name__ == "__main__":
    sys.exit(main())
