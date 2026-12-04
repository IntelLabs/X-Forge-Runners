"""develop vs X-Forge optimized vs libxsmm/RAJAPerf `vectorized`, on one node.

Builds three RAJAPerf trees with bench.py's compiler and flags: develop, develop with every
kernel's X-Forge output (``<ws>/<K>/output/<K>_optimized``) overlaid, and the vectorized
worktree. Times Base_OpenMP of each (vectorized: every tuning) in interleaved process runs at
the X-Forge spec's sizes, with bench.py's pinning, and checks every timed variant/tuning
against its own binary's Base_Seq checksum.

Builds, the merged overlay and results go to CMP_ROOT (default: ``rajaperf-compare`` next to
this repository), which also holds the vectorized worktree:
``git -C RAJAPerf worktree add ../rajaperf-compare/vectorized origin/vectorized``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent.parent
CMP = Path(os.environ.get("CMP_ROOT", WS / "rajaperf-compare")).resolve()
sys.path.insert(0, str(HERE))
import bench  # noqa: E402

KERNELS = ["DIFFUSION3DPA", "EDGE3D", "ENERGY", "FEMSWEEP", "INTSC_HEXRECT", "MASS3DEA",
           "MASS3DPA_ATOMIC", "MASSVEC3DPA", "NODAL_ACCUMULATION_3D", "VOL3D"]  # fmt: skip
ARMS = ("develop", "xforge", "vectorized")


def run_proc(exe: Path, kernel: str, extra: list[str], variants: list[str], tunings: list[str] | None,
             threads: int, runs: Path, check: bool = False):  # fmt: skip
    if check:
        extra = bench.check_args(extra)
    with tempfile.TemporaryDirectory(prefix="cmp_", dir=runs) as out:
        cmd = [*bench.pinning(), str(exe), "-k", kernel, "-v", *variants,
               *(["-t", *tunings] if tunings else []), *extra, "--outdir", out]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, text=True, env=bench.env(threads))
        if r.returncode != 0:
            raise RuntimeError(
                f"{' '.join(cmd)} exited {r.returncode}:\n{(r.stdout + r.stderr)[-3000:]}"
            )
        times = parse_times(Path(out), kernel)
        sums = parse_checksums(Path(out), kernel) if check else {}
    return times, sums


def parse_times(out: Path, kernel: str) -> dict[tuple[str, str], float]:
    import csv

    lines = (out / "RAJAPerf-kernel-run-data.csv").read_text().splitlines()
    head = next(
        i for i, line in enumerate(lines) if line.startswith("Kernel") and "Variant" in line
    )
    rows = list(csv.reader(lines[head:]))
    hdr = [h.strip() for h in rows[0]]
    got = {}
    for row in rows[1:]:
        d = dict(zip(hdr, (c.strip() for c in row), strict=False))
        if d.get("Kernel") == f"Apps_{kernel}":
            t = float(d["Mean time per rep (sec.)"])
            if t > 0 and t != float("inf"):
                got[(d["Variant"], d["Tuning"])] = t * 1e6
    return got


def parse_checksums(out: Path, kernel: str) -> dict[tuple[str, str], tuple[float, float]]:
    """(variant, tuning) -> (tolerance, checksum), parsed as bench.parse_checksum does."""
    block = (
        (out / "RAJAPerf-checksum.txt")
        .read_text()
        .split(f"Apps_{kernel}", 1)[1]
        .split("-------", 1)[0]
    )
    got = {}
    for m in re.finditer(r"^(\w+)-(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", block, re.M):
        try:
            got[(m.group(1), m.group(2))] = (float(m.group(4)), float(m.group(5)))
        except ValueError:
            pass
    return got


def merged_overlay(ws: Path, dest: Path) -> dict[str, str]:
    """Every kernel's finalized X-Forge output in one overlay; kernel -> status."""
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    status = {}
    for k in KERNELS:
        src = ws / k / "output" / f"{k}_optimized"
        if not src.is_dir():
            status[k] = "no output (develop code)"
            continue
        if why := bench.check_overlay(k, src):
            status[k] = f"output rejected: {why}"
            continue
        for f in (p for p in src.rglob("*") if p.is_file()):
            (dest / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest / f.relative_to(src))
        status[k] = "optimized: " + ", ".join(
            str(p.relative_to(src)) for p in src.rglob("*") if p.is_file()
        )
    return status


def geomean(xs: list[float]) -> float:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--develop", type=Path, default=WS / "RAJAPerf")
    p.add_argument("--vectorized", type=Path, default=CMP / "vectorized")
    p.add_argument("--ws", type=Path, default=WS / "rajaperf-ws")
    p.add_argument("--spec", type=Path, default=HERE / "specs/default.yaml")
    p.add_argument("--out", type=Path, default=CMP / "results")
    p.add_argument("--rounds", type=int, default=int(os.environ.get("XF_ROUNDS", 5)))
    p.add_argument("--threads", type=int, default=int(os.environ.get("XF_THREADS", 64)))
    p.add_argument("--kernels", nargs="*", default=KERNELS)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    root = CMP / "builds"
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    cmake, built_with = bench.cmake_args()
    status = merged_overlay(a.ws, CMP / "xforge_overlay")
    exes = {
        "develop": bench.build(a.develop.resolve(), None, root, cmake),
        "xforge": bench.build(a.develop.resolve(), CMP / "xforge_overlay", root, cmake),
        "vectorized": bench.build(a.vectorized.resolve(), None, root, cmake),
    }
    raw: dict = {"built_with": built_with, "pinning": " ".join(bench.pinning()), "threads": a.threads,
                 "rounds": a.rounds, "xforge_status": status, "results": {}}  # fmt: skip

    for k in a.kernels:
        for size in ("llc", "dram"):
            extra, _ = bench.size_args(a.spec, size)
            rec: dict = {"checks": {}, "times": {arm: {} for arm in ARMS}}
            try:
                for (
                    arm
                ) in ARMS:  # correctness: every timed tuning against the binary's own Base_Seq
                    tun = None if arm == "vectorized" else ["default"]
                    _, sums = run_proc(exes[arm], k, extra, ["Base_Seq", "Base_OpenMP"], tun,
                                       a.threads, runs, check=True)  # fmt: skip
                    ref = sums[("Base_Seq", "default")]
                    for (v, t), (tol, cks) in sums.items():
                        if v == "Base_OpenMP":
                            rel = abs(cks - ref[1]) / max(abs(ref[1]), 1e-300)
                            rec["checks"][f"{arm}/{t}"] = {
                                "rel": rel,
                                "tol": tol,
                                "pass": rel <= tol,
                            }
                for i in range(a.rounds):
                    for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                        tun = None if arm == "vectorized" else ["default"]
                        times, _ = run_proc(
                            exes[arm], k, extra, ["Base_OpenMP"], tun, a.threads, runs
                        )
                        for (_, t), us in times.items():
                            rec["times"][arm].setdefault(t, []).append(us)
            except Exception as exc:  # one kernel's failure must not stop the rest
                rec["error"] = str(exc)[-2000:]
            raw["results"][f"{k}/{size}"] = rec
            (a.out / "raw.json").write_text(json.dumps(raw, indent=1))
            print(f"{k}/{size}: {'error' if 'error' in rec else 'ok'}", flush=True)

    write_report(raw, a.out / "COMPARISON.md")
    return 0


def write_report(raw: dict, path: Path) -> None:
    med = lambda xs: statistics.median(xs) if xs else float("nan")  # noqa: E731
    lines = [
        "# develop vs X-Forge vs vectorized (Base_OpenMP, one node, interleaved)", "",
        f"Built with `{raw['built_with']}`; {raw['threads']} threads, `{raw['pinning']}`, "
        f"OMP_PLACES=cores OMP_PROC_BIND=close; median of {raw['rounds']} interleaved process runs per arm. "
        "Speedup = develop default time / arm time. vectorized: its fastest tuning (all tunings run). "
        "A failed checksum marks the arm with `FAIL` and excludes it from the geomean.", "",
        "| Kernel | size | develop us | X-Forge us | X-Forge speedup | vectorized best | vectorized us | vectorized speedup | X-Forge / vectorized |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]  # fmt: skip
    sp = {"xforge": {"llc": [], "dram": []}, "vectorized": {"llc": [], "dram": []}}
    for key, rec in raw["results"].items():
        k, size = key.split("/")
        if "error" in rec:
            lines.append(f"| {k} | {size} | error: {rec['error'].splitlines()[-1][:120]} |||||||")
            continue
        ok = lambda arm, t, rec=rec: rec["checks"].get(f"{arm}/{t}", {}).get("pass", False)  # noqa: E731
        dev = med(rec["times"]["develop"].get("default", []))
        xf = med(rec["times"]["xforge"].get("default", []))
        vt = {t: med(v) for t, v in rec["times"]["vectorized"].items() if ok("vectorized", t)}
        vbest = min(vt, key=vt.get) if vt else None
        s_xf = dev / xf if ok("xforge", "default") else float("nan")
        s_v = dev / vt[vbest] if vbest else float("nan")
        sp["xforge"][size].append(s_xf)
        sp["vectorized"][size].append(s_v)
        xf_txt = f"{s_xf:.2f}x" if ok("xforge", "default") else "FAIL"
        lines.append(f"| {k} | {size} | {dev:.1f} | {xf:.1f} | {xf_txt} | {vbest or 'FAIL'} | "
                     f"{vt.get(vbest, float('nan')):.1f} | {s_v:.2f}x | {s_xf / s_v:.2f} |")  # fmt: skip
    lines += ["", "| geomean | X-Forge | vectorized |", "|---|---:|---:|"]
    for size in ("llc", "dram"):
        lines.append(
            f"| {size} | {geomean(sp['xforge'][size]):.2f}x | {geomean(sp['vectorized'][size]):.2f}x |"
        )
    both = lambda arm: geomean(sp[arm]["llc"] + sp[arm]["dram"])  # noqa: E731
    lines.append(f"| both | {both('xforge'):.2f}x | {both('vectorized'):.2f}x |")
    lines += ["", "X-Forge output per kernel:", ""]
    lines += [f"- {k}: {s}" for k, s in raw["xforge_status"].items()]
    bad = [f"{key} {arm}: rel {c['rel']:.2e} > tol {c['tol']:.1e}" for key, rec in raw["results"].items()
           for arm, c in rec.get("checks", {}).items() if not c["pass"]]  # fmt: skip
    lines += ["", "Checksum failures:", ""] + ([f"- {b}" for b in bad] or ["- none"])
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else CMP / "results"
        write_report(json.loads((out / "raw.json").read_text()), out / "COMPARISON.md")
        sys.exit(0)
    sys.exit(main())
