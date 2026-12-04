# Xe-Forge-Runners
![GitHub License](https://img.shields.io/github/license/IntelLabs/Xe-Forge-Runners)

This repository collects runners for [X-Forge](https://github.com/IntelLabs/X-Forge):
scripts that point X-Forge at a code base outside it, build and time that code base's
kernels as X-Forge's external benchmark, and run the optimizations as batch jobs.

| Runner | What it optimizes |
|---|---|
| [rajaperf/](rajaperf/) | The `Base_OpenMP` variant of the RAJAPerf Apps kernels, one Slurm job per kernel |

A runner expects an X-Forge checkout next to this repository (`../X-Forge`, or `XF_ROOT`)
with its `.env` holding the LLM endpoint, and a Python environment that imports `x_forge`
(`XF_PYTHON`). Each runner's scripts say in their header what else they read.

## rajaperf

```bash
rajaperf/submit.sh                 # the ten Apps kernels, one job each
rajaperf/submit.sh VOL3D ENERGY    # some of them
```

`submit.sh` finds RAJAPerf at `../RAJAPerf` (or `RAJAPERF`) and writes workspaces, logs and
the lessons ledger to `../rajaperf-ws` (or `WS_ROOT`). `bench.py` is the external benchmark:
it builds the suite with the trial's files in place and times baseline and trial at the
sizes in `specs/default.yaml`.

`compare.py` (Slurm: `compare.sbatch`) builds develop, develop with every kernel's X-Forge
output, and libxsmm/RAJAPerf's `vectorized` branch with the same compiler and flags, checks
their checksums and times them interleaved on one node; it writes `COMPARISON.md` to
`../rajaperf-compare/results` (or `CMP_ROOT`):

```bash
git -C ../RAJAPerf worktree add ../rajaperf-compare/vectorized origin/vectorized
sbatch --dependency=afterany:<kernel jobs> --export=ALL,RUNNER=$PWD/rajaperf \
  --output=../rajaperf-compare/cmp-%j.log rajaperf/compare.sbatch
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [Apache License 2.0](LICENSE).
