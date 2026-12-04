#!/usr/bin/env bash
#SBATCH --partition=emr
#SBATCH --constraint=ddr5600
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
# develop vs X-Forge vs vectorized on one node (compare.py), e.g. after a submit.sh run:
#   sbatch --dependency=afterany:<jobs> --export=ALL,RUNNER=$PWD/rajaperf \
#     --output=../rajaperf-compare/cmp-%j.log rajaperf/compare.sbatch [compare.py args]
# RUNNER is this directory (sbatch runs a spooled copy of this file); XF_PYTHON and CMP_ROOT
# override the defaults.
set -euo pipefail
: "${RUNNER:?this directory, e.g. --export=ALL,RUNNER=\$PWD/rajaperf}"
XF_PYTHON=${XF_PYTHON:-$(cd "$RUNNER/../.." && pwd)/.xf-test-venv/bin/python}
export XF_CPUS=${XF_CPUS:-0-63} XF_MEMNODE=${XF_MEMNODE:-0} XF_THREADS=${XF_THREADS:-64}
echo "== $(date -Is) on $(hostname), job ${SLURM_JOB_ID:-none}"
lscpu | grep -E "Model name|Core\(s\) per socket|Socket\(s\)|NUMA node[0-9] CPU"
"$XF_PYTHON" "$RUNNER/compare.py" "$@"
echo "== $(date -Is) done"
