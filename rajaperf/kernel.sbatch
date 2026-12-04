#!/usr/bin/env bash
#SBATCH --partition=emr
#SBATCH --constraint=ddr5600
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
# One X-Forge optimization of one RAJAPerf kernel on one node. Submit with submit.sh, which
# passes XF_ROOT, RUNNER (this directory), RAJAPERF, WS_ROOT and XF_PYTHON (sbatch runs a
# spooled copy of this file).
set -euo pipefail
K=${1:?kernel name, e.g. VOL3D}
: "${XF_ROOT:?}" "${RUNNER:?}" "${RAJAPERF:?}" "${WS_ROOT:?}" "${XF_PYTHON:?}"
cd "$XF_ROOT"  # where .env (the LLM endpoint) is found

# Timed and checking runs: the first socket's 64 physical cores and its memory only.
export XF_CPUS=${XF_CPUS:-0-63} XF_MEMNODE=${XF_MEMNODE:-0} XF_THREADS=${XF_THREADS:-64}
export XF_ROUNDS=${XF_ROUNDS:-5} XF_RUN_PREFIX=""
# Builds of this job only: jobs on other nodes never share a build directory.
export XF_BUILD_ROOT=$WS_ROOT/builds/$K
export MAX_TRIALS=${MAX_TRIALS:-10} MAX_TURNS=${MAX_TURNS:-200}
export RAJAPERF WS_ROOT XF_PYTHON
SPEC=$RUNNER/specs/$K.yaml
[[ -f $SPEC ]] || SPEC=$RUNNER/specs/default.yaml

echo "== $(date -Is) $K on $(hostname), job ${SLURM_JOB_ID:-none}"
lscpu | grep -E "Model name|Core\(s\) per socket|Socket\(s\)|NUMA node[0-9] CPU"
echo "X-Forge $(git -C "$XF_ROOT" rev-parse --short HEAD)$(git -C "$XF_ROOT" diff --quiet || echo +dirty)," \
     "runner $(git -C "$RUNNER" rev-parse --short HEAD 2>/dev/null || echo none)," \
     "RAJAPerf $(git -C "$RAJAPERF" rev-parse --short HEAD), spec $SPEC"

echo "== baseline survey"
for V in llc dram; do
  "$XF_PYTHON" "$RUNNER/bench.py" --repo "$RAJAPERF" --kernel "$K" --survey \
    --spec "$SPEC" --variant "$V" | sed "s/^/[$V] /"
done | tee "$WS_ROOT/$K.survey.txt"

echo "== optimize"
"$RUNNER/optimize.sh" "$K"
echo "== $(date -Is) done"
