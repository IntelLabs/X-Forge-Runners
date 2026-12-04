#!/usr/bin/env bash
# Optimize the Base_OpenMP variant of one RAJAPerf kernel with X-Forge (dspy-agent engine).
#   rajaperf/optimize.sh VOL3D [more x-forge flags]
# RAJAPERF: the RAJAPerf checkout (read-only); XF_RUN_PREFIX: where timed runs execute
# (e.g. "srun --jobid=<held job> --overlap -N1 -n1 -c256 --cpu-bind=none");
# WS_ROOT: workspaces and the shared lessons ledger; XF_PYTHON: interpreter with x_forge.
set -euo pipefail
K=${1:?kernel name, e.g. VOL3D}
shift
HERE=$(cd "$(dirname "$0")" && pwd)
RAJAPERF=$(cd "${RAJAPERF:?set RAJAPERF to the RAJAPerf checkout}" && pwd)
WS_ROOT=${WS_ROOT:-$PWD/rajaperf-ws}
PY=${XF_PYTHON:-python}
SPEC=$HERE/specs/$K.yaml
[[ -f $SPEC ]] || SPEC=$HERE/specs/default.yaml
mkdir -p "$WS_ROOT"
exec "$PY" -m x_forge.cli --engine "${XF_ENGINE:-dspy-agent}" --dsl cpp --device cpu \
  -n "$K" --workspace "$WS_ROOT/$K" \
  --kernel-repo "$RAJAPERF" --repo-trials \
  -s "$SPEC" \
  --external-benchmark "$PY $HERE/bench.py --repo $RAJAPERF --kernel $K --baseline {baseline} --trial {trial} --spec {spec} --variant {variant}" \
  --lessons "$WS_ROOT/lessons" --max-trials "${MAX_TRIALS:-10}" --no-unitrace "$@"
