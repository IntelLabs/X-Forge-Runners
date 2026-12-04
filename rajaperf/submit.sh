#!/usr/bin/env bash
# Submit one Slurm job per RAJAPerf kernel, each optimizing its Base_OpenMP variant:
#   rajaperf/submit.sh                 # the ten apps kernels
#   rajaperf/submit.sh VOL3D ENERGY    # some of them
# XF_ROOT (the X-Forge checkout, default: a sibling of this repository), RAJAPERF, WS_ROOT,
# XF_PYTHON, MAX_TRIALS, MAX_TURNS and SBATCH_ARGS (e.g. "--time=4:00:00")
# override the defaults below; STAGGER (default 120 s) spaces the job starts, so the agents'
# first, uncached prompts do not all hit the LLM's per-minute token limit at once. Every
# submission is appended to $WS_ROOT/submissions.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
XF_ROOT=$(cd "${XF_ROOT:-$HERE/../../X-Forge}" && pwd)
RAJAPERF=$(cd "${RAJAPERF:-$XF_ROOT/../RAJAPerf}" && pwd)
WS_ROOT=${WS_ROOT:-$(cd "$XF_ROOT/.." && pwd)/rajaperf-ws}
XF_PYTHON=${XF_PYTHON:-$(cd "$XF_ROOT/.." && pwd)/.xf-test-venv/bin/python}
KERNELS=("$@")
[[ ${#KERNELS[@]} -gt 0 ]] || KERNELS=(DIFFUSION3DPA EDGE3D ENERGY FEMSWEEP INTSC_HEXRECT
  MASS3DEA MASS3DPA_ATOMIC MASSVEC3DPA NODAL_ACCUMULATION_3D VOL3D)

[[ -f $XF_ROOT/.env ]] || { echo "no $XF_ROOT/.env: the LLM endpoint is configured there" >&2; exit 1; }
"$XF_PYTHON" -c "import x_forge" || { echo "$XF_PYTHON cannot import x_forge" >&2; exit 1; }
mkdir -p "$WS_ROOT/logs"
delay=0
for K in "${KERNELS[@]}"; do
  [[ -f $RAJAPERF/src/apps/$K-OMP.cpp ]] || { echo "no kernel $K in $RAJAPERF" >&2; exit 1; }
  # shellcheck disable=SC2086
  id=$(sbatch --parsable --job-name "xf-$K" --output "$WS_ROOT/logs/$K-%j.log" \
    --begin="now+${delay}" \
    --export=ALL,XF_ROOT="$XF_ROOT",RUNNER="$HERE",RAJAPERF="$RAJAPERF",WS_ROOT="$WS_ROOT",XF_PYTHON="$XF_PYTHON" \
    ${SBATCH_ARGS:-} "$HERE/kernel.sbatch" "$K")
  echo "$(date -Is) $K job $id log $WS_ROOT/logs/$K-$id.log" | tee -a "$WS_ROOT/submissions.txt"
  delay=$((delay + ${STAGGER:-120}))
done
