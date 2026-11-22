#!/usr/bin/env bash
# One array task = CHUNK structures from a pending list, run one after another.
# Do not sbatch this directly; use ../submit.sh, which fills in account,
# partition, size and the task list from cluster.env.
#SBATCH --job-name=dft-relax
#SBATCH --nodes=1
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append

set -uo pipefail
: "${DFT_ROOT:?submit via submit.sh}" "${RUN_ROOT:?}" "${TASK_LIST:?}"
source "$DFT_ROOT/cluster.env"

[[ -n "$PY_MODULES" ]] && module load $PY_MODULES
[[ -n "$VASP_MODULES" ]] && module load $VASP_MODULES
ulimit -s unlimited 2>/dev/null || ulimit -s hard   # VASP needs a large stack
source "$DFT_VENV/bin/activate"

echo "job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date)"
echo "ntasks=${SLURM_NTASKS:-?}  VASP_CMD=$VASP_CMD"

# Run python in the background so the batch shell can forward Slurm's early
# USR1 warning (sent 15 min before the limit) to the driver, which then lets
# VASP finish its current ionic step and saves the state for resubmission.
python "$DFT_ROOT/run_relax.py" --run-root "$RUN_ROOT" --task-list "$TASK_LIST" \
    --task-index "${SLURM_ARRAY_TASK_ID:-0}" --chunk "${CHUNK:-1}" ${RUN_ARGS:-} &
PID=$!
trap 'kill -USR1 $PID 2>/dev/null' USR1 TERM
while kill -0 $PID 2>/dev/null; do
    wait $PID          # returns early when a trapped signal arrives
done
wait $PID; rc=$?       # real exit status (3 = stopped for wall time, resubmit)
echo "finished with exit code $rc at $(date)"
exit $rc
