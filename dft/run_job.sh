#!/usr/bin/env bash
# Run any pipeline command as a small Slurm job on a compute node, so nothing
# executes on the login node. The command runs in dft/ with cluster.env sourced,
# the Python module loaded and .venv activated.
#
#   bash run_job.sh python prepare.py --config configs/sio2.yaml --input uflow_S1=... --with-reference
#   bash run_job.sh python collect.py --run-root runs/SiO2
#   bash run_job.sh python plot_fig5.py --run-root runs/SiO2
#   bash run_job.sh bash tests/run_mock_test.sh .venv/bin/python
#
# The job's log goes to dft/logs/job_<id>.out. With WAIT=1 the script waits
# for the job and prints the log. Resources: JOB_CPUS (2), JOB_MEM (8G),
# JOB_TIME (01:00:00).
set -euo pipefail
DFT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DFT_ROOT
source "$DFT_ROOT/cluster.env"
[[ $# -ge 1 ]] || { sed -n '2,14p' "$0"; exit 1; }

mkdir -p "$DFT_ROOT/logs/job_scripts"
CMD=$(printf '%q ' "$@")
JOB_SCRIPT="$DFT_ROOT/logs/job_scripts/job_$(date +%Y%m%d_%H%M%S)_$$.sh"
cat > "$JOB_SCRIPT" <<EOF
#!/bin/bash
set -eo pipefail
cd "$DFT_ROOT"
source cluster.env
if [[ -n "\$PY_MODULES" ]]; then module load \$PY_MODULES; fi
if [[ -d "\$DFT_VENV" ]]; then source "\$DFT_VENV/bin/activate"; fi
echo "[\$(hostname)] \$(date)  $CMD"
$CMD
EOF

args=(${SLURM_ACCOUNT:+--account="$SLURM_ACCOUNT"} --job-name=dft-tool --nodes=1 --ntasks=1
      --cpus-per-task="${JOB_CPUS:-2}" --mem="${JOB_MEM:-8G}" --time="${JOB_TIME:-01:00:00}"
      --output="$DFT_ROOT/logs/job_%j.out")
[[ -n "$SLURM_PARTITION" ]] && args+=(--partition="$SLURM_PARTITION")
[[ -n "$SLURM_QOS" ]] && args+=(--qos="$SLURM_QOS")

if [[ -n "${WAIT:-}" ]]; then
    out=$(sbatch --parsable --wait "${args[@]}" "$JOB_SCRIPT") && rc=0 || rc=$?
    jid=${out%%;*}
    cat "$DFT_ROOT/logs/job_${jid}.out"
    exit $rc
fi
jid=$(sbatch --parsable "${args[@]}" "$JOB_SCRIPT")
echo "submitted job ${jid%%;*} -> $DFT_ROOT/logs/job_${jid%%;*}.out"
