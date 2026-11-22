#!/usr/bin/env bash
# End-to-end dry run with a fake VASP: prepare -> run (with injected crashes,
# restarts and a wall-time stop) -> collect -> plot. Needs only the Python env.
#   bash tests/run_mock_test.sh [PYTHON]
# On the cluster (no license needed), as a compute job:
#   bash run_job.sh bash tests/run_mock_test.sh .venv/bin/python
set -euo pipefail
DFT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${1:-python}"
# The fake VASP runs inside each calc folder, so a relative interpreter path
# must be made absolute (without resolving the venv symlink).
if [[ "$PY" == */* ]]; then PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"; fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/dft_mock.XXXXXX")"
echo "work dir: $WORK"

"$PY" "$DFT_ROOT/tests/make_fake_inputs.py" "$WORK/inputs" --n 12

# Fake POTCAR library (only the TITEL line is checked).
mkdir -p "$WORK/potcars/Si" "$WORK/potcars/O"
echo "  PAW_PBE Si 05Jan2001"$'\n'"   TITEL  = PAW_PBE Si 05Jan2001" > "$WORK/potcars/Si/POTCAR"
echo "  PAW_PBE O 08Apr2002"$'\n'"   TITEL  = PAW_PBE O 08Apr2002"   > "$WORK/potcars/O/POTCAR"
export VASP_POTCAR_DIR="$WORK/potcars"
export VASP_CMD="$PY $DFT_ROOT/tests/mock_vasp.py"
# Independent of any enclosing Slurm job's time limit (the driver reads it via
# squeue otherwise); step 1 below overrides this with a 3-second deadline.
export DFT_DEADLINE_EPOCH=$(( $(date +%s) + 864000 ))

RUN="$WORK/run"
"$PY" "$DFT_ROOT/prepare.py" --config "$DFT_ROOT/configs/sio2.yaml" --run-root "$RUN" \
    --input uflow_S1="$WORK/inputs/uflow_S1" --input uflow_S5="$WORK/inputs/uflow_S5" \
    --input crystalflow_S100="$WORK/inputs/crystalflow_S100" --with-reference

# 0) A VASP_CMD that cannot start must abort (exit 4) without marking anything failed.
set +e
VASP_CMD="/nonexistent/vasp_std" "$PY" "$DFT_ROOT/run_relax.py" --run-root "$RUN" --calc reference/mp-7000
rc=$?
set -e
[[ $rc -eq 4 ]] || { echo "FAIL: expected exit 4 for a missing VASP binary, got $rc"; exit 1; }
[[ ! -e "$RUN/calcs/reference/mp-7000/result.json" ]] || { echo "FAIL: setup error left a result.json"; exit 1; }
echo "OK: missing VASP binary aborts cleanly (exit 4)"

# 1) Wall-time path: a deadline 3 s away with a 0.5 s/step fake VASP must stop
#    cleanly (exit 3) and leave the calc resumable.
"$PY" "$DFT_ROOT/run_relax.py" --run-root "$RUN" --list-pending > "$WORK/pending.txt"
set +e
DFT_POLL_SECONDS=0.5 MOCK_SLEEP=0.5 DFT_DEADLINE_EPOCH=$(( $(date +%s) + 3 )) "$PY" - "$DFT_ROOT" "$RUN" "$WORK" <<'EOF'
import sys, subprocess, os
root, run, work = sys.argv[1:]
cfg = os.path.join(run, "config.yaml")
txt = open(cfg).read()
# Shrink margins so a 3-second job can exercise them.
open(cfg, "w").write(txt.replace("walltime_margin_min: 20", "walltime_margin_min: 0.03")
                        .replace("min_minutes_to_start: 30", "min_minutes_to_start: 0.0"))
rc = subprocess.call([sys.executable, f"{root}/run_relax.py", "--run-root", run,
                      "--task-list", f"{work}/pending.txt", "--task-index", "0", "--chunk", "1"])
open(cfg, "w").write(txt)
sys.exit(rc)
EOF
rc=$?
set -e
[[ $rc -eq 3 ]] || { echo "FAIL: expected exit 3 from the wall-time stop, got $rc"; exit 1; }
echo "OK: wall-time stop produced exit 3"

# 2) Everything else, including resuming the interrupted calc.
"$PY" "$DFT_ROOT/run_relax.py" --run-root "$RUN" --all
"$PY" "$DFT_ROOT/collect.py" --run-root "$RUN"
"$PY" "$DFT_ROOT/plot_fig5.py" --run-root "$RUN"
"$PY" "$DFT_ROOT/plot_fig5.py" --run-root "$RUN" --after static
echo "mock pipeline OK -> $RUN/results"
