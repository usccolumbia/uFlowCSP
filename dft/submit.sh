#!/usr/bin/env bash
# Submit every structure of a run that still needs work as one Slurm job array.
# Safe to re-run at any time: finished structures are skipped, interrupted ones
# resume from their last ionic step.
#
#   bash submit.sh runs/SiO2                      # all pending
#   bash submit.sh runs/SiO2 --label reference    # only the MP reference polymorphs (do this first)
#   bash submit.sh runs/SiO2 --retry-failed       # also restart failed ones from scratch
#   DRY_RUN=1 bash submit.sh runs/SiO2            # print the sbatch command only
set -euo pipefail
DFT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DFT_ROOT
source "$DFT_ROOT/cluster.env"

[[ $# -ge 1 ]] || { sed -n '2,10p' "$0"; exit 1; }
RUN_ROOT="$(cd "$1" && pwd)"; shift
export RUN_ROOT

# --- license / setup checks: fail here, not 200 times in the queue ----------
problems=()
[[ -x "$DFT_VENV/bin/python" ]] || problems+=("python env missing: run 'bash setup_env.sh'")
[[ -n "$VASP_POTCAR_DIR" ]] || problems+=("VASP_POTCAR_DIR is empty (set it in cluster.local.env)")
[[ -z "$VASP_POTCAR_DIR" || -d "$VASP_POTCAR_DIR" ]] || problems+=("VASP_POTCAR_DIR=$VASP_POTCAR_DIR is not a readable directory")
if [[ -z "${SKIP_VASP_CHECK:-}" ]]; then
    ( [[ -n "$PY_MODULES" ]] && module load $PY_MODULES; [[ -n "$VASP_MODULES" ]] && module load $VASP_MODULES
      bin=$(echo "$VASP_CMD" | tr ' ' '\n' | grep -E '^vasp|/vasp' | tail -1)
      [[ -z "$bin" ]] || command -v "$bin" >/dev/null ) 2>/dev/null \
      || problems+=("VASP binary from VASP_CMD='$VASP_CMD' not found after 'module load $VASP_MODULES' (set VASP_BIN / VASP_MODULES in cluster.local.env)")
fi
if (( ${#problems[@]} )); then
    printf 'Cannot submit:\n'; printf '  - %s\n' "${problems[@]}"; exit 1
fi

# --- options ------------------------------------------------------------------
LABELS=() RETRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --label) LABELS+=("$2"); shift 2 ;;
        --retry-failed) RETRY=1; shift ;;
        *) echo "unknown option $1"; exit 1 ;;
    esac
done
RUN_ARGS=""; [[ $RETRY -eq 1 ]] && RUN_ARGS="--retry-failed"

# --- pending list: plain file checks only, nothing is computed on the login node.
# Same rule as run_relax.py --list-pending: no result.json yet, or failed with --retry-failed.
[[ -f "$RUN_ROOT/manifest.csv" ]] || { echo "$RUN_ROOT/manifest.csv missing: run prepare.py first (bash run_job.sh python prepare.py ...)"; exit 1; }
mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/tasklists"
TASK_LIST="$RUN_ROOT/tasklists/pending_$(date +%Y%m%d_%H%M%S).txt"
: > "$TASK_LIST"
# manifest.csv columns: calc_id,label,...,calc_dir (last); written with CRLF line ends.
while IFS=, read -r cid label dir; do
    if (( ${#LABELS[@]} )); then
        keep=0; for l in "${LABELS[@]}"; do [[ "$l" == "$label" ]] && keep=1; done
        (( keep )) || continue
    fi
    res="$RUN_ROOT/$dir/result.json"
    if [[ ! -f "$res" ]]; then
        echo "$cid" >> "$TASK_LIST"
    elif (( RETRY )) && grep -q '"status": "failed"' "$res"; then
        echo "$cid" >> "$TASK_LIST"
    fi
done < <(awk -F, 'NR > 1 { sub(/\r$/, ""); print $1 "," $2 "," $NF }' "$RUN_ROOT/manifest.csv")

N=$(grep -c . "$TASK_LIST" || true)
if [[ "$N" -eq 0 ]]; then
    echo "Nothing pending in $RUN_ROOT."; rm -f "$TASK_LIST"; exit 0
fi
NT=$(( (N + CHUNK - 1) / CHUNK ))
export TASK_LIST CHUNK RUN_ARGS

args=(${SLURM_ACCOUNT:+--account="$SLURM_ACCOUNT"} --ntasks="$NTASKS" --mem-per-cpu="$MEM_PER_CPU" --time="$TIME_LIMIT"
      --array="0-$((NT - 1))%$MAX_PARALLEL" --output="$RUN_ROOT/logs/relax_%A_%a.out"
      --export=ALL)
[[ -n "$SLURM_PARTITION" ]] && args+=(--partition="$SLURM_PARTITION")
[[ -n "$SLURM_QOS" ]] && args+=(--qos="$SLURM_QOS")
# shellcheck disable=SC2206
[[ -n "$EXTRA_SBATCH" ]] && args+=($EXTRA_SBATCH)

echo "$N structures pending -> $NT array tasks of $CHUNK (max $MAX_PARALLEL at once), list: $TASK_LIST"
if [[ -n "${DRY_RUN:-}" ]]; then
    echo sbatch "${args[@]}" "$DFT_ROOT/slurm/relax_array.sbatch"; exit 0
fi
sbatch "${args[@]}" "$DFT_ROOT/slurm/relax_array.sbatch"
