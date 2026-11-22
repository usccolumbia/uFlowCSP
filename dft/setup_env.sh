#!/usr/bin/env bash
# One-time setup on the cluster: create dft/.venv with the pipeline's Python packages.
#   bash setup_env.sh
set -euo pipefail
DFT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DFT_ROOT
source "$DFT_ROOT/cluster.env"

if [[ -n "$PY_MODULES" ]]; then
    module load $PY_MODULES
fi

PY=""
for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1 &&
       "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PY="$cand"; break
    fi
done
if [[ -z "$PY" ]]; then
    echo "No python >= 3.10 found. Set PY_MODULES in cluster.local.env (see 'module avail python')." >&2
    exit 1
fi

echo "Using $($PY --version) at $(command -v $PY)"
"$PY" -m venv "$DFT_VENV"
source "$DFT_VENV/bin/activate"
pip install --upgrade pip
pip install -r "$DFT_ROOT/requirements.txt"
python -c "import pymatgen.core, pandas, matplotlib, yaml; print('dft env OK')"
