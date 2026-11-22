#!/usr/bin/env bash
# OPTIONAL: generate input structures with uFlowCSP on a GPU node, for
# compositions you do not already have CIFs for. Needs the repo's own
# environment (README Part 1) and model.ckpt in the repo root.
#
#   sbatch --account=<account> --partition=<gpu partition> \
#          --export=ALL,FORMULA=Si3O6,STEPS="1 5",NUM=200 dft/slurm/generate.sbatch
#
# Output: dft/inputs/<FORMULA>/S<steps>/<FORMULA>/sample_*.cif, ready for
#   prepare.py --input uflow_S1=dft/inputs/Si3O6/S1 --input uflow_S5=dft/inputs/Si3O6/S5
# The formula fixes the cell contents: Si3O6 = 9 atoms, as in the CrystalFlow
# SiO2 study. Invalid samples are dropped, so ask for a few more than you need.
#SBATCH --job-name=uflow-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=uflow_gen_%j.out

set -euo pipefail
: "${FORMULA:?set FORMULA, e.g. Si3O6}"
STEPS="${STEPS:-1 5}"
NUM="${NUM:-200}"
REPO="${REPO:-$SLURM_SUBMIT_DIR}"          # submit from the repository root
CKPT="${CKPT:-$REPO/model.ckpt}"

# TODO: activate the uFlowCSP environment, here or via GEN_ENV_ACTIVATE, e.g.
#   GEN_ENV_ACTIVATE="module load <conda module>; conda activate meanflow"
eval "${GEN_ENV_ACTIVATE:-true}"

cd "$REPO"
for S in $STEPS; do
    python src/uflowcsp.py --ckpt_path "$CKPT" --formula "$FORMULA" \
        --num_samples_per_formula "$NUM" --num_sampling_steps "$S" \
        --save_generated_dir "dft/inputs/$FORMULA/S$S"
done
