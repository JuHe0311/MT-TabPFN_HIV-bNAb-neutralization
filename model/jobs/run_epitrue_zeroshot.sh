#!/bin/bash
#SBATCH --job-name=bnab_epiT_zs
#SBATCH --array=0-5                         # 6 combos: 3 accessory x 2 modes (bias is fixed to N, see below)
#SBATCH --chdir=
#SBATCH --output=logs/bnab_%A_%a.out        # %A = job ID, %a = array task ID
#SBATCH --error=logs/bnab_%A_%a.err
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00                     # <-- per job; adjust once you know a real runtime
# =============================================================================
# Zero-shot (leave-one-antibody-out) sweep on CATNAP-2022, epitope-restricted feature space
# (--only-epitopes True).
# The paper's single zero-shot run is task 7 of run_all_paper.sh; this script is
# the wider sweep around it.
# =============================================================================

set -euo pipefail
mkdir -p logs results

# --- activate the conda env ---
source ~/miniforge3/etc/profile.d/conda.sh
conda activate env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# bNAbs.py defaults to the CATNAP-2022 (LBUM) epitope-class dictionaries, which
# is what this script needs, so no --classes_file is passed.

# --- build the parameter grid ------------------------------------------------
# bias is fixed to N (see header); only mode and accessory vary.
combos=()
for mode in MT-class MT-all; do
  for acc in None All Split; do
    combos+=("--mode ${mode} --bias-config N --include-accessory ${acc}")
  done
done

args=${combos[$SLURM_ARRAY_TASK_ID]}

echo "===================================================="
echo "Array task ${SLURM_ARRAY_TASK_ID}: ${args} --only-epitopes True --zero-shot True"
echo "Node: $(hostname)   Started: $(date)"
echo "===================================================="

python bNAbs.py ${args} --only-epitopes "True" --patch-task-column "True" --zero-shot "True"

echo "Finished task ${SLURM_ARRAY_TASK_ID} at $(date)"
