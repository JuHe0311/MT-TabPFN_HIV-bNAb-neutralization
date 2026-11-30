#!/bin/bash
#SBATCH --job-name=bnab_epiF
#SBATCH --array=0-17                        # 18 combos: 3 accessory x 2 modes x 3 biases
#SBATCH --chdir=
#SBATCH --output=logs/bnab_%A_%a.out        # %A = job ID, %a = array task ID
#SBATCH --error=logs/bnab_%A_%a.err
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00                     # <-- per job; adjust once you know a real runtime

mkdir -p logs

# --- activate the conda env ---
source ~/miniforge3/etc/profile.d/conda.sh
conda activate env

# --- build the parameter grid ---
combos=()
for mode in MT-class MT-all; do
  for bias in N lj lu; do
    for acc in None All Split; do
      combos+=("--mode ${mode} --bias-config ${bias} --include-accessory ${acc}")
    done
  done
done

args=${combos[$SLURM_ARRAY_TASK_ID]}

echo "===================================================="
echo "Array task ${SLURM_ARRAY_TASK_ID}: ${args} --only-epitopes False"
echo "Node: $(hostname)   Started: $(date)"
echo "===================================================="

python bNAbs.py ${args} --only-epitopes "False" --patch-task-column "True"

echo "Finished task ${SLURM_ARRAY_TASK_ID} at $(date)"
