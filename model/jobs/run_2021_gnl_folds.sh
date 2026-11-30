#!/bin/bash
# =============================================================================
# run_2021_gnl_folds.sh
#
# TabPFN on the CATNAP-2021 data using Shimagaki et al.'s (GNL) 5-fold
# train/test split instead of our own, so the TabPFN numbers are directly
# comparable to GNL on an IDENTICAL test set. This is the run behind Fig. 3b.
#
# Identical to task 8 of run_all_paper.sh -- kept as a standalone script so the
# GNL-fold run can be submitted on its own without the whole array.
#
# Inputs:
#     data/catnap2021_glyco_data.parquet                  the plain 2021 data
#     data/GNL_folds.csv                                  GNL's fold assignment
#     data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl    Jaccard on THOSE folds
#
# The fold map is applied at load time via --fold_file, so no separate
# GNL-split parquet is needed. The Jaccard MUST be the one recomputed on the
# GNL folds: it is derived from each fold's training labels, so a Jaccard built
# on any other split would leak test labels into the attention bias. Rebuild it with preprocessing/make_gnl_folds.py if missing.
#
# Settings mirror the main CATNAP-2024 run:
#     MODE=MT-class  BIAS=lj  ACCESSORY=Split  PATCH_TASK_COLUMN=True
# The output CSV carries a "-GNL_folds" tag taken from the fold file's name, so
# it cannot overwrite a standard-split result.
#
# Run from the flat cluster dir that holds bNAbs.py, patches.py, bias.py,
# utils.py and data/:
#       sbatch run_2021_gnl_folds.sh
# =============================================================================

#SBATCH --job-name=bnab_gnl_folds
#SBATCH --chdir=   # <-- set to your run dir
#SBATCH --output=logs/bnab_gnl_%j.out
#SBATCH --error=logs/bnab_gnl_%j.err
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail
mkdir -p logs results

source ~/miniforge3/etc/profile.d/conda.sh
conda activate env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATA="./data/catnap2021_glyco_data.parquet"
JACC="./data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl"
FOLDS="./data/GNL_folds.csv"

echo "===================================================="
echo "GNL-fold 2021 run   Node: $(hostname)   GPU: ${CUDA_VISIBLE_DEVICES:-unset}   Started: $(date)"
echo "===================================================="

echo "--- preflight ---"
for f in "${DATA}" "${JACC}" "${FOLDS}" "./data/catnap2021_glyco_data_classes.py" \
         "bNAbs.py" "patches.py" "bias.py" "utils.py"; do
    [[ -f "$f" ]] || { echo "MISSING: $f (cwd $(pwd))" >&2; exit 1; }
    echo "  ok  $f"
done

grep -q -- "--classes_file" bNAbs.py \
    || { echo "ERROR: bNAbs.py has no --classes_file option" >&2; exit 1; }

python bNAbs.py \
    --data_file    "${DATA}" \
    --jaccard_file "${JACC}" \
    --fold_file    "${FOLDS}" \
    --classes_file ./data/catnap2021_glyco_data_classes.py \
    --mode MT-class --bias-config lj \
    --include-accessory Split --only-epitopes False --patch-task-column True

echo "  result -> results/MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv"
echo "Finished at $(date)"
