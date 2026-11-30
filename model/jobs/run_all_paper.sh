#!/bin/bash
# =============================================================================
# run_all_paper.sh
#
# Runs every model job needed to reproduce the paper AND the supplement, as one
# SLURM array. Structure follows the existing run_*.sh scripts (same SBATCH
# header, conda env, per-task banners).
#
# Run from the directory that holds bNAbs.py, patches.py, bias.py, utils.py
# and data/   (the flat cluster layout):
#       sbatch run_all_paper.sh
#
# ----------------------------------------------------------------------------
# WHAT EACH TASK PRODUCES  (CSV written to ./results/)
#
#  id  mode     bias acc    epi  data            output CSV                                                            used in
#  --  -------- ---- -----  ---  --------------  --------------------------------------------------------------------  -----------------------------
#   0  ST       -    None   no   2024            ST-None.csv                                                           Tab 1-3, suppl "ST"
#   1  MT-all   N    None   no   2024            MT-all-N-patch_task_column.csv                                        Tab 1, suppl "MT-a"
#   2  MT-all   N    All    no   2024            MT-all-N-patch_task_column-include_All_accessory.csv                  Tab 1-2, suppl "MT-a+"
#   3  MT-class N    Split  no   2024            MT-class-N-patch_task_column-include_Split_accessory.csv              Tab 2-3, suppl "MT-c+"; Fig 3c baseline
#   4  MT-class lu   Split  no   2024            MT-class-lu-patch_task_column-include_Split_accessory.csv             Tab 3, suppl "MT-c+_uni"
#   5  MT-class lj   Split  no   2024            MT-class-lj-patch_task_column-include_Split_accessory.csv             Tab 3-4, Fig 3a, suppl "MT-c+_jac"
#   6  MT-class lj   Split  yes  2024            MT-class-lj-patch_task_column-include_Split_accessory-only_epitopes.csv  Tab 4, suppl "MT-c+_jac,ep"
#   7  MT-class N    Split  no   2024            MT-class-N-patch_task_column-include_Split_accessory-zero_shot.csv    Fig 3c (zero-shot / LOAO)
#   8  MT-class lj   Split  no   2021/GNL folds  MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv   Fig 3b (GNL comparison)
#
# All tables (ROC-AUC and average precision) derive from these CSVs -- each
# stores per-fold out-of-fold probabilities plus the phenotype -- so there are no
# extra runs. The figures are produced in visualization/make_paper_figures.ipynb,
# not here; its supplementary attention section additionally needs a recording
# run (see visualization/README.md).
#
# ----------------------------------------------------------------------------
# TASK 7 -- zero-shot is a flag, not a separate script
# Leave-one-antibody-out lives in bNAbs.py behind --zero-shot True. (An older
# standalone bNAbs_zero_shot.py existed; its only extra feature was
# --exclude-lineage, which the paper does not use, and its Jaccard masking is a
# no-op at --bias-config N. The flag is therefore equivalent here.)
#
# TASK 8 -- CATNAP-2021 on GNL's folds
# Fig 3b compares against GNL (Shimagaki et al.) on IDENTICAL test pairs, so the
# model is run on the 2021 data with GNL's own fold assignment, supplied via
# --fold_file. The matching Jaccard MUST be the one recomputed on those folds
# (data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl); reusing any other
# Jaccard would leak test labels into the attention bias. The output carries a
# "-GNL_folds" tag taken from the fold file's name, so it cannot collide with
# task 5. 
#
# ----------------------------------------------------------------------------
# EPITOPE-CLASS DICTIONARIES (2024 vs 2021)
# bNAbs.py defaults to the CATNAP-2024 (LBUM) class dictionaries. The 2021 task
# passes --classes_file ./data/catnap2021_glyco_data_classes.py to override them.
# The target bnAbs are the same in both; the accessory panels differ (337 vs 344),
# which matters because every task here uses --include-accessory All or Split.
# =============================================================================

#SBATCH --job-name=bnab_paper
#SBATCH --array=0-8
#SBATCH --chdir=  # <-- set to your run dir
#SBATCH --output=logs/bnab_%A_%a.out
#SBATCH --error=logs/bnab_%A_%a.err
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00                       

set -euo pipefail
mkdir -p logs results

source ~/miniforge3/etc/profile.d/conda.sh
conda activate env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- data files -------------------------------------------------------------
DATA_2024="./data/lbum_glyco_data.parquet";       JACC_2024="./data/lbum_Jaccard_full.pkl"
DATA_2021="./data/catnap2021_glyco_data.parquet"
JACC_2021_GNL="./data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl"
FOLDS_GNL="./data/GNL_folds.csv"
CLASSES_2021="./data/catnap2021_glyco_data_classes.py"
COMMON_2024="--data_file ${DATA_2024} --jaccard_file ${JACC_2024}"

TID="${SLURM_ARRAY_TASK_ID}"
TAG="${SLURM_ARRAY_JOB_ID:-local}_${TID}"

# bNAbs.py defaults to the CATNAP-2024 (LBUM) epitope-class dictionaries. The
# 2021 task passes --classes_file to override them; nothing edits bNAbs.py.

echo "===================================================="
echo "Array task ${TID}   Node: $(hostname)   GPU: ${CUDA_VISIBLE_DEVICES:-unset}   Started: $(date)"
echo "===================================================="

case "${TID}" in
  0) python bNAbs.py ${COMMON_2024} --mode ST \
        --include-accessory None --only-epitopes False ;;
  1) python bNAbs.py ${COMMON_2024} --mode MT-all --bias-config N \
        --include-accessory None  --only-epitopes False --patch-task-column True ;;
  2) python bNAbs.py ${COMMON_2024} --mode MT-all --bias-config N \
        --include-accessory All   --only-epitopes False --patch-task-column True ;;
  3) python bNAbs.py ${COMMON_2024} --mode MT-class --bias-config N \
        --include-accessory Split --only-epitopes False --patch-task-column True ;;
  4) python bNAbs.py ${COMMON_2024} --mode MT-class --bias-config lu \
        --include-accessory Split --only-epitopes False --patch-task-column True ;;
  5) python bNAbs.py ${COMMON_2024} --mode MT-class --bias-config lj \
        --include-accessory Split --only-epitopes False --patch-task-column True ;;
  6) python bNAbs.py ${COMMON_2024} --mode MT-class --bias-config lj \
        --include-accessory Split --only-epitopes True  --patch-task-column True ;;

  7) # zero-shot (LOAO) on CATNAP-2024. --bias-config N is required by bNAbs.py:
     # a label-derived bias would leak the held-out bnAb's labels.
     python bNAbs.py ${COMMON_2024} --mode MT-class --bias-config N \
        --include-accessory Split --only-epitopes False --patch-task-column True \
        --zero-shot True ;;

  8) # CATNAP-2021 on GNL's folds, for Fig 3b. The 2021 class dicts are passed
     # with --classes_file, and the Jaccard must be the one recomputed on the
     # GNL folds.
     echo "--- preflight (2021 / GNL folds) ---"
     for f in "${DATA_2021}" "${JACC_2021_GNL}" "${FOLDS_GNL}" \
              "${CLASSES_2021}"; do
         [[ -f "$f" ]] || { echo "MISSING: $f (cwd $(pwd))" >&2; exit 1; }; echo "  ok  $f"
     done
     python bNAbs.py \
        --data_file    "${DATA_2021}" \
        --jaccard_file "${JACC_2021_GNL}" \
        --fold_file    "${FOLDS_GNL}" \
        --classes_file "${CLASSES_2021}" \
        --mode MT-class --bias-config lj \
        --include-accessory Split --only-epitopes False --patch-task-column True
     echo "  result -> results/MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv"
     ;;

  *) echo "no job for task id ${TID}" >&2; exit 1 ;;
esac

echo "Finished task ${TID} at $(date)"
