#!/bin/bash
#SBATCH --job-name=gnl_fig6
#SBATCH --array=0-1                         # 0 = CATNAP 2024, 1 = CATNAP 2021
#SBATCH --output=logs/gnl_fig6_%A_%a.out    # %A = job ID, %a = array task
#SBATCH --error=logs/gnl_fig6_%A_%a.err
# No --chdir on purpose. Slurm defaults the working directory to wherever you
# ran sbatch from, so SUBMIT FROM INSIDE THE REPO:
#     cd <repo> && mkdir -p logs && sbatch run_fig6.sh
# A --chdir pointing at a path that does not exist (or that has no logs/
# subdirectory) makes slurm unable to create the --output file, and it then
# kills the job before the script runs - the job flashes through CG and leaves
# logs/ completely empty. The preflight below verifies the cwd is a checkout.
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
# =============================================================================
# Reproduce the GNL performance values of Figure 6 (Shimagaki et al. 2026) on
# BOTH CATNAP vintages, and export raw per-pair predictions for AUROC.
#
#   array task 0  CATNAP Nov 2024   raw-data/catnap_single.csv       (ships with the repo)
#   array task 1  CATNAP Jul 2021   raw-data/catnap_single_2021.csv  (from 00_get_catnap_2021.sh)
#

if [[ ! -f src/tools_imputation_minimum.jl ]]; then
    echo "ERROR: $(pwd) is not a paper-ic50-prediction checkout." >&2
    echo "  cd into the repo and submit from there:" >&2
    echo "     cd <repo> && mkdir -p logs && sbatch run_fig6.sh" >&2
    exit 1
fi

#     sbatch run_fig6.sh                  # both vintages
#     sbatch --array=1 run_fig6.sh        # just the 2021 one
# =============================================================================

set -euo pipefail

trap 'echo "ERROR: ${BASH_SOURCE[0]} failed at line $LINENO (exit $?)" >&2' ERR

echo "job ${SLURM_JOB_ID:-local}  array task ${SLURM_ARRAY_TASK_ID:-none}  on $(hostname)  at $(date)"
echo "cwd: $(pwd)"

mkdir -p logs

# --- configuration -----------------------------------------------------------
JULIA_PKGS=(CSV DataFrames StatsBase Distributions Clustering)
N_FOLDS=5             
N_REPEATS=10                            
THRESHOLD=50          

export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-path_to_julia.julia}"
mkdir -p "$JULIA_DEPOT_PATH"

export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}


CONDA_SH="${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
if [[ ! -f "$CONDA_SH" ]]; then
    echo "conda profile script not found: $CONDA_SH" >&2
    echo "  find yours with:  conda info --base" >&2
    echo "  then re-run with: CONDA_SH=<base>/etc/profile.d/conda.sh sbatch ..." >&2
    exit 1
fi
set +u
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "${CONDA_ENV:-path_to_env}"
set -u
echo "conda env: ${CONDA_DEFAULT_ENV:-unknown}   python: $(command -v python)"

# --- make julia available ----------------------------------------------------
JULIA_MODULE="${JULIA_MODULE:-}"
JULIA_BIN="${JULIA_BIN:-}"

if [[ -n "$JULIA_MODULE" ]]; then
    # `module` is a shell function and is often absent in a non-interactive
    # shell, so initialise it first if need be.
    if ! command -v module >/dev/null 2>&1; then
        for init in /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh; do
            if [[ -f "$init" ]]; then set +u; source "$init"; set -u; break; fi
        done
    fi
    set +u; module load "$JULIA_MODULE"; set -u
    echo "module loaded: $JULIA_MODULE"
fi
if [[ -n "$JULIA_BIN" ]]; then
    [[ -x "$JULIA_BIN" ]] || { echo "JULIA_BIN is not executable: $JULIA_BIN" >&2; exit 1; }
    export PATH="$(dirname "$JULIA_BIN"):$PATH"
fi

if ! command -v julia >/dev/null 2>&1; then
    cat >&2 <<'MSG'
ERROR: julia is not on PATH on this node.

Find out which applies, on a LOGIN node:

  1. a module exists:
         module avail julia          # or: module spider julia
     then submit with it named, e.g.
         JULIA_MODULE=julia/1.10.4 sbatch run_fig6.sh

  2. no module - install it yourself, into folder rather than home quota:
         export JULIAUP_DEPOT_PATH=path
         export JULIA_DEPOT_PATH=path
         curl -fsSL https://install.julialang.org | sh -s -- --yes
         juliaup add 1.10 && juliaup default 1.10
     then submit with
         JULIA_BIN=$JULIAUP_DEPOT_PATH/bin/julia sbatch run_fig6.sh

Their notebooks declare Julia 1.8.2. 1.10 (the LTS) runs their code fine in
normal use; if anything errors on syntax, `juliaup add 1.8.5` matches them most
closely.
MSG
    exit 1
fi
echo "julia: $(command -v julia)  $(julia --version)"

# --- one-time Julia package install ------------------------------------------
if [[ "${SETUP_ONLY:-0}" == "1" ]]; then
    echo "installing Julia packages into $JULIA_DEPOT_PATH"
    julia -e 'using Pkg
              for p in ARGS
                  @info "installing $p"; Pkg.add(p)
              end
              Pkg.precompile()' "${JULIA_PKGS[@]}"
    echo "done - now: sbatch run_fig6.sh"
    exit 0
fi

# --- which dataset is this array task? ---------------------------------------
TAGS=(2024 2021)
ASSAYS=(raw-data/catnap_single.csv raw-data/catnap_single_2021.csv)
IDX=${SLURM_ARRAY_TASK_ID:-0}
TAG=${TAGS[$IDX]}
ASSAY=${ASSAYS[$IDX]}
OUT_DIR="$PWD/output_${TAG}"
PERF="fig6_performance_${TAG}.csv"

# Julia runs with cwd = note/, so these must be absolute.
export GNL_ASSAY_CSV="$PWD/$ASSAY"
export GNL_DIR_OUT="$OUT_DIR"
mkdir -p "$OUT_DIR"

# --- preflight ---------------------------------------------------------------
echo "--- preflight (array task $IDX -> CATNAP $TAG) ---"
for f in src/tools_imputation_minimum.jl \
         note/01_preprocess.jl \
         note/02_gnl_fold.jl \
         03_auroc.py \
         "$ASSAY" \
         raw-data/env_feature_catnap.txt \
         raw-data/catnap_antibody-types_w_class_O.csv \
         processed-data/var_reg_char_25-12-30_14-8_V1toV5_merged.csv; do
    if [[ ! -f "$f" ]]; then
        echo "MISSING: $f  (cwd: $(pwd))" >&2
        if [[ "$f" == "raw-data/catnap_single_2021.csv" ]]; then
            echo "  -> run 00_get_catnap_2021.sh on your laptop (it needs Docker)" >&2
            echo "     and copy its catnap_single_2021.csv into raw-data/ here." >&2
            echo "     Or submit only the 2024 task: sbatch --array=0 run_fig6.sh" >&2
        fi
        exit 1
    fi
    echo "  ok  $f"
done
ls raw-data/virseqs_aa_O_*.fasta >/dev/null || {
    echo "MISSING: raw-data/virseqs_aa_O_*.fasta" >&2; exit 1; }

julia -e 'missing_pkgs = String[]
          for p in ARGS
              try
                  @eval using $(Symbol(p))
              catch
                  push!(missing_pkgs, p)
              end
          end
          isempty(missing_pkgs) ||
              error("missing Julia packages: " * join(missing_pkgs, ", ") *
                    "\nRun on a login node first: SETUP_ONLY=1 bash run_fig6.sbatch")
          println("  ok  all ", length(ARGS), " Julia packages import")' "${JULIA_PKGS[@]}"

# Record the vintage in the log. This is the easiest thing to get wrong and the
# whole comparison depends on it.
echo
echo "===================================================="
echo "CATNAP $TAG"
echo "  assay table : $ASSAY"
echo "                $(( $(wc -l < "$ASSAY") - 1 )) rows, modified $(date -r "$ASSAY" '+%Y-%m-%d')"
echo "  output dir  : $OUT_DIR"
echo "  Node: $(hostname)   Started: $(date)"
echo "===================================================="

# --- 1. their preprocessing (once per dataset, cached) -----------------------
echo
echo "1/3  preprocessing (their process.ipynb)  $(date)"
if [[ -f "$OUT_DIR/projected_seq_PCA_O.txt" ]]; then
    echo "  $OUT_DIR/projected_seq_PCA_O.txt exists - skipping (delete to redo)"
else
    ( cd note && julia 01_preprocess.jl )
fi

# --- 2. GNL, one run per fold ------------------------------------------------
# Standard k-fold cross-validation: the five folds of a repeat are one
# partition of the observed entries, each withheld in turn, so every observed
# value gets exactly one out-of-fold prediction. One julia process per fold
# simply because their notebook code is top-level and mutates IC50_in_process
# in place - launching it per fold is safer than wrapping their cells in a loop.
for r in $(seq 1 "$N_REPEATS"); do
    for i in $(seq 1 "$N_FOLDS"); do
        echo
        echo "2/3  CATNAP $TAG, repeat $r/$N_REPEATS, fold $i/$N_FOLDS   $(date)"
        ( cd note && julia 02_gnl_fold.jl "$i" "$r" )
    done
done

# --- 3. performance values ---------------------------------------------------
echo
echo "3/3  scoring CATNAP $TAG  $(date)"
python 03_auroc.py --pred-dir "$OUT_DIR" \
                   --assay "$ASSAY" \
                   --out "$PERF" \
                   --threshold "$THRESHOLD" \
                   --n-folds "$N_FOLDS" \
                   --n-repeats "$N_REPEATS"

echo
echo "===================================================="
echo "CATNAP $TAG finished at $(date)"
echo "  raw predictions : $OUT_DIR/predictions_rep*_fold*.csv"
echo "  per-antibody    : $PERF"
echo "===================================================="
