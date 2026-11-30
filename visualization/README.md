# Visualization

All paper figures are produced by a single notebook, **`make_paper_figures.ipynb`**.
One section per figure; each section is independent, so you can run only the
section you need.

| Figure | Section (cells) | Needs | Writes |
|--------|-----------------|-------|--------|
| Fig. 1 — epitope-class positions | "Figure 1" (3–4) | nothing (positions are hardcoded) | `epitope_positions.png` |
| Fig. 2 — method comparison, 3-panel dumbbell | "Figure 2" (5–7) | 4 result CSVs + GNL baseline table | `fig_results_dumbbell.png` |
| Supplementary — attention analysis | "Supplementary" (8–10) | **recorded tensors you must generate yourself** (see below) | `fig2_top_attention_ratio.png`, `fig2_bottom_rho.png` |

The supplementary section is guarded: if the recorded tensors are not present it
prints a `[skip]` message and the rest of the notebook still runs. **Figures 1
and 2 need no extra data beyond what is already in the repository.**

## Configuration

All paths come from environment variables with sensible defaults, so normally
you can just run the notebook from this folder:

| Variable | Default | Meaning |
|----------|---------|---------|
| `REPO_ROOT` | `..` | repository root |
| `FIG_OUT_DIR` | `<REPO_ROOT>/results` | where figures are written |
| `EMBED_DIR_J` | `<REPO_ROOT>/embeddings_lj` | recorded tensors, **Jaccard-bias** run |
| `EMBED_DIR_N` | `<REPO_ROOT>/embeddings_N` | recorded tensors, **no-bias** run |
| `JACCARD_PKL` | `<REPO_ROOT>/data/lbum_Jaccard_full.pkl` | Jaccard matrix matching the recorded run |

Set them before launching Jupyter, e.g.

```bash
export REPO_ROOT=/absolute/path/to/tabpfn-hiv-bnab-neutralization
export FIG_OUT_DIR=$REPO_ROOT/results
jupyter lab make_paper_figures.ipynb
```

## Figure 1 — epitope-class positions

Self-contained: the HXB2 position sets for the five epitope-binding classes are
defined in the cell itself. No data files, no model runs.

## Figure 2 — method comparison (3-panel dumbbell)

Three panels, each comparing two methods per bnAb:

| Panel | Compares | Source |
|-------|----------|--------|
| CATNAP 2022 | ENS (LBUM) vs TabPFN-MT | published ENS values + our result CSV |
| CATNAP 2021 | GNL vs TabPFN-MT | GNL baseline table + our 2021 result CSV |
| Zero-shot (LOAO) | TabPFN-MT vs TabPFN-MT zero-shot | two of our result CSVs |

ROC AUC is computed in the notebook from the per-fold probabilities stored in
each result CSV (`roc_mean_std`): one AUROC per bnAb per fold, then mean (std)
across folds. Folds in which a bnAb has only one class present are dropped.

**Inputs — result CSVs** (read from `results/`; the task numbers refer to
`model/jobs/run_all_paper.sh`):

| Label in figure | File | Produced by |
|-----------------|------|-------------|
| `TabPFN-MT` | `MT-class-lj-patch_task_column-include_Split_accessory.csv` | task 5 |
| `TabPFN-MT (2021, GNL folds)` | `MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv` | task 8 |
| `TabPFN-MT no-bias` | `MT-class-N-patch_task_column-include_Split_accessory.csv` | task 3 |
| `TabPFN-MT zero-shot` | `MT-class-N-patch_task_column-include_Split_accessory-zero_shot.csv` | task 7 |

**Inputs — baselines:**

- **GNL** — `baselines/gnl_shimagaki/results/fig6_performance_2021.csv`, columns
  `AUROC_fold_mean` / `AUROC_fold_sd`. Already in the repository; see
  `baselines/README.md` for how it was obtained.
- **ENS (LBUM)** — published values from Igiraneza et al. (2024), pasted inline
  in the notebook as a literal table. Not recomputed.

All four result CSVs are already committed, so this figure reproduces as-is.

## Supplementary — attention analysis

This is the only figure whose inputs are **not** in the repository: it reads the
raw per-layer embeddings and attention matrices of a model run, which are far
too large to distribute (gigabytes). You have to generate them.

The figure contrasts a **Jaccard-bias** run against a **no-bias** run on two
quantities:

- top panel, `R_sim` — ratio of mean embedding cosine similarity between samples
  of the *same* bnAb vs *different* bnAbs, per transformer block;
- bottom panel, `rho` — attention-mass enrichment onto same-bnAb samples.

### Step 1 — record the tensors

Run the model twice, once per bias setting, with activation recording on:

```bash
cd model

# --- run A: Jaccard bias ---
python bNAbs.py \
    --data_file ../data/lbum_glyco_data.parquet \
    --jaccard_file ../data/lbum_Jaccard_full.pkl \
    --mode MT-all --bias-config lj \
    --include-accessory None --patch-task-column False \
    --n-estimators 1 \
    --record "embeddings" "attention_scores"

mv embeddings ../embeddings_lj          

# --- run B: no bias ---
python bNAbs.py \
    --data_file ../data/lbum_glyco_data.parquet \
    --jaccard_file ../data/lbum_Jaccard_full.pkl \
    --mode MT-all --bias-config N \
    --include-accessory None --patch-task-column False \
    --n-estimators 1 \
    --record "embeddings" "attention_scores"

mv embeddings ../embeddings_N
```

Why these flags:

- `--record "embeddings" "attention_scores"` — turns on recording. Both values
  are needed: the top panel uses the embeddings, the bottom panel the attention
  scores.
- `--n-estimators 1` — one estimator only. With the default 4 you get four sets
  of tensors per fold and the figure code cannot tell them apart.
- `--mode MT-all` — the analysis compares samples across all bnAbs in one
  training set, so it needs the single-task-column-free, all-bnAb setting.
- `--include-accessory None` — accessory antibodies must stay out. The notebook's
  hardcoded `TRAIN_SIZES` assumes a training set of target bnAbs only.
- `--patch-task-column False` — the figure isolates the effect of the *attention
  bias*. Whatever you choose, it must be **the same in both runs**, or the
  comparison also folds in the task column.
- The two runs must use the **same** `--data_file` and `--jaccard_file`, and
  `JACCARD_PKL` must point at that same Jaccard file.

### Step 2 — point the notebook at the folders

```bash
export EMBED_DIR_J=/path/to/embeddings_lj
export EMBED_DIR_N=/path/to/embeddings_N
export JACCARD_PKL=/path/to/data/lbum_Jaccard_full.pkl
```

### ⚠ The recording folder is hardcoded — read this before running

`model/patches.py` writes every recorded tensor into a folder literally named
`embeddings` in the **current working directory**, with no tag for the bias
config, the fold or the job. Two consequences:

1. **Move or rename `embeddings/` between the two runs.** Otherwise run B writes
   into the same folder as run A, the two get interleaved, and the figure is
   silently wrong.
2. **Run each recording as a single job, not a SLURM array.** Every array task
   writes into the same `embeddings/` folder. A 5-fold run should leave
   **exactly 5 files per layer per kind**; if you see dozens, the folder holds
   several runs mixed together and must be deleted and regenerated.

### Expected folder contents

| Pattern | What it is |
|---------|------------|
| `block_{layer}_{HHMMSS}.pt` | per-layer sample embeddings |
| `attn_scores_{layer}_{HHMMSS}.pt` | per-layer sample attention matrices |
| `ab_virus_order_{i}.npy` | the (antibody, virus) row order of each fold |

The figure code (`gather_files`) groups files by layer and then sorts by the
`HHMMSS` timestamp to recover fold order — which is why a folder containing more
than one run cannot be untangled and must be regenerated.


## Outputs

Everything is written to `FIG_OUT_DIR` (default `results/`):

```
epitope_positions.png          Fig. 1
fig_results_dumbbell.png       Fig. 2
fig2_top_attention_ratio.png   Supplementary, top panel
fig2_bottom_rho.png            Supplementary, bottom panel
```

Figures are saved at `dpi=300` (Figs. 1–2) and `dpi=200` (supplementary).
Titles are deliberately omitted — captions are set in the manuscript.
