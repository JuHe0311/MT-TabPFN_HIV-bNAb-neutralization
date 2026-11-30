# Results

Output tables written by the model, one file per configuration. These are the
inputs to `visualization/make_paper_figures.ipynb`, so the figures can be
reproduced without rerunning the GPU jobs.

## File contents

Each CSV holds one row per **bnAb–virus pair**:

| Column | Meaning |
|--------|---------|
| `antibody`, `virus_id` | the pair |
| `probs_fold_1` … `probs_fold_5` | predicted probability of resistance, filled only in the fold where that pair was in the **test** set (the other four are empty) |
| `phenotype` | ground truth: 1 = resistant (IC50 ≥ 50 µg/mL), 0 = sensitive |

These are raw out-of-fold predictions, **not** aggregated metrics. AUROC is
computed from them in the notebook (`roc_mean_std`): one AUROC per bNAb per
fold, then mean (SD) across folds, skipping folds in which a bnAb has only one
class present.

## Filename convention

```
{mode}-{bias}[-{fold_tag}][-patch_task_column][-include_{All|Split}_accessory]
       [-only_epitopes][-use_glyco][-zero_shot][-RS{seed}].csv
```

- `mode`: `ST` (one model per bNAb), `MT-class` (one per epitope class) or `MT-all` (one for all)
- `bias`: `N` none · `u`/`j` uniform/Jaccard · `lu`/`lj` the same with gamma (see `model/README.md`)
- `fold_tag`: present only when `--fold_file` was used; taken from the fold file's name. `GNL_folds` = the Shimagaki et al. split
- `include_{All|Split}_accessory`: accessory antibodies added to training (all, or split per epitope class)
- `only_epitopes`: feature space restricted to epitope-relevant Env positions
- `use_glyco`: glycosylation encoding kept (`O` not folded into `N`)
- `zero_shot`: leave-one-antibody-out evaluation
- `RS{seed}`: non-default random state

## Filecontent and Usage in Figures and Tables

| File | Figure / table |
|------|----------------|
| `MT-class-lj-patch_task_column-include_Split_accessory.csv` | Tables 3–4, Fig. 2 panel a (CATNAP-2022) |
| `MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv` | Fig. 2 panel b (CATNAP-2021, GNL folds) |
| `MT-class-N-patch_task_column-include_Split_accessory.csv` | Tables 2–3, Fig. 2 panel c baseline |
| `MT-class-N-patch_task_column-include_Split_accessory-zero_shot.csv` | Fig. 2 panel c (zero-shot / LOAO) |
| `ST-None.csv`, `MT-all-N-*.csv`, `MT-class-lu-*.csv`, `*-only_epitopes.csv` | Tables 1–4 and the supplement |

`epitope_positions.png`, `fig_results_dumbbell.png` and the
`fig2_*_attention_*.png` files are the figures themselves, written here by the
notebook (override with `FIG_OUT_DIR`).

The paired Wilcoxon test comparing the GNL-fold result against GNL is in
`analysis/`; it reads the CSVs here and writes its own output there.
