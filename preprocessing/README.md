# Preprocessing

Builds the model inputs from the raw CATNAP / LANL downloads.

## `data_creation.ipynb`
The dataset-building notebook. It:
- reads the raw CATNAP assay and virus tables (e.g. `data/CATNAP/assay_*.txt`,
  `viruses_*.txt`) and the Env alignments (via `Bio.SeqIO`),
- encodes each alignment position as a feature and assembles the per-pair
  tables written as `*.parquet` (the LBUM/CATNAP-2022 set and the CATNAP-2021
  set),
- computes the **Jaccard** bNAb-similarity matrices (saved as the `*_Jaccard.pkl`
  files), including the fold-separated, accessory-aware variant used in training.

Run it once to regenerate the files listed in `data/README.md`. The 5-fold
cross-validation splits reuse Igiraneza et al. (2024).

> Check the output filenames against `data/README.md` before a model run — the
> notebook and the model loaders should agree on the parquet / Jaccard names.

## `catnap2021_glyco_data_classes.py`
Epitope-binding-class membership (target + accessory antibodies, grouped into
CD4bs / C3_V3 / MPER / V1_V2 / Other) for the CATNAP-2021 dataset. Used in
place of the class dictionaries hardcoded in the model for the CATNAP-2021 run
only (see `model/README.md`).

## `make_gnl_folds.py` — the GNL cross-validation split (Fig. 3b)

Our 5-fold split and GNL's (Shimagaki et al.) are different partitions of the
same CATNAP-2021 data, so comparing per-antibody AUROC across them mixes
"different model" with "different test set". To remove that confound we
re-evaluate our model on GNL's exact test folds. This script produces the two
artefacts that requires.

### What it produces

| Output | What it is | Committed? |
|--------|-----------|------------|
| `data/GNL_folds.csv` | fold map: which `(antibody, virus_id)` pair GNL held out in which fold | **yes** (221 KB) |
| `data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl` | per-fold Jaccard **recomputed on GNL's folds** | no (gitignored, ~17 MB) |

The fold map is committed, so **reproducing Fig. 3b does not need a clone of the
GNL repository** — only re-deriving the fold map does.

### Why the Jaccard must be rebuilt

The Jaccard bNAb-similarity matrix is derived from each fold's *training*
labels, so a Jaccard built on any other split would have been fed pairs that are
test pairs under GNL's split, leaking test labels into the attention bias. The
script therefore recomputes it with
`fold_data = data[data[f"fold_{fold}"] != "test"]`, exactly as
`data_creation.ipynb` cell 22 does for the LBUM folds.

The `get_Jaccard` copy in the script was verified to reproduce the original
CATNAP-2021 Jaccard bit-for-bit (max absolute difference 0.0) before that
matrix, which belonged to the superseded stratified split, was retired.

`bNAbs.py` cannot detect a mismatch between `--fold_file` and `--jaccard_file` —
they are independent arguments — so keep the two filenames paired.

### Usage

Deriving the fold map needs a GNL clone (see `baselines/README.md`; that
repository is GPL-licensed and is referenced, not redistributed). Run from the
repository root:

```bash
python preprocessing/make_gnl_folds.py \
    --predictions-dir  /path/to/paper-ic50-prediction/output_2021 \
    --data-file        data/catnap2021_glyco_data.parquet \
    --out-folds        data/GNL_folds.csv \
    --out-jaccard      data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl
```

To rebuild only the Jaccard from the committed fold map — no GNL clone needed:

```bash
python preprocessing/make_gnl_folds.py \
    --folds-file  data/GNL_folds.csv \
    --data-file   data/catnap2021_glyco_data.parquet \
    --out-jaccard data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl
```

`--validate-against` is optional but recommended: it checks that this script's
copy of `get_Jaccard` reproduces the shipped Jaccard bit-for-bit when run on
*our* folds, which is what licenses trusting its output on GNL's. Expect
`max abs diff = 0.00e+00`.

`--predictions-dir` must hold `predictions_rep1_fold1.csv` …
`predictions_rep1_fold5.csv`, each with columns `antibody`, `virus_id`, `fold`,
where `fold` is that pair's out-of-fold test fold.

### How the fold map is applied

The script assigns folds with the same rules `bNAbs.py` uses at run time (see
`apply_external_folds` there):

- a target pair GNL tested → `test` in that fold, `train` in the other four;
- a target pair GNL never tested → `train` in all five folds (training-only, so
  its data still informs the model but is never scored);
- any non-target antibody → `NaN` in every fold. Accessory antibodies enter the
  training set via `--include-accessory`, so labelling them `train` would add
  them twice, and `test` would score antibodies meant to be training-only.
  GNL's predictions *do* cover accessory antibodies, which is why this rule
  matters.

### Expected output

```
33 target bNAbs
11779 target pairs over 32 bNAbs
target bNAbs with NO GNL predictions (never testable): ['4E10']
2164 target pairs training-only
fold 1: 2355 test / 11588 train
fold 2: 2337 test / 11606 train
fold 3: 2354 test / 11589 train
fold 4: 2378 test / 11565 train
fold 5: 2355 test / 11588 train
Jaccard over 377 antibodies
```

**`4E10` is absent from GNL's predictions entirely**, so it has no comparable
test set and is training-only here; the GNL comparison covers 32 of the 33
target bNAbs. Note also that GNL's published performance table
(`baselines/gnl_shimagaki/results/fig6_performance_2021.csv`) omits `DH270.1`
and `VRC13`; AUROC for those two is computable from GNL's per-pair predictions
if you want all 32 in the figure.

### Running the model on the result

```bash
cd model
python bNAbs.py \
    --data_file    ../data/catnap2021_glyco_data.parquet \
    --jaccard_file ../data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl \
    --fold_file    ../data/GNL_folds.csv \
    --mode MT-class --bias-config lj \
    --include-accessory Split --only-epitopes False --patch-task-column True
```

This writes `results/MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv`
— the `-GNL_folds` tag comes from the fold file's name, so an external-fold run
can never overwrite a standard-split result.

> `get_Jaccard` is duplicated in this script rather than imported, so that
> `model/utils.py` stays untouched and the script runs without torch. It is a
> behaviour-for-behaviour copy of `data_creation.ipynb` cell 12; the only
> deviation is how `neutralized_viruses` is built, avoiding a `groupby().apply()`
> pattern deprecated in pandas ≥ 2.2.
