# Data

The model inputs are **committed to this repository** (~65 MB), so the figures
and tables reproduce from a plain clone with no external downloads. They are
derived from the public CATNAP database (Los Alamos HIV database).

| File | Size | What it is |
|------|------|-----------|
| `lbum_glyco_data.parquet` | 16 MB | CATNAP-2024 (Igiraneza/LBUM) bnAb–virus pairs, alignment-encoded, with fold labels. The **default** `--data_file`. |
| `lbum_Jaccard_full.pkl` | 23 MB | per-fold Jaccard bnAb-similarity matrices for the above. The **default** `--jaccard_file`. |
| `catnap2021_glyco_data.parquet` | 9.6 MB | CATNAP-2021 snapshot, used for the GNL comparison (Fig. 3b). |
| `catnap2021_glyco_data_GNL_folds_Jaccard.pkl` | 16 MB | per-fold Jaccard for the 2021 set on **GNL's** folds. Rebuildable — see below. |
| `GNL_folds.csv` | 221 KB | the GNL (Shimagaki et al.) 5-fold split: which `(antibody, virus_id)` pair they held out in which fold. 11,779 target pairs over 32 bnAbs. Built by `preprocessing/make_gnl_folds.py`. |
| `catnap2021_glyco_data_classes.py` | 5 KB | epitope-binding-class membership (33 target + 344 accessory antibodies, grouped into CD4bs / C3_V3 / MPER / V1_V2 / gp120_gp41) for the CATNAP-2021 set. Passed to the model with `--classes_file` (a path, not an import), so it can live anywhere; a copy is also kept in `preprocessing/`. |

The only data **not** committed are the recorded activation tensors for the
supplementary attention figure — gigabytes, regenerated on demand. See
`visualization/README.md`.

## Provenance and licensing

None of the data in this folder is covered by the repository's EUPL-1.2
licence; it is third-party material, redistributed here so the figures
reproduce from a plain clone:

- all files derive from the public **CATNAP** database (Los Alamos National
  Laboratory HIV Databases) and are subject to its terms of use;
- the `fold_1` … `fold_5` columns of `lbum_glyco_data.parquet` are the
  cross-validation split released by **Igiraneza et al. (2024)**, reused so the
  ENS (LBUM) comparison is fold-matched;
- `GNL_folds.csv` is the fold assignment of **Shimagaki et al. (2026)**,
  extracted from their published out-of-fold predictions.

The Jaccard matrices and the alignment encoding are computed by this
repository's own code (`preprocessing/`), but they are derived from the above
and are redistributed on the same footing. Cite the original sources, not this
repository, when using the data itself. See the root `LICENSE`.

## Formats

Both parquet files carry the columns `antibody`, `virus_id`, `sequence`,
`aligned_sequence`, `subtype`, `phenotype`, `ic50` and `fold_1` … `fold_5`.
The fold columns hold `"train"`, `"test"` or `NaN`; accessory antibodies are
`NaN` and enter the training set via `--include-accessory`, never through the
fold columns. `phenotype` is 1 for resistant (IC50 ≥ 50 µg/mL) and 0 for
sensitive.

Each Jaccard pickle is a dict indexed `[fold][antibody][antibody]`, computed
only from that fold's **training** labels — so a Jaccard file is valid **only**
for the split it was built on.

## Pairing the fold file and the Jaccard

`bNAbs.py` cannot detect a mismatch between `--fold_file` and `--jaccard_file`:
they are independent arguments. Passing an external fold file together with a
Jaccard built on a different split runs without complaint and silently leaks
test information into the attention bias. Keep them paired:

| Split | `--data_file` | `--fold_file` | `--jaccard_file` |
|-------|---------------|---------------|------------------|
| CATNAP-2024 LBUM folds (default) | `lbum_glyco_data.parquet` | *(none)* | `lbum_Jaccard_full.pkl` |
| CATNAP-2021, GNL folds | `catnap2021_glyco_data.parquet` | `GNL_folds.csv` | `catnap2021_glyco_data_GNL_folds_Jaccard.pkl` |

## Rebuilding the GNL-fold Jaccard

It is committed for convenience, but can be regenerated in a couple of minutes
from the committed fold map:

```bash
python preprocessing/make_gnl_folds.py \
    --folds-file  data/GNL_folds.csv \
    --data-file   data/catnap2021_glyco_data.parquet \
    --out-jaccard data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl
```

See `preprocessing/README.md` for why a separate Jaccard is needed at all, and
for how to re-derive `GNL_folds.csv` itself from GNL's published predictions.


## Provenance

Source: CATNAP, Los Alamos HIV database
(https://www.hiv.lanl.gov/components/sequence/HIV/neutralization/), processed by
`preprocessing/data_creation.ipynb`. The cross-validation splits reuse Igiraneza
et al. (2024); the GNL split is derived from the published out-of-fold
predictions of Shimagaki et al. (2026) — see `baselines/README.md`.
