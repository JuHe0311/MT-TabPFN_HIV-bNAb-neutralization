# Predicting Antibody Neutralization of HIV with Multi-Task Tabular Foundation Models

Code, data and result tables for the paper *Predicting Antibody Neutralization
of HIV with Multi-Task Tabular Foundation Models* (Hellmig et al.).

We extend the tabular foundation model **TabPFN (v2.5)** to a multi-task setting
for predicting whether a broadly neutralizing antibody (bNAb) neutralizes an
HIV-1 strain. Task information is injected two ways: a **task column** and a
**bias on the sample (cross-)attention** that encodes bNAb similarity
(Jaccard-based or epitope-class uniform). Models are trained and evaluated on
bnAb–virus neutralization data from the **CATNAP** database.

## Repository layout

```
.
├── model/            TabPFN multi-task model (training + evaluation) — core code
│   └── jobs/         SLURM batch scripts documenting every run
├── preprocessing/    dataset-building notebook, epitope classes, GNL fold builder
├── visualization/    make_paper_figures.ipynb — all paper figures (outputs stripped)
├── baselines/        how the ENS (LBUM) and GNL baselines were obtained/rerun
├── analysis/         statistical tests reported in the paper
├── results/          per-pair model output tables (one CSV per configuration)
├── data/             preprocessed model inputs (committed, ~91 MB)
├── requirements.txt
└── LICENSE
```

Each subfolder has its own `README.md` with the details.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Python >= 3.10
pip install -r requirements.txt
```

The model uses the **TabPFN-2.5** classifier checkpoint
(`tabpfn-v2.5-classifier-v2.5_default.ckpt`); it is downloaded/cached by the
`tabpfn` package on first use. A CUDA GPU is required for training/evaluation.
Note that the `tabpfn` **package** version (8.x) and the **model** version
(2.5) are different numbers, and the `<9` upper bound in `requirements.txt` is
required — see the comment there. The GNL baseline additionally needs **Julia**
(see `baselines/`).

## Data

The model inputs are **committed to this repository** (~91 MB in `data/`), so
everything here reproduces from a plain clone with no external downloads. They
are derived from the public CATNAP database. See `data/README.md` for the file
list, formats, and which Jaccard file goes with which split.

The only inputs **not** committed are the recorded activation tensors for the
supplementary attention figure (gigabytes, regenerated on demand) — see
`visualization/README.md`.

### Datasets and cross-validation folds

Three data/fold combinations are used, each with its own Jaccard matrix (the
Jaccard is derived from a fold's *training* labels, so it is valid only for the
split it was built on):

| Dataset | Folds | Jaccard | Used for |
|---------|-------|---------|----------|
| CATNAP-2024 (`lbum_glyco_data.parquet`) | the released folds of Igiraneza et al. (2024) | `lbum_Jaccard_full.pkl` | all tables, Fig. 3a, Fig. 3c (zero-shot), supplement |
| CATNAP-2021 (`catnap2021_glyco_data.parquet`) | the folds of **Shimagaki et al. (GNL)**, via `data/GNL_folds.csv` | `catnap2021_glyco_data_GNL_folds_Jaccard.pkl` | **Fig. 3b** — the GNL comparison |

For Fig. 3b both methods are scored on **identical test pairs**, by re-running
our model on GNL's own folds. See `preprocessing/README.md`.

## Running the model

All runs go through `model/bNAbs.py`, including leave-one-antibody-out
(`--zero-shot True`). Example:

```bash
cd model
python bNAbs.py \
    --data_file ../data/lbum_glyco_data.parquet \
    --jaccard_file ../data/lbum_Jaccard_full.pkl \
    --mode MT-class --bias-config lj --include-accessory Split \
    --only-epitopes False --patch-task-column True
```

Key options: `--mode {ST, MT-class, MT-all}`, `--bias-config {N, u, j, lu, lj}`
(none / uniform / Jaccard / uniform+gamma / Jaccard+gamma), `--include-accessory
{None, All, Split}`, `--only-epitopes {True, False}`, `--zero-shot
{True, False}`, `--n-estimators N`, `--record`.

By default the cross-validation folds are the `fold_1`…`fold_5` columns of
`--data_file`. **`--fold_file`** overrides them with an external fold
definition, which is how the GNL comparison is run:

```bash
python bNAbs.py \
    --data_file ../data/catnap2021_glyco_data.parquet \
    --jaccard_file ../data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl \
    --fold_file ../data/GNL_folds.csv \
    --mode MT-class --bias-config lj --include-accessory Split \
    --only-epitopes False --patch-task-column True
```

The output filename then carries a tag taken from the fold file's name, so an
external-fold run can never overwrite a standard-split result. **`--fold_file`
and `--jaccard_file` are independent arguments and nothing checks that they
match** — pass a Jaccard built on the same folds, or the attention bias leaks
test information.

The exact parameter grids used for the paper are in `model/jobs/`
(`run_all_paper.sh` runs every job needed for the paper and supplement). Each
run writes one table to `results/`; the filename encodes the settings.

## Reproducing the figures

All figures come from one notebook, `visualization/make_paper_figures.ipynb`
(one section per figure, each independently runnable):

| Figure | Inputs |
|--------|--------|
| Fig. 1 — epitope-class positions | none (positions hardcoded in the notebook) |
| Fig. 2 — method comparison (3-panel dumbbell) | `results/` (TabPFN-MT) + `baselines/gnl_shimagaki/results/` (GNL) + published ENS (LBUM) values |
| Supplementary — attention analysis | recorded embedding/attention tensors from a model run with `--record` |

Figures 1 and 2 reproduce from the committed data with no extra steps. The
supplementary figure needs tensors you generate yourself; the notebook skips
that section cleanly if they are absent. See `visualization/README.md` for the
recording recipe and the path variables.

The paired significance test for the GNL comparison in Fig. 2b is in
`analysis/` — 29 of 30 bnAbs favour TabPFN-MT, two-sided exact Wilcoxon
signed-rank *p* = 2.6 × 10⁻⁸. See `analysis/README.md`.

## Baselines

- **ENS (LBUM)** — Igiraneza et al. (2024). Not retrained; AUROC values taken
  from their publication. The CATNAP-2024 cross-validation folds used here are
  reused from their release.
- **GNL** — Shimagaki et al. (2026). GNL is a regression model and reports no
  AUROC, so it was rerun from the authors' repository to obtain raw out-of-fold
  predictions, which we score with our `03_auroc.py`. We **reference** that
  repository rather than redistributing it (it is large and GPL-licensed).
  Its fold assignment is committed as `data/GNL_folds.csv` so Fig. 3b
  reproduces without that clone. Full procedure in `baselines/README.md`.

## Citation

If you use this code, please cite the paper:

```
```

TabPFN: Hollmann et al., *Nature* 637 (2025); TabPFN-2.5: Grinsztajn et al.,
arXiv:2511.08667 (2025).

## License

The original work of this repository — the code and documentation written by
the authors — is released under the **European Union Public Licence v. 1.2
(EUPL-1.2)**; see `LICENSE`.

Third-party material included or referenced here is **not** covered by that
licence and remains under its own terms:

- the **CATNAP** data (Los Alamos National Laboratory HIV Databases) from which
  `data/` is derived;
- the **CATNAP-2024 cross-validation folds** reused from Igiraneza et al. (2024)
  for the ENS (LBUM) comparison;
- the **GNL folds and published performance table** of Shimagaki et al. (2026)
  (`data/GNL_folds.csv`, `baselines/gnl_shimagaki/results/`), and the two
  GPL-derived Julia files in `baselines/gnl_shimagaki/` — see
  `baselines/gnl_shimagaki/NOTICE.txt`;
- the **TabPFN** package and model weights (Prior Labs), declared in
  `requirements.txt`.

The GPL is one of the licences the EUPL-1.2 Appendix lists as compatible, so
the GPL-derived files can sit alongside this work; they stay under the GPL and
are not relicensed. See `baselines/README.md` for details.
