# Baselines

Two published methods are compared against TabPFN-MT.

## ENS (LBUM) — Igiraneza et al. (2024)

Ensemble of the language-based universal model (LBUM) with random forests and
gradient-boosted machines, from:

> Igiraneza et al. *Learning patterns of HIV-1 resistance to broadly
> neutralizing antibodies with reduced subtype bias using multi-task learning.*
> PLOS Computational Biology 20(11): e1012618 (2024).

**Not retrained.** The reported AUROC values are taken directly from that
publication, and the cross-validation folds and train/test splits used
throughout this project are reused from the authors' release.
Their models, code and cross-validation splits are published at
<https://github.com/iaime/LBUM>.

## GNL — Shimagaki et al. (2026)

Grouped Neutralization Learning, from:

> Shimagaki, Kher, Lynch, Barton. *Predicting viral sensitivity to antibodies
> using genetic sequences and antibody similarities.* PLOS Computational Biology
> 22(3): e1014095 (2026).

The paper reports neither AUROC nor their raw prediction values so we reran it to
obtain raw predictions and scored those ourselves.

### We reference, not redistribute, their code
The GNL implementation is the authors' repository
**`bartonlab/paper-ic50-prediction`** (Julia; GPL-licensed; ~5 GB with outputs).
We do **not** redistribute it. Clone it yourself:

```bash
git clone https://github.com/bartonlab/paper-ic50-prediction
cd paper-ic50-prediction
git checkout 60bdadf     # commit used for this work
```

### What is included here (`gnl_shimagaki/`)
Only our own thin rerun layer:

| File | Ours? | Purpose |
|------|-------|---------|
| `03_auroc.py`        | yes | compute per-antibody AUROC (and CV-R) from GNL's out-of-fold predictions |
| `run_fig6.sh`        | yes | driver: preprocess + 5-fold GNL for the 2021 and 2024 tables, then score |
| `01_preprocess.jl`   | derived | **generated from** the repo's `note/process.ipynb`; only patched so `DIR_OUT` is settable/`mkpath`'d and `GNL_ASSAY_CSV` selects the CATNAP vintage |
| `02_gnl_fold.jl`     | derived | **generated from** the repo's `note/GNL.ipynb` (5-fold CV driver), same minimal patching |
| `results/fig6_performance_{2021,2024}.csv` | yes | the per-antibody AUROC tables consumed by Fig. 3 (panel **b** uses the 2021 table) |

> **License note:** this repository's own code is licensed **EUPL-1.2** (see
> the root `LICENSE`). `01_preprocess.jl` and `02_gnl_fold.jl` are *not*: they
> are derivatives of the GPL-licensed `bartonlab/paper-ic50-prediction` and
> remain governed by **the GPL**, as recorded in `NOTICE.txt`. This is not a
> conflict — the EUPL-1.2 Appendix lists the GPL v2 and v3 among its compatible
> licences — but the two files are not relicensed and are not part of the EUPL
> work. The same holds for `results/fig6_performance_{2021,2024}.csv`, which are
> scored from the GNL authors' output, and for `data/GNL_folds.csv`, which is
> their fold assignment.
>
> If you would rather keep the repository free of GPL code entirely, delete
> those two `.jl` files and instead apply the two patches described above to a
> fresh clone — the procedure below is unchanged either way.

### Procedure
1. Clone the repo at the commit above; copy `01_preprocess.jl` and
   `02_gnl_fold.jl` into its `note/` directory.
2. Provide the CATNAP assay table via `GNL_ASSAY_CSV` (the 2024 table ships with
   the repo; extract a 2021 one for the 2021 comparison).
3. Run `run_fig6.sh` — it preprocesses and runs 5-fold CV for both vintages,
   writing out-of-fold predictions to `output_2021/` and `output_2024/`.
4. Score with `python 03_auroc.py` → `fig6_performance_{2021,2024}.csv`.
   (GNL's target is u = −ln(IC50); `03_auroc.py` flips the sign so "resistant"
   is the positive class, and takes labels from the assay table.)

The paper's main comparison (Fig. 3b) uses the **2021** GNL table, matching the
CATNAP-2021 snapshot used in Shimagaki et al.

For the comparison to be fair, TabPFN-MT is re-run on GNL's own
cross-validation folds so that both methods are scored on identical test pairs;
the fold map is `data/GNL_folds.csv` (see `preprocessing/README.md`). The
paired significance test on the resulting per-bnAb ROC-AUCs is in `analysis/`.
