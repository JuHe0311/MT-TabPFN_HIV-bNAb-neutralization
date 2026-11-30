# Model — Multi-Task TabPFN

Core code for the paper. **These files are the model implementation and are
provided as-is.**

| File | Role |
|------|------|
| `bNAbs.py`   | entry point: cross-validated training + evaluation, including the `--zero-shot` (LOAO) mode and `--fold_file` (external fold maps) |
| `bias.py`    | attention-bias matrices (`BIAS_CONFIGS`, `TabPFNv25AttnBias`) |
| `patches.py` | runtime patches to TabPFN-2.5 (task column, attention-bias injection, embedding/score recording) |
| `utils.py`   | feature encoding, fold handling, prediction helpers |
| `jobs/`      | SLURM batch scripts that document every run made for the paper; `run_all_paper.sh` runs all of them |

## Bias configs (`--bias-config`)

| key  | meaning |
|------|---------|
| `N`  | no bias (task column only) |
| `u`  | epitope-class **u**niform bias |
| `j`  | **J**accard bias (alpha, beta) |
| `lu` | uniform bias with log |
| `lj` | Jaccard bias with log — the setting used for the main results |

## Running

```bash
cd model
python bNAbs.py --data_file ../data/<data>.parquet \
                --jaccard_file ../data/<data>_Jaccard.pkl \
                --mode {ST|MT-class|MT-all} --bias-config {N|u|j|lu|lj} \
                --include-accessory {None|All|Split} \
                --only-epitopes {True|False} --patch-task-column True
```

Intra-package imports (`from patches import ...`, etc.) assume the `model/`
directory is the working directory (or on `PYTHONPATH`). Each run writes one
table to `../results/`; the filename encodes the settings (see
`../results/README.md`).

Other options: `--n-estimators N` (default 4), `--RS` (random state),
`--use-glyco`, and `--record` for saving activations (below).

## Cross-validation folds (`--fold_file`)

By default the folds are the `fold_1`…`fold_5` columns of `--data_file`
(`"train"` / `"test"` / empty). `--fold_file` replaces them with an external
fold definition — a `.csv` or `.parquet` keyed on `antibody` + `virus_id`, in
either layout:

- **long**: a `fold` column giving each pair's test fold (1–5) → `test` there,
  `train` in the other four;
- **wide**: `fold_1`…`fold_5` columns used as given.

Assignment rules (`apply_external_folds` in `bNAbs.py`):

- a target bnAb pair listed in the file → `test` in that fold, `train` in the others;
- a target pair **not** listed → `train` in all five folds (training-only, never scored);
- any non-target antibody → empty in every fold, whatever the file says.
  Accessory antibodies enter the training set via `--include-accessory`, so
  labelling them `train` would add them twice and `test` would score
  training-only antibodies. Fold files that also cover accessory antibodies
  (GNL's predictions do) can therefore be passed in unfiltered.

The output filename gains a tag from the fold file's name, so an external-fold
run cannot overwrite a standard-split result.

> **The Jaccard must match the folds.** It is computed from each fold's training
> labels, so a Jaccard built on a different split leaks test labels into the
> attention bias. `--fold_file` and `--jaccard_file` are independent arguments
> and nothing verifies they agree — keep them paired (see `../data/README.md`).

Used for the GNL comparison (Fig. 3b):

```bash
python bNAbs.py --data_file ../data/catnap2021_glyco_data.parquet \
                --jaccard_file ../data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl \
                --fold_file ../data/GNL_folds.csv \
                --mode MT-class --bias-config lj --include-accessory Split \
                --only-epitopes False --patch-task-column True
```

## Zero-shot (leave-one-antibody-out)

Zero-shot evaluation lives in the same `bNAbs.py`, switched on with
`--zero-shot True`. For every bnAb of interest, its own training rows are
dropped and the model is tested on exactly that bnAb, so it has to transfer to a
task it has never seen a label for.

```bash
python bNAbs.py --data_file ../data/<data>.parquet \
                --jaccard_file ../data/<data>_Jaccard.pkl \
                --mode MT-class --bias-config N --include-accessory Split \
                --patch-task-column True --zero-shot True
```

- Requires `--mode MT-all` or `MT-class` (not `ST`).
- **Only supported with `--bias-config N`** (no bias): a label-derived bias
  (Jaccard/uniform) is computed from the training labels and would leak the
  held-out bnAb's labels, so the run would not be zero-shot. This is enforced
  with an assertion.
- The output filename gets a `-zero_shot` suffix so a zero-shot run cannot
  overwrite a normal run's CSV.


## Recording activations (`--record`)

For the supplementary attention analysis, `--record "embeddings"
"attention_scores"` saves per-layer tensors. Use `--n-estimators 1`, and note
that `patches.py` writes into a hardcoded `./embeddings` folder with no tag for
the bias config or job — so each recording run must be a single job and its
folder moved before the next one. Full recipe in `../visualization/README.md`.

## Epitope-class dictionaries (`--classes_file`)

`bNAbs.py` hardcodes the **CATNAP-2022 (LBUM)** class dictionaries
(`grouped_bnAbs_of_interest`, `grouped_accessory_abs`) near the top, and uses
them by default. To run on another dataset, point `--classes_file` at a Python
file that binds those two names:

```bash
python bNAbs.py --data_file ../data/catnap2021_glyco_data.parquet \
                --jaccard_file ../data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl \
                --fold_file ../data/GNL_folds.csv \
                --classes_file ../data/catnap2021_glyco_data_classes.py \
                --mode MT-class --bias-config lj --include-accessory Split \
                --only-epitopes False --patch-task-column True
```

The file is executed and must define `grouped_bnAbs_of_interest` and
`grouped_accessory_abs` as `{class_name: [antibody, ...]}`; `accessory_abs` is
recomputed from it. Every run prints which dictionaries are active and how many
antibodies they hold, so a mix-up is visible in the log.

**When it matters.** The 33 target bnAbs are identical in the 2021 and 2022
dictionaries, so `--classes_file` changes nothing for `--include-accessory
None`. The accessory panels differ (337 for 2022, 344 for 2021, with all five
classes affected), so for `--include-accessory All` or `Split` the wrong
dictionary silently trains on a partly wrong accessory panel rather than
failing. `jobs/run_2021_gnl_folds.sh` passes the flag and preflight-checks the file.

> Earlier versions of this code had the 2021 dictionaries imported at the top of
> `bNAbs.py`, overriding the 2022 ones, and the job scripts stripped that import
> with `sed` into a disposable copy for 2022 runs. `--classes_file` replaces all
> of that; nothing edits `bNAbs.py` any more.
