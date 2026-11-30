#!/usr/bin/env python3
"""
make_gnl_folds.py -- build the GNL (Shimagaki et al.) cross-validation split and
its matching Jaccard matrix for the CATNAP-2021 baseline comparison (Fig. 3b).

We re-evaluate our model on GNL's exact test
folds, which requires two artefacts:

  1. a fold map   -- which (antibody, virus) pair GNL held out in which fold,
                     recovered from their published out-of-fold predictions;
  2. a Jaccard    -- the bNAb-similarity attention bias RECOMPUTED on those
                     folds. The Jaccard is derived from the training labels of
                     each fold, so a Jaccard built on any other split would leak
                     test labels if reused here.

The fold map is written as a small CSV that is committed to the repository, so
reproducing Fig. 3b does NOT require a clone of the GNL repository. Only
re-deriving the fold map itself does.

USAGE
-----
From the repository root, with a clone of the GNL repository available:

    python preprocessing/make_gnl_folds.py \
        --predictions-dir /path/to/paper-ic50-prediction/output_2021 \
        --data-file       data/catnap2021_glyco_data.parquet \
        --out-folds       data/GNL_folds.csv \
        --out-jaccard     data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl

If you only have the committed fold map and want to (re)build the Jaccard,
skip the GNL clone:

    python preprocessing/make_gnl_folds.py \
        --folds-file data/GNL_folds.csv \
        --data-file  data/catnap2021_glyco_data.parquet \
        --out-jaccard data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl

RUNNING THE MODEL ON THE RESULT
-------------------------------
    python bNAbs.py \
        --data_file    ./data/catnap2021_glyco_data.parquet \
        --jaccard_file ./data/catnap2021_glyco_data_GNL_folds_Jaccard.pkl \
        --fold_file    ./data/GNL_folds.csv \
        --mode MT-class --bias-config lj \
        --include-accessory Split --patch-task-column True

`bNAbs.py --fold_file` applies the fold map at load time (see
`apply_external_folds` there), so the separate GNL parquet this script used to
produce is no longer needed.

INPUT: GNL's predictions
------------------------
`--predictions-dir` must contain `predictions_rep1_fold1.csv` ...
`predictions_rep1_fold5.csv` from a GNL run on the 2021 data, each with at least
the columns `antibody`, `virus_id` and `fold`, where `fold` is the out-of-fold
test fold of that pair. See `baselines/README.md` for how those are obtained;
that repository is GPL-licensed and is referenced, not redistributed.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# get_Jaccard -- copy of `preprocessing/data_creation.ipynb` cell 12.
# ---------------------------------------------------------------------------
def get_Jaccard(data, bnAbs_of_interest):
    bnAbs_of_interest = list(bnAbs_of_interest)
    Jaccard = np.eye(len(bnAbs_of_interest)) / 2

    recorded_viruses = data.groupby("antibody")["virus_id"].apply(set)
    _neutralized = (data.loc[data["phenotype"] == 0]
                        .groupby("antibody")["virus_id"].apply(set))
    neutralized_viruses = {ab: _neutralized.get(ab, set())
                           for ab in recorded_viruses.index}

    for i, j in zip(*np.triu_indices(len(bnAbs_of_interest), k=1)):
        bnAb_A = bnAbs_of_interest[i]
        bnAb_B = bnAbs_of_interest[j]
        shared_viruses = recorded_viruses[bnAb_A] & recorded_viruses[bnAb_B]
        if len(shared_viruses) == 0:
            # no overlapping assay data for the two, we assume they are different
            Jaccard[i, j] = 0
        else:
            num_viruses_neutralized_by_any = len(
                (neutralized_viruses[bnAb_A] & shared_viruses)
                | (neutralized_viruses[bnAb_B] & shared_viruses))
            num_viruses_neutralized_by_both = len(
                neutralized_viruses[bnAb_A] & neutralized_viruses[bnAb_B])
            if num_viruses_neutralized_by_any > 0:
                # the antibodies share assay data and at least one of them
                # neutralizes some virus on this shared data; we approximate
                # their similarity as the ratio of viruses neutralized by both
                # vs viruses neutralized by any of the two
                Jaccard[i, j] = (num_viruses_neutralized_by_both
                                 / num_viruses_neutralized_by_any)
            else:
                # they share assay data but neither neutralizes anything on it:
                # if neither neutralizes any virus at all we assume they are
                # very similar, otherwise very different
                if len(neutralized_viruses[bnAb_A]) == len(neutralized_viruses[bnAb_B]) == 0:
                    Jaccard[i, j] = 1
                else:
                    Jaccard[i, j] = 0

    Jaccard = Jaccard + Jaccard.T
    Jaccard_dict = {k_1: {k_2: Jaccard[i, j]
                          for j, k_2 in enumerate(bnAbs_of_interest)}
                    for i, k_1 in enumerate(bnAbs_of_interest)}
    return Jaccard, Jaccard_dict


# ---------------------------------------------------------------------------
# epitope-class dictionaries
# ---------------------------------------------------------------------------
def load_target_abs(classes_file=None, repo_root=Path(".")):
    """
    The 2021 target bnAbs, from `catnap2021_glyco_data_classes.py`.

    `bNAbs.py` imports this as `data.catnap2021_glyco_data_classes`, but the
    file also lives in `preprocessing/`, so both locations are searched.
    """
    candidates = ([Path(classes_file)] if classes_file else
                  [repo_root / "data" / "catnap2021_glyco_data_classes.py",
                   repo_root / "preprocessing" / "catnap2021_glyco_data_classes.py",
                   Path(__file__).with_name("catnap2021_glyco_data_classes.py")])
    for path in candidates:
        if path.is_file():
            ns = {}
            exec(path.read_text(), ns)          # noqa: S102 - trusted repo file
            grouped = ns["grouped_bnAbs_of_interest"]
            return sum(grouped.values(), []), path
    raise FileNotFoundError(
        "catnap2021_glyco_data_classes.py not found; pass --classes-file. "
        f"Looked in: {', '.join(str(c) for c in candidates)}")


# ---------------------------------------------------------------------------
# step 1 -- fold map from GNL's out-of-fold predictions
# ---------------------------------------------------------------------------
def build_fold_map(predictions_dir, target_abs):
    predictions_dir = Path(predictions_dir)
    files = sorted(predictions_dir.glob("predictions_rep1_fold*.csv"))
    if not files:
        raise FileNotFoundError(
            f"no predictions_rep1_fold*.csv in {predictions_dir}")
    print(f"[1/3] reading {len(files)} GNL prediction file(s) from {predictions_dir}")

    pred = pd.concat([pd.read_csv(f, usecols=["antibody", "virus_id", "fold"])
                      for f in files], ignore_index=True)
    n_all = len(pred)
    pred = pred.drop_duplicates(["antibody", "virus_id"])

    # GNL also predicts accessory antibodies; only the target bnAbs are scored,
    # and `bNAbs.py` ignores fold entries for non-targets anyway. Filtering here
    # keeps the committed CSV small and its contents meaningful.
    folds = (pred[pred["antibody"].isin(target_abs)]
             .sort_values(["antibody", "virus_id"])
             .reset_index(drop=True))

    missing = sorted(set(target_abs) - set(folds["antibody"]))
    print(f"      {n_all} prediction rows -> {len(pred)} unique pairs "
          f"-> {len(folds)} target pairs over {folds['antibody'].nunique()} bnAbs")
    print(f"      folds present: {sorted(folds['fold'].unique())}")
    if missing:
        print(f"      target bnAbs with NO GNL predictions (never testable): {missing}")
    return folds


# ---------------------------------------------------------------------------
# step 2 -- apply the fold map to the data
# ---------------------------------------------------------------------------
def apply_fold_map(data, folds, target_abs):
    """
    Same semantics as `apply_external_folds` in `bNAbs.py`, which is what the
    model uses at run time; duplicated here (rather than imported) so this
    script does not need torch:

      * target pair listed by GNL -> 'test' in that fold, 'train' in the other four
      * target pair not listed    -> 'train' in all five folds (training-only)
      * any non-target antibody   -> NaN in all folds (accessory enters training
                                     via --include-accessory, so labelling it
                                     'train' would add it twice)
    """
    data = data.copy()
    key_ab = data["antibody"].astype(str)
    key_vi = data["virus_id"].astype(str)

    lookup = {(str(a), str(v)): int(f) for a, v, f
              in folds[["antibody", "virus_id", "fold"]].itertuples(index=False)}
    assigned = np.array([lookup.get(k, 0) for k in zip(key_ab, key_vi)])
    is_target = data["antibody"].isin(list(target_abs)).to_numpy()

    for i in range(1, 6):
        col = np.full(len(data), np.nan, dtype=object)
        col[is_target & (assigned == i)] = "test"
        col[is_target & (assigned != i)] = "train"
        data[f"fold_{i}"] = col

    n_test = int((is_target & (assigned > 0)).sum())
    print(f"[2/3] applied fold map: {n_test} target pairs testable, "
          f"{int((is_target & (assigned == 0)).sum())} target pairs training-only, "
          f"{int((~is_target).sum())} non-target rows left as NaN")
    for i in range(1, 6):
        print(f"      fold {i}: {int((data[f'fold_{i}'] == 'test').sum())} test / "
              f"{int((data[f'fold_{i}'] == 'train').sum())} train")

    total = sum(int((data[f"fold_{i}"] == "test").sum()) for i in range(1, 6))
    assert total == n_test, "every testable pair must be test in exactly one fold"
    return data


# ---------------------------------------------------------------------------
# step 3 -- Jaccard per fold, on that fold's training data
# ---------------------------------------------------------------------------
def build_jaccard(data):
    """
    Follows `data_creation.ipynb` cell 22: for each fold, everything that is not
    that fold's test set is training data, and the Jaccard is computed over all
    antibodies present in the file.
    """
    antibodies = data["antibody"].unique()
    print(f"[3/3] recomputing Jaccard per fold over {len(antibodies)} antibodies")
    Jaccard_dicts = {}
    for fold in range(1, 6):
        fold_data = data.loc[data[f"fold_{fold}"] != "test"]
        _, Jaccard_dicts[fold] = get_Jaccard(fold_data, antibodies)
        print(f"      fold {fold}: built from {len(fold_data)} training rows")
    return Jaccard_dicts



def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", required=True,
                   help="CATNAP-2021 parquet, e.g. data/catnap2021_glyco_data.parquet")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--predictions-dir",
                     help="GNL output_2021 folder holding predictions_rep1_fold*.csv "
                          "(derives the fold map)")
    src.add_argument("--folds-file",
                     help="an existing fold map CSV, e.g. data/GNL_folds.csv "
                          "(skips the GNL clone)")
    p.add_argument("--out-folds", default=None,
                   help="where to write the fold map CSV (only with --predictions-dir)")
    p.add_argument("--out-jaccard", default=None,
                   help="where to write the per-fold Jaccard pickle")
    p.add_argument("--classes-file", default=None,
                   help="catnap2021_glyco_data_classes.py (auto-detected if omitted)")
    args = p.parse_args()

    repo_root = Path(args.data_file).resolve().parent.parent
    target_abs, classes_path = load_target_abs(args.classes_file, repo_root)
    print(f"[0/3] {len(target_abs)} target bnAbs from {classes_path}")

    if args.predictions_dir:
        folds = build_fold_map(args.predictions_dir, target_abs)
        if args.out_folds:
            Path(args.out_folds).parent.mkdir(parents=True, exist_ok=True)
            folds.to_csv(args.out_folds, index=False)
            print(f"      wrote {args.out_folds} ({len(folds)} rows)")
    else:
        folds = pd.read_csv(args.folds_file)
        print(f"[1/3] read fold map {args.folds_file}: {len(folds)} rows, "
              f"{folds['antibody'].nunique()} bnAbs")

    if not args.out_jaccard:
        print("no --out-jaccard given; stopping after the fold map")
        return 0

    data = pd.read_parquet(args.data_file)
    data = apply_fold_map(data, folds, target_abs)
    Jaccard_dicts = build_jaccard(data)

    Path(args.out_jaccard).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jaccard, "wb") as f:
        pickle.dump(Jaccard_dicts, f)
    print(f"      wrote {args.out_jaccard}")
    print("\ndone. Run the model with:")
    print(f"  --data_file {args.data_file} \\")
    print(f"  --jaccard_file {args.out_jaccard} \\")
    print(f"  --fold_file {args.out_folds or args.folds_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
