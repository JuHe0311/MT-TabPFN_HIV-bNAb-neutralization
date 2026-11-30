#!/usr/bin/env python3
"""
CROSS-VALIDATION SCHEME
Standard k-fold CV with k = 5. Within one repeat, the
observed matrix entries are partitioned into 5 parts; each part is withheld in
turn while GNL is refit on the other four, so every observed value gets exactly
one out-of-fold prediction. Metrics are computed per antibody from those
pooled out-of-fold predictions.

If --n-repeats > 1, the whole 5-fold CV is redone with a different partition
and the per-antibody metrics are averaged over repeats, with the spread
reported as a standard deviation. They used 10 repeats.



This script builds the label from the raw assay file with the rule:
     - sensitive (0) iff IC50 < threshold, else resistant (1)
     - a left-censored "<x" counts as x, the detection threshold itself
     - ANY right-censored measurement makes the pair resistant, whatever its
       magnitude
     - several uncensored measurements are combined by their geometric mean

Usage
-----
  python3 03_auroc.py --pred-dir output_2021 \
                      --assay raw-data/catnap_single_2021.csv \
                      --out fig6_performance_2021.csv
  python3 03_auroc.py --pred-dir output_2021 --assay ... --n-repeats 10
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

# The Figure 6 panel, copied verbatim from src/figure.jl lines 544-549.
FIG6_PANEL = {
    "V1V2":  ["PG16", "PG9", "PGDM1400", "PGT145", "VRC26.08", "VRC26.25"],
    "V3":    ["10-1074", "2G12", "PGT121", "PGT128", "10-996", "DH270.5",
              "DH270.6", "PGT135", "VRC29.03", "VRC38.01"],
    "CD4BS": ["3BNC117", "b12", "VRC-CH31", "VRC01", "CH103", "CH01", "HJ16",
              "NIH45-46", "VRC-PG04", "VRC03", "VRC07"],
    "FP":    ["PGT151", "VRC34.01"],
    "SI":    ["35O22", "8ANC195"],
    "MPER":  ["2F5", "10E8v4"],
}
PAPER_MEAN_CVR = 0.60      # what the paper reports for GNL in Fig 6 / S4 Table

# CATNAP writes censoring either leading (">50") or trailing ("50<"); both mean
# "greater than". Mirrors the branches of parse_value in
# src/tools_imputation_minimum.jl, but WITHOUT its 2x / 0.5x rescaling.
_RIGHT = (re.compile(r"^>\s*(\d+(\.\d*)?|\.\d+)$"),
          re.compile(r"^(\d+(\.\d*)?|\.\d+)\s*<$"))
_LEFT = (re.compile(r"^<\s*(\d+(\.\d*)?|\.\d+)?$"),
         re.compile(r"^(\d+(\.\d*)?|\.\d+)\s*>$"))


def _classify(s):
    """-> (magnitude as printed, 'right' | 'left' | 'none')"""
    s = str(s).strip()
    for rx in _RIGHT:
        if rx.match(s):
            return float(re.sub(r"[<>]", "", s)), "right"
    for rx in _LEFT:
        if rx.match(s):
            return float(re.sub(r"[<>]", "", s)), "left"
    try:
        return float(s), "none"
    except ValueError:
        return np.nan, "bad"


def build_labels(assay_path: pathlib.Path, threshold: float) -> pd.DataFrame:
    """antibody, virus_id, resistant  -- see note 2 in the module docstring."""
    a = pd.read_csv(assay_path, low_memory=False, dtype=str)
    a = a.rename(columns=lambda c: c.strip())
    a = a[a.IC50.notna() & (a.IC50.astype(str).str.strip() != "")].copy()
    cls = a.IC50.map(_classify)
    a["mag"] = [c[0] for c in cls]
    a["cens"] = [c[1] for c in cls]
    a = a[a.mag.notna() & (a.mag > 0)]

    def rule(x):
        if (x.cens == "right").any():
            return 1                                   # any right-censored
        unc = x.loc[x.cens == "none", "mag"]
        vals = unc if len(unc) else x.mag              # left-censored -> its threshold
        ic50 = float(np.exp(np.mean(np.log(vals))))    # geometric mean
        return int(not (ic50 < threshold))             # sensitive iff < threshold

    lab = (a.groupby(["Antibody", "Virus"], sort=False)
             .apply(rule, include_groups=False)
             .rename("resistant").reset_index()
             .rename(columns={"Antibody": "antibody", "Virus": "virus_id"}))
    print(f"  labels from {assay_path.name}: {len(lab):,} pairs, "
          f"{100 * lab.resistant.mean():.1f}% resistant "
          f"(resistant = right-censored, or geometric-mean IC50 >= {threshold:g})")
    return lab


def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def score_per_fold(pred: pd.DataFrame, col: str, panel: dict) -> pd.DataFrame:
    """AUROC computed WITHIN each fold separately, per antibody.

    This gives a fold-to-fold spread for free - no refitting - but note each
    fold holds only ~1/5 of an antibody's pairs, so it is a noisier quantity
    than the repeat-to-repeat spread and is undefined for antibodies whose
    fold happens to be single-class.
    """
    rows = []
    for (ab, f), g in pred[pred.antibody.isin(panel)].groupby(["antibody", "fold"]):
        rows.append({"antibody": ab, "fold": f, "n": len(g),
                     "AUROC": _auc(g.resistant.values, -g[col].values)})
    return pd.DataFrame(rows)


def score_one_repeat(pred: pd.DataFrame, col: str, panel: dict) -> pd.DataFrame:
    """Per-antibody metrics from one repeat's pooled out-of-fold predictions.

    `pred` must already carry a `resistant` column joined in from the assay
    table. The score for the positive class (resistant) is -u_pred, because
    u = -ln(IC50) so a high u means a low IC50, i.e. sensitive.
    """
    pred = pred.copy()
    pred["score_resistant"] = -pred[col]

    rows = []
    for ab, cls in panel.items():
        g = pred[pred.antibody == ab]
        if g.empty:
            rows.append({"antibody": ab, "epitope_class": cls, "n": 0,
                         "prevalence_resistant": np.nan, "CV_R": np.nan,
                         "spearman": np.nan, "AUROC": np.nan})
            continue
        y = g.resistant.values
        rows.append({
            "antibody": ab, "epitope_class": cls, "n": len(g),
            "prevalence_resistant": float(y.mean()),
            "CV_R": pearsonr(g.u_true, g[col])[0] if len(g) > 2 else np.nan,
            "spearman": spearmanr(g.u_true, g[col])[0] if len(g) > 2 else np.nan,
            "AUROC": (roc_auc_score(y, g.score_resistant)
                      if len(np.unique(y)) == 2 else np.nan),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", type=pathlib.Path, required=True)
    ap.add_argument("--assay", type=pathlib.Path, required=True,
                    help="the catnap_single*.csv this run used - the binary "
                         "labels are built from it, see note 2 above")
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("fig6_performance.csv"))
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=50.0,
                    help="IC50 above this (ug/mL) is resistant (default 50)")
    ap.add_argument("--use-glr", action="store_true",
                    help="score the pre-refinement values instead of the "
                         "low-rank ones the paper reports")
    args = ap.parse_args()

    col = "u_pred_glr" if args.use_glr else "u_pred_lowrank"
    panel = {ab: cls for cls, members in FIG6_PANEL.items() for ab in members}
    labels = build_labels(args.assay, args.threshold)

    print(f"{args.n_repeats} repeat(s) of {args.n_folds}-fold CV, scoring {col}")
    per_repeat, pooled_all, per_fold_all = [], [], []
    for r in range(1, args.n_repeats + 1):
        parts = []
        for f in range(1, args.n_folds + 1):
            p = args.pred_dir / f"predictions_rep{r}_fold{f}.csv"
            if not p.exists():
                sys.exit(f"missing {p} - did repeat {r} fold {f} finish?")
            parts.append(pd.read_csv(p))
        pred = pd.concat(parts, ignore_index=True)

        # Within a repeat the five folds are one partition, so no pair should
        # appear twice. If it does, the folds were not a clean partition.
        dup = int(pred.duplicated(["antibody", "virus_id"]).sum())
        if dup:
            print(f"  ! repeat {r}: {dup:,} pairs predicted more than once "
                  f"- the folds are not a clean partition")
            pred = pred.drop_duplicates(["antibody", "virus_id"], keep="first")
        print(f"  repeat {r}: {len(pred):,} out-of-fold predictions "
              f"over {pred.antibody.nunique()} antibodies "
              f"(ranks {sorted(pred.rank_used.unique())})")

        before = len(pred)
        pred = pred.merge(labels, on=["antibody", "virus_id"], how="inner")
        if len(pred) < before:
            print(f"    {before - len(pred):,} predictions had no label in the "
                  f"assay table and were dropped")
        if pred.empty:
            sys.exit("no predictions matched a label - is --assay the file this "
                     "run actually used?")
        s = score_one_repeat(pred, col, panel)
        s["repeat"] = r
        per_repeat.append(s)
        pooled_all.append(pred)
        pf = score_per_fold(pred, col, panel)
        pf["repeat"] = r
        per_fold_all.append(pf)

    allr = pd.concat(per_repeat, ignore_index=True)

    # ------------------------------------------------- aggregate over repeats --
    if args.n_repeats > 1:
        g = allr.groupby(["antibody", "epitope_class"], as_index=False)
        res = g.agg(n=("n", "mean"),
                    prevalence_resistant=("prevalence_resistant", "mean"),
                    CV_R=("CV_R", "mean"), CV_R_sd=("CV_R", "std"),
                    spearman=("spearman", "mean"),
                    AUROC=("AUROC", "mean"), AUROC_sd=("AUROC", "std"))
        res["n_repeats"] = args.n_repeats
    else:
        res = allr.drop(columns="repeat")

    # fold-to-fold spread of the AUROC, per antibody
    pf = pd.concat(per_fold_all, ignore_index=True)
    fold_sd = (pf.groupby("antibody")
                 .agg(AUROC_fold_mean=("AUROC", "mean"),
                      AUROC_fold_sd=("AUROC", "std"),
                      n_folds_scored=("AUROC", "count"))
                 .reset_index())
    res = res.merge(fold_sd, on="antibody", how="left")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    pf.to_csv(args.out.with_name(args.out.stem + "_per_fold.csv"), index=False)

    # ------------------------------------------------------------- report ------
    pd.set_option("display.width", 170)
    print()
    print("=" * 80)
    print(f"Figure 6 panel  |  resistant = right-censored, or geometric-mean "
          f"IC50 >= {args.threshold:g} ug/mL  |  {col}")
    print("=" * 80)
    print(res.sort_values(["epitope_class", "AUROC"], ascending=[True, False])
             .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    ok = res[res.CV_R.notna()]
    auc = res[res.AUROC.notna()]
    print()
    print(f"  antibodies found in the matrix : {len(ok)} of {len(res)}")
    print(f"  mean CV-R   over antibodies    : {ok.CV_R.mean():.3f} "
          f"+/- {ok.CV_R.std():.3f} (sd across {len(ok)} antibodies)")
    print(f"      paper reports {PAPER_MEAN_CVR:.2f} for GNL on this panel")
    print(f"  mean Spearman                  : {ok.spearman.mean():.3f} "
          f"+/- {ok.spearman.std():.3f}")
    print(f"  mean AUROC  over antibodies    : {auc.AUROC.mean():.3f} "
          f"+/- {auc.AUROC.std():.3f} (sd across {len(auc)} antibodies)")
    print(f"      sem {auc.AUROC.std() / max(len(auc), 1) ** 0.5:.3f}, "
          f"range {auc.AUROC.min():.3f}-{auc.AUROC.max():.3f}")
    fsd = res.AUROC_fold_sd.dropna()
    if len(fsd):
        print(f"  fold-to-fold sd of AUROC       : median {fsd.median():.3f} "
              f"across antibodies (defined for {len(fsd)} of {len(res)})")
    if args.n_repeats > 1 and "AUROC_sd" in res.columns:
        rsd = res.AUROC_sd.dropna()
        print(f"  repeat-to-repeat sd of AUROC   : median {rsd.median():.3f} "
              f"(n_repeats={args.n_repeats}) <- the one to quote as uncertainty")
    else:
        print(f"  repeat-to-repeat sd           : needs --n-repeats > 1; "
              f"10 matches their protocol")

    pooled = pd.concat(pooled_all, ignore_index=True)
    pooled = pooled[pooled.antibody.isin(panel)].copy()
    if pooled.resistant.nunique() == 2:
        pa = roc_auc_score(pooled.resistant, -pooled[col])
        print(f"  pooled AUROC over the panel    : {pa:.3f}")
        if pa < 0.5:
            print(f"  !! below 0.5 - the sign is inverted; flipped it is "
                  f"{1 - pa:.3f}. See note 1 at the top of this script.")

    print()
    print("  per epitope class:")
    cols = [c for c in ("CV_R", "spearman", "AUROC") if c in ok.columns]
    print(ok.groupby("epitope_class")[cols].mean()
            .to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\n  wrote {args.out}")
    print(f"  wrote {args.out.with_name(args.out.stem + '_per_fold.csv')} "
          f"(AUROC within each fold)")
    print("  raw per-pair values are in predictions_rep*_fold*.csv, so you can "
          "rescore at\n  another threshold, or on u_pred_glr, without refitting.")


if __name__ == "__main__":
    main()
