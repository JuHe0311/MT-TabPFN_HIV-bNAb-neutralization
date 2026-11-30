#!/usr/bin/env python3
"""
wilcoxon_gnl_comparison.py -- paired significance test for TabPFN-MT vs GNL
(Shimagaki et al.) on the CATNAP-2021 data, scored on GNL's 5-fold split.

USAGE
-----
    python analysis/wilcoxon_gnl_comparison.py \
        --tabpfn results/MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv \
        --data-file data/catnap2021_glyco_data.parquet \
        --gnl-table baselines/gnl_shimagaki/results/fig6_performance_2021.csv
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------------
# per-bnAb ROC-AUC, averaged over folds
# ---------------------------------------------------------------------------
def fold_mean_auc(long_df, score_col, sign=1):
    """
    long_df must have columns antibody, fold, phenotype, <score_col>.
    One AUC per (antibody, fold), then the mean over folds. Folds in which a
    bnAb has only one class present are skipped, matching how the figure's
    numbers are computed.
    """
    def one(g):
        if g["phenotype"].nunique() < 2:
            return np.nan
        return roc_auc_score(g["phenotype"], sign * g[score_col])

    per_fold = (long_df.groupby(["antibody", "fold"])
                       .apply(one, include_groups=False)
                       .rename("auc").reset_index())
    return per_fold.groupby("antibody")["auc"].mean(), per_fold


def tabpfn_auc(tabpfn_csv):
    """Our result CSV stores one probability column per fold, filled only in the
    fold where that pair was in the test set."""
    df = pd.read_csv(tabpfn_csv)
    fold_cols = [c for c in df.columns if c.startswith("probs_fold_")]
    if not fold_cols:
        raise ValueError(f"{tabpfn_csv}: no probs_fold_* columns")
    n_scored = df[fold_cols].notna().sum(axis=1)
    if n_scored.max() > 1:
        raise ValueError("a pair is scored in more than one fold")
    long = (df.melt(id_vars=["antibody", "virus_id", "phenotype"],
                    value_vars=fold_cols, var_name="fold", value_name="prob")
              .dropna(subset=["prob"]))
    return fold_mean_auc(long, "prob", sign=+1)


def gnl_auc_from_predictions(pred_dir, data_file):
    """GNL's AUC from their raw out-of-fold predictions."""
    files = sorted(glob.glob(str(Path(pred_dir) / "predictions_rep1_fold*.csv")))
    if not files:
        raise FileNotFoundError(f"no predictions_rep1_fold*.csv in {pred_dir}")
    gp = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    gp["virus_id"] = gp["virus_id"].astype(str)

    truth = pd.read_parquet(data_file)[["antibody", "virus_id", "phenotype"]]
    truth["virus_id"] = truth["virus_id"].astype(str)
    gp = gp.merge(truth, on=["antibody", "virus_id"], how="left")
    # GNL predicts a wider panel than ours, so some of its pairs have no label
    # here. Those are dropped; verify none belong to a bnAb you are scoring.
    missing = gp["phenotype"].isna()
    if missing.any():
        abs_affected = sorted(gp.loc[missing, "antibody"].unique())
        print(f"note: dropped {int(missing.sum())} GNL pairs with no phenotype in "
              f"{Path(data_file).name}, over {len(abs_affected)} antibodies")
        gp = gp[~missing]

    # u = -ln(IC50), so resistance is the NEGATIVE of the prediction
    return fold_mean_auc(gp, "u_pred_lowrank", sign=-1)


def gnl_auc_from_table(table_csv):
    t = pd.read_csv(table_csv)
    return t.set_index("antibody")["AUROC_fold_mean"], None


# ---------------------------------------------------------------------------
# paired test
# ---------------------------------------------------------------------------
def paired_report(a, b, label_a="TabPFN-MT", label_b="GNL"):
    d = (a - b).values
    n = len(d)
    n_zero = int((d == 0).sum())
    method = "exact" if n_zero == 0 else "approx"

    res = wilcoxon(a, b, alternative="two-sided", method=method)

    # Hodges-Lehmann pseudomedian + distribution-free CI from the Walsh averages
    walsh = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    z = norm.ppf(0.975)
    k = int(np.floor(n * (n + 1) / 4 - z * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    k = max(k, 0)
    hl, lo, hi = np.median(walsh), walsh[k], walsh[len(walsh) - 1 - k]

    print(f"  n (paired bnAbs)        {n}")
    print(f"  {label_a} higher        {int((d > 0).sum())}")
    print(f"  {label_b} higher        {int((d < 0).sum())}")
    print(f"  ties                    {n_zero}")
    print(f"  mean {label_b} AUC      {b.mean():.3f}")
    print(f"  mean {label_a} AUC      {a.mean():.3f}")
    print(f"  mean difference         {d.mean():+.4f}")
    print(f"  median difference       {np.median(d):+.4f}")
    print(f"  Hodges-Lehmann          {hl:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"  W ({method})            {res.statistic:.0f}")
    print(f"  p two-sided ({method})  {res.pvalue:.3e}")
    return dict(n=n, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                W=float(res.statistic), p=float(res.pvalue),
                median=float(np.median(d)),
                hl=float(hl), ci_lo=float(lo), ci_hi=float(hi),
                mean_a=float(a.mean()), mean_b=float(b.mean()), method=method)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tabpfn", required=True,
                   help="our GNL-fold result CSV")
    p.add_argument("--data-file", required=True,
                   help="CATNAP-2021 parquet (supplies the phenotype labels)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--gnl-table", help="the authors' published per-bnAb table (n=30)")
    src.add_argument("--gnl-predictions-dir",
                     help="their output_2021 folder with predictions_rep1_fold*.csv (n=32)")
    p.add_argument("--classes-file", default=None,
                   help="epitope-class dicts, to restrict to target bnAbs and group the "
                        "per-class summary (default: no restriction)")
    p.add_argument("--out-csv", default=None, help="write the per-bnAb table here")
    args = p.parse_args()

    tab, _ = tabpfn_auc(args.tabpfn)
    if args.gnl_predictions_dir:
        gnl, _ = gnl_auc_from_predictions(args.gnl_predictions_dir, args.data_file)
        gnl_src = f"recomputed from {args.gnl_predictions_dir}"
    else:
        gnl, _ = gnl_auc_from_table(args.gnl_table)
        gnl_src = f"published table {args.gnl_table}"

    df = pd.concat([tab.rename("TabPFN"), gnl.rename("GNL")], axis=1)

    ab2class = None
    if args.classes_file:
        ns = {}
        exec(Path(args.classes_file).read_text(), ns)   # noqa: S102 - trusted repo file
        ab2class = {a: c for c, v in ns["grouped_bnAbs_of_interest"].items() for a in v}
        df = df[df.index.isin(ab2class)]

    dropped = df[df.isna().any(axis=1)].index.tolist()
    df = df.dropna()
    df["diff"] = df["TabPFN"] - df["GNL"]
    if ab2class:
        df["class"] = df.index.map(ab2class)

    print(f"TabPFN   : {args.tabpfn}")
    print(f"GNL      : {gnl_src}")
    print(f"labels   : {args.data_file} (phenotype)")
    if dropped:
        print(f"excluded : {sorted(dropped)}  (no value for one of the two methods)")
    print()
    print("=" * 66)
    print("PAIRED WILCOXON SIGNED-RANK -- per-bnAb fold-mean ROC-AUC")
    print("=" * 66)
    stats = paired_report(df["TabPFN"], df["GNL"])

    if ab2class:
        print()
        print("per epitope class (descriptive -- n is small, these are underpowered)")
        print(f"  {'class':<12}{'n':>3}{'TabPFN':>9}{'GNL':>8}{'medΔ':>9}{'wins':>8}")
        for c in ["V1_V2", "C3_V3", "CD4bs", "gp120_gp41", "MPER"]:
            s = df[df["class"] == c]
            if len(s) == 0:
                continue
            print(f"  {c:<12}{len(s):>3}{s.TabPFN.mean():>9.3f}{s.GNL.mean():>8.3f}"
                  f"{s['diff'].median():>+9.3f}{int((s['diff'] > 0).sum()):>5}/{len(s):<2}")

    print()
    print("=" * 66)
    print("PER bnAb (sorted by difference)")
    print("=" * 66)
    for ab, r in df.sort_values("diff", ascending=False).iterrows():
        cls = f"{r['class']:<12}" if ab2class else ""
        print(f"  {ab:<11}{cls}{r.TabPFN:>8.3f}{r.GNL:>8.3f}{r['diff']:>+9.3f}")

    if args.out_csv:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv)
        print(f"\nwrote {args.out_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
