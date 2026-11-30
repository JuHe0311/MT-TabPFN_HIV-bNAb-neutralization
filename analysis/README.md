# Analysis

Statistical tests reported in the paper. The model runs themselves live in
`model/`, and the figures in `visualization/`; this folder holds analyses that
are neither — they consume the result tables in `results/` and produce numbers
quoted in the text.

## `wilcoxon_gnl_comparison.py`

The paired significance test behind the GNL comparison
(Fig. 3b): **is TabPFN-MT better than GNL across the bnAb panel?**

- **Test:** two-sided *exact* Wilcoxon signed-rank, one paired observation per
  bnAb (its ROC-AUC averaged over the five folds). This is the only test the
  script runs.
- **Pairing:** both methods are scored on *identical* test pairs, because
  TabPFN-MT was re-run on GNL's own folds (`--fold_file data/GNL_folds.csv`,
  see `preprocessing/README.md`). Without that the comparison would confound
  "different model" with "different split".
- **bnAb set:** the 30 bnAbs the figure plots, i.e. those with a value from
  both methods. 4E10 is absent from GNL's data entirely; DH270.1 and VRC13 are
  absent from the performance table published by Shimagaki et al.
- **Effect size:** the Hodges-Lehmann estimate of the median paired difference,
  with a distribution-free 95% CI from the Walsh averages. This is the
  Wilcoxon's own companion interval, not a second test.

Run it from the repository root:

```bash
python analysis/wilcoxon_gnl_comparison.py \
    --tabpfn results/MT-class-lj-GNL_folds-patch_task_column-include_Split_accessory.csv \
    --data-file data/catnap2021_glyco_data.parquet \
    --gnl-table baselines/gnl_shimagaki/results/fig6_performance_2021.csv \
    --classes-file data/catnap2021_glyco_data_classes.py \
    --out-csv analysis/gnl_comparison_per_bnab.csv
```

Everything it needs is committed, so this reproduces from a plain clone.

### Outputs

| File | What it is |
|------|-----------|
| `gnl_comparison_wilcoxon.txt` | the script's full output as quoted in the paper — the test result, a per-class summary, and the per-bnAb table. Regenerate with the command in its header. |
| `gnl_comparison_per_bnab.csv` | the 30 paired ROC-AUC values (`antibody, TabPFN, GNL, diff, class`). These are the test's **input**; the file contains no p-values. |


