import torch, pickle, os
import numpy as np
import pandas as pd
import time, argparse, json, os
from functools import reduce
from patches import patch_TabPFN_task_column
from bias import BIAS_CONFIGS, TabPFNv25AttnBias
from utils import parse_str_to_bool, bool_or_float, parse_bool_or_float_to_float, feature_encode, get_fold, get_predictions
from pathlib import Path

DEVICE = "cuda:0"

###########################
# data specific constants #
###########################

grouped_bnAbs_of_interest = {
    'C3_V3': ['2G12', 'PGT128', 'PGT121', '10-1074', 'PGT135', 'DH270.1', 'DH270.5', 'DH270.6', 'VRC29.03'],
    'CD4bs': ['3BNC117', 'b12', 'VRC01', 'VRC07', 'HJ16', 'NIH45-46', 'VRC-CH31', 'VRC-PG04', 'VRC03', 'VRC13'],
    'MPER': ['2F5', '4E10'],
    'gp120_gp41': ['8ANC195', '35O22', 'PGT151', 'VRC34.01'],
    'V1_V2': ['PG9', 'PG16', 'CH01', 'PGT145', 'VRC26.25', 'PGDM1400', 'VRC38.01', 'VRC26.08']
}
grouped_accessory_abs = {'C3_V3': ['PGT130', 'PGT126', '16G6', 'PGDM21', '10-1341', '10-1121', 'BG8', '10-303', 'PCDN-38B', '4139', '3881', 'VRC29.01', '5G2', '4487', '4490', '10A3', 'DH563', 'PGDM11', '4025', 'DH270.IA2', 'CH48', '447-52D', 'DH270.IA3', 'F425', 'DH270.IA1', 'PCDN-33A', 'DH270.4', 'HGN194', '10-847', 'PGT125', '0.5γ', '3904', 'BG18', '3869', '10-1130', '3791', '4508', 'BF520.1', 'DH270.2', 'CH14', '1D9', '4210', 'VRC29.02', 'VRC29.04', 'PGT131', '4022', 'VRC41.02', '10-1146', '2219', '3906', 'PGT137', 'PCDN-38A', '10A37', 'VRC24', 'PGT127', 'AIIMS-P01', 'VRC21.01', '2557', 'VRC21.02', 'DH270.IA4', '10-259', 'PGT136', 'PGT122', 'KD-247', '3074', '1F10', '3694', 'DH270.3', 'PGT124', '3019', '10-996', '2558', 'VRC22.01', '10-410', 'VRC41.01', 'PGDM12', '1-79', 'PGT123', '717G2', '4121', 'BiIA-DG', '2191', '10-1369', 'VRC28.01', 'BiIA-SG'], 'CD4bs': ['8ANC134', 'N49P11', '1NC9', 'B21', 'F105', 'N60P22', 'CH105', 'VRC-CH32', '12A12', 'VRC02', '12A21', 'C8', '3BNC62', 'B9', 'DRVIA6b', 'DRVIA1', 'VRC-CH30', 'CH104', 'CH18', '49G2', '179NC75', '561_02_12', 'DRVIA3', 'IOMA', 'CH27', 'b6', 'VRC06b', '45-46m28', 'CH106', '561_01_55', 'CH235.9', 'JM4', '3BNC55', '561_01_18', 'N49P18.1', 'VRC18', 'NC37', 'VRC06', 'J3', 'CH13', '45-46m2', 'JM2', 'b13', 'JM4-IgG3', 'N60P25.1', 'VRC23b', 'N49P7.2', 'Y498', 'CH17', '3BNC60', 'DRVIA4', '1F7', 'N49P19', 'CH16', 'VRC16', 'VRC27', 'A14', 'D7', 'CH98', 'VRC23', 'CAP257-RH1', '45-46m25', 'A16', 'VRC-PG20', 'CH103', 'VRC-CH33', 'CH45', 'DRVIA7', 'VRC-CH34', 'N6', 'N60P31.1', 'N60P1.1', '15e', 'VRC-PG19', 'N49P9.1', 'CH44', 'N60P2.1', 'N49P7', 'JM4-IgG2b', 'N49P6', 'N49P7.1', '3E3', '45-46m7', 'CH28', 'CH235.12', 'N49P9', 'A12', 'CH235', '1B2530', '8ANC131'], 'MPER': ['DH511.1', 'm66-S31K', 'DH511.6', '10E8v4', 'PGZL1_gVmDmJ', 'Z13e1', 'm66-S28H-G30K', 'LN01', 'PGZL1', 'DH511.11P', '10E8 IgG mutant 3', 'm66-S28H-G30K-S31K', 'm66-G30K', 'm66-Y100eW', '10E8v4-5R-100cF', '10E8 IgG mutant 2', 'DH511.12P', '10E8', 'm66', '10E8 IgG mutant 5', 'DH511.3', 'PGZL1.H4K3', 'DH511.2_K3', '7H6', 'm66.6', 'DH517', 'DH511.2', 'DH511.5', '10E8 IgG mutant 1', 'CH12', 'm66-S28H', 'DH511.4'], 'gp120_gp41': ['PGT157', 'PGT152', 'vFP7.05', 'VRC34.03', 'VRC34YD.02', 'VRC34YD.03', 'vFP20.01', 'VRC34YD.06', 'VRC34.05', '10M6', 'VRC34YD.07', '7K3', '13I10', '4O20', 'VRC34.02', 'PGT153', 'ACS202', 'VRC34.07', '2E7', 'VRC34YD.05', '3BC315', 'VRC34YD.01', 'vFP1.01', 'vFP16.02', 'PGT158', 'HK20', 'vFP5.01', 'VRC34.04', '1E2', 'PGT156', 'VRC34.06', 'vFP7.04', 'VRC34YD.04', '2N5', '10J4', 'PGT155', 'PGT154', '3BC176'], 'V1_V2': ['VRC26.03', 'VRC26.04', 'PCT64-35M', 'PCT64-24F', 'PCT64-24H', 'PCT64-35H', 'PCT64-35G', 'VRC26.16', 'VRC38.11', 'PCT64-24A', 'VRC26.21', 'PCT64-35I', 'VRC26.12', '1393A', '697-D', 'VRC26.11', 'VRC26.02', 'PCT64-18C', 'PGDM1403', 'PCT64-35S', 'PCT64-35N', 'CH02', 'PGDM1404', 'CH03', 'PCT64-35O', 'VRC26.01', 'VRC26.06', 'VRC38.10', 'PGDM1402', 'CH04', 'QA013.4', 'PCT64-35C', 'QA013.32', 'VRC26.13', 'VRC26.14', 'VRC26.28', 'BG1', 'VRC26.15', 'PCT64-18B', 'QA013.19', 'VRC26.29', 'VRC26.09', 'VRC26.20', 'VRC26.30', 'VRC26.32', 'VRC38.12', 'PCT64-35D', 'VRC38.05', 'PGT143', 'QA013.3', 'VRC26.05', 'VRC26.18', 'VRC38.07', 'VRC26.22', 'PGDM1406', 'PCT64-18F', 'PCT64-35E', '1357', '1361', 'VRC38.13', 'VRC26.23', 'PGDM1401', 'VRC26.24', 'QA013.53', 'PGT144', 'VRC38.03', 'PGT141', 'PGT142', 'VRC26.27', 'VRC38.09', 'PCT64-24E', 'PCT64-35B', 'VRC26.07', '830A', 'PCT64-24B', 'PGDM1405', 'VRC26.26', 'VRC26.31', 'VRC38.08', 'VRC26.10', 'VRC38.02', 'VRC38.06', 'VRC38.14', 'VRC26.33', 'PCT64-35F', 'PCT64-24G', 'VRC38.04', 'PCT64-35K', 'PCT64-18D', '2158', 'VRC26.19', 'VRC26.17']}
accessory_abs = sum(grouped_accessory_abs.values(), [])
# The dictionaries above are the CATNAP-2022 (LBUM) defaults. For another
# dataset -- e.g. the CATNAP-2021 snapshot -- pass --classes_file; see below.

epitope_positions = {
    "CD4bs": set([96, 97, 102, 105, 106, 109, 112, 121, 122, 123, 124, 125, 126, 127, 196, 197, 198, 199, 255, 256, 257, 258, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 375, 376, 382, 384, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 453, 454, 455, 456, 457, 458, 459, 460, 461, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 480]),
    "V1_V2": set(range(131, 196+1)),
    "C3_V3": set(range(296, 331+1)) | set(range(332, 384+1)),
    "MPER": set(range(660, 683+1)),
    "gp120_gp41": set(range(1, 683+1)),
}

########
# args #
########

parser = argparse.ArgumentParser()


parser.add_argument(
    "--data_file",
    help="""Path to the data file. 
            Note that data should be compatible with the constants defined
            at the top of this script. Expected format is .parquet.""",
    default="./data/lbum_glyco_data.parquet"
)
parser.add_argument(
    "--jaccard_file",
    help="""Path to the Jaccard file. Defaults to './data/lbum_Jaccard_full.pkl'.
            Expected format is a pickled dictionary with indexing [fold][antibody][antibody].""",
    default="./data/lbum_Jaccard_full.pkl",
)
parser.add_argument(
    "--classes_file", "--classes-file",
    default=None,
    help="""Optional path to a Python file defining the epitope-binding-class
            dictionaries 'grouped_bnAbs_of_interest' and
            'grouped_accessory_abs'. By default the CATNAP-2022 (LBUM)
            dictionaries hardcoded at the top of this script are used.
            Pass e.g. ./data/catnap2021_glyco_data_classes.py for a
            CATNAP-2021 run. The target bnAbs happen to be the same in both;
            the accessory antibody panels differ, so this matters whenever
            --include-accessory is All or Split."""
)
parser.add_argument(
    "--fold_file",
    default=None,
    help="""Optional path to an EXTERNAL fold definition (.csv or .parquet).
            By default (None) the folds are taken from the 'fold_1'..'fold_5'
            columns of --data_file, i.e. the standard LBUM folds -- behaviour is
            then exactly as before this option existed.
            The file identifies bnAb-virus pairs by the columns 'antibody' and
            'virus_id' and may be given in either layout:
              * long: an extra column 'fold' with the TEST fold (1-5) of the pair;
                      the pair is 'test' in that fold and 'train' in the other four.
              * wide: columns 'fold_1'..'fold_5' holding 'train'/'test'/NaN directly.
            Pairs not listed in the file are never tested: target bnAbs become
            training-only ('train' in all folds), accessory Abs keep NaN.
            NOTE: --jaccard_file must have been recomputed on the SAME folds,
            otherwise the attention bias leaks test information."""
)
parser.add_argument(
    "--fold-tag",
    default=None,
    help="""Tag inserted into the output file name when --fold_file is used, so a
            run with external folds cannot overwrite a standard-split result.
            Defaults to the stem of the fold file."""
)
parser.add_argument(
    "--mode",
    choices=["ST", "MT-all", "MT-class"],
    help="""Which training loop to run.""",
    required = True
)
parser.add_argument(
    "--bias-config",
    choices=BIAS_CONFIGS,
    help="""Eg. which kind of attention bias to use for TabPFN. 
            Has to be one of the names of the configs listed in configs.py"""
)
parser.add_argument(
    "--patch-task-column",
    choices=[True, False],
    type = parse_str_to_bool,
    default=False,
    help="""Whether to apply the task-column patch.
            Does not work with ST."""
)
parser.add_argument(
    "--include-accessory",
    choices=["None", "All", "Split"],
    default="None",
    help="""
            Which type of accessory Ab data to include in training set.
            For --mode MT-all, 'All' and 'Split' have the same behavior.
            For --mode MT-class, 'All' indicates that
            for each split, still all accessory Abs will be included in training
            data, while 'Split' means that we will split based on epitope groups."""
)
parser.add_argument(
    "--only-epitopes",
    choices=[True, False],
    type = parse_str_to_bool,
    default=False,
    help="""Whether reduce features to only be the epitopes. For bnAb-v-class
            bnAb-v-class-all, bnAb-v-bnAb, these correspond to the epitopes of
            the corresponding epitope class of the bnAb(s) we are predicting,
            for bnAb-v-all we choose all epitope positions of all epitope classes."""
)
parser.add_argument(
    "--use-glyco",
    choices=[True, False],
    type=parse_str_to_bool,
    default=False,
    help="""Whether to turn any 'O' into 'N' in the sequence (False) or not (True)"""
)
parser.add_argument(
    "--RS",
    type=int,
    default=42,
    help="""Random State"""
)
parser.add_argument(
    "--record",
    type=str,
    nargs="+",
    default=None,
)
parser.add_argument(
    "--n-estimators",
    type=int,
    default=4,
    help="""Number of estimators for the classifier"""
)
parser.add_argument(
    "--zero-shot",
    choices=[True, False],
    type = parse_str_to_bool,
    default=False,
    help="""Leave-one-antibody-out (zero-shot) evaluation.
            For every bnAb of interest, all of its own training rows are removed
            from the training set and the model is then evaluated on exactly that
            bnAb's test rows. The remaining bnAbs (and, depending on
            --include-accessory, the accessory Abs) stay in the training set, so
            the model has to transfer to a task it has never seen a label for.
            Requires --mode MT-all or MT-class and --bias-config N; each fold is
            refit once per held-out bnAb, so runtime grows by roughly the number
            of bnAbs."""
)

##################################################
# optional external class dicts (--classes_file) #
##################################################

def load_class_dicts(classes_file):
    """
    Read 'grouped_bnAbs_of_interest' and 'grouped_accessory_abs' from an
    external Python file, replacing the CATNAP-2022 defaults hardcoded above.

    The file is executed, so it may be the same module the preprocessing
    notebook writes (e.g. data/catnap2021_glyco_data_classes.py). It only has
    to bind those two names to dicts of {class_name: [antibody, ...]}.
    """
    path = Path(classes_file)
    if not path.is_file():
        raise FileNotFoundError(f"--classes_file not found: {path}")

    ns = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)   # noqa: S102 - trusted repo file

    missing = [k for k in ("grouped_bnAbs_of_interest", "grouped_accessory_abs")
               if k not in ns]
    if missing:
        raise ValueError(f"--classes_file {path} does not define {missing}")

    targets, accessory = ns["grouped_bnAbs_of_interest"], ns["grouped_accessory_abs"]
    if not isinstance(targets, dict) or not isinstance(accessory, dict):
        raise ValueError(f"--classes_file {path}: both names must be dicts")
    return targets, accessory


##################################################
# optional external fold maps (see --fold_file)  #
##################################################

def apply_external_folds(data, fold_file, target_abs):
    """
    Return a copy of `data` whose 'fold_1'..'fold_5' columns are replaced by an
    external fold definition. See the --fold_file help text for the accepted
    layouts.

    Only target bnAbs are ever assigned 'train'/'test'. Every other antibody
    (accessory and unused) keeps NaN, whatever the fold file says about it --
    that is how accessory rows have always entered the training set, because
    get_fold() pulls them in via --include-accessory. Labelling them 'train'
    would add them twice, and 'test' would score antibodies that are meant to
    be training-only. Fold files that also cover accessory Abs (GNL's
    per-pair predictions do) are therefore safe to pass in unfiltered.

    Target pairs that the fold file does not list become training-only, i.e.
    'train' in all five folds, so their data still informs the model but is
    never scored.
    """
    fold_file = Path(fold_file)
    folds = (pd.read_parquet(fold_file) if fold_file.suffix == ".parquet"
             else pd.read_csv(fold_file))

    missing = {"antibody", "virus_id"} - set(folds.columns)
    if missing:
        raise ValueError(f"--fold_file {fold_file} is missing column(s) {sorted(missing)}")

    wide_cols = [f"fold_{i}" for i in range(1, 6)]
    has_wide = all(c in folds.columns for c in wide_cols)
    has_long = "fold" in folds.columns
    if not (has_wide or has_long):
        raise ValueError(
            f"--fold_file {fold_file} must contain either a 'fold' column "
            f"(the test fold of each pair) or all of {wide_cols}"
        )

    # normalise the fold file to the wide layout
    if has_wide:
        src = folds[["antibody", "virus_id"] + wide_cols].copy()
    else:
        src = folds[["antibody", "virus_id"]].copy()
        f = folds["fold"].astype(int).to_numpy()
        for i in range(1, 6):
            src[f"fold_{i}"] = np.where(f == i, "test", "train")

    # merge on string keys so an int-vs-str virus_id cannot silently fail to match
    data = data.copy()
    data["_ab"] = data["antibody"].astype(str)
    data["_vi"] = data["virus_id"].astype(str)
    src["_ab"] = src["antibody"].astype(str)
    src["_vi"] = src["virus_id"].astype(str)
    src = src.drop_duplicates(subset=["_ab", "_vi"])

    merged = data[["_ab", "_vi"]].merge(
        src[["_ab", "_vi"] + wide_cols], on=["_ab", "_vi"], how="left"
    )
    listed = merged[wide_cols].notna().any(axis=1).to_numpy()
    is_target = data["antibody"].isin(list(target_abs)).to_numpy()

    for i in range(1, 6):
        col = merged[f"fold_{i}"].to_numpy(dtype=object)   # listed pairs; NaN elsewhere
        col = np.where(~listed & is_target, "train", col)  # unlisted targets: training-only
        col = np.where(is_target, col, np.nan)             # non-targets: ALWAYS NaN
        data[f"fold_{i}"] = col

    n_used = int((listed & is_target).sum())
    n_ignored = len(src) - n_used
    print(f"- external folds from {fold_file.name}: "
          f"{n_used} target pairs assigned, "
          f"{int((~listed & is_target).sum())} target pairs training-only, "
          f"{int((~is_target).sum())} accessory/other rows left as NaN")
    if n_ignored > 0:
        print(f"  note: {n_ignored} entr(ies) in the fold file were ignored "
              f"(not in --data_file, or not a target bnAb)")
    for i in range(1, 6):
        print(f"    fold {i}: {int((data[f'fold_{i}'] == 'test').sum())} test / "
              f"{int((data[f'fold_{i}'] == 'train').sum())} train")

    return data.drop(columns=["_ab", "_vi"])


######################################################
# different training modes to be called in fold loop #
######################################################

def mt_all(
    fold,
    data_train,
    data_test,
    attn_bias,
    args,
    epitope_positions = None
):

    #--------------------------------------------#
    # zero-shot: leave one bnAb out of the train #
    # set at a time and test on exactly that one #
    #--------------------------------------------#
    # One fit per bnAb of interest, each without that bnAb's own training rows;
    # every other bnAb (and any accessory Ab) stays in. Returns one concatenated
    # DataFrame per fold, matching the shape mt_class returns. Only reached when
    # args.zero_shot is True; otherwise the original single-fit body below runs.
    if args.zero_shot:
        scores = []
        print(f"- Getting zero-shot scores for class ", end="", flush=True)
        for bnAb_class_name, bnAb_class in grouped_bnAbs_of_interest.items():
            print(f"{bnAb_class_name}", end=": ", flush=True)

            for bnAb in bnAb_class:
                print(f"{bnAb}", end=" ", flush=True)

                # drop the held-out bnAb's own training rows; test only on it
                data_train_zs = data_train.loc[data_train["antibody"] != bnAb]
                data_test_zs = data_test.loc[data_test["antibody"] == bnAb]

                if len(data_test_zs) == 0:
                    print(f"(no test data, skipped)", end=" ", flush=True)
                    continue
                if len(data_train_zs) == 0:
                    print(f"(no train data left, skipped)", end=" ", flush=True)
                    continue

                (data_train_zs, data_test_zs), feature_columns = feature_encode(
                    [data_train_zs, data_test_zs],
                    epitope_positions=epitope_positions,
                )

                preds = get_predictions(
                    data_train_zs,
                    data_test_zs,
                    feature_columns=feature_columns,
                    attn_bias=attn_bias,
                    device=DEVICE,
                    RANDOM_STATE=RANDOM_STATE,
                    record_activations=args.record,
                    n_estimators=args.n_estimators,
                )
                scores.append(preds.rename(columns={'probs': f'probs_fold_{fold}'}))
            print("")

        return [pd.concat(scores, axis=0)]

    (data_train, data_test),  feature_columns = feature_encode(
        [data_train, data_test],
        epitope_positions=epitope_positions,
    )

    #------------#
    # get scores #
    #------------#
    scores = []
    preds = get_predictions(
        data_train,
        data_test,
        feature_columns=feature_columns,
        attn_bias=attn_bias,
        device=DEVICE,
        RANDOM_STATE=RANDOM_STATE,
        record_activations=args.record,
        n_estimators=args.n_estimators,
    )
    #preds is a pd.DataFrame with columns [['antibody', 'virus_id', 'probs', 'phenotype']]
    scores.append(preds.rename(columns={'probs': f'probs_fold_{fold}'}))

    return scores


def mt_class(
    fold,
    data_train,
    data_test,
    attn_bias,
    args,
    epitope_positions = {}
):

    #---------------------------#
    # loop through bnAb classes #
    #---------------------------#
    scores = []
    print(f"- Getting {'zero-shot ' if args.zero_shot else ''}scores for class ", end="", flush=True)
    for bnAb_class_name, bnAb_class in grouped_bnAbs_of_interest.items():
        print(f"{bnAb_class_name}", end=" ", flush=True)

        data_train_class = data_train.loc[data_train["antibody"].isin(bnAb_class)]
        data_test_class = data_test.loc[data_test["antibody"].isin(bnAb_class)]
        
        if args.include_accessory == "All":
            # include all accessory Abs:
            data_train_accessory = data_train.loc[data_train["antibody"].isin(accessory_abs)]
            data_train_class = pd.concat([data_train_class, data_train_accessory])
        elif args.include_accessory == "Split":
            # we only want to include accessory abs which are in the respective epitope group
            data_train_accessory = data_train.loc[data_train["antibody"].isin(grouped_accessory_abs[bnAb_class_name])]
            data_train_class = pd.concat([data_train_class, data_train_accessory])

        #---------------------------------------------#
        # zero-shot: leave one bnAb of this class out #
        # of the train set and test on exactly that   #
        # one, keeping the rest of the class in       #
        #---------------------------------------------#
        # Reuses data_train_class, so the accessory handling above applies
        # unchanged; only the held-out bnAb is taken out on top. The 'continue'
        # skips the original (non-zero-shot) code below.
        if args.zero_shot:
            print("", flush=True)
            for bnAb in bnAb_class:
                print(f"  {bnAb}", end=" ", flush=True)

                data_train_zs = data_train_class.loc[data_train_class["antibody"] != bnAb]
                data_test_zs = data_test_class.loc[data_test_class["antibody"] == bnAb]

                if len(data_test_zs) == 0:
                    print(f"(no test data, skipped)", end=" ", flush=True)
                    continue
                if len(data_train_zs) == 0:
                    print(f"(no train data left, skipped)", end=" ", flush=True)
                    continue

                (data_train_zs, data_test_zs), feature_columns_zs = feature_encode(
                    [data_train_zs, data_test_zs],
                    epitope_positions = epitope_positions.get(bnAb_class_name, None),
                )

                preds = get_predictions(
                    data_train_zs,
                    data_test_zs,
                    feature_columns=feature_columns_zs,
                    attn_bias=attn_bias,
                    device=DEVICE,
                    RANDOM_STATE=RANDOM_STATE,
                    record_activations=args.record,
                    n_estimators=args.n_estimators,
                )
                scores.append(preds.rename(columns={'probs': f'probs_fold_{fold}'}))
            continue

        (data_train_class, data_test_class), feature_columns = feature_encode(
            [data_train_class, data_test_class], 
            epitope_positions = epitope_positions.get(bnAb_class_name, None),
        )

        preds = get_predictions(
            data_train_class, 
            data_test_class,
            feature_columns=feature_columns,
            attn_bias=attn_bias,
            device=DEVICE,
            RANDOM_STATE=RANDOM_STATE,
            record_activations=args.record,
            n_estimators=args.n_estimators,
        )
        #preds is a pd.DataFrame with columns [['antibody', 'virus_id', 'probs', 'phenotype']]
        scores.append(preds.rename(columns={'probs': f'probs_fold_{fold}'}))
    print("")

    return [pd.concat(scores, axis=0)]

def st(
    fold,
    data_train,
    data_test,
    args,
    epitope_positions = {}
):

    #---------------------------#
    # loop through bnAb classes #
    #---------------------------#
    scores = []
    print(f"- Getting scores for class ", end="", flush=True)
    for bnAb_class_name, bnAb_class in grouped_bnAbs_of_interest.items():
        print(f"{bnAb_class_name}", end=": ", flush=True)

        for bnAb in bnAb_class:
            print(f"{bnAb}", end=" ", flush=True)

            data_train_bnAb = data_train.loc[data_train["antibody"] == bnAb]
            data_test_bnAb_ = data_test.loc[data_test["antibody"] == bnAb]

            if args.include_accessory == "All":
                # include all accessory Abs:
                data_train_accessory = data_train.loc[data_train["antibody"].isin(accessory_abs)]
                data_train_bnAb = pd.concat([data_train_bnAb, data_train_accessory])
            elif args.include_accessory == "Split":
                # we only want to include accessory abs which are in the respective epitope group
                data_train_accessory = data_train.loc[data_train["antibody"].isin(grouped_accessory_abs[bnAb_class_name])]
                data_train_bnAb = pd.concat([data_train_bnAb, data_train_accessory])

            (data_train_bnAb, data_test_bnAb), feature_columns = feature_encode(
                [data_train_bnAb, data_test_bnAb_], 
                epitope_positions = epitope_positions.get(bnAb_class_name, None),
                include_antibody=False,
            )

            preds = get_predictions(
                data_train_bnAb, 
                data_test_bnAb,
                feature_columns=feature_columns,
                attn_bias=None,
                device=DEVICE,
                RANDOM_STATE=RANDOM_STATE,
                record_activations=args.record,
                n_estimators=args.n_estimators
            )
            #out is a pd.DataFrame with columns [['antibody', 'virus_id', 'probs', 'phenotype']]
            scores.append(preds.rename(columns={'probs': f'probs_fold_{fold}'}))
        print("")

    return [pd.concat(scores, axis=0)]


########
# main #
########

if __name__ == "__main__":
    args = parser.parse_args()

    # Optionally replace the hardcoded CATNAP-2022 class dictionaries. These are
    # module-level globals read at call time by mt_all/mt_class/st, so rebinding
    # them here is enough -- no other code has to change.
    if args.classes_file is not None:
        grouped_bnAbs_of_interest, grouped_accessory_abs = load_class_dicts(args.classes_file)
        accessory_abs = sum(grouped_accessory_abs.values(), [])
        _classes_src = str(args.classes_file)
    else:
        _classes_src = "built-in CATNAP-2022 (LBUM) defaults"
    print(f"Epitope classes: {_classes_src} "
          f"({len(sum(grouped_bnAbs_of_interest.values(), []))} target, "
          f"{len(accessory_abs)} accessory)")

    print(f"Using dataset {args.data_file}")
    print(f"Using Jaccard file {args.jaccard_file}")
    print(f"Mode: {args.mode}")
    print(f"Bias config name: {args.bias_config}")
    print(f"Do patch task column: {args.patch_task_column}")
    print(f"Include accessory bnAbs: {args.include_accessory}")
    print(f"Only use epitope features: {args.only_epitopes}")
    print(f"Zero-shot (leave-one-bnAb-out): {args.zero_shot}")
    print(f"Use glyco info: {args.use_glyco}")
    print(f"Random State: {args.RS}")
    print(f"External fold file: {args.fold_file}")

    if args.mode != "ST":
        assert args.bias_config is not None
    
    if args.mode == "ST":
        assert args.patch_task_column == False
        assert args.bias_config is None
        # In ST each bnAb is its own task with nothing else in its training set,
        # so a leave-one-out run would have nothing left to fit on.
        assert args.zero_shot == False, "--zero-shot requires --mode MT-all or MT-class"

    if args.zero_shot:
        assert args.bias_config == "N", "--zero-shot is only supported with --bias-config N (no bias)"

    print("")


    #--------------------#
    # load external data #
    #--------------------#

    data = pd.read_parquet(args.data_file)[["antibody", "virus_id", "aligned_sequence", "phenotype"] + [f"fold_{i}" for i in range(1, 6)]]

    # optionally replace the fold columns with an external fold definition.
    # Default (args.fold_file is None) keeps the folds that come with the data
    # file, i.e. the standard LBUM folds.
    if args.fold_file is not None:
        data = apply_external_folds(
            data,
            args.fold_file,
            target_abs=sum(grouped_bnAbs_of_interest.values(), []),
        )
        print("  NOTE: --jaccard_file must have been recomputed on THESE folds,")
        print("        otherwise the attention bias leaks test information.")
        print("")

    with open(args.jaccard_file, "rb") as f:
        Jaccard_dicts = pickle.load(f)

    #----------------#
    # configurations #
    #----------------#

    RANDOM_STATE = args.RS

    if not args.use_glyco:
        data["aligned_sequence"] = data["aligned_sequence"].str.replace("O", "N")

    # optionally apply task column patch
    if args.patch_task_column:
        patch_TabPFN_task_column(repeat_task_features=True)

    if args.include_accessory == "None":
        include_accessory = [] #for get_fold
        # choose relevant bnAbs for attention
        # attention biases themselves will be instantiated within the folds, see below
        grouped_attn_relevant_bnAbs = grouped_bnAbs_of_interest
    else:
        include_accessory = accessory_abs #for get_fold
        # we just fully ignore any accessory antibodies not listed in accessory_abs
        grouped_attn_relevant_bnAbs = {
            key: list(set(grouped_bnAbs_of_interest.get(key, [])) | set(grouped_accessory_abs.get(key, [])))
            for key in grouped_bnAbs_of_interest.keys() | grouped_accessory_abs.keys()
        }


    #----------------------#
    # main loop over folds #
    #----------------------#

    all_scores = []
    for fold in range(1,6):
        print(f"Getting scores for fold {fold}")


        data_train, data_test = get_fold(data, fold, include_accessory=include_accessory, RANDOM_STATE=RANDOM_STATE)

        # Attention biases are computed directly from the data
        # ie we get a set of 5 different attention biases computed on the respective folds
        # train data. To prevent data leakage, we need to select the corresponding bias here.
        if args.bias_config is not None:
            attn_bias = TabPFNv25AttnBias(
                Jaccard_dicts[fold],
                grouped_relevant_bnAbs=grouped_attn_relevant_bnAbs,
                config=BIAS_CONFIGS[args.bias_config],
            )

        # run fold
        if args.mode == "MT-all":
            all_scores += mt_all(fold, data_train, data_test, attn_bias, args, epitope_positions=set.union(*epitope_positions.values()) if args.only_epitopes else None)
        elif args.mode == "MT-class":
            all_scores += mt_class(fold, data_train, data_test, attn_bias, args, epitope_positions=epitope_positions if args.only_epitopes else {})
        elif args.mode == "ST":
            all_scores += st(fold, data_train, data_test, args, epitope_positions=epitope_positions if args.only_epitopes else {})

        if args.bias_config is not None:
            del attn_bias
        if DEVICE=="cuda":
            torch.cuda.empty_cache()
    
    #--------#
    # output #
    #--------#

    # all_scores is list of pd.DataFrames with columns [['antibody', 'virus_id', 'probs_fold_{i}', 'phenotype']]
    # we merge these
    result = reduce(
        lambda left, right: pd.merge(left, right, on=['antibody', 'virus_id', 'phenotype'], how='outer'), 
        all_scores
    )
    # and clean the layout
    result = result[['antibody', 'virus_id'] + [f'probs_fold_{i}' for i in range(1, 6)] + ['phenotype']]


    # a run with external folds must not overwrite a standard-split result
    fold_tag = ""
    if args.fold_file is not None:
        fold_tag = f"-{args.fold_tag or Path(args.fold_file).stem}"

    os.makedirs("./results", exist_ok=True)
    result.to_csv(
        f"./results/{args.mode}"
            f"-{args.bias_config}"
            f"{fold_tag}"
            f"{'-patch_task_column' if args.patch_task_column else ''}"
            f"{f'-include_{args.include_accessory}_accessory' if args.include_accessory != 'None' else ''}"
            f"{f'-only_epitopes' if args.only_epitopes else ''}"
            f"{f'-use_glyco' if args.use_glyco else ''}"
            f"{f'-zero_shot' if args.zero_shot else ''}"
            f"{f'-RS{args.RS}' if args.RS != 42 else ''}"
            f".csv",
        index=False
    )
    
    print("")
    print("-------------------------------------------------------")
    print("")

