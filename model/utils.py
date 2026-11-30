import torch
import torch.nn as nn
import tabpfn
from patches import patch_v25_attention_bias, patch_v25_performance, patch_v25_save_embeddings_after_block, patch_v25_save_scores_in_block
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
import gc
from pathlib import Path

TABPFN_v25_PATH = Path("~/.cache/tabpfn/tabpfn-v2.5-classifier-v2.5_default.ckpt").expanduser()

####################
# general utilites #
####################

def parse_str_to_bool(s):
    if s in ["True", "true", "1"]:
        return True
    elif s in ["False", "false", "0"]:
        return False
    raise Exception(f"Invalid boolean value: {s}")

def bool_or_float(value):
    # Handle boolean cases
    if value.lower() in ["true", "t", "yes", "y"]:
        return True
    if value.lower() in ["false", "f", "no", "n"]:
        return False
    # Handle float cases
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid value: '{value}'. Expected True, False, or a float."
        )

def parse_bool_or_float_to_float(bof, b_true, b_false):
    if isinstance(bof, bool):
        if bof:
            return b_true
        else:
            return b_false
    elif isinstance(bof, float):
        return bof
    else:
        raise Exception("Expected float or bool as input.")

def merge_dict_with_template(template, mine):
    # Start with a shallow copy of the sample data
    output = template.copy()
    
    for key, value in mine.items():
        # If the key exists in both, and both are dictionaries, merge them recursively
        if key in output and isinstance(output[key], dict) and isinstance(value, dict):
            output[key] = merge_dict_with_template(output[key], value)
        else:
            # Otherwise, mine wins and overwrites or adds the value
            output[key] = value
            
    return output


##################
# get_classifier #
##################
# very reduced version of get_classifier
# we only offer TabPFN v2.5 with additional
# possibility to save recorded activations

def get_classifier(
    *, 
    device,
    RANDOM_STATE=42,
    record_activations=None,
    n_estimators=4,
    **kwargs
):
    # load standard v2.5 model with n ensemble members
    checkpoint = torch.load(TABPFN_v25_PATH)
    
    config, _ = tabpfn.architectures.tabpfn_v2_5.parse_config(checkpoint["config"])
    model = tabpfn.architectures.tabpfn_v2_5.get_architecture(config, cache_trainset_representation=False)
    inference_config = tabpfn.model_loading._get_inference_config_from_checkpoint(checkpoint, nn.CrossEntropyLoss(reduction="none"))
    model.load_state_dict(checkpoint["state_dict"])


    #----------------------------------------#
    # patch attention bias into architecture #
    #----------------------------------------#
    
    patch_v25_attention_bias(model)
    patch_v25_performance(model)
    if record_activations is not None:
        if "attention_scores" in record_activations:
            patch_v25_save_scores_in_block(model)
        if "embeddings" in record_activations:
            patch_v25_save_embeddings_after_block(model)


    #--------------------#
    # wrap in classifier #
    #--------------------#

    model.to(device)

    clf = tabpfn.TabPFNClassifier(
        n_estimators = n_estimators,
        random_state = RANDOM_STATE,
        model_path = [tabpfn.base.ClassifierModelSpecs(model, config, inference_config)],
        device = device,
        ignore_pretraining_limits = True,
        auto_scale_n_estimators = False,
        **kwargs
    )

    return clf


####################
# HXB2 translation #
####################

# from CATNAP:
ALIGNED_HXB2 = 'MRVKE----KY-QHLWRWG----WRWGTM---LLGMLM--ICSATE-----KL----WVTVYYGVPVWKEAT--TTLFCASDAKAYDTEVHNVWATHACVPTDPNPQEVVL---VNVTEN-FNMWKNDMVEQMHEDIISLWDQSLKPCVKLTPLCVSLKCTDLKNDTNTNS-------------------------SSGRMIMEKGEIKNCSFNIS-TSI-RGK-VQKEYAFFYKLDIIPIDN-----------------------------------DTTSYKLTSCNTSVITQACPKVSFEPIPIHYCAPAGFAIL---KC-N-NKTF-N-GTGPCTNVSTVQCTHGIRPVVSTQLLLNGS--LAE-EEVVIRSVNFT--DNAKTIIVQLNTS---VEINCTRPNNN-TRKRIRIQR-GPGR--AFVTIGKI---GN---MRQAHCNISRAKWNN-TLKQIASKLRE--QFG--------NNKT------IIF----KQS--SGGDPEIVTHSFNCGGE--------FFY-CNSTQLFNSTWFNSTWS------------TEGSNNTEGSDTIT--LPCRIKQIINM---------WQKVGKAMYAP-PI-SG-QIRCSSNITGLLLTRDGG------------------NSNNESEIFRPGGGDMR-DNWRSELYKYKVVKIEPLGVAPTKAKRRVVQ-------REKRAV-G--IG-ALFLGFLGAAGSTMGAASMTLTVQARQLLSGIVQQQNNLLRAIEAQQHLLQLTVWGIKQLQARILAVERYLKDQQLLGIWGCSGKLICTTAVPWNASWS---------NK---SLEQIW--NHTTWMEWDREINNYTSLIHSLIEESQNQQEKNEQELLELDKWASLWNWFNITNWLWYIKLFIMIVGGLVGLRIVFAVLSIVNRVRQGYSPLSFQTHLPT--PRG-PDRPEGIEEEGGERDRDRSIRLVNGSLALIWDDLRSLCL-FSYHRLRDLLLIVTRIVELLGR-------RGW-----------EALKYWWNLLQYWSQELKNSAVSLLNATAIAVA---EGTDRV-IEVVQ----------------------GACRAIRHIPRRIRQGLERILL---------*'

position_translator = {}
# HXB2-relative position encodings are 1-based
# which is why position_translator[0] should not
# be populated
lastpos = 0
for i, pos in enumerate(ALIGNED_HXB2):
    if pos == "-":
        position_translator[lastpos].append(i)
    else:
        lastpos += 1
        position_translator[lastpos] = [i]
del lastpos

####################
# feature encoding #
####################

def feature_encode(
    dfs,
    epitope_positions=None, 
    drop_features_constant_in=[0],
    include_antibody=True,
):
    """
    This function expects
    - dfs to be a list of pd.DataFrame s with at least the column [['aligned_sequence']] and optionally the column [['antibody']] if include_antibody is True (see below)
    - epitope_positions: a list of HXB2-relative epitope positions. If provided, will only encode features for positions corresponding
        to these.
    - drop_features_constant_in: A list of indices corresponding to DataFrame s provided in dfs.
        Any features which are constant in these DataFrames will be removed globally.
    - include_antibody: A boolean indicating whether the antibody should be included as the first column

    It will return
    - A list of pd.DataFrame s without the column 'aligned_sequence' but with the feature encoding columns added to the end of the DataFrame s.
    - A list of the names of the added columns. 
      Names for AA positions will have the format "p:[position in original aligned sequence]"
      All categorical features will end with '*'
    """
    keys = [f"df_{i}" for i in range(len(dfs))]
    data = pd.concat(dfs, keys=keys)
    
    valid_positions = list(range(len(data.iloc[0]["aligned_sequence"])))
    if epitope_positions is not None:
        assert len(valid_positions) == len(ALIGNED_HXB2)
        valid_positions = sorted(list(set(sum([position_translator[p] for p in epitope_positions], []))))
        data["aligned_sequence"] = data["aligned_sequence"].map(
            lambda x: "".join([x[i] for i in valid_positions])
        )
    len_aligned_sequence = len(valid_positions)

    assert (data["aligned_sequence"].map(len) == len_aligned_sequence).all()

    #----------#
    # encoding #
    #----------#
    # for this reduced version of the code, we just use a passthrough encoding

    feature_column_names = [f"p:{p}_*" for p in valid_positions]
    new_cols = pd.DataFrame(
        data["aligned_sequence"].apply(list).tolist(),
        columns=feature_column_names,
        index=data.index
    )
    # join it back
    data = pd.concat([data.drop("aligned_sequence", axis=1), new_cols], axis=1)


    #---------------------#
    # additional features #
    #---------------------#

    if include_antibody:
        data["antibody_enc*"] = data["antibody"]
        feature_column_names = ["antibody_enc*"] + feature_column_names


    # drop constant features
    if len(drop_features_constant_in) > 0:
        is_constant_per_df = data.loc[[f"df_{i}" for i in drop_features_constant_in]].groupby(level=0).nunique() == 1
        constant_columns = set(data.columns[is_constant_per_df.any()])
        to_drop = [x for x in feature_column_names if x in constant_columns]
        feature_column_names = [x for x in feature_column_names if x not in constant_columns]
        data = data.drop(to_drop, axis=1)
    
    return [data.loc[k] for k in keys], feature_column_names


############
# get fold #
############

def get_fold(
    data, 
    fold, 
    *, 
    include_accessory,
    RANDOM_STATE
):
    """
    Expected input:
    - data: pandas.DataFrame with columns [['antibody', 'phenotype', f'fold_{fold}']]
        values in f'fold_{fold}' should either be 'train', 'test' or Nan
    - fold: name of the fold to identify the fold column (see above)
    - include_accessory: list of accessory antibody names which should be included in train data

    Returns:
    - data_train, data_test: two pandas.Dataframes which are mutually exclusive subsets of
        the original input data DataFrame, representing train and test data selected according to
        the information in the fold column and optionally stratified.
    """

    data_train = data.loc[data[f"fold_{fold}"] == "train"] #note: this excludes the accessory bnAbs, they have Nans for the fold columns!
    data_test = data.loc[data[f"fold_{fold}"] == "test"]
    if len(include_accessory) > 0:
        data_train = pd.concat([data_train, data.loc[data[f"antibody"].isin(include_accessory)]])

    # Just to make sure, since TabPFN sometimes adds SVD features
    # and item-wise self-attention is only theoretically permutation equivariant
    np.random.seed(RANDOM_STATE)
    data_train = data_train.sample(frac=1, replace=False)
    data_test = data_test.sample(frac=1, replace=False)

    #print(f"created fold data with data_train.shape={data_train.shape}; data_test.shape={data_test.shape}")
    
    return data_train, data_test


#############################################
# get AUC scores give data_train, data_test #
#############################################

def get_predictions(
    data_train, 
    data_test,
    *,
    feature_columns,
    attn_bias,
    device="cuda",
    RANDOM_STATE=42,
    record_activations=None,
    n_estimators=4,
):
    """
    This function expects:
    - data_train to be a pandas DataFrame which contains at least the columns 'antibody', 'phenotype' and some feature columns
        antibody and feature columns are expected to be numeric
    - data_test to be a pandas DataFrame with at least the columns 'antibody', 'phenotype', 'virus_id' and some features columns
        antibody and feature columns are expected to be numeric
    - feature_columns to be a pd.Index detailing the feature columns of data_train and data_test
    - attn_bias to be a pre-configured AttnBias object.
    - record_activations to be either None, or a list containing "embeddings", "attention_scores" or both
    - n_estimators to be an integer specifying the number of estimators for the classifier

    The function will prepare the dataframe for TabPFN, get the according classifier and perform prediction using the specified attention bias.
    It will then return the results as a pd.DataFrame with the columns 'antibody', 'virus_id', 'probs', 'phenotype'
    where probs indicates the predicted probability of phenotype == 1.

    NOTE:   This is designed such that it is run inside a fold-loop.
            Strictly speaking, this is inefficient, since we thus run the preparation
            below in each fold separately, but since it is tightly coupled with the
            logic of choosing columns etc., we believe this is fine and much clearer than
            handling DFs with variable number of columns to begin with.
    """
    data_test = data_test.copy()
    scores = {}
    
    #--------------#
    # prepare data #
    #--------------#

    X_train = data_train[feature_columns].to_numpy()
    X_test = data_test[feature_columns].to_numpy()
    y_train = data_train["phenotype"]
    #y_test = data_test["phenotype"]

    if record_activations is not None:
        output_dir = Path("./embeddings")
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%H%M%S")
        file_path = output_dir / f"ab_virus_order_{timestamp}.npy"
        np.save(file_path, pd.concat([data_train, data_test])[['antibody', 'virus_id']].to_numpy()) 

    #----------------------------------------#
    # fit and calculate test loss as ROC AUC #
    #----------------------------------------#

    print(f"getting predictions with X_train: {X_train.shape} ; X_test: {X_test.shape} for Random State {RANDOM_STATE}")

    clf = get_classifier(
        device=device,
        RANDOM_STATE=RANDOM_STATE,
        categorical_features_indices=[i for i in feature_columns if i.endswith("*")],
        record_activations=record_activations,
        n_estimators=n_estimators,
    )
    
    # Instead of the new get_info/set_info
    # interface, we use the old way where
    # the AttnBias sets the info directly
    # on the classifier ("pacemaker style")
    if attn_bias is not None:
        attn_bias.set_info(clf, antibodies_train=data_train["antibody"], antibodies_test=data_test["antibody"])

    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]

    # cleanup
    # IMPORTANT to add gc.collect and torch.cuda.synchronize, else sometimes
    # the attention bias Tensors do not get cleared from cache
    del clf
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    
    # return predictions
    data_test["probs"] = probs
    return data_test[["antibody", "virus_id", "probs", "phenotype"]]
