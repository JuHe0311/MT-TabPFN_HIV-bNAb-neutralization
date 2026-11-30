import torch
import numpy as np
import pandas as pd
from utils import merge_dict_with_template

NUM_TABPFNv25_THINKING_TOKENS = 64

BIAS_CONFIGS = {

    ########
    # v2.5 #
    ########

    "j": {"attn_bias_type": "Jaccard", "alpha": 1, "beta": 1, "thinking_token_bias": 0},
    "u": {"attn_bias_type": "Uniform", "alpha": 1, "beta": 1, "thinking_token_bias": 0},
    "N": {"attn_bias_type": "NONE", "alpha": 1, "beta": 1, "thinking_token_bias": 0},
    "lu": {"attn_bias_type": "Uniform", "alpha": 1, "beta": 1, "gamma": 1, "thinking_token_bias": 0},
    "lj": {"attn_bias_type": "Jaccard", "alpha": 1, "beta": 1, "gamma": 1, "thinking_token_bias": 0},

}


class TabPFNv25AttnBias():

    default_config = {
        "attn_bias_type": "NONE", "alpha": 1, "beta": 1, "gamma": None, "mask_bias": 0, "thinking_token_bias": 0
    }

    def __init__(
        self,
        Jaccard_dict,
        *,
        grouped_relevant_bnAbs,
        config,
        NUM_MODEL_THINKING_TOKENS=64,
    ):
        """
        We expect a Jaccard_dict of the format 
        {
            "antibodyA": {"antibodyA": 1, "antibodyB": 0.3, ...},
            ...
        }

        grouped_relevant_bnAbs will be used to both subselect all relevant bnAbs from the Jaccard matrix
            NOTE:   we do this because it is easier to just housekeep one big Jaccard matrix for everything
                    and subselect during runtime.
        and to determine the weights of the uniform bias.

        It MUST contain all antibodies which will occur in the ensuing fit/predict passes, it CAN contain more though.
        """
        
        self.relevant_bnAbs = sum(grouped_relevant_bnAbs.values(), [])
        self.grouped_relevant_bnAbs = grouped_relevant_bnAbs

        # Convert Jaccard dict to a lookup table for faster performance
        self.bnAb_to_index_map = {b: i for i, b in enumerate(self.relevant_bnAbs)}
        self.Jaccard = torch.zeros((len(self.relevant_bnAbs), len(self.relevant_bnAbs)), dtype=torch.float16)
        for c1 in self.relevant_bnAbs:
            for c2 in self.relevant_bnAbs:
                self.Jaccard[self.bnAb_to_index_map[c1], self.bnAb_to_index_map[c2]] = Jaccard_dict[c1][c2]


        self.NUM_MODEL_THINKING_TOKENS = NUM_MODEL_THINKING_TOKENS
        self.config = merge_dict_with_template(self.default_config, config)

        if self.config["attn_bias_type"] == "NONE" and (self.config["mask_bias"] != 0 or self.config["thinking_token_bias"] != 0):
            print("WARNING: attn_bias_type NONE will discard any effects of mask_bias or thinking_token_bias!")

        print("Instantiated new v2.5 attention bias. Exemplary bias for q=[2F5, b12], k=[b12, 2F5, 4E10] with thinking_tokens_q=0, thinking_tokens_k=2 and alpha, beta, gamma according to config:")
        print(self.get_attn_bias(
            pd.Series(["2F5", "b12"]), 
            pd.Series(["b12", "2F5", "4E10"]), 
            device="cpu", 
            thinking_tokens_q=0, 
            thinking_tokens_k=2,
            **self.config
        ))
        

    def get_raw_attn_bias(self, q, k, *, 
        attn_bias_type, 
        device, 
        alpha=1, 
        beta=1,
        gamma=None,
        mask_bias=0,
    ):
        """
        Internal convenience method.

        This method simply constructs an attention bias for lists q, k of antibodies
        which will correspond to q, k of the eventual attention.
        device must be specified so that the bias is sent there.
        alpha and beta are parameters introduced by the research project. They indicate
        preprocessing of the Jaccard/ Uniform attention types.
        """
        assert isinstance(q, pd.Series) and isinstance(k, pd.Series)
        idx1 = q.map(self.bnAb_to_index_map).values.copy()
        idx2 = k.map(self.bnAb_to_index_map).values.copy()
        assert not (np.isnan(idx1).any() or np.isnan(idx2).any())

        # Note: for accessory = true, the instantiated
        # bias will have approx. 42.000^2 entries of float16
        # which are ~ 3.29 GiB
        if attn_bias_type == "Jaccard":
            scaled_Jaccard = (self.Jaccard*alpha).clone().fill_diagonal_(beta)

            if gamma is not None:
                scaled_Jaccard = gamma*torch.log(scaled_Jaccard)

            bias = scaled_Jaccard[idx1[:, None], idx2]


        elif attn_bias_type == "Uniform":
            Uniform = torch.full_like(self.Jaccard, 0, dtype=torch.float16)
            for cl in self.grouped_relevant_bnAbs.values():
                for bnAb in cl:
                    Uniform[self.bnAb_to_index_map[bnAb], [self.bnAb_to_index_map[c] for c in cl]] = 0.5
            Uniform.fill_diagonal_(beta)

            if gamma is not None:
                Uniform = gamma*torch.log(Uniform)

            bias = Uniform[idx1[:, None], idx2]


        elif attn_bias_type == "NONE":
            return None


        else:
            raise Exception("Unknown bias type.")


        return bias.to(device, dtype=torch.float16)

    def get_attn_bias(self, q, k, *, device, 
        thinking_tokens_q=None, 
        thinking_tokens_k=None,
        thinking_token_bias=0,
        **kwargs
    ):
        """
        TabPFN v2.5 includes thinking tokens during the ICL stage which we have to consider when creating the attention bias.
        We support setting the attention weight TO and FROM these thinking tokens by any other sample to self.thinking_token_bias.
        """
        if thinking_tokens_q is None:
            thinking_tokens_q = self.NUM_MODEL_THINKING_TOKENS
        if thinking_tokens_k is None:
            thinking_tokens_k = self.NUM_MODEL_THINKING_TOKENS

        bias = self.get_raw_attn_bias(q, k, device = "cpu", **kwargs)

        if bias is not None:
            bias = torch.hstack([torch.full((bias.shape[0], thinking_tokens_k), thinking_token_bias), bias])
            bias = torch.vstack([torch.full((thinking_tokens_q, bias.shape[1]), thinking_token_bias), bias])
            return bias.to(device, dtype=torch.float16).contiguous()
        else:
            return None

    def set_info(self, clf, *, antibodies_train, antibodies_test):
        """
        Set the attention biases at the corresponding points of the architecture of clf.
        For more info see tabPFN_patches.py
        """
        assert clf.device is not None and clf.device != "auto"

        attn_bias_train = self.get_attn_bias(
            antibodies_train, antibodies_train, 
            device=clf.device,
            **self.config
        )
        if antibodies_test is not None:
            attn_bias_test = self.get_attn_bias(
                antibodies_test, antibodies_train,  
                device=clf.device, 
                thinking_tokens_q=0, #test set has no thinking tokens
                **self.config
            )
        else:
            attn_bias_test = None

        for m in clf.model_path:
            for block in m.model.blocks:
                block.per_column_attention_between_cells.attn_bias_train = attn_bias_train
                block.per_column_attention_between_cells.attn_bias_test = attn_bias_test
        
        return True