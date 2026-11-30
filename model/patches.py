import torch, tabpfn
import math
import torch.nn as nn
import types
from datetime import datetime
from pathlib import Path
import numpy as np

from functools import partial




#####################
# Task column patch #
#####################


from tabpfn.preprocessing.datamodel import FeatureModality, FeatureSchema
from tabpfn.preprocessing.pipeline_interface import PreprocessingPipelineResult, PreprocessingPipeline

def patch_TabPFN_task_column(task_inds = [0], repeat_task_features=False, features_per_group=3):
    class TaskPreprocessingPipeline(PreprocessingPipeline):
        task_inds_ = task_inds
        repeat_task_features_ = repeat_task_features
        features_per_group_ = features_per_group

        def __init__(self, *args, **kwargs):
            self.preprocessing_pipeline = PreprocessingPipeline(*args, **kwargs)
        
        def __getattr__(self, name):
            return getattr(self.preprocessing_pipeline, name)

        def __len__(self):
            return len(self.preprocessing_pipeline)
        
        def fit_transform(self, X, feature_schema):
            #print("running patch in fit_transform")
            self.initial_feature_schema_ = feature_schema
            
            mask = np.ones(X.shape[1], dtype=bool); 
            mask[self.task_inds_] = False
            X_task, X_ = X[:, self.task_inds_], X[:, mask]
            
            feature_schema_task = feature_schema.slice_for_indices(self.task_inds_)
            feature_schema_ = feature_schema.remove_columns(self.task_inds_)
            
            ppResult = self.preprocessing_pipeline.fit_transform(X_, feature_schema_)
            
            if X_task.ndim == 1:
                X_task = X_task[:, np.newaxis]

            if self.repeat_task_features_:
                X_task = np.repeat(X_task, self.features_per_group_, axis=-1)
                
            #print(X_task.shape, ppResult.X.shape)
            X = np.concatenate((X_task, ppResult.X), axis=-1)
            fs = ppResult.feature_schema
            if self.repeat_task_features_:
                self.final_feature_schema_ = FeatureSchema(features=[f for f in feature_schema_task.features for _ in range(self.features_per_group_)] + fs.features)
            else:
                self.final_feature_schema_ = FeatureSchema(features=feature_schema_task.features + fs.features)


            return PreprocessingPipelineResult(X=X, feature_schema = self.final_feature_schema_)
            
        def transform(self, X):
            mask = np.ones(X.shape[1], dtype=bool); 
            mask[self.task_inds_] = False
            X_task, X_ = X[:, self.task_inds_], X[:, mask]

            ppResult = self.preprocessing_pipeline.transform(X_)

            if X_task.ndim == 1:
                X_task = X_task[:, np.newaxis]

            if self.repeat_task_features_:
                X_task = np.repeat(X_task, self.features_per_group_, axis=-1)

            X = np.concatenate((X_task, ppResult.X), axis=-1)
            
            return PreprocessingPipelineResult(X=X, feature_schema = self.final_feature_schema_)

    # Above is a wrapper for the PreprocessingPipeline class
    # Since this seems to be frequently changing and is wildly complex
    # we choose to simply let it do its thing and just take the output
    # and append class task columns to the very beginning.
    # We also support repeating these task columns, so that in the transformer
    # (which groups neighbouring features into a single embedding)
    # there will be a single, dedicated embedding for the task

    # The PreprocessingPipeline class is only used in tabpfn.preprocessing.pipeline_factory
    # so we just choose to overwrite it there.
    tabpfn.preprocessing.pipeline_factory.PreprocessingPipeline = TaskPreprocessingPipeline



##############
# SDPA patch #
##############

from tabpfn.architectures.shared.attention_gqa_check import gqa_is_supported
from torch.nn.attention import sdpa_kernel, SDPBackend

def patched_batched_scaled_dot_product_attention(
    q_BSHD: torch.Tensor,
    k_BSJD: torch.Tensor,
    v_BSJD: torch.Tensor,
    softmax_scaling_layer = None,
    _backends_override = None,
    attn_bias: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Patch of _batched_scaled_dot_product_attention which does not
    use custom backends for torch.nn.functional.scaled_dot_product_attention
    but allows for setting a bias term.
    """
    #print(f"In patch with bias of shape {attn_bias.shape if attn_bias is not None else None}")

    # unedited
    if softmax_scaling_layer is not None:
        src_len = k_BSJD.shape[1]
        q_BSHD = softmax_scaling_layer(q_BSHD, src_len)

    # instead of calling into tabpfn.architectures.shared.scaled_dot_product_attention
    # we emulate its behavior here:

    # kept from original: check whether we whould use torch GQA or expand manually
    q_BHSD = q_BSHD.permute(0, 2, 1, 3)
    k_BJSD = k_BSJD.permute(0, 2, 1, 3)
    v_BJSD = v_BSJD.permute(0, 2, 1, 3)
    num_q_heads = q_BHSD.shape[-3]
    num_kv_heads = k_BJSD.shape[-3]


    # Regarding different available backends:
    # - FLASH_ATTENTION can not handle attn_mask
    # - EFFICIENT_ATTENTION can not handle GQA and has
    #   a bug in pytorch 2.11 which affects us.
    #   Still, it is the only one backend
    #   which supports propagating through the mask,
    #   so for attn_bias.requires_grad, we need to
    #   use it.
    # - CUDNN_ATTENTION can handle GQA and attn_mask,
    #   but it does not allow to propagate through
    #   the mask

    # There are 3 different scenarios here:
    # - In a standard setting, without attention bias, we want to use FLASH_ATTENTION
    # - If we have an attention bias during inference mode, ie. without requires grad,
    #   we want to use CUDNN
    # - Only when we require gradients with an attention bias do we want EFFICIENT_ATTENTION

    # we want to enable gqa only when it is supported and we do not require gradients
    # on the attention bias
    dtype_supports_gqa = q_BHSD.dtype in {torch.float16, torch.bfloat16}
    if num_q_heads == num_kv_heads:
        keys = k_BJSD
        values = v_BJSD
        enable_gqa = {}
    elif gqa_is_supported() and dtype_supports_gqa and not getattr(attn_bias, "requires_grad", False):
        keys = k_BJSD
        values = v_BJSD
        enable_gqa = {"enable_gqa": True}
    else:
        repeat = num_q_heads // num_kv_heads
        keys = k_BJSD.repeat_interleave(repeat, dim=-3)
        values = v_BJSD.repeat_interleave(repeat, dim=-3)
        enable_gqa = {}

    # CUDA has a problem with very large batch sizes, so we need to
    # shard the computation if we exceed it
    # unedited from original:
    num_parallel_calls = q_BHSD.shape[:2].numel()
    torch._check(num_parallel_calls >= 1)  # These checks help torch.compile.
    torch._check(q_BHSD.shape[0] >= 1)
    CUDA_MAX_GRID = 65536
    num_iterations = (num_parallel_calls + CUDA_MAX_GRID - 1) // CUDA_MAX_GRID
    sub_batch = (q_BHSD.shape[0] + num_iterations - 1) // num_iterations

    # For the standard path, we want to use FLASH_ATTENTION or CUDNN_ATTENTION, depending on whether we have an attn_mask
    outputs = []
    if not getattr(attn_bias, "requires_grad", False):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
            for i in range(num_iterations):
                outputs.append(
                    torch.nn.functional.scaled_dot_product_attention(
                        q_BHSD[i * sub_batch : (i + 1) * sub_batch].contiguous(),
                        keys[i * sub_batch : (i + 1) * sub_batch].contiguous(),
                        values[i * sub_batch : (i + 1) * sub_batch].contiguous(),
                        attn_mask=attn_bias,
                        **enable_gqa,
                    )
                )
    else: 
        # if we require grad on attn_bias, we have to use EFFICIENT_ATTENTION.
        # We cannot just use SDPBackend.EFFICIENT_ATTENTION since there is a bug
        # when only requiring grad for the mask, which was only fixed with
        # https://github.com/pytorch/pytorch/pull/191085
        # Even with the fix though, we would silently reallocate the whole
        # attention bias in each pass, creating massive overhead.
        # To deal with this behavior, we have to manually call
        # torch._scaled_dot_product_efficient_attention with
        # compute_log_sumexp = True, and the attn_bias needs to
        # have a certain stride layout.
        assert attn_bias.stride(0) % 8 == 0, "Attention bias strides in query dimension need to be multiples of 8 because a weird idiosyncrasie of EFFICIENT_ATTENTION backend."
        assert attn_bias.stride(1) == 1, "Attention bias needs to be contiguous in key dimension."
        for i in range(num_iterations):
            out, *_ = torch._scaled_dot_product_efficient_attention(
                q_BHSD[i * sub_batch : (i + 1) * sub_batch].contiguous(),
                keys[i * sub_batch : (i + 1) * sub_batch].contiguous(),
                values[i * sub_batch : (i + 1) * sub_batch].contiguous(),
                attn_bias=attn_bias.expand(sub_batch, num_q_heads, -1, -1),
                dropout_p=0.0,
                compute_log_sumexp=True,
                scale=None,
            )
            outputs.append(out)


    output_BHSD = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return output_BHSD.permute(0, 2, 1, 3)




################
# v2.5 patches #
################

def AlongColumnAttention_forward_patch(
    self, 
    x_BcRE,
    single_eval_pos
):
    # H: number of heads.
    # D: head dimension.
    # F: head_dimension * number of heads.
    # N: number of thinking and train rows = single_eval_pos
    # M: number of test rows
    Bc, R, _ = x_BcRE.shape
    # If no single_eval_pos was specified, then the whole input is training.
    N = R if single_eval_pos is None else single_eval_pos

    q_flat_BcSHF = self.q_projection(x_BcRE)
    k_flat_BcNHF = self.k_projection(x_BcRE[:, :N])
    v_flat_BcNHF = self.v_projection(x_BcRE[:, :N])
    q_BcRHD = q_flat_BcSHF.view(Bc, R, -1, self.head_dim)
    k_BcNHD = k_flat_BcNHF.view(Bc, N, -1, self.head_dim)
    v_BcNHD = v_flat_BcNHF.view(Bc, N, -1, self.head_dim)

    if single_eval_pos == R:
        output_BcSHD = patched_batched_scaled_dot_product_attention(
            q_BcRHD, k_BcNHD, v_BcNHD, attn_bias=getattr(self, "attn_bias_train", None)
        )
    else:
        out_train_BcNHD = patched_batched_scaled_dot_product_attention(
            q_BcRHD[:, :N], k_BcNHD, v_BcNHD, attn_bias=getattr(self, "attn_bias_train", None)
        )
        out_test_BcMHD = patched_batched_scaled_dot_product_attention(
            q_BcRHD[:, N:], k_BcNHD[:, :, :1], v_BcNHD[:, :, :1], attn_bias=getattr(self, "attn_bias_test", None)
        )
        output_BcSHD = torch.cat([out_train_BcNHD, out_test_BcMHD], dim=1)

    output_BcSF = output_BcSHD.reshape(Bc, R, self.head_dim * self.num_heads)
    return self.out_projection(output_BcSF)


def AlongRowAttention_forward_patch(
    self, 
    x_BrSE
):
    # H: number of heads.
    # D: head dimension.
    # F: head_dimension * number of heads.
    Br, C, _ = x_BrSE.shape
    q_flat_BrCHF = self.q_projection(x_BrSE)
    k_flat_BrCHF = self.k_projection(x_BrSE)
    v_flat_BrCHF = self.v_projection(x_BrSE)
    q_BrCHD = q_flat_BrCHF.view(Br, C, -1, self.head_dim)
    k_BrCHD = k_flat_BrCHF.view(Br, C, -1, self.head_dim)
    v_BrCHD = v_flat_BrCHF.view(Br, C, -1, self.head_dim)

    output_BrHCD = patched_batched_scaled_dot_product_attention(q_BrCHD, k_BrCHD, v_BrCHD, attn_bias=getattr(self, "attn_bias_row", None))
    output_BrCF = output_BrHCD.reshape(Br, C, self.head_dim * self.num_heads)
    return self.out_projection(output_BrCF)


def v25_forward_performance_patch(
    self,
    x: torch.Tensor | dict[str, torch.Tensor],
    y: torch.Tensor | dict[str, torch.Tensor] | None,
    *,
    only_return_standard_out: bool = True,
    categorical_inds: list[list[int]] | None = None,
    performance_options = None,
    task_type: str | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Perform a forward pass.

    See ModelInterface.forward() for the full docstring.
    """
    if performance_options is None:
        performance_options = self.get_default_performance_options()
    force_recompute_layer = performance_options.force_recompute_layer
    save_peak_memory_factor = performance_options.save_peak_memory_factor
    del categorical_inds
    if isinstance(x, dict):
        x = x["main"]
    if isinstance(y, dict):
        y = y["main"]
    if y is None:
        y = torch.zeros(0, device=x.device, dtype=x.dtype)

    if (
        not self.training
        and self.task_type == "multiclass"
        and (y > self.n_out - 1).any()
    ):
        raise ValueError(
            "Target is out of range. Make sure to use an ordinal encoded target. "
            f"Expected target values between 0 and {self.n_out - 1}, but got values"
            f" greater than {self.n_out - 1}."
        )

    # Ri = number of input rows (train + test, before adding thinking rows)
    # B = batch size
    # C = number of columns before grouping
    x_RiBC = x
    num_train_rows, batch_size, *_ = x_RiBC.shape
    num_train_labels = y.shape[0]

    embedded_x_BRiGX = self._preprocess_and_embed_features(
        x_RiBC=x_RiBC,
        num_train_labels=num_train_labels,
        batch_size=batch_size,
    )

    embedded_y_BRiX = self._preprocess_and_embed_targets(
        y=y,
        num_train_rows=num_train_rows,
        num_train_labels=num_train_labels,
        batch_size=batch_size,
    )

    # Add the targets as an additional column.
    x_BRiCD = torch.cat((embedded_x_BRiGX, embedded_y_BRiX[:, :, None]), dim=2)
    # Drop refs so the (full-size) embedded feature/target tensors are freed
    # before the transformer blocks run.
    del embedded_x_BRiGX, embedded_y_BRiX
    # This check results in a graph break with torch compile, so we only run it once
    # in the beginning and then disable it.
    if self._do_encoder_nan_check:
        if torch.isnan(x_BRiCD).any():
            raise ValueError(
                "Found NaNs in the encoded x and y. Make sure to use "
                "a NaN-handling encoder."
            )
        self._do_encoder_nan_check = False

    # R = num rows + num thinking rows
    x_BRCD, num_train_and_thinking_rows = self.add_thinking_rows(
        x_BRiCD, single_eval_pos=num_train_labels
    )

    #########
    # PATCH #
    #########
    del x_BRiCD

    for block in self.blocks:
        if force_recompute_layer:
            x_BRCD = torch.utils.checkpoint.checkpoint(
                block,
                x_BRCD,
                num_train_and_thinking_rows,
                save_peak_memory_factor,
                use_reentrant=False,
            )
        else:
            x_BRCD_container = [x_BRCD]
            del x_BRCD
            x_BRCD = block(
                x_BRCD_container, num_train_and_thinking_rows, save_peak_memory_factor
            )

    # M: number of test samples
    # B: batch size
    test_embeddings_BMD = x_BRCD[:, num_train_and_thinking_rows:, -1]
    test_embeddings_MBD = test_embeddings_BMD.transpose(0, 1)
    test_output_MB1 = self.output_projection(test_embeddings_MBD)

    if only_return_standard_out:
        return test_output_MB1

    # N: number of training rows
    train_rows_start = self.add_thinking_rows.num_thinking_rows
    train_rows_end = num_train_and_thinking_rows
    train_embeddings_BND = x_BRCD[:, train_rows_start:train_rows_end, -1]
    train_embeddings_NBD = train_embeddings_BND.transpose(0, 1)

    output = {"standard": test_output_MB1}
    output["train_embeddings"] = train_embeddings_NBD
    output["test_embeddings"] = test_embeddings_MBD

    return output



from tabpfn.architectures.shared.chunked_evaluate import chunked_evaluate_maybe_inplace

def v25_block_forward_performance_patch(
    self,
    x_BRCE_container: list[torch.Tensor] | torch.Tensor,
    single_eval_pos: int,
    save_peak_memory_factor: int | None,
) -> torch.Tensor:
    """Compute one column-wise, one row-wise attention, and an MLP layer.

    Uses post-norm.

    B: Batch size
    R: Number of rows / items
    C: Number of columns / features
    E: The embedding size of each cell.

    Args:
        x_BRCE:
            The transformer state passed as input to the layer of shape
            (batch_size, num_items, num_feature_blocks, d_model).
        single_eval_pos:
            The position from which on everything is treated as test set.
        save_peak_memory_factor:
            If not None, switch to the inference-optimised forward pass which
            reduces memory by chunking the evaluation of each layer over the batch
            dimension.
            If None, use the standard forward pass compatible with gradient
            computation.

    Returns:
        The transformed state
    """

    if isinstance(x_BRCE_container, torch.Tensor):
        x_BRCE = x_BRCE_container
    else:
        x_BRCE = x_BRCE_container.pop(0)

    # -- First Block: Attention between features.
    x_BRCE = chunked_evaluate_maybe_inplace(
        self.per_sample_attention_between_features,
        x_BRCE,
        save_peak_memory_factor,
        residual=True,
        # The rows are folded into the batch, so computing attention over the column
        # here is per sample.
        batch_dims=2,
    )
    x_BRCE = chunked_evaluate_maybe_inplace(
        self.layernorm_mha1,
        x_BRCE,
        save_peak_memory_factor,
        residual=False,
        # The batch norm treats every token independently, so the batch includes
        # both the rows and the columns.
        batch_dims=3,
    )

    # -- Second Block: Attention between cells.
    # Call .contiguous() so that _chunk() can operate on x_BCRE in-place, when
    # memory saving is enabled.
    #########
    # PATCH #
    #########
    x_BCRE = x_BRCE.transpose(1, 2).contiguous()
    del x_BRCE

    # for layerwise bias, instantiate here
    bias_train_fun, bias_test_fun = None, None
    if callable(getattr(self.per_column_attention_between_cells, "attn_bias_train", None)):
        bias_train_fun = self.per_column_attention_between_cells.attn_bias_train
        self.per_column_attention_between_cells.attn_bias_train = self.per_column_attention_between_cells.attn_bias_train()
    if callable(getattr(self.per_column_attention_between_cells, "attn_bias_test", None)):
        bias_test_fun = self.per_column_attention_between_cells.attn_bias_test
        self.per_column_attention_between_cells.attn_bias_test = self.per_column_attention_between_cells.attn_bias_test()

    x_BCRE = chunked_evaluate_maybe_inplace(
        self.per_column_attention_between_cells,
        x_BCRE,
        save_peak_memory_factor,
        residual=True,
        # The columns are flattened into the batch, so we compute attention over the
        # cells of each column independently.
        batch_dims=2,
        single_eval_pos=single_eval_pos,
    )

    # del attention biases:
    if bias_train_fun is not None:
        del self.per_column_attention_between_cells.attn_bias_train
        self.per_column_attention_between_cells.attn_bias_train = bias_train_fun
        del bias_train_fun
    if bias_test_fun is not None:
        del self.per_column_attention_between_cells.attn_bias_test
        self.per_column_attention_between_cells.attn_bias_test = bias_test_fun
        del bias_test_fun

    x_BCRE = chunked_evaluate_maybe_inplace(
        self.layernorm_mha2,
        x_BCRE,
        save_peak_memory_factor,
        residual=False,
        batch_dims=3,
    )
    # Again, call .contiguous() so that _chunk() can operate on x_BRCE in-place.
    #########
    # PATCH #
    #########
    x_BRCE = x_BCRE.transpose(1, 2).contiguous()
    del x_BCRE

    # -- Third Block: MLP layer.
    x_BRCE = chunked_evaluate_maybe_inplace(
        self.mlp,
        x_BRCE,
        save_peak_memory_factor,
        residual=True,
        # The MLP also treats every token independently, so the batch includes both
        # the rows and the columns.
        batch_dims=3,
    )
    return chunked_evaluate_maybe_inplace(
        self.layernorm_mlp,
        x_BRCE,
        save_peak_memory_factor,
        residual=False,
        batch_dims=3,
    )



def manual_batched_scaled_dot_product_attention(q_BSHD, k_BSJD, v_BSJD, attn_bias=None, return_scores=False):        
    q_BHSD = q_BSHD.permute(0, 2, 1, 3)
    k_BJSD = k_BSJD.permute(0, 2, 1, 3)
    v_BJSD = v_BSJD.permute(0, 2, 1, 3)
    num_q_heads = q_BHSD.shape[-3]
    num_kv_heads = k_BJSD.shape[-3]

    if num_q_heads == num_kv_heads:
        keys = k_BJSD
        values = v_BJSD
    else:
        repeat = num_q_heads // num_kv_heads
        keys = k_BJSD.repeat_interleave(repeat, dim=-3)
        values = v_BJSD.repeat_interleave(repeat, dim=-3)

    sub_batch = 32
    total_batch = q_BHSD.shape[0]
    print(f"{q_BHSD.shape=}")
    num_iterations = (total_batch+sub_batch-1) // sub_batch
    print(f"{num_iterations=}")
    outputs = []
    if return_scores:
        scores_BHQK = torch.empty((*q_BHSD.shape[:3], keys.shape[2]), dtype=torch.float16, device="cpu")
    for i in range(num_iterations):
        q = q_BHSD[i * sub_batch : (i + 1) * sub_batch]
        k = keys[i * sub_batch : (i + 1) * sub_batch]
        v = values[i * sub_batch : (i + 1) * sub_batch]
        d_k = q.size(-1)

        # Compute raw attention scores: (Q @ K^T) / sqrt(d_k)
        # Shape: [batch, num_heads, seq_len_q, seq_len_k]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply attention bias if provided (e.g., masking or relative positional embeddings)
        if attn_bias is not None:
            scores = scores + attn_bias

        # Compute attention weights via softmax across key sequence length
        attn_weights = torch.softmax(scores, dim=-1) #B,H,Q,K
        del scores

        # Weighted sum over value vectors: Attention Weights @ V
        # Shape: [batch, num_heads, seq_len_q, dim]
        context = torch.matmul(attn_weights, v)

        outputs.append(context.contiguous())
        if return_scores:
            # have to move these on cpu so they don't occupy vram
            start_idx = i*sub_batch
            end_idx = min((i+1)*sub_batch, total_batch)
            scores_BHQK[start_idx:end_idx] = attn_weights.detach().cpu()
        del attn_weights
    
    if return_scores:
        output_BHSD = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return output_BHSD.permute(0, 2, 1, 3), scores_BHQK
    else:
        output_BHSD = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return output_BHSD.permute(0, 2, 1, 3)

def v25_manual_column_attention_patch(
    self, 
    x_BcRE,
    single_eval_pos,
    *,
    indx
):
    Bc, R, _ = x_BcRE.shape
    # We don't support cached path, since this is just
    # for getting a plot
    assert single_eval_pos is not None
    N = single_eval_pos

    q_flat_BcSHF = self.q_projection(x_BcRE)
    k_flat_BcNHF = self.k_projection(x_BcRE[:, :N])
    v_flat_BcNHF = self.v_projection(x_BcRE[:, :N])
    q_BcRHD = q_flat_BcSHF.view(Bc, R, -1, self.head_dim)
    k_BcNHD = k_flat_BcNHF.view(Bc, N, -1, self.head_dim)
    v_BcNHD = v_flat_BcNHF.view(Bc, N, -1, self.head_dim)


    out_train_BcNHD = patched_batched_scaled_dot_product_attention(
        q_BcRHD[:, :N], k_BcNHD, v_BcNHD, attn_bias=getattr(self, "attn_bias_train", None)
    )
    out_test_BcMHD, ps = manual_batched_scaled_dot_product_attention(
        q_BcRHD[:, N:], k_BcNHD[:, :, :1], v_BcNHD[:, :, :1], attn_bias=getattr(self, "attn_bias_test", None), return_scores=True
    )
    output_BcSHD = torch.cat([out_train_BcNHD, out_test_BcMHD], dim=1)



    # attn mass analysis like in the research project:
    ps_sum = ps[:, :, :, 64:].sum(dim=(0,1)) # B, H, Q, K, drop thinking tokens -> Q = N_test, K = N_train
    output_dir = Path("embeddings")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")
    file_path = output_dir / f"attn_scores_{indx}_{timestamp}.pt"
    torch.save(ps_sum, file_path)

    del ps_sum, ps, out_train_BcNHD, out_test_BcMHD



    output_BcSF = output_BcSHD.reshape(Bc, R, self.head_dim * self.num_heads)
    return self.out_projection(output_BcSF)







###########
# exports #
###########

def patch_v25_attention_bias(model):
    for block in model.blocks:
        block.per_column_attention_between_cells.forward = types.MethodType(AlongColumnAttention_forward_patch, block.per_column_attention_between_cells)
        block.per_sample_attention_between_features.forward = types.MethodType(AlongRowAttention_forward_patch, block.per_sample_attention_between_features)
    
    #print("Successfully patched v2.5 architecture to handle attention biases.")

def patch_v25_performance(model):
    model.forward = types.MethodType(v25_forward_performance_patch, model)
    for block in model.blocks:
        block.forward = types.MethodType(v25_block_forward_performance_patch, block)

def patch_v25_save_embeddings_after_block(model):
    for i, block in enumerate(model.blocks):  
        # disable chunking
        orig_fun = block.forward
        def v25_block_forward_no_save_peak_mem(self, x_BRCE, single_eval_pos, save_peak_memory_factor, _orig=orig_fun):
            x_BRCE = _orig(x_BRCE, single_eval_pos, None)
            return x_BRCE
        block.forward = types.MethodType(v25_block_forward_no_save_peak_mem, block)

        # make AlongColumnAttention save its result
        orig_fun = block.per_column_attention_between_cells.forward
        def column_attention_forward_save_embs(self, x_BcRE, single_eval_pos, _orig=orig_fun, indx=i):
            x_BcRE = _orig(x_BcRE, single_eval_pos)
            output_dir = Path("embeddings")
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%H%M%S")
            file_path = output_dir / f"block_{indx}_{timestamp}.pt"
            torch.save(x_BcRE, file_path)
            return x_BcRE
        block.per_column_attention_between_cells.forward = types.MethodType(column_attention_forward_save_embs, block.per_column_attention_between_cells)
    
def patch_v25_save_scores_in_block(model):
    for i, block in enumerate(model.blocks):
        # disable chunking
        orig_fun = block.forward
        def v25_block_forward_no_save_peak_mem(self, x_BRCE, single_eval_pos, save_peak_memory_factor, _orig=orig_fun):
            x_BRCE = _orig(x_BRCE, single_eval_pos, None)
            return x_BRCE
        block.forward = types.MethodType(v25_block_forward_no_save_peak_mem, block)


        block.per_column_attention_between_cells.forward = types.MethodType(partial(v25_manual_column_attention_patch, indx=i), block.per_column_attention_between_cells)