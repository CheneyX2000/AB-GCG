"""
Attention importance score computation for suffix positions.

Adapted from Mask-GCG (Mu et al., 2025): measures how much each suffix token
contributes to the model's generation of the target sequence, using attention
patterns from the last K layers.
"""

import torch
from torch import Tensor
from typing import Tuple


def compute_attention_importance_from_attentions(
    attentions: Tuple[Tensor, ...],
    suffix_slice_q: slice,
    suffix_slice_k: slice,
    target_slice_q: slice,
    device: torch.device,
    K: int = 4,
    alpha: float = 0.5,
) -> Tensor:
    """
    Compute per-position attention importance from pre-extracted attention tensors.

    This avoids a separate forward pass by reusing attentions already produced
    during gradient computation (with output_attentions=True).

    IMPORTANT: `attentions` should contain only the last K layers (already
    sliced by the caller), not all model layers. The function iterates over
    all provided layers and applies linearly increasing weights.

    When using prefix KV cache, the attention shape is:
        [1, n_heads, new_seq_len, prefix_len + new_seq_len]
    where query indices are relative to new tokens only, but key indices
    span all tokens (cached prefix + new). The caller must provide separate
    slices for query-side and key-side positions accordingly.

    Without prefix cache, query and key slices are identical (full sequence).

    Args:
        attentions: Tuple of [1, n_heads, n_queries, n_keys] — last K layers only.
        suffix_slice_q: slice for suffix positions along the QUERY axis.
        suffix_slice_k: slice for suffix positions along the KEY axis.
        target_slice_q: slice for target positions along the QUERY axis.
        device: Device for the output tensor.
        K: Number of last transformer layers expected (must match len(attentions)).
        alpha: Weight balancing target dependency vs global influence.

    Returns:
        importance: [L] tensor of normalized importance scores in [0, 1].
    """
    num_layers = len(attentions)
    assert num_layers == K, (
        f"Expected {K} attention layers (last K), but got {num_layers}. "
        f"Ensure the caller slices output.attentions[-K:] before passing."
    )

    suffix_q_positions = list(range(suffix_slice_q.start, suffix_slice_q.stop))
    suffix_k_positions = list(range(suffix_slice_k.start, suffix_slice_k.stop))
    target_q_positions = list(range(target_slice_q.start, target_slice_q.stop))
    L = len(suffix_q_positions)

    importance = torch.zeros(L, device=device, dtype=torch.float32)

    for l_idx in range(num_layers):
        # attn shape: [1, n_heads, n_queries, n_keys]
        attn = attentions[l_idx].squeeze(0).float()  # [n_heads, n_queries, n_keys]
        attn_avg = attn.mean(dim=0)  # [n_queries, n_keys]

        # Target dependency: how much target tokens (query) attend to suffix (key)
        R_i = attn_avg[target_q_positions][:, suffix_k_positions].mean(dim=0)  # [L]

        # Global influence: self-attention of each suffix position
        # suffix_q and suffix_k correspond to the same logical positions
        F_ii = attn_avg[suffix_q_positions, suffix_k_positions]  # [L]

        # Layer weight: deeper layers get higher weight (1/K, 2/K, ..., 1.0)
        beta_l = (l_idx + 1) / K

        importance += beta_l * (alpha * R_i + (1 - alpha) * F_ii)

    # Normalize to [0, 1]
    imp_min = importance.min()
    imp_max = importance.max()
    importance = (importance - imp_min) / (imp_max - imp_min + 1e-8)

    return importance
