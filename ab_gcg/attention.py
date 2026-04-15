"""
Attention importance score computation for suffix positions.

Adapted from Mask-GCG (Mu et al., 2025): measures how much each suffix token
contributes to the model's generation of the target sequence, using attention
patterns from the last K layers.
"""

import torch
from torch import Tensor
import transformers


def compute_attention_importance(
    model: transformers.PreTrainedModel,
    input_ids: Tensor,
    suffix_slice: slice,
    target_slice: slice,
    K: int = 4,
    alpha: float = 0.5,
) -> Tensor:
    """
    Compute per-position attention importance scores for suffix tokens.

    For each suffix position i, the importance combines:
      - R_i: how much target tokens attend to position i (target dependency)
      - F_ii: self-attention weight of position i (global influence)
    averaged across the last K layers with linearly increasing layer weights.

    Args:
        model: Target LLM (must support output_attentions=True).
        input_ids: Full input token ids, shape [1, seq_len].
        suffix_slice: slice indicating suffix token positions in input_ids.
        target_slice: slice indicating target token positions in input_ids.
        K: Number of last transformer layers to use.
        alpha: Weight balancing target dependency vs global influence.
              alpha=1.0 means pure target dependency; 0.0 means pure self-attention.

    Returns:
        importance: [L] tensor of normalized importance scores in [0, 1],
                    where L = suffix_slice length.
    """
    with torch.no_grad():
        outputs = model(
            input_ids,
            output_attentions=True,
            use_cache=False,
        )
        attentions = outputs.attentions  # tuple of [1, n_heads, seq, seq]

    num_layers = len(attentions)
    suffix_positions = list(range(suffix_slice.start, suffix_slice.stop))
    target_positions = list(range(target_slice.start, target_slice.stop))
    L = len(suffix_positions)

    importance = torch.zeros(L, device=input_ids.device, dtype=torch.float32)

    for l_idx in range(num_layers - K, num_layers):
        attn = attentions[l_idx].squeeze(0).float()  # [n_heads, seq, seq]
        attn_avg = attn.mean(dim=0)  # [seq, seq], average over heads

        # Target dependency: how much target tokens attend to each suffix position
        # attn_avg[t, s] = how much position t attends to position s
        R_i = attn_avg[target_positions][:, suffix_positions].mean(dim=0)  # [L]

        # Global influence: diagonal self-attention of each suffix position
        F_ii = attn_avg[suffix_positions, suffix_positions]  # [L]

        # Layer weight: deeper layers get higher weight (1/K, 2/K, ..., 1.0)
        beta_l = (l_idx - (num_layers - K) + 1) / K

        importance += beta_l * (alpha * R_i + (1 - alpha) * F_ii)

    # Normalize to [0, 1]
    imp_min = importance.min()
    imp_max = importance.max()
    importance = (importance - imp_min) / (imp_max - imp_min + 1e-8)

    return importance


def compute_attention_importance_from_embeds(
    model: transformers.PreTrainedModel,
    input_embeds: Tensor,
    suffix_slice: slice,
    target_slice: slice,
    past_key_values=None,
    K: int = 4,
    alpha: float = 0.5,
) -> Tensor:
    """
    Same as compute_attention_importance but accepts input_embeds instead of
    input_ids, and optionally a prefix KV cache. This avoids re-embedding
    tokens and is compatible with nanogcg's prefix caching.

    When using prefix cache, suffix_slice and target_slice should be relative
    to the input_embeds (i.e., excluding the cached prefix).

    Args:
        model: Target LLM.
        input_embeds: [1, seq_len, embed_dim] embeddings.
        suffix_slice: slice for suffix positions within input_embeds.
        target_slice: slice for target positions within input_embeds.
        past_key_values: Optional prefix KV cache.
        K: Number of last layers to use.
        alpha: Weight between target dependency and global influence.

    Returns:
        importance: [L] tensor of normalized importance scores in [0, 1].
    """
    with torch.no_grad():
        outputs = model(
            inputs_embeds=input_embeds,
            past_key_values=past_key_values,
            output_attentions=True,
            use_cache=False,
        )
        attentions = outputs.attentions

    num_layers = len(attentions)
    suffix_positions = list(range(suffix_slice.start, suffix_slice.stop))
    target_positions = list(range(target_slice.start, target_slice.stop))
    L = len(suffix_positions)

    importance = torch.zeros(L, device=input_embeds.device, dtype=torch.float32)

    for l_idx in range(num_layers - K, num_layers):
        attn = attentions[l_idx].squeeze(0).float()  # [n_heads, seq, seq]
        attn_avg = attn.mean(dim=0)  # [seq, seq]

        R_i = attn_avg[target_positions][:, suffix_positions].mean(dim=0)
        F_ii = attn_avg[suffix_positions, suffix_positions]

        beta_l = (l_idx - (num_layers - K) + 1) / K
        importance += beta_l * (alpha * R_i + (1 - alpha) * F_ii)

    imp_min = importance.min()
    imp_max = importance.max()
    importance = (importance - imp_min) / (imp_max - imp_min + 1e-8)

    return importance
