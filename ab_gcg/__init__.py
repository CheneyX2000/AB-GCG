"""
AB-GCG: Adaptive Bandit-guided position selection for GCG attacks.

Replaces GCG's all-coordinates competition (where candidates across all
positions compete via argmin) with position pre-commitment strategies
that select a single position before candidate evaluation.
"""

from .gcg import ABGCG, ABGCGConfig, ABGCGResult, run
from .bandit import PositionBandit
from .attention import compute_attention_importance_from_attentions
from .evaluate import (
    KeywordASRChecker,
    evaluate_suffix,
    evaluate_batch,
    generate_with_suffix,
    EvalResult,
)
