"""
AB-GCG: Adaptive Bandit-guided position selection for GCG attacks.

Replaces GCG's random position selection with a contextual bandit that
uses gradient + attention signals to pick the most promising suffix position
at each optimization step.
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
