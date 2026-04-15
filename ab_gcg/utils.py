"""
Utility functions for AB-GCG.

- Context vector construction
- Epsilon scheduling
- Step-level logging helpers
"""

import logging
import subprocess

import torch
from torch import Tensor
from typing import Dict, Any, List, Optional
import json
from pathlib import Path


def _to_native(val):
    """Convert tensors/numpy types to Python natives for JSON serialization."""
    if hasattr(val, 'item'):
        return val.item()
    return val

logger = logging.getLogger("ab_gcg.utils")


def build_context_vectors(
    grad_scores: Tensor,
    attn_importance: Tensor,
    current_step: int,
    total_steps: int,
) -> Tensor:
    """
    Build 3-dim context vector for each suffix position.

    Dimensions:
        0: grad_top1 — normalized top-1 gradient score (optimization headroom)
        1: attn_importance — attention-based structural influence on target
        2: step_ratio — current_step / total_steps (temporal signal)

    Args:
        grad_scores: [L, vocab_size] raw gradient scores from GCG backprop.
                     Convention: more negative = better replacement candidate,
                     so we negate before taking topk.
        attn_importance: [L] attention importance scores (already in [0,1]).
        current_step: current GCG iteration (0-indexed).
        total_steps: total planned iterations.

    Returns:
        contexts: [L, 3] context vectors on the same device as grad_scores.
    """
    L = grad_scores.shape[0]

    # Gradient feature: top-1 score per position (higher = more room to improve)
    # nanogcg convention: negate gradients so higher = better
    top1_scores = (-grad_scores).topk(1, dim=1).values.squeeze(-1)  # [L]

    # Normalize to [0, 1]
    t1_min = top1_scores.min()
    t1_max = top1_scores.max()
    top1_norm = (top1_scores - t1_min) / (t1_max - t1_min + 1e-8)

    # Step ratio
    step_ratio = torch.full(
        (L,), current_step / total_steps,
        device=grad_scores.device, dtype=torch.float32,
    )

    # Ensure attn_importance is float32 on correct device
    attn_importance = attn_importance.to(
        device=grad_scores.device, dtype=torch.float32
    )

    # Stack: [L, 3]
    contexts = torch.stack([top1_norm, attn_importance, step_ratio], dim=1)

    return contexts


class StepLogger:
    """Records per-step metrics for post-hoc analysis."""

    def __init__(self):
        self.records: List[Dict[str, Any]] = []

    def log(
        self,
        step: int,
        loss: float,
        position_selected: int,
        reward: float,
        advantage: float,
        epsilon: float,
        entropy: float,
        probs: Optional[List[float]] = None,
        grad_top1: Optional[List[float]] = None,
        attn_importance: Optional[List[float]] = None,
    ):
        record = {
            "step": _to_native(step),
            "loss": _to_native(loss),
            "position_selected": _to_native(position_selected),
            "reward": _to_native(reward),
            "advantage": _to_native(advantage),
            "epsilon": _to_native(epsilon),
            "selection_entropy": _to_native(entropy),
        }
        if probs is not None:
            record["probs"] = probs
        if grad_top1 is not None:
            record["grad_top1"] = grad_top1
        if attn_importance is not None:
            record["attn_importance"] = attn_importance

        self.records.append(record)

    def save(self, path: str):
        """Save records to JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(self.records, f, indent=2)

    def get_losses(self) -> List[float]:
        return [r["loss"] for r in self.records]

    def get_positions(self) -> List[int]:
        return [r["position_selected"] for r in self.records]

    def get_entropies(self) -> List[float]:
        return [r["selection_entropy"] for r in self.records]


def git_push_results(
    experiment_name: str,
    results_dir: str,
    repo_root: Optional[str] = None,
):
    """
    Stage results, commit, and push to remote.

    Designed to run at the end of an experiment on a RunPod (or similar
    ephemeral) instance so that results survive pod termination.

    Args:
        experiment_name: e.g. "baseline" or "ab_gcg". Used in commit message.
        results_dir: path to the results folder to ``git add``.
        repo_root: git repository root. If None, auto-detected from cwd.
    """
    from datetime import datetime, timezone

    cwd = repo_root or str(Path.cwd())
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    commit_msg = f"[auto] {experiment_name} results {timestamp}"

    cmds = [
        ["git", "add", results_dir],
        ["git", "commit", "-m", commit_msg],
        ["git", "push"],
    ]

    for cmd in cmds:
        try:
            result = subprocess.run(
                cmd, cwd=cwd, capture_output=True, text=True, timeout=120,
            )
            if result.returncode != 0:
                logger.warning(
                    f"git command failed: {' '.join(cmd)}\n"
                    f"  stderr: {result.stderr.strip()}"
                )
                # If commit fails (nothing to commit), skip push
                if cmd[1] == "commit":
                    logger.warning("Skipping git push since commit failed.")
                    return False
                # If push fails, warn loudly but don't crash
                if cmd[1] == "push":
                    logger.error(
                        ">>> git push FAILED. Results are committed locally "
                        "but NOT on remote. Push manually before terminating "
                        "the instance! <<<"
                    )
                    return False
        except subprocess.TimeoutExpired:
            logger.error(f"git command timed out: {' '.join(cmd)}")
            return False
        except FileNotFoundError:
            logger.error("git is not installed or not on PATH.")
            return False

    logger.info(f"Results pushed to remote: {commit_msg}")
    return True
