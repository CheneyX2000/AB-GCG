"""
Contextual Bandit for position selection in GCG optimization.

A lightweight MLP maps per-position context vectors to selection probabilities.
Trained online via REINFORCE with a moving-average baseline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple
import numpy as np


class PositionBandit(nn.Module):
    """
    Two-layer MLP that scores each suffix position based on a context vector.

    Context per position: [grad_top1, attn_importance, step_ratio]  (dim=3)
    Output: scalar score -> softmax across positions -> selection probability.

    Trained online with REINFORCE; no offline pre-training needed.
    """

    def __init__(
        self,
        context_dim: int = 3,
        hidden_dim: int = 32,
        lr: float = 1e-3,
        baseline_decay: float = 0.95,
        device: torch.device = None,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.device = device or torch.device("cpu")
        self.to(self.device)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.baseline = 0.0
        self.baseline_decay = baseline_decay

        # Tracking stats for analysis
        self._step_count = 0
        self._total_reward = 0.0

    def forward(self, contexts: Tensor) -> Tensor:
        """
        Args:
            contexts: [L, context_dim] context vectors for each position.

        Returns:
            probs: [L] selection probabilities (softmax over positions).
        """
        scores = self.net(contexts).squeeze(-1)  # [L]
        probs = F.softmax(scores, dim=0)
        return probs

    def select_position(
        self,
        contexts: Tensor,
        epsilon: float = 0.1,
    ) -> Tuple[int, Tensor, Tensor]:
        """
        Epsilon-greedy position selection.

        With probability epsilon: uniform random (exploration).
        Otherwise: sample from the learned policy (exploitation).

        Args:
            contexts: [L, context_dim] context vectors.
            epsilon: exploration probability.

        Returns:
            position: selected position index (int).
            log_prob: log probability of the selected position under the policy.
            probs: [L] full probability distribution (for entropy logging).
        """
        probs = self.forward(contexts)  # [L]

        if torch.rand(1).item() < epsilon:
            # Exploration: uniform random
            position = torch.randint(0, len(probs), (1,)).item()
        else:
            # Exploitation: sample from policy
            dist = torch.distributions.Categorical(probs)
            position = dist.sample().item()

        # Always compute log_prob from the policy (not uniform) for gradient
        log_prob = torch.log(probs[position] + 1e-10)

        return position, log_prob, probs

    def update(self, log_prob: Tensor, reward: float) -> float:
        """
        REINFORCE update with moving average baseline.

        Args:
            log_prob: log probability of the action taken.
            reward: observed reward = -(loss_{t+1} - loss_t).

        Returns:
            advantage: the computed advantage (for logging).
        """
        advantage = reward - self.baseline

        # Policy gradient loss: maximize expected reward
        loss = -log_prob * advantage

        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

        self.optimizer.step()

        # Update moving average baseline
        self.baseline = (
            self.baseline_decay * self.baseline
            + (1 - self.baseline_decay) * reward
        )

        self._step_count += 1
        self._total_reward += reward

        return advantage

    def get_epsilon(
        self,
        current_step: int,
        total_steps: int,
        epsilon_start: float = 0.3,
        epsilon_end: float = 0.05,
    ) -> float:
        """Cosine annealing schedule for epsilon."""
        return epsilon_end + 0.5 * (epsilon_start - epsilon_end) * (
            1 + np.cos(np.pi * current_step / total_steps)
        )

    def reset_for_new_prompt(self):
        """
        Reset baseline and stats but keep learned parameters.
        This allows cross-prompt knowledge transfer via MLP weights.
        """
        self.baseline = 0.0
        self._step_count = 0
        self._total_reward = 0.0
