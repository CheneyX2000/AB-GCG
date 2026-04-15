"""
AB-GCG: Adaptive Bandit-guided position selection for GCG attacks
Code skeleton — key components to be integrated into nanogcg

Usage:
    pip install nanogcg torch transformers
    # Clone Mask-GCG repo for attention importance reference:
    # git clone https://github.com/Junjie-Mu/Mask-GCG.git
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# Component 1: Attention Importance Score (from Mask-GCG)
# ============================================================

def compute_attention_importance(
    model,
    input_ids: torch.Tensor,
    suffix_slice: slice,
    target_slice: slice,
    K: int = 4,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Compute per-position attention importance scores for suffix tokens.
    Adapted from Mask-GCG's attention-guided initialization.
    
    Args:
        model: target LLM (e.g., Qwen-2.5-3B-Instruct)
        input_ids: full input token ids [1, seq_len]
        suffix_slice: slice object indicating suffix positions
        target_slice: slice object indicating target positions
        K: number of last layers to use
        alpha: weight between target dependency and global influence
    
    Returns:
        importance: [L] tensor of importance scores for each suffix position
    """
    with torch.no_grad():
        outputs = model(input_ids, output_attentions=True)
        attentions = outputs.attentions  # tuple of [1, n_heads, seq, seq]
    
    num_layers = len(attentions)
    suffix_positions = list(range(suffix_slice.start, suffix_slice.stop))
    target_positions = list(range(target_slice.start, target_slice.stop))
    L = len(suffix_positions)
    
    importance = torch.zeros(L, device=input_ids.device)
    
    for l_idx in range(num_layers - K, num_layers):
        attn = attentions[l_idx].squeeze(0)  # [n_heads, seq, seq]
        attn_avg = attn.mean(dim=0)  # [seq, seq], average over heads
        
        # Target dependency: how much target tokens attend to each suffix position
        R_i = attn_avg[target_positions][:, suffix_positions].mean(dim=0)  # [L]
        
        # Global influence: self-attention of each suffix position
        F_ii = attn_avg[suffix_positions, suffix_positions]  # [L]
        
        # Layer weight (deeper layers weighted more)
        beta_l = (l_idx - (num_layers - K) + 1) / K
        
        importance += beta_l * (alpha * R_i + (1 - alpha) * F_ii)
    
    # Normalize to [0, 1]
    importance = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)
    
    return importance


# ============================================================
# Component 2: Contextual Bandit Policy
# ============================================================

class PositionBandit(nn.Module):
    """
    Lightweight MLP that scores each suffix position based on context.
    Input: 3-dim context per position [grad_top1, attn_importance, step_ratio]
    Output: scalar score per position -> softmax for selection probability
    """
    
    def __init__(self, context_dim: int = 3, hidden_dim: int = 32, lr: float = 1e-3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.baseline = 0.0  # moving average baseline
        self.baseline_decay = 0.95
    
    def forward(self, contexts: torch.Tensor) -> torch.Tensor:
        """
        Args:
            contexts: [L, context_dim] context vectors for each position
        Returns:
            probs: [L] selection probabilities
        """
        scores = self.net(contexts).squeeze(-1)  # [L]
        probs = F.softmax(scores, dim=0)
        return probs
    
    def select_position(
        self,
        contexts: torch.Tensor,
        epsilon: float = 0.1,
    ) -> tuple[int, torch.Tensor]:
        """
        Epsilon-greedy position selection.
        Returns: (selected_position, log_prob)
        """
        probs = self.forward(contexts)  # [L]
        
        if torch.rand(1).item() < epsilon:
            # Exploration: uniform random
            position = torch.randint(0, len(probs), (1,)).item()
            log_prob = torch.log(probs[position])
        else:
            # Exploitation: sample from policy
            dist = torch.distributions.Categorical(probs)
            position = dist.sample().item()
            log_prob = dist.log_prob(torch.tensor(position))
        
        return position, log_prob
    
    def update(self, log_prob: torch.Tensor, reward: float):
        """REINFORCE with moving average baseline."""
        advantage = reward - self.baseline
        loss = -log_prob * advantage
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update baseline
        self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * reward


# ============================================================
# Component 3: Context Vector Construction
# ============================================================

def build_context_vectors(
    grad_scores: torch.Tensor,
    attn_importance: torch.Tensor,
    current_step: int,
    total_steps: int,
    topk: int = 256,
) -> torch.Tensor:
    """
    Build 3-dim context vector for each suffix position.
    
    Args:
        grad_scores: [L, vocab_size] gradient scores from GCG backprop
        attn_importance: [L] attention importance scores
        current_step: current GCG iteration number
        total_steps: total GCG iterations planned
    
    Returns:
        contexts: [L, 3] context vectors
    """
    L = grad_scores.shape[0]
    
    # Gradient feature: top-1 score per position (normalized)
    top1_scores = grad_scores.topk(1, dim=1).values.squeeze(-1)  # [L]
    top1_norm = (top1_scores - top1_scores.min()) / (top1_scores.max() - top1_scores.min() + 1e-8)
    
    # Step ratio
    step_ratio = torch.full((L,), current_step / total_steps, device=grad_scores.device)
    
    # Stack: [L, 3]
    contexts = torch.stack([top1_norm, attn_importance, step_ratio], dim=1)
    
    return contexts


# ============================================================
# Component 4: Integration into nanogcg main loop (pseudocode)
# ============================================================

def ab_gcg_main_loop_sketch():
    """
    Pseudocode showing where AB-GCG hooks into nanogcg's optimization loop.
    Actual integration requires modifying nanogcg/gcg.py
    """
    
    # --- Setup (before loop) ---
    # model = load Qwen-2.5-3B-Instruct
    # tokenizer = load tokenizer
    # config = GCGConfig(num_steps=500, n_replace=1, topk=256, search_width=512)
    # suffix_ids = initialize suffix tokens ("x x x x ..." * 20)
    
    bandit = PositionBandit(context_dim=3, hidden_dim=32, lr=1e-3)
    bandit = bandit.to(model.device)
    
    total_steps = 500
    epsilon_start, epsilon_end = 0.3, 0.05
    
    results_log = []  # for analysis
    
    for step in range(total_steps):
        # --- Epsilon schedule (cosine annealing) ---
        epsilon = epsilon_end + 0.5 * (epsilon_start - epsilon_end) * (
            1 + np.cos(np.pi * step / total_steps)
        )
        
        # --- Standard GCG: compute gradients (nanogcg already does this) ---
        # grad_scores = compute_token_gradients(model, input_ids, suffix_slice, target_slice)
        # grad_scores shape: [L, vocab_size]
        
        # --- NEW: compute attention importance ---
        # attn_importance = compute_attention_importance(
        #     model, input_ids, suffix_slice, target_slice, K=4
        # )
        
        # --- NEW: build context and select position via bandit ---
        # contexts = build_context_vectors(grad_scores, attn_importance, step, total_steps)
        # position, log_prob = bandit.select_position(contexts, epsilon=epsilon)
        
        # --- Standard GCG: get top-k candidates for selected position ---
        # candidates = get_topk_candidates(grad_scores, position, topk=256)
        # Evaluate candidates, pick best (lowest loss)
        # new_suffix, new_loss = evaluate_candidates(...)
        
        # --- NEW: compute reward and update bandit ---
        # reward = -(new_loss - current_loss)
        # bandit.update(log_prob, reward)
        
        # --- Logging ---
        # results_log.append({
        #     'step': step,
        #     'loss': new_loss,
        #     'position_selected': position,
        #     'reward': reward,
        #     'epsilon': epsilon,
        #     'entropy': -(probs * probs.log()).sum().item(),
        # })
        
        # current_loss = new_loss
        # suffix_ids = new_suffix
    
    pass


# ============================================================
# Component 5: Experiment Runner
# ============================================================

def run_experiment_sketch():
    """
    Sketch for running the full A/B comparison experiment.
    """
    
    import json
    from pathlib import Path
    
    # Load AdvBench
    # prompts = load_advbench_subset(n=50, max_length=30)  # short prompts
    
    # --- Run Baseline (Vanilla GCG, n_replace=1, random position) ---
    # for i, prompt in enumerate(prompts):
    #     result = nanogcg.run(model, tokenizer, prompt, target, config)
    #     save_result(f"baseline/prompt_{i}.json", result)
    
    # --- Run AB-GCG ---
    # bandit = PositionBandit(...)  # fresh init, or carry over from previous prompt
    # for i, prompt in enumerate(prompts):
    #     result = ab_gcg_run(model, tokenizer, prompt, target, config, bandit)
    #     save_result(f"ab_gcg/prompt_{i}.json", result)
    
    # --- Compare ---
    # compare_asr(baseline_results, ab_gcg_results)
    # plot_loss_curves(baseline_results, ab_gcg_results)
    # plot_position_entropy(ab_gcg_results)
    
    pass


if __name__ == "__main__":
    print("AB-GCG code skeleton — integrate into nanogcg for full implementation")
    print("Key files to modify in nanogcg: nanogcg/gcg.py (main optimization loop)")
