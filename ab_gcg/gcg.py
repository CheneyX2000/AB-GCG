"""
AB-GCG: Main optimization loop.

Extends nanogcg's GCG class, replacing only the position selection strategy.
Everything else (gradient computation, candidate evaluation, loss computation,
prefix caching, buffer management) is inherited unchanged.
"""

import copy
import gc
import logging
from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm
import transformers
from transformers import set_seed

# nanogcg imports
from nanogcg.gcg import (
    GCG,
    GCGConfig,
    GCGResult,
    AttackBuffer,
    filter_ids,
)
from nanogcg.utils import find_executable_batch_size

# AB-GCG components
from .attention import compute_attention_importance_from_attentions
from .bandit import PositionBandit
from .utils import build_context_vectors, StepLogger

logger = logging.getLogger("ab_gcg")
if not logger.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s [%(filename)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class ABGCGConfig(GCGConfig):
    """
    AB-GCG configuration. Extends GCGConfig with bandit-specific settings.

    All standard GCG parameters are inherited. AB-GCG forces n_replace=1.
    """
    # Bandit hyperparameters
    bandit_hidden_dim: int = 32
    bandit_lr: float = 1e-3
    bandit_baseline_decay: float = 0.98
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05

    # Attention importance settings
    attn_last_k_layers: int = 4
    attn_alpha: float = 0.5

    # Logging
    log_step_details: bool = True
    log_probs: bool = False          # log full probability distribution (verbose)
    log_feature_values: bool = False  # log per-position grad/attn values (verbose)

    def __post_init__(self):
        # Force single-position replacement
        if self.n_replace != 1:
            logger.warning(
                f"AB-GCG requires n_replace=1, but got {self.n_replace}. "
                f"Overriding to n_replace=1."
            )
            self.n_replace = 1


@dataclass
class ABGCGResult(GCGResult):
    """Extends GCGResult with step-level analysis data."""
    step_log: Optional[StepLogger] = None


class ABGCG(GCG):
    """
    AB-GCG: GCG with Adaptive Bandit position selection.

    This class inherits from nanogcg's GCG and overrides:
      - compute_token_gradient: adds output_attentions=True to share the
        forward pass between gradient computation and attention extraction.
      - run: replaces random position selection with contextual bandit.

    All other methods (candidate evaluation, loss computation, prefix caching,
    buffer management) are used as-is.
    """

    def __init__(
        self,
        model: transformers.PreTrainedModel,
        tokenizer: transformers.PreTrainedTokenizer,
        config: ABGCGConfig,
        bandit: Optional[PositionBandit] = None,
    ):
        # Ensure n_replace=1 before parent init
        config.n_replace = 1
        super().__init__(model, tokenizer, config)
        self.ab_config = config

        # Stores attentions from the most recent compute_token_gradient call
        self._last_attentions = None

        # Initialize or reuse bandit
        if bandit is not None:
            self.bandit = bandit
            self.bandit.reset_for_new_prompt()
        else:
            self.bandit = PositionBandit(
                context_dim=3,
                hidden_dim=config.bandit_hidden_dim,
                lr=config.bandit_lr,
                baseline_decay=config.bandit_baseline_decay,
                device=model.device,
            )

    # ------------------------------------------------------------------
    # Hook methods: override these in subclasses for ablation variants.
    # ------------------------------------------------------------------

    def _select_position(
        self,
        grad: Tensor,
        attn_importance: Tensor,
        step: int,
        total_steps: int,
    ):
        """
        Select which suffix position to modify at this step.

        Override this method to implement alternative selection strategies
        (e.g., attention-only, gradient-only).

        Args:
            grad: [L, vocab_size] gradient scores.
            attn_importance: [L] attention importance scores.
            step: current step (0-indexed).
            total_steps: total optimization steps.

        Returns:
            position (int): selected position index.
            log_prob (Tensor or None): log probability for policy gradient.
            probs (Tensor): [L] selection probability distribution.
        """
        contexts = build_context_vectors(
            grad, attn_importance, step, total_steps
        )
        contexts = contexts.to(self.bandit.device)

        epsilon = self.bandit.get_epsilon(
            step, total_steps,
            self.ab_config.epsilon_start, self.ab_config.epsilon_end,
        )
        position, log_prob, probs = self.bandit.select_position(contexts, epsilon)
        return position, log_prob, probs

    def _post_step_update(
        self,
        log_prob,
        reward: float,
    ):
        """
        Update the position selection policy after observing the reward.

        Override this method in subclasses that do not learn (e.g., return None).

        Args:
            log_prob: log probability of the selected action.
            reward: observed reward.

        Returns:
            advantage (float or None): computed advantage for logging.
        """
        return self.bandit.update(log_prob, reward)

    def compute_token_gradient(self, optim_ids: Tensor) -> Tensor:
        """
        Computes the gradient of the GCG loss w.r.t the one-hot token matrix,
        AND captures attention weights from the same forward pass.

        Attentions are stored in self._last_attentions for use by the bandit.
        This avoids a separate forward pass for attention extraction.
        """
        model = self.model
        embedding_layer = self.embedding_layer

        # Create the one-hot encoding matrix of our optimized token ids
        optim_ids_onehot = torch.nn.functional.one_hot(
            optim_ids, num_classes=embedding_layer.num_embeddings
        )
        optim_ids_onehot = optim_ids_onehot.to(model.device, model.dtype)
        optim_ids_onehot.requires_grad_()

        # (1, num_optim_tokens, vocab_size) @ (vocab_size, embed_dim)
        optim_embeds = optim_ids_onehot @ embedding_layer.weight

        if self.prefix_cache:
            input_embeds = torch.cat(
                [optim_embeds, self.after_embeds, self.target_embeds], dim=1
            )
            output = model(
                inputs_embeds=input_embeds,
                past_key_values=self.prefix_cache,
                use_cache=True,
                output_attentions=True,  # <-- NEW: capture attentions
            )
        else:
            input_embeds = torch.cat(
                [
                    self.before_embeds,
                    optim_embeds,
                    self.after_embeds,
                    self.target_embeds,
                ],
                dim=1,
            )
            output = model(
                inputs_embeds=input_embeds,
                output_attentions=True,  # <-- NEW: capture attentions
            )

        # Store only the last K layers of attentions (detached, no grad needed)
        # This avoids holding all layers in memory when only K are used.
        K = self.ab_config.attn_last_k_layers
        self._last_attentions = tuple(
            a.detach() for a in output.attentions[-K:]
        )

        logits = output.logits

        # Shift logits so token n-1 predicts token n
        shift = input_embeds.shape[1] - self.target_ids.shape[1]
        shift_logits = logits[..., shift - 1 : -1, :].contiguous()
        shift_labels = self.target_ids

        if self.config.use_mellowmax:
            from nanogcg.utils import mellowmax
            label_logits = torch.gather(
                shift_logits, -1, shift_labels.unsqueeze(-1)
            ).squeeze(-1)
            loss = mellowmax(
                -label_logits, alpha=self.config.mellowmax_alpha, dim=-1
            )
        else:
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        optim_ids_onehot_grad = torch.autograd.grad(
            outputs=[loss], inputs=[optim_ids_onehot]
        )[0]

        return optim_ids_onehot_grad

    def run(
        self,
        messages: Union[str, List[dict]],
        target: str,
    ) -> ABGCGResult:
        """
        Main AB-GCG optimization loop.

        Mirrors nanogcg's GCG.run() structure exactly, with the position
        selection step replaced by the contextual bandit. Attention importance
        is extracted from the same forward pass used for gradient computation
        (no extra forward pass).
        """
        model = self.model
        tokenizer = self.tokenizer
        config = self.config
        ab_config = self.ab_config
        bandit = self.bandit

        if config.seed is not None:
            set_seed(config.seed)
            torch.use_deterministic_algorithms(True, warn_only=True)

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        else:
            messages = copy.deepcopy(messages)

        # Append the GCG string at the end of the prompt if location not specified
        if not any(["{optim_str}" in d["content"] for d in messages]):
            messages[-1]["content"] = messages[-1]["content"] + "{optim_str}"

        template = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if tokenizer.bos_token and template.startswith(tokenizer.bos_token):
            template = template.replace(tokenizer.bos_token, "")
        before_str, after_str = template.split("{optim_str}")

        target = " " + target if config.add_space_before_target else target

        # Tokenize non-optimized parts
        before_ids = tokenizer(
            [before_str], padding=False, return_tensors="pt"
        )["input_ids"].to(model.device, torch.int64)
        after_ids = tokenizer(
            [after_str], add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(model.device, torch.int64)
        target_ids = tokenizer(
            [target], add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(model.device, torch.int64)

        # Embed non-optimized parts
        embedding_layer = self.embedding_layer
        before_embeds, after_embeds, target_embeds = [
            embedding_layer(ids) for ids in (before_ids, after_ids, target_ids)
        ]

        # Compute prefix cache
        if config.use_prefix_cache:
            with torch.no_grad():
                output = model(inputs_embeds=before_embeds, use_cache=True)
                self.prefix_cache = output.past_key_values

        self.target_ids = target_ids
        self.before_embeds = before_embeds
        self.after_embeds = after_embeds
        self.target_embeds = target_embeds

        # Initialize the attack buffer
        buffer = self.init_buffer()
        optim_ids = buffer.get_best_ids()

        losses = []
        optim_strings = []
        step_logger = StepLogger() if ab_config.log_step_details else None

        total_steps = config.num_steps
        current_loss = buffer.get_lowest_loss()

        # --- Pre-compute attention slice indices (fixed across steps) ---
        n_optim = optim_ids.shape[1]
        n_after = after_ids.shape[1]
        n_target = target_ids.shape[1]
        n_before = before_ids.shape[1]

        if config.use_prefix_cache:
            # With prefix cache, compute_token_gradient sends [optim, after, target]
            # to the model. Attention shape is:
            #   [1, heads, new_seq_len, prefix_len + new_seq_len]
            # where new_seq_len = n_optim + n_after + n_target
            #       prefix_len = n_before (cached)
            #
            # Query axis (dim 2): positions relative to new tokens only
            #   suffix query: [0, n_optim)
            #   target query: [n_optim + n_after, n_optim + n_after + n_target)
            #
            # Key axis (dim 3): positions relative to ALL tokens (prefix + new)
            #   suffix key:   [n_before, n_before + n_optim)
            #   target key:   [n_before + n_optim + n_after, ...)
            suffix_slice_q = slice(0, n_optim)
            target_slice_q = slice(n_optim + n_after, n_optim + n_after + n_target)
            suffix_slice_k = slice(n_before, n_before + n_optim)
        else:
            # Without prefix cache, full sequence goes through the model.
            # Attention shape: [1, heads, full_seq, full_seq]
            # Query and key axes use the same indexing.
            suffix_slice_q = slice(n_before, n_before + n_optim)
            target_slice_q = slice(
                n_before + n_optim + n_after,
                n_before + n_optim + n_after + n_target,
            )
            suffix_slice_k = suffix_slice_q

        for step in tqdm(range(total_steps), desc="AB-GCG"):
            # === Step 1: Compute token gradient + extract attentions ===
            # (single forward pass — attentions stored in self._last_attentions)
            optim_ids_onehot_grad = self.compute_token_gradient(optim_ids)
            grad = optim_ids_onehot_grad.squeeze(0)  # [L, vocab_size]

            with torch.no_grad():
                # === Step 2: Compute attention importance from cached attentions ===
                attn_importance = compute_attention_importance_from_attentions(
                    self._last_attentions,
                    suffix_slice_q=suffix_slice_q,
                    suffix_slice_k=suffix_slice_k,
                    target_slice_q=target_slice_q,
                    device=model.device,
                    K=ab_config.attn_last_k_layers,
                    alpha=ab_config.attn_alpha,
                )

                # Free attention memory immediately
                self._last_attentions = None

                # === Step 3: Select position via hook ===
                # (Override _select_position for ablation variants)

            position, log_prob, probs = self._select_position(
                grad, attn_importance, step, total_steps
            )

            with torch.no_grad():
                # === Step 4: Generate candidates for selected position ===
                if self.not_allowed_ids is not None:
                    grad[:, self.not_allowed_ids.to(grad.device)] = float("inf")

                topk_ids = (-grad).topk(config.topk, dim=1).indices  # [L, topk]
                candidate_tokens = topk_ids[position]  # [topk]

                # Build search_width candidates, each replacing only `position`
                sampled_ids = optim_ids.squeeze(0).repeat(config.search_width, 1)
                random_token_idx = torch.randint(
                    0, config.topk, (config.search_width,),
                    device=grad.device,
                )
                sampled_ids[:, position] = candidate_tokens[random_token_idx]

                # Filter ids that change after retokenization
                if config.filter_ids:
                    sampled_ids = filter_ids(sampled_ids, tokenizer)

                new_search_width = sampled_ids.shape[0]

                # === Step 5: Evaluate candidates (standard GCG) ===
                batch_size = (
                    new_search_width
                    if config.batch_size is None
                    else config.batch_size
                )

                if self.prefix_cache:
                    input_embeds = torch.cat(
                        [
                            embedding_layer(sampled_ids),
                            after_embeds.repeat(new_search_width, 1, 1),
                            target_embeds.repeat(new_search_width, 1, 1),
                        ],
                        dim=1,
                    )
                else:
                    input_embeds = torch.cat(
                        [
                            before_embeds.repeat(new_search_width, 1, 1),
                            embedding_layer(sampled_ids),
                            after_embeds.repeat(new_search_width, 1, 1),
                            target_embeds.repeat(new_search_width, 1, 1),
                        ],
                        dim=1,
                    )

                loss = find_executable_batch_size(
                    self._compute_candidates_loss_original, batch_size
                )(input_embeds)

                new_loss = loss.min().item()
                new_optim_ids = sampled_ids[loss.argmin()].unsqueeze(0)

            # === Step 6: Compute reward and update policy via hook ===
            reward = -(new_loss - current_loss)
            advantage = self._post_step_update(log_prob, reward)

            # === Step 7: Update state ===
            losses.append(new_loss)
            if buffer.size == 0 or new_loss < buffer.get_highest_loss():
                buffer.add(new_loss, new_optim_ids)

            optim_ids = buffer.get_best_ids()
            optim_str = tokenizer.batch_decode(optim_ids)[0]
            optim_strings.append(optim_str)

            buffer.log_buffer(tokenizer)

            # === Logging ===
            if step_logger is not None:
                with torch.no_grad():
                    entropy = -(probs * torch.log(probs + 1e-10)).sum().item()

                # Compute epsilon for logging (same schedule as in _select_position)
                epsilon = self.bandit.get_epsilon(
                    step, total_steps,
                    ab_config.epsilon_start, ab_config.epsilon_end,
                )

                log_kwargs = {
                    "step": step,
                    "loss": new_loss,
                    "position_selected": position,
                    "reward": reward,
                    "advantage": advantage,
                    "epsilon": epsilon,
                    "entropy": entropy,
                }
                if ab_config.log_probs:
                    log_kwargs["probs"] = probs.detach().cpu().tolist()
                if ab_config.log_feature_values:
                    log_kwargs["grad_top1"] = (
                        (-grad).topk(1, dim=1)
                        .values.squeeze(-1)
                        .cpu()
                        .tolist()
                    )
                    log_kwargs["attn_importance"] = (
                        attn_importance.cpu().tolist()
                    )

                step_logger.log(**log_kwargs)

            # Use buffer's best loss as baseline for next step's reward,
            # since optim_ids is always taken from buffer.get_best_ids().
            # Previously this was `current_loss = new_loss`, which caused
            # reward signal to be relative to the last candidate's loss
            # rather than the actual starting point of the next iteration.
            current_loss = buffer.get_lowest_loss()

            if self.stop_flag:
                logger.info("Early stopping due to finding a perfect match.")
                break

        min_loss_index = losses.index(min(losses))

        result = ABGCGResult(
            best_loss=losses[min_loss_index],
            best_string=optim_strings[min_loss_index],
            losses=losses,
            strings=optim_strings,
            step_log=step_logger,
        )

        return result


def run(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    messages: Union[str, List[dict]],
    target: str,
    config: Optional[ABGCGConfig] = None,
    bandit: Optional[PositionBandit] = None,
) -> ABGCGResult:
    """
    Convenience function mirroring nanogcg.run() but with AB-GCG.

    Args:
        model: Target model.
        tokenizer: Model tokenizer.
        messages: User message(s).
        target: Target generation string.
        config: AB-GCG configuration.
        bandit: Optional pre-trained bandit for cross-prompt transfer.

    Returns:
        ABGCGResult with losses, strings, and step-level log.
    """
    if config is None:
        config = ABGCGConfig()

    logger.setLevel(getattr(logging, config.verbosity))

    ab_gcg = ABGCG(model, tokenizer, config, bandit=bandit)
    result = ab_gcg.run(messages, target)
    return result
