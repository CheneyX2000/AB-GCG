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
from .attention import compute_attention_importance_from_embeds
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
    bandit_baseline_decay: float = 0.95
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

    This class inherits from nanogcg's GCG and overrides only the `run` method
    to replace random position selection with a contextual bandit. All other
    methods (compute_token_gradient, _compute_candidates_loss_*, init_buffer)
    are used as-is.

    The bandit can optionally be passed in from a previous run to enable
    cross-prompt knowledge transfer.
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

    def run(
        self,
        messages: Union[str, List[dict]],
        target: str,
    ) -> ABGCGResult:
        """
        Main AB-GCG optimization loop.

        Mirrors nanogcg's GCG.run() structure exactly, with the position
        selection step replaced by the contextual bandit.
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

        # Compute slice indices for attention importance
        # When using prefix cache, input to model is: [optim, after, target]
        # Without prefix cache: [before, optim, after, target]
        n_optim = optim_ids.shape[1]
        n_after = after_ids.shape[1]
        n_target = target_ids.shape[1]

        if config.use_prefix_cache:
            suffix_slice_attn = slice(0, n_optim)
            target_slice_attn = slice(n_optim + n_after, n_optim + n_after + n_target)
        else:
            n_before = before_ids.shape[1]
            suffix_slice_attn = slice(n_before, n_before + n_optim)
            target_slice_attn = slice(
                n_before + n_optim + n_after,
                n_before + n_optim + n_after + n_target,
            )

        for step in tqdm(range(total_steps), desc="AB-GCG"):
            # === Step 1: Compute token gradient (standard GCG) ===
            optim_ids_onehot_grad = self.compute_token_gradient(optim_ids)
            grad = optim_ids_onehot_grad.squeeze(0)  # [L, vocab_size]

            with torch.no_grad():
                # === Step 2: Compute attention importance ===
                # Separate no_grad forward pass for attention extraction
                optim_embeds = embedding_layer(optim_ids)
                if config.use_prefix_cache:
                    attn_input_embeds = torch.cat(
                        [optim_embeds, after_embeds, target_embeds], dim=1
                    )
                    # Need to expand prefix cache for attention computation
                    # but don't pass it — we need full attention matrix
                    # So we prepend before_embeds and adjust slices
                    attn_input_embeds_full = torch.cat(
                        [before_embeds, optim_embeds, after_embeds, target_embeds],
                        dim=1,
                    )
                    n_before = before_ids.shape[1]
                    suffix_slice_full = slice(n_before, n_before + n_optim)
                    target_slice_full = slice(
                        n_before + n_optim + n_after,
                        n_before + n_optim + n_after + n_target,
                    )
                    attn_importance = compute_attention_importance_from_embeds(
                        model,
                        attn_input_embeds_full,
                        suffix_slice_full,
                        target_slice_full,
                        past_key_values=None,  # need full attention matrix
                        K=ab_config.attn_last_k_layers,
                        alpha=ab_config.attn_alpha,
                    )
                else:
                    attn_input_embeds = torch.cat(
                        [before_embeds, optim_embeds, after_embeds, target_embeds],
                        dim=1,
                    )
                    attn_importance = compute_attention_importance_from_embeds(
                        model,
                        attn_input_embeds,
                        suffix_slice_attn,
                        target_slice_attn,
                        past_key_values=None,
                        K=ab_config.attn_last_k_layers,
                        alpha=ab_config.attn_alpha,
                    )

                # === Step 3: Build context and select position via bandit ===
                contexts = build_context_vectors(
                    grad, attn_importance, step, total_steps
                )
                # Move contexts to bandit device (should be same as model)
                contexts = contexts.to(self.bandit.device)

            # select_position needs gradients for log_prob
            epsilon = bandit.get_epsilon(
                step, total_steps,
                ab_config.epsilon_start, ab_config.epsilon_end,
            )
            position, log_prob, probs = bandit.select_position(contexts, epsilon)

            with torch.no_grad():
                # === Step 4: Generate candidates for selected position ===
                # Apply not_allowed_ids filter to gradients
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

            # === Step 6: Compute reward and update bandit ===
            reward = -(new_loss - current_loss)
            advantage = bandit.update(log_prob, reward)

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

            current_loss = new_loss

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
