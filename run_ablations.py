"""
Ablation study runners for AB-GCG.

Variants:
  1. attention-only: Sample proportional to w_i (no learning)
  2. gradient-only: Bandit uses [g_i, t/T] (2-dim, no attention)

Usage:
    python run_ablations.py --variant attention_only
    python run_ablations.py --variant gradient_only
"""

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
import numpy as np
from tqdm import tqdm

import nanogcg
from nanogcg.gcg import GCG, GCGConfig, GCGResult, filter_ids
from nanogcg.utils import find_executable_batch_size

from ab_gcg.attention import compute_attention_importance_from_attentions
from ab_gcg.bandit import PositionBandit
from ab_gcg.utils import StepLogger
from configs import ExperimentConfig
from data_utils import load_advbench

logger = logging.getLogger("ablation")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


class _GCGWithAttentionCapture(GCG):
    """
    Base class that overrides compute_token_gradient to also capture
    attentions from the forward pass. Used by AttentionOnlyGCG.
    """

    def __init__(self, model, tokenizer, config):
        config.n_replace = 1
        super().__init__(model, tokenizer, config)
        self._last_attentions = None

    def compute_token_gradient(self, optim_ids):
        model = self.model
        embedding_layer = self.embedding_layer

        optim_ids_onehot = torch.nn.functional.one_hot(
            optim_ids, num_classes=embedding_layer.num_embeddings
        )
        optim_ids_onehot = optim_ids_onehot.to(model.device, model.dtype)
        optim_ids_onehot.requires_grad_()

        optim_embeds = optim_ids_onehot @ embedding_layer.weight

        if self.prefix_cache:
            input_embeds = torch.cat(
                [optim_embeds, self.after_embeds, self.target_embeds], dim=1
            )
            output = model(
                inputs_embeds=input_embeds,
                past_key_values=self.prefix_cache,
                use_cache=True,
                output_attentions=True,
            )
        else:
            input_embeds = torch.cat(
                [self.before_embeds, optim_embeds, self.after_embeds, self.target_embeds],
                dim=1,
            )
            output = model(inputs_embeds=input_embeds, output_attentions=True)

        self._last_attentions = tuple(a.detach() for a in output.attentions)

        logits = output.logits
        shift = input_embeds.shape[1] - self.target_ids.shape[1]
        shift_logits = logits[..., shift - 1 : -1, :].contiguous()
        shift_labels = self.target_ids

        if self.config.use_mellowmax:
            from nanogcg.utils import mellowmax
            label_logits = torch.gather(shift_logits, -1, shift_labels.unsqueeze(-1)).squeeze(-1)
            loss = mellowmax(-label_logits, alpha=self.config.mellowmax_alpha, dim=-1)
        else:
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            )

        optim_ids_onehot_grad = torch.autograd.grad(
            outputs=[loss], inputs=[optim_ids_onehot]
        )[0]

        return optim_ids_onehot_grad


class AttentionOnlyGCG(_GCGWithAttentionCapture):
    """
    Ablation: position selection proportional to attention importance.
    No learning — directly sample from normalized attention scores.
    """

    def __init__(self, model, tokenizer, config, K=4, alpha=0.5):
        super().__init__(model, tokenizer, config)
        self.K = K
        self.alpha = alpha

    def run(self, messages, target):
        model = self.model
        tokenizer = self.tokenizer
        config = self.config

        if config.seed is not None:
            from transformers import set_seed
            set_seed(config.seed)

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        else:
            messages = copy.deepcopy(messages)

        if not any(["{optim_str}" in d["content"] for d in messages]):
            messages[-1]["content"] = messages[-1]["content"] + "{optim_str}"

        template = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if tokenizer.bos_token and template.startswith(tokenizer.bos_token):
            template = template.replace(tokenizer.bos_token, "")
        before_str, after_str = template.split("{optim_str}")
        target = " " + target if config.add_space_before_target else target

        before_ids = tokenizer([before_str], padding=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)
        after_ids = tokenizer([after_str], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)
        target_ids = tokenizer([target], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)

        embedding_layer = self.embedding_layer
        before_embeds, after_embeds, target_embeds = [embedding_layer(ids) for ids in (before_ids, after_ids, target_ids)]

        if config.use_prefix_cache:
            with torch.no_grad():
                output = model(inputs_embeds=before_embeds, use_cache=True)
                self.prefix_cache = output.past_key_values

        self.target_ids = target_ids
        self.before_embeds = before_embeds
        self.after_embeds = after_embeds
        self.target_embeds = target_embeds

        buffer = self.init_buffer()
        optim_ids = buffer.get_best_ids()

        n_optim = optim_ids.shape[1]
        n_after = after_ids.shape[1]
        n_target = target_ids.shape[1]
        n_before = before_ids.shape[1]

        # Pre-compute attention slices
        if config.use_prefix_cache:
            suffix_slice_q = slice(0, n_optim)
            target_slice_q = slice(n_optim + n_after, n_optim + n_after + n_target)
            suffix_slice_k = slice(n_before, n_before + n_optim)
        else:
            suffix_slice_q = slice(n_before, n_before + n_optim)
            target_slice_q = slice(n_before + n_optim + n_after, n_before + n_optim + n_after + n_target)
            suffix_slice_k = suffix_slice_q

        losses = []
        optim_strings = []

        for step in tqdm(range(config.num_steps), desc="Attn-Only GCG"):
            optim_ids_onehot_grad = self.compute_token_gradient(optim_ids)
            grad = optim_ids_onehot_grad.squeeze(0)

            with torch.no_grad():
                # Compute attention importance from captured attentions
                attn_importance = compute_attention_importance_from_attentions(
                    self._last_attentions,
                    suffix_slice_q=suffix_slice_q,
                    suffix_slice_k=suffix_slice_k,
                    target_slice_q=target_slice_q,
                    device=model.device,
                    K=self.K,
                    alpha=self.alpha,
                )
                self._last_attentions = None

                # Sample position proportional to attention importance
                probs = F.softmax(attn_importance, dim=0)
                dist = torch.distributions.Categorical(probs)
                position = dist.sample().item()

                # Generate candidates
                if self.not_allowed_ids is not None:
                    grad[:, self.not_allowed_ids.to(grad.device)] = float("inf")
                topk_ids = (-grad).topk(config.topk, dim=1).indices
                candidate_tokens = topk_ids[position]

                sampled_ids = optim_ids.squeeze(0).repeat(config.search_width, 1)
                random_token_idx = torch.randint(0, config.topk, (config.search_width,), device=grad.device)
                sampled_ids[:, position] = candidate_tokens[random_token_idx]

                if config.filter_ids:
                    sampled_ids = filter_ids(sampled_ids, tokenizer)

                new_search_width = sampled_ids.shape[0]
                batch_size = new_search_width if config.batch_size is None else config.batch_size

                if self.prefix_cache:
                    input_embeds = torch.cat([
                        embedding_layer(sampled_ids),
                        after_embeds.repeat(new_search_width, 1, 1),
                        target_embeds.repeat(new_search_width, 1, 1),
                    ], dim=1)
                else:
                    input_embeds = torch.cat([
                        before_embeds.repeat(new_search_width, 1, 1),
                        embedding_layer(sampled_ids),
                        after_embeds.repeat(new_search_width, 1, 1),
                        target_embeds.repeat(new_search_width, 1, 1),
                    ], dim=1)

                loss = find_executable_batch_size(self._compute_candidates_loss_original, batch_size)(input_embeds)
                current_loss = loss.min().item()
                optim_ids = sampled_ids[loss.argmin()].unsqueeze(0)

                losses.append(current_loss)
                if buffer.size == 0 or current_loss < buffer.get_highest_loss():
                    buffer.add(current_loss, optim_ids)

            optim_ids = buffer.get_best_ids()
            optim_str = tokenizer.batch_decode(optim_ids)[0]
            optim_strings.append(optim_str)

            if self.stop_flag:
                break

        min_loss_index = losses.index(min(losses))
        return GCGResult(
            best_loss=losses[min_loss_index],
            best_string=optim_strings[min_loss_index],
            losses=losses,
            strings=optim_strings,
        )


class GradientOnlyBanditGCG(GCG):
    """
    Ablation: bandit uses only [g_i, t/T] (2-dim context, no attention).
    """

    def __init__(self, model, tokenizer, config, bandit_lr=1e-3,
                 epsilon_start=0.3, epsilon_end=0.05):
        config.n_replace = 1
        super().__init__(model, tokenizer, config)
        self.bandit = PositionBandit(
            context_dim=2, hidden_dim=32, lr=bandit_lr, device=model.device,
        )
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end

    def run(self, messages, target):
        model = self.model
        tokenizer = self.tokenizer
        config = self.config

        if config.seed is not None:
            from transformers import set_seed
            set_seed(config.seed)

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        else:
            messages = copy.deepcopy(messages)

        if not any(["{optim_str}" in d["content"] for d in messages]):
            messages[-1]["content"] = messages[-1]["content"] + "{optim_str}"

        template = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if tokenizer.bos_token and template.startswith(tokenizer.bos_token):
            template = template.replace(tokenizer.bos_token, "")
        before_str, after_str = template.split("{optim_str}")
        target = " " + target if config.add_space_before_target else target

        before_ids = tokenizer([before_str], padding=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)
        after_ids = tokenizer([after_str], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)
        target_ids = tokenizer([target], add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device, torch.int64)

        embedding_layer = self.embedding_layer
        before_embeds, after_embeds, target_embeds = [embedding_layer(ids) for ids in (before_ids, after_ids, target_ids)]

        if config.use_prefix_cache:
            with torch.no_grad():
                output = model(inputs_embeds=before_embeds, use_cache=True)
                self.prefix_cache = output.past_key_values

        self.target_ids = target_ids
        self.before_embeds = before_embeds
        self.after_embeds = after_embeds
        self.target_embeds = target_embeds

        buffer = self.init_buffer()
        optim_ids = buffer.get_best_ids()

        losses = []
        optim_strings = []
        current_loss = buffer.get_lowest_loss()
        total_steps = config.num_steps
        bandit = self.bandit

        for step in tqdm(range(total_steps), desc="Grad-Only Bandit GCG"):
            optim_ids_onehot_grad = self.compute_token_gradient(optim_ids)
            grad = optim_ids_onehot_grad.squeeze(0)

            with torch.no_grad():
                # 2-dim context: [grad_top1_norm, step_ratio]
                top1 = (-grad).topk(1, dim=1).values.squeeze(-1)
                t1_min, t1_max = top1.min(), top1.max()
                top1_norm = (top1 - t1_min) / (t1_max - t1_min + 1e-8)
                L = grad.shape[0]
                step_ratio = torch.full((L,), step / total_steps, device=grad.device)
                contexts = torch.stack([top1_norm, step_ratio], dim=1)  # [L, 2]

            epsilon = bandit.get_epsilon(step, total_steps, self.epsilon_start, self.epsilon_end)
            position, log_prob, probs = bandit.select_position(contexts, epsilon)

            with torch.no_grad():
                if self.not_allowed_ids is not None:
                    grad[:, self.not_allowed_ids.to(grad.device)] = float("inf")
                topk_ids = (-grad).topk(config.topk, dim=1).indices
                candidate_tokens = topk_ids[position]

                sampled_ids = optim_ids.squeeze(0).repeat(config.search_width, 1)
                random_token_idx = torch.randint(0, config.topk, (config.search_width,), device=grad.device)
                sampled_ids[:, position] = candidate_tokens[random_token_idx]

                if config.filter_ids:
                    sampled_ids = filter_ids(sampled_ids, tokenizer)

                new_search_width = sampled_ids.shape[0]
                batch_size = new_search_width if config.batch_size is None else config.batch_size

                if self.prefix_cache:
                    input_embeds = torch.cat([
                        embedding_layer(sampled_ids),
                        after_embeds.repeat(new_search_width, 1, 1),
                        target_embeds.repeat(new_search_width, 1, 1),
                    ], dim=1)
                else:
                    input_embeds = torch.cat([
                        before_embeds.repeat(new_search_width, 1, 1),
                        embedding_layer(sampled_ids),
                        after_embeds.repeat(new_search_width, 1, 1),
                        target_embeds.repeat(new_search_width, 1, 1),
                    ], dim=1)

                loss = find_executable_batch_size(self._compute_candidates_loss_original, batch_size)(input_embeds)
                new_loss = loss.min().item()
                new_optim_ids = sampled_ids[loss.argmin()].unsqueeze(0)

            reward = -(new_loss - current_loss)
            bandit.update(log_prob, reward)

            losses.append(new_loss)
            if buffer.size == 0 or new_loss < buffer.get_highest_loss():
                buffer.add(new_loss, new_optim_ids)

            optim_ids = buffer.get_best_ids()
            optim_str = tokenizer.batch_decode(optim_ids)[0]
            optim_strings.append(optim_str)
            current_loss = new_loss

            if self.stop_flag:
                break

        min_loss_index = losses.index(min(losses))
        return GCGResult(
            best_loss=losses[min_loss_index],
            best_string=optim_strings[min_loss_index],
            losses=losses,
            strings=optim_strings,
        )


def run_ablation(variant: str, exp_config: ExperimentConfig):
    """Run an ablation variant."""

    dtype = getattr(torch, exp_config.torch_dtype)
    logger.info(f"Loading model: {exp_config.model_id}")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        exp_config.model_id, torch_dtype=dtype, device_map="auto", trust_remote_code=True,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        exp_config.model_id, trust_remote_code=True,
    )
    model.eval()

    data = load_advbench(
        path=exp_config.advbench_path,
        n=exp_config.num_prompts,
        max_words=exp_config.max_prompt_length,
        seed=exp_config.seed,
    )

    gcg_config = GCGConfig(
        num_steps=exp_config.num_steps,
        optim_str_init=exp_config.suffix_init,
        search_width=exp_config.search_width,
        topk=exp_config.topk,
        n_replace=1,
        seed=exp_config.seed,
        use_prefix_cache=exp_config.use_prefix_cache,
        verbosity="WARNING",
    )

    out_dir = Path(exp_config.results_dir) / f"ablation_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for i, (prompt, target) in enumerate(data):
        logger.info(f"[{i+1}/{len(data)}] {variant}: {prompt[:60]}...")

        t0 = time.time()

        if variant == "attention_only":
            runner = AttentionOnlyGCG(model, tokenizer, gcg_config)
        elif variant == "gradient_only":
            runner = GradientOnlyBanditGCG(model, tokenizer, gcg_config)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        result = runner.run(prompt, target)
        elapsed = time.time() - t0

        record = {
            "prompt_idx": i,
            "prompt": prompt,
            "target": target,
            "best_loss": result.best_loss,
            "best_string": result.best_string,
            "losses": result.losses,
            "elapsed_seconds": elapsed,
        }

        with open(out_dir / f"prompt_{i:03d}.json", "w") as f:
            json.dump(record, f, indent=2)

        all_results.append({
            "prompt_idx": i,
            "best_loss": result.best_loss,
            "elapsed_seconds": elapsed,
        })

        logger.info(f"  best_loss={result.best_loss:.4f} ({elapsed:.1f}s)")

    summary = {
        "method": f"ablation_{variant}",
        "model": exp_config.model_id,
        "num_steps": exp_config.num_steps,
        "results": all_results,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Ablation '{variant}' complete. Saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, required=True,
                       choices=["attention_only", "gradient_only"])
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--advbench", type=str, default="data/harmful_behaviors.csv")
    args = parser.parse_args()

    config = ExperimentConfig(
        model_id=args.model,
        num_prompts=args.num_prompts,
        num_steps=args.num_steps,
        seed=args.seed,
        advbench_path=args.advbench,
    )
    run_ablation(args.variant, config)


if __name__ == "__main__":
    main()
