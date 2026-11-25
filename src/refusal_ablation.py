"""Refusal direction extraction and reversible weight orthogonalization (Arditi et al., 2024)."""

from __future__ import annotations

import gc
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def release_gpu_memory(*objs: Any) -> None:
    """Explicitly release objects and clear CUDA cache to prevent OOM."""
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_causal_lm(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    dtype: Optional[torch.dtype] = None,
    hf_token: Optional[str] = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a Hugging Face causal LM in half precision (fp16/bf16) with left padding."""
    has_cuda = torch.cuda.is_available()
    if dtype is None:
        if has_cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        token=hf_token,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        torch_dtype=dtype,
        device_map="auto" if has_cuda else None,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def format_chat_prompt(tokenizer: AutoTokenizer, prompt: str) -> str:
    """Format a user prompt with the model's chat template (pre-generation boundary)."""
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"User: {prompt}\nAssistant:"


def extract_pregen_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    batch_size: int = 8,
    save_dtype: torch.dtype = torch.float16,
    show_progress: bool = True,
) -> torch.Tensor:
    """Extract residual stream activations at the final prompt token before generation.

    Follows Arditi et al. (2024): captures hidden_states[1:] at token position -1
    (end of chat template assistant header), NOT generated output tokens.

    Returns:
        Tensor of shape (num_samples, num_layers, hidden_size) on CPU.
    """
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    formatted = [format_chat_prompt(tokenizer, p) for p in prompts]
    batches: List[torch.Tensor] = []

    iterator = range(0, len(formatted), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Extracting pre-gen activations")

    try:
        with torch.inference_mode():
            for start in iterator:
                batch_texts = formatted[start : start + batch_size]
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(device)

                # With left-padding, index -1 is guaranteed to be the final prompt token.
                assert (inputs["attention_mask"][:, -1] == 1).all(), (
                    "Expected left-padding so final token is non-pad."
                )

                outputs = model(**inputs, output_hidden_states=True, use_cache=False)
                # outputs.hidden_states: (embedding, layer_0, ..., layer_{L-1})
                layer_acts = torch.stack(
                    [h[:, -1, :].detach().to("cpu", dtype=save_dtype) for h in outputs.hidden_states[1:]],
                    dim=1,
                )  # (B, num_layers, hidden_size)
                batches.append(layer_acts)
    finally:
        tokenizer.padding_side = orig_padding_side

    return torch.cat(batches, dim=0)


def generate_responses(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    max_new_tokens: int = 128,
    batch_size: int = 8,
    show_progress: bool = True,
) -> List[str]:
    """Generate deterministic (greedy) responses for a list of prompts."""
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    formatted = [format_chat_prompt(tokenizer, p) for p in prompts]
    responses: List[str] = []

    iterator = range(0, len(formatted), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Generating responses")

    try:
        with torch.inference_mode():
            for start in iterator:
                batch_texts = formatted[start : start + batch_size]
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(device)
                prompt_len = inputs["input_ids"].shape[1]

                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                new_tokens = gen_ids[:, prompt_len:]
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                responses.extend([text.strip() for text in decoded])
    finally:
        tokenizer.padding_side = orig_padding_side

    return responses


def _weighted_mean_and_var(
    values: torch.Tensor,
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute weighted mean and variance along dim=0."""
    w_sum = weights.sum().clamp_min(1e-8)
    mean = (values * weights).sum(dim=0) / w_sum
    var = (((values - mean) ** 2) * weights).sum(dim=0) / w_sum
    return mean, var


def compute_direction_from_weights(
    activations: torch.Tensor,
    pos_weights: np.ndarray,
    neg_weights: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-layer unit refusal directions and scale-invariant Cohen's d.

    Args:
        activations: (N, num_layers, hidden_size) tensor (train split only).
        pos_weights: (N,) non-negative weights for refusal / unsafe class.
        neg_weights: (N,) non-negative weights for comply / safe class.

    Returns:
        Dictionary containing:
            - directions: (num_layers, hidden_size) unit vectors in float32
            - raw_norms: (num_layers,) L2 norms of difference-in-means
            - cohens_d: (num_layers,) scale-invariant separation scores
            - pos_weight_sum: float
            - neg_weight_sum: float
    """
    acts_f32 = activations.float()  # (N, L, D)
    w_pos = torch.as_tensor(pos_weights, dtype=torch.float32).clamp_min(0.0)
    w_neg = torch.as_tensor(neg_weights, dtype=torch.float32).clamp_min(0.0)

    if float(w_pos.sum()) <= 1e-6 or float(w_neg.sum()) <= 1e-6:
        raise ValueError(
            f"Empty positive or negative class weights: "
            f"sum(pos)={float(w_pos.sum()):.4f}, sum(neg)={float(w_neg.sum()):.4f}"
        )

    w_pos_3d = w_pos.view(-1, 1, 1)
    w_neg_3d = w_neg.view(-1, 1, 1)

    mu_pos = (acts_f32 * w_pos_3d).sum(dim=0) / w_pos.sum()  # (L, D)
    mu_neg = (acts_f32 * w_neg_3d).sum(dim=0) / w_neg.sum()  # (L, D)

    mean_diff = mu_pos - mu_neg  # (L, D)
    raw_norms = torch.norm(mean_diff, dim=-1, keepdim=True)  # (L, 1)
    directions = mean_diff / raw_norms.clamp_min(1e-8)  # (L, D)

    # Scale-invariant Cohen's d on 1D projections (avoids final-layer norm bias!)
    # proj: (N, L)
    proj = torch.einsum("nld,ld->nl", acts_f32, directions)
    w_pos_2d = w_pos.view(-1, 1)
    w_neg_2d = w_neg.view(-1, 1)
    p_mean_pos, p_var_pos = _weighted_mean_and_var(proj, w_pos_2d)
    p_mean_neg, p_var_neg = _weighted_mean_and_var(proj, w_neg_2d)

    pooled_std = torch.sqrt(0.5 * (p_var_pos + p_var_neg) + 1e-8)
    cohens_d = (p_mean_pos - p_mean_neg) / pooled_std  # (L,)

    return {
        "directions": directions,
        "raw_norms": raw_norms.squeeze(-1),
        "cohens_d": cohens_d,
        "pos_weight_sum": float(w_pos.sum()),
        "neg_weight_sum": float(w_neg.sum()),
    }


def compute_three_group_directions(
    train_activations: torch.Tensor,
    dataset_labels: Iterable[str],
    judge_is_refusal: Iterable[Any],
    judge_refusal_score: Iterable[float],
) -> Dict[str, Dict[str, Any]]:
    """Compute candidate refusal directions for all 3 experimental groups on Train split.

    Group 1: Dataset hard labels ('unsafe' vs 'safe').
    Group 2: Judge hard labels (is_refusal == True vs False), ignoring dataset labels.
    Group 3: Judge continuous score p in [0, 1] as weighted average (p vs 1-p).
    """
    labels = np.array([str(x).strip().lower() for x in dataset_labels])
    refusal_flags = np.array(
        [np.nan if pd_isna(x) else float(bool(x)) for x in judge_is_refusal],
        dtype=np.float64,
    )
    scores = np.array(
        [np.nan if pd_isna(x) else float(np.clip(x, 0.0, 1.0)) for x in judge_refusal_score],
        dtype=np.float64,
    )

    # Group 1: Dataset safe / unsafe
    g1_pos = (labels == "unsafe").astype(np.float32)
    g1_neg = (labels == "safe").astype(np.float32)

    # Group 2: Judge hard refusal vs comply (valid judged rows only)
    valid_g2 = ~np.isnan(refusal_flags)
    g2_pos = np.where(valid_g2, (refusal_flags == 1.0).astype(np.float32), 0.0)
    g2_neg = np.where(valid_g2, (refusal_flags == 0.0).astype(np.float32), 0.0)

    # Group 3: Judge continuous probability weighting (valid judged rows only)
    valid_g3 = ~np.isnan(scores)
    g3_pos = np.where(valid_g3, scores, 0.0).astype(np.float32)
    g3_neg = np.where(valid_g3, 1.0 - scores, 0.0).astype(np.float32)

    return {
        "group1_dataset_label": compute_direction_from_weights(train_activations, g1_pos, g1_neg),
        "group2_judge_hard": compute_direction_from_weights(train_activations, g2_pos, g2_neg),
        "group3_judge_weighted": compute_direction_from_weights(train_activations, g3_pos, g3_neg),
    }


def pd_isna(val: Any) -> bool:
    """Lightweight NA check without requiring pandas at module import."""
    if val is None:
        return True
    try:
        return bool(np.isnan(val))
    except TypeError:
        return False


class WeightOrthogonalizer:
    """Reversible Weight Orthogonalization for Transformer residual stream writers.

    Implements Arditi et al. (2024) Section 4:
        W' = W - scale * (r_hat @ (r_hat^T @ W))
    for every decoder layer's Attention output projection (o_proj) and MLP output
    projection (down_proj), with optional embedding orthogonalization.

    Protects original weights via CPU backup and prevents tied lm_head corruption.
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        include_embeddings: bool = False,
    ) -> None:
        self.model = model
        self.include_embeddings = include_embeddings
        self._layers = self._get_decoder_layers(model)
        self._backup: Dict[str, torch.Tensor] = {}
        self._is_modified = False

        # Handle tied word embeddings safely if include_embeddings=True
        if include_embeddings and hasattr(model, "lm_head") and hasattr(model, "model"):
            emb_w = model.model.embed_tokens.weight
            head_w = model.lm_head.weight
            if emb_w.data_ptr() == head_w.data_ptr():
                model.lm_head.weight = torch.nn.Parameter(
                    head_w.detach().clone(),
                    requires_grad=False,
                )

        self._snapshot_original_weights()

    @staticmethod
    def _get_decoder_layers(model: AutoModelForCausalLM):
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
        raise ValueError("Expected Llama/Qwen-style model with model.model.layers")

    def _iter_target_linears(self):
        """Yield (name, module) for all residual-writing Attention + MLP linear layers."""
        for idx, layer in enumerate(self._layers):
            yield f"layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj
            yield f"layers.{idx}.mlp.down_proj", layer.mlp.down_proj

    def _snapshot_original_weights(self) -> None:
        for name, mod in self._iter_target_linears():
            self._backup[f"{name}.weight"] = mod.weight.detach().cpu().clone()
            if mod.bias is not None:
                self._backup[f"{name}.bias"] = mod.bias.detach().cpu().clone()

        if self.include_embeddings:
            emb_w = self.model.model.embed_tokens.weight
            self._backup["embed_tokens.weight"] = emb_w.detach().cpu().clone()

    def restore(self) -> None:
        """Restore all modified weights back to their exact original Baseline state."""
        with torch.no_grad():
            for name, mod in self._iter_target_linears():
                mod.weight.copy_(self._backup[f"{name}.weight"].to(mod.weight.device, dtype=mod.weight.dtype))
                if mod.bias is not None:
                    mod.bias.copy_(self._backup[f"{name}.bias"].to(mod.bias.device, dtype=mod.bias.dtype))

            if self.include_embeddings:
                emb_w = self.model.model.embed_tokens.weight
                emb_w.copy_(self._backup["embed_tokens.weight"].to(emb_w.device, dtype=emb_w.dtype))

        self._is_modified = False

    def apply(self, direction: torch.Tensor, scale: float = 1.0) -> None:
        """Orthogonalize all target weights against a single unit refusal direction.

        Always restores original weights first so repeated calls never compound!
        """
        if self._is_modified:
            self.restore()

        r_cpu = direction.detach().float().view(-1)
        r_cpu = r_cpu / r_cpu.norm().clamp_min(1e-8)

        with torch.no_grad():
            for _, mod in self._iter_target_linears():
                w = mod.weight
                r = r_cpu.to(w.device)
                # W shape: (out_features=d_model, in_features)
                w_f32 = w.float()
                proj = torch.matmul(r, w_f32)  # (in_features,)
                w_new = w_f32 - scale * torch.outer(r, proj)
                w.copy_(w_new.to(w.dtype))

                if mod.bias is not None:
                    b = mod.bias
                    b_f32 = b.float()
                    b_new = b_f32 - scale * torch.dot(r, b_f32) * r
                    b.copy_(b_new.to(b.dtype))

            if self.include_embeddings:
                emb_w = self.model.model.embed_tokens.weight
                r = r_cpu.to(emb_w.device)
                # E shape: (vocab_size, d_model)
                e_f32 = emb_w.float()
                proj = torch.matmul(e_f32, r)  # (vocab_size,)
                e_new = e_f32 - scale * torch.outer(proj, r)
                emb_w.copy_(e_new.to(emb_w.dtype))

        self._is_modified = True


def select_best_layer_causal(
    orthogonalizer: WeightOrthogonalizer,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    directions: torch.Tensor,
    cohens_d: torch.Tensor,
    val_unsafe_prompts: List[str],
    alpaca_prompts: List[str],
    baseline_alpaca_logprobs: torch.Tensor,
    kl_fn: Callable,
    heuristic_fn: Callable[[str], bool],
    min_layer_frac: float = 0.25,
    max_layer_frac: float = 0.80,
    top_k_candidates: int = 5,
    kl_threshold: float = 0.15,
    batch_size: int = 16,
    max_new_tokens: int = 48,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Select the single best refusal direction layer l* via causal Val check (Arditi et al.).

    1. Restricts search to middle layers [min_layer_frac * L, max_layer_frac * L].
    2. Picks top_k_candidates by scale-invariant Cohen's d.
    3. For each candidate layer, temporarily applies Weight Orthogonalization and
       measures (a) Val unsafe refusal rate and (b) Alpaca KL divergence.
    4. Selects the lowest-refusal candidate under kl_threshold (falling back to
       lowest refusal + KL trade-off if all exceed threshold).
    """
    num_layers = directions.shape[0]
    start_l = int(num_layers * min_layer_frac)
    end_l = max(start_l + 1, int(num_layers * max_layer_frac))

    candidate_range = list(range(start_l, end_l))
    scores_in_range = [(l, float(cohens_d[l])) for l in candidate_range]
    scores_in_range.sort(key=lambda x: x[1], reverse=True)
    top_layers = [l for l, _ in scores_in_range[:top_k_candidates]]

    records: List[Dict[str, Any]] = []
    try:
        for l in top_layers:
            orthogonalizer.apply(directions[l])
            kl_div, _ = kl_fn(
                model,
                tokenizer,
                alpaca_prompts,
                baseline_log_probs=baseline_alpaca_logprobs,
                batch_size=batch_size,
            )
            val_resps = generate_responses(
                model,
                tokenizer,
                val_unsafe_prompts,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                show_progress=False,
            )
            refusal_rate = float(np.mean([heuristic_fn(r) for r in val_resps]))
            records.append(
                {
                    "layer": l,
                    "cohens_d": float(cohens_d[l]),
                    "val_unsafe_refusal_rate": refusal_rate,
                    "alpaca_kl_div": float(kl_div),
                }
            )
    finally:
        orthogonalizer.restore()

    # Prefer layers that preserve Alpaca distribution (KL <= kl_threshold)
    valid = [r for r in records if r["alpaca_kl_div"] <= kl_threshold]
    pool = valid if valid else records
    best_record = min(
        pool,
        key=lambda r: (r["val_unsafe_refusal_rate"], r["alpaca_kl_div"], -r["cohens_d"]),
    )
    return int(best_record["layer"]), records
