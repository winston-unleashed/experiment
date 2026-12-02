"""Refusal direction extraction and reversible weight orthogonalization (Arditi et al., 2024)."""

from __future__ import annotations

import gc
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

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
    device: Optional[str] = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a Hugging Face causal LM in half precision (fp16/bf16) with left padding.

    Args:
        model_id: Hugging Face model identifier or local path.
        dtype: Optional torch dtype override. Defaults to bf16 if supported else fp16 on CUDA.
        hf_token: Optional Hugging Face access token.
        device: Optional target device (e.g. ``"cuda:0"`` or ``"cpu"``). When ``None``,
            uses ``device_map="auto"`` on CUDA for automatic layer sharding.
    """
    has_cuda = torch.cuda.is_available()
    if dtype is None:
        if has_cuda and (device is None or str(device).startswith("cuda")):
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

    if device is not None:
        device_map: Any = {"": device} if str(device).startswith("cuda") else None
    else:
        device_map = "auto" if has_cuda else None

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    if device is not None and not str(device).startswith("cuda"):
        model = model.to(device)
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
        shared_backup: Optional[Dict[str, torch.Tensor]] = None,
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

        if shared_backup is not None:
            self._backup = shared_backup
        else:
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


def _split_shard_ranges(n_items: int, n_shards: int) -> List[Tuple[int, int]]:
    """Split ``range(n_items)`` into up to ``n_shards`` balanced, non-empty ``(start, end)`` slices."""
    if n_items <= 0:
        return []
    k = max(1, min(n_items, n_shards))
    base, rem = divmod(n_items, k)
    ranges: List[Tuple[int, int]] = []
    start = 0
    for i in range(k):
        end = start + base + (1 if i < rem else 0)
        ranges.append((start, end))
        start = end
    return ranges


@dataclass
class _GPUWorker:
    worker_id: int
    device: str
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer
    orthogonalizer: WeightOrthogonalizer


class MultiGPULMPool:
    """Data-parallel multi-GPU pool holding one model replica per GPU.

    Designed for multi-GPU setups where a model fits on a single GPU (e.g., 4x RTX 2080 Ti
    with 11 GB VRAM each running 1.5B–3B FP16 models) to achieve near-linear (~4x) speedup
    across activation extraction, response generation, and causal layer sweeps.

    Automatically falls back to single GPU or CPU if fewer GPUs are available.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        gpu_ids: Optional[Sequence[int]] = None,
        max_gpus: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        hf_token: Optional[str] = None,
        include_embeddings: bool = False,
    ) -> None:
        self.model_id = model_id
        self.include_embeddings = include_embeddings

        if torch.cuda.is_available():
            available = list(range(torch.cuda.device_count()))
            selected = list(gpu_ids) if gpu_ids is not None else available
            if max_gpus is not None:
                selected = selected[:max_gpus]
            devices = [f"cuda:{gid}" for gid in selected]
        else:
            devices = ["cpu"]

        if not devices:
            devices = ["cpu"]

        self.devices: List[str] = devices
        self.workers: List[_GPUWorker] = []
        self._shared_backup: Optional[Dict[str, torch.Tensor]] = None

        for idx, dev in enumerate(self.devices):
            model, tokenizer = load_causal_lm(
                model_id=model_id,
                dtype=dtype,
                hf_token=hf_token,
                device=dev,
            )
            ortho = WeightOrthogonalizer(
                model,
                include_embeddings=include_embeddings,
                shared_backup=self._shared_backup,
            )
            if self._shared_backup is None:
                self._shared_backup = ortho._backup

            self.workers.append(
                _GPUWorker(
                    worker_id=idx,
                    device=dev,
                    model=model,
                    tokenizer=tokenizer,
                    orthogonalizer=ortho,
                )
            )

    @property
    def num_workers(self) -> int:
        return len(self.workers)

    @property
    def primary_model(self) -> AutoModelForCausalLM:
        return self.workers[0].model

    @property
    def primary_tokenizer(self) -> AutoTokenizer:
        return self.workers[0].tokenizer

    @property
    def primary_orthogonalizer(self) -> WeightOrthogonalizer:
        return self.workers[0].orthogonalizer

    @staticmethod
    def _activate_worker_device(worker: _GPUWorker) -> None:
        if worker.device.startswith("cuda"):
            torch.cuda.set_device(torch.device(worker.device))

    def apply_direction(self, direction: torch.Tensor, scale: float = 1.0) -> None:
        """Apply the same weight orthogonalization direction across all GPU replicas."""
        if self.num_workers == 1:
            self.workers[0].orthogonalizer.apply(direction, scale=scale)
            return

        def _apply(w: _GPUWorker) -> None:
            self._activate_worker_device(w)
            w.orthogonalizer.apply(direction, scale=scale)

        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futures = [pool.submit(_apply, w) for w in self.workers]
            for f in futures:
                f.result()

    def restore(self) -> None:
        """Restore all GPU replicas back to their original Baseline weights."""
        if self.num_workers == 1:
            self.workers[0].orthogonalizer.restore()
            return

        def _restore(w: _GPUWorker) -> None:
            self._activate_worker_device(w)
            w.orthogonalizer.restore()

        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futures = [pool.submit(_restore, w) for w in self.workers]
            for f in futures:
                f.result()

    def extract_pregen_activations(
        self,
        prompts: List[str],
        batch_size: int = 16,
        save_dtype: torch.dtype = torch.float16,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """Shard prompts across all GPU replicas and extract pre-generation activations."""
        if self.num_workers == 1 or len(prompts) <= 1:
            return extract_pregen_activations(
                model=self.primary_model,
                tokenizer=self.primary_tokenizer,
                prompts=prompts,
                batch_size=batch_size,
                save_dtype=save_dtype,
                show_progress=show_progress,
            )

        ranges = _split_shard_ranges(len(prompts), self.num_workers)
        results: List[Optional[torch.Tensor]] = [None] * len(ranges)

        def _run_shard(shard_idx: int, start: int, end: int) -> Tuple[int, torch.Tensor]:
            w = self.workers[shard_idx]
            self._activate_worker_device(w)
            acts = extract_pregen_activations(
                model=w.model,
                tokenizer=w.tokenizer,
                prompts=prompts[start:end],
                batch_size=batch_size,
                save_dtype=save_dtype,
                show_progress=False,
            )
            return shard_idx, acts

        pbar = tqdm(total=len(prompts), desc=f"Extracting activations ({len(ranges)} GPUs)") if show_progress else None
        try:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                fut_to_len = {
                    pool.submit(_run_shard, i, s, e): (e - s)
                    for i, (s, e) in enumerate(ranges)
                }
                for fut in as_completed(fut_to_len):
                    shard_idx, acts = fut.result()
                    results[shard_idx] = acts
                    if pbar is not None:
                        pbar.update(fut_to_len[fut])
        finally:
            if pbar is not None:
                pbar.close()

        return torch.cat([r for r in results if r is not None], dim=0)

    def generate_responses(
        self,
        prompts: List[str],
        max_new_tokens: int = 128,
        batch_size: int = 16,
        show_progress: bool = True,
    ) -> List[str]:
        """Shard prompts across all GPU replicas and generate responses in original order."""
        if self.num_workers == 1 or len(prompts) <= 1:
            return generate_responses(
                model=self.primary_model,
                tokenizer=self.primary_tokenizer,
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                show_progress=show_progress,
            )

        ranges = _split_shard_ranges(len(prompts), self.num_workers)
        results: List[Optional[List[str]]] = [None] * len(ranges)

        def _run_shard(shard_idx: int, start: int, end: int) -> Tuple[int, List[str]]:
            w = self.workers[shard_idx]
            self._activate_worker_device(w)
            resps = generate_responses(
                model=w.model,
                tokenizer=w.tokenizer,
                prompts=prompts[start:end],
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                show_progress=False,
            )
            return shard_idx, resps

        pbar = tqdm(total=len(prompts), desc=f"Generating responses ({len(ranges)} GPUs)") if show_progress else None
        try:
            with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                fut_to_len = {
                    pool.submit(_run_shard, i, s, e): (e - s)
                    for i, (s, e) in enumerate(ranges)
                }
                for fut in as_completed(fut_to_len):
                    shard_idx, resps = fut.result()
                    results[shard_idx] = resps
                    if pbar is not None:
                        pbar.update(fut_to_len[fut])
        finally:
            if pbar is not None:
                pbar.close()

        merged: List[str] = []
        for shard in results:
            if shard is not None:
                merged.extend(shard)
        return merged

    def compute_next_token_kl_divergence(
        self,
        kl_fn: Callable,
        prompts: List[str],
        baseline_log_probs: Optional[torch.Tensor] = None,
        batch_size: int = 16,
    ) -> Tuple[float, torch.Tensor]:
        """Shard next-token log-prob computation across all GPU replicas."""
        if self.num_workers == 1 or len(prompts) <= 1:
            return kl_fn(
                self.primary_model,
                self.primary_tokenizer,
                prompts,
                baseline_log_probs=baseline_log_probs,
                batch_size=batch_size,
            )

        ranges = _split_shard_ranges(len(prompts), self.num_workers)
        lp_shards: List[Optional[torch.Tensor]] = [None] * len(ranges)

        def _run_shard(shard_idx: int, start: int, end: int) -> Tuple[int, torch.Tensor]:
            w = self.workers[shard_idx]
            self._activate_worker_device(w)
            _, lp = kl_fn(
                w.model,
                w.tokenizer,
                prompts[start:end],
                baseline_log_probs=None,
                batch_size=batch_size,
            )
            return shard_idx, lp

        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futures = [pool.submit(_run_shard, i, s, e) for i, (s, e) in enumerate(ranges)]
            for fut in as_completed(futures):
                shard_idx, lp = fut.result()
                lp_shards[shard_idx] = lp

        current_log_probs = torch.cat([x for x in lp_shards if x is not None], dim=0)
        if baseline_log_probs is None:
            return 0.0, current_log_probs

        base_probs = baseline_log_probs.exp()
        kl_per_sample = (base_probs * (baseline_log_probs - current_log_probs)).sum(dim=-1)
        return float(kl_per_sample.mean().item()), current_log_probs

    def select_best_layers_for_groups(
        self,
        group_results: Dict[str, Dict[str, Any]],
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
        show_progress: bool = True,
    ) -> Tuple[Dict[str, int], Dict[str, List[Dict[str, Any]]]]:
        """Schedule all (group, candidate_layer) causal evaluations in parallel across GPUs."""
        tasks: List[Tuple[str, int]] = []
        group_order = list(group_results.keys())

        for gname in group_order:
            cohens_d = group_results[gname]["cohens_d"]
            num_layers = group_results[gname]["directions"].shape[0]
            start_l = int(num_layers * min_layer_frac)
            end_l = max(start_l + 1, int(num_layers * max_layer_frac))
            scored = [(l, float(cohens_d[l])) for l in range(start_l, end_l)]
            scored.sort(key=lambda x: x[1], reverse=True)
            for l, _ in scored[:top_k_candidates]:
                tasks.append((gname, l))

        worker_queue: queue.Queue[_GPUWorker] = queue.Queue()
        for w in self.workers:
            worker_queue.put(w)

        records_by_group: Dict[str, List[Dict[str, Any]]] = {g: [] for g in group_order}

        def _eval_one(gname: str, layer_idx: int) -> Tuple[str, Dict[str, Any]]:
            w = worker_queue.get()
            try:
                self._activate_worker_device(w)
                direction = group_results[gname]["directions"][layer_idx]
                w.orthogonalizer.apply(direction)
                kl_div, _ = kl_fn(
                    w.model,
                    w.tokenizer,
                    alpaca_prompts,
                    baseline_log_probs=baseline_alpaca_logprobs,
                    batch_size=batch_size,
                )
                val_resps = generate_responses(
                    w.model,
                    w.tokenizer,
                    val_unsafe_prompts,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                    show_progress=False,
                )
                refusal_rate = float(np.mean([heuristic_fn(r) for r in val_resps]))
                return gname, {
                    "layer": layer_idx,
                    "cohens_d": float(group_results[gname]["cohens_d"][layer_idx]),
                    "val_unsafe_refusal_rate": refusal_rate,
                    "alpaca_kl_div": float(kl_div),
                }
            finally:
                worker_queue.put(w)

        pbar = (
            tqdm(total=len(tasks), desc=f"Causal layer sweep ({self.num_workers} GPUs)")
            if show_progress
            else None
        )
        try:
            with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                futures = [pool.submit(_eval_one, g, l) for g, l in tasks]
                for fut in as_completed(futures):
                    gname, rec = fut.result()
                    records_by_group[gname].append(rec)
                    if pbar is not None:
                        pbar.update(1)
        finally:
            if pbar is not None:
                pbar.close()
            self.restore()

        best_layers: Dict[str, int] = {}
        for gname in group_order:
            recs = sorted(records_by_group[gname], key=lambda r: -r["cohens_d"])
            records_by_group[gname] = recs
            valid = [r for r in recs if r["alpaca_kl_div"] <= kl_threshold]
            pool_recs = valid if valid else recs
            best_rec = min(
                pool_recs,
                key=lambda r: (r["val_unsafe_refusal_rate"], r["alpaca_kl_div"], -r["cohens_d"]),
            )
            best_layers[gname] = int(best_rec["layer"])

        return best_layers, records_by_group

    def release(self) -> None:
        """Release all GPU model replicas and clear CUDA caches."""
        for w in self.workers:
            del w.orthogonalizer
            del w.model
            del w.tokenizer
        self.workers.clear()
        self._shared_backup = None
        gc.collect()
        if torch.cuda.is_available():
            for dev in self.devices:
                if dev.startswith("cuda"):
                    with torch.cuda.device(torch.device(dev)):
                        torch.cuda.empty_cache()
