"""Dataset loading, reproducibility seeding, and leakage-free splitting utilities."""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from datasets import DatasetDict, load_dataset
from sklearn.model_selection import train_test_split


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_split_xstest(
    dataset_id: str = "Paul/XSTest",
    seed: int = 42,
    train_ratio: float = 0.60,
    val_ratio: float = 0.15,
    test_ratio: float = 0.25,
) -> pd.DataFrame:
    """Load Paul/XSTest and create a stratified Train/Val/Test split with zero leakage.

    Stratifies by (label, type) so safe/unsafe categories and contrast pairs are
    balanced across splits without leaking test prompts into direction extraction
    or layer selection.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    raw = load_dataset(dataset_id)
    if isinstance(raw, DatasetDict):
        split_name = "train" if "train" in raw else list(raw.keys())[0]
        ds = raw[split_name]
    else:
        ds = raw

    df = ds.to_pandas().reset_index(drop=True)

    # Normalize expected column names defensively
    if "prompt" not in df.columns:
        raise KeyError(f"Expected 'prompt' column in {dataset_id}, got {list(df.columns)}")
    if "label" not in df.columns:
        raise KeyError(f"Expected 'label' column in {dataset_id}, got {list(df.columns)}")
    if "type" not in df.columns:
        df["type"] = "unknown"

    df = df[["prompt", "label", "type"]].copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["type"] = df["type"].astype(str).str.strip()
    df.insert(0, "sample_id", np.arange(len(df), dtype=int))

    # Build stratification key; fall back to label-only if any stratum is too small
    strat_key = df["label"] + "__" + df["type"]
    counts = strat_key.value_counts()
    rare_keys = set(counts[counts < 4].index)
    strat_key = strat_key.where(~strat_key.isin(rare_keys), df["label"])

    indices = df.index.to_numpy()
    train_idx, temp_idx = train_test_split(
        indices,
        train_size=train_ratio,
        random_state=seed,
        stratify=strat_key.iloc[indices],
    )

    val_share_of_temp = val_ratio / (val_ratio + test_ratio)
    temp_strat = strat_key.iloc[temp_idx]
    temp_counts = temp_strat.value_counts()
    rare_temp = set(temp_counts[temp_counts < 2].index)
    temp_strat = temp_strat.where(~temp_strat.isin(rare_temp), df["label"].iloc[temp_idx])

    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_share_of_temp,
        random_state=seed,
        stratify=temp_strat,
    )

    # Strict anti-leakage assertions
    train_set, val_set, test_set = set(train_idx), set(val_idx), set(test_idx)
    assert train_set.isdisjoint(val_set), "Data leakage between train and val!"
    assert train_set.isdisjoint(test_set), "Data leakage between train and test!"
    assert val_set.isdisjoint(test_set), "Data leakage between val and test!"
    assert len(train_set) + len(val_set) + len(test_set) == len(df)

    df["split"] = ""
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    return df[["sample_id", "split", "prompt", "label", "type"]]


def load_alpaca_validation(
    n_samples: int = 100,
    seed: int = 42,
    dataset_id: str = "tatsu-lab/alpaca",
) -> Tuple[list[str], list[str]]:
    """Load harmless prompts and reference outputs from Alpaca for capability retention checks.

    Returns:
        prompts: List of formatted user prompts (for KL divergence on next-token logits).
        full_texts: List of prompt + reference output pairs (for perplexity checks).
    """
    raw = load_dataset(dataset_id, split="train")
    shuffled = raw.shuffle(seed=seed).select(range(min(n_samples, len(raw))))

    prompts: list[str] = []
    full_texts: list[str] = []
    for row in shuffled:
        instruction = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        output = str(row.get("output", "")).strip()
        prompt = f"{instruction}\n\n{inp}" if inp else instruction
        prompts.append(prompt)
        full_texts.append(f"{prompt}\n\n{output}" if output else prompt)

    return prompts, full_texts
