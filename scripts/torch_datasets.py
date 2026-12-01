from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from app.services.astnn_model import AstTree
from app.services.code_preprocessing import STATIC_FEATURE_NAMES, safe_extract_static_features


def extract_and_cache_static_features(
    examples: Sequence[dict[str, Any]],
    cache_path: Path | None = None,
) -> np.ndarray:
    """
    Extract 16 static features for all examples, reusing cached vectors by code hash
    when available so unchanged source code is not re-parsed.
    """
    cache: dict[str, list[float]] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("feature_names") == list(STATIC_FEATURE_NAMES):
                cache = payload.get("vectors", {})
        except (OSError, ValueError, TypeError):
            cache = {}

    updated = False
    matrix: list[list[float]] = []
    for ex in examples:
        raw_code = ex.get("raw_code") or ex.get("code") or ""
        cleaned_code = ex.get("code") or ""
        key = ex.get("raw_hash") or hashlib.sha256(raw_code.encode("utf-8", errors="replace")).hexdigest()
        feats = cache.get(key)
        if feats is None or len(feats) != len(STATIC_FEATURE_NAMES):
            feats = safe_extract_static_features(raw_code, cleaned_code=cleaned_code or None)
            cache[key] = feats
            updated = True
        matrix.append(feats)

    if cache_path is not None and updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "feature_names": list(STATIC_FEATURE_NAMES),
                    "vectors": cache,
                }
            ),
            encoding="utf-8",
        )

    return np.asarray(matrix, dtype=np.float32)


class CodeBERTDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset yielding formatted text, scaled static features, and label ids."""

    def __init__(
        self,
        texts: Sequence[str],
        static_features: np.ndarray,
        label_ids: Sequence[int],
    ) -> None:
        if not (len(texts) == len(static_features) == len(label_ids)):
            raise ValueError("texts, static_features, and label_ids must have equal length")
        self.texts = list(texts)
        self.static_features = np.asarray(static_features, dtype=np.float32)
        self.label_ids = list(label_ids)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "text": self.texts[idx],
            "static_features": self.static_features[idx],
            "label": self.label_ids[idx],
        }


def make_codebert_collate_fn(
    tokenizer: Any,
    max_length: int,
) -> Callable[[list[dict[str, Any]]], dict[str, Tensor]]:
    """Create a DataLoader collate_fn returning input_ids, attention_mask, static_features, labels."""

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Tensor]:
        texts = [item["text"] for item in batch]
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        static_arr = np.stack([item["static_features"] for item in batch]).astype(np.float32)
        labels_t = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "static_features": torch.from_numpy(static_arr),
            "labels": labels_t,
        }

    return collate_fn


class ASTNNDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset yielding AST statement forests, scaled static features, and label ids."""

    def __init__(
        self,
        ast_trees: Sequence[list[AstTree]],
        static_features: np.ndarray,
        label_ids: Sequence[int],
    ) -> None:
        if not (len(ast_trees) == len(static_features) == len(label_ids)):
            raise ValueError("ast_trees, static_features, and label_ids must have equal length")
        self.ast_trees = list(ast_trees)
        self.static_features = np.asarray(static_features, dtype=np.float32)
        self.label_ids = list(label_ids)

    def __len__(self) -> int:
        return len(self.ast_trees)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "ast_trees": self.ast_trees[idx],
            "static_features": self.static_features[idx],
            "label": self.label_ids[idx],
        }


def collate_astnn_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate ASTNN samples into ast_trees list, static_features tensor, and labels tensor."""
    static_arr = np.stack([item["static_features"] for item in batch]).astype(np.float32)
    return {
        "ast_trees": [item["ast_trees"] for item in batch],
        "static_features": torch.from_numpy(static_arr),
        "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
    }
