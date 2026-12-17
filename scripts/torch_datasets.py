from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from app.services.astnn_model import AstTree, create_cpp_parser, encode_ast
from app.services.code_preprocessing import STATIC_FEATURE_NAMES, safe_extract_static_features
from app.services.problem_constraints import VALID_INPUT_MODES, format_codebert_input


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


class LazyCodeBERTDataset(Dataset[dict[str, Any]]):
    """Disk-backed PyTorch Dataset for CodeBERT that formats samples on the fly."""

    def __init__(
        self,
        disk_dataset: Any,
        indices: Sequence[int],
        static_features: np.ndarray,
        label_ids: Sequence[int],
        *,
        input_mode: str = "legacy",
        tokenizer: Any = None,
        max_length: int = 512,
        static_by_local_idx: bool = False,
    ) -> None:
        if len(indices) != len(label_ids):
            raise ValueError("indices and label_ids must have equal length")
        self.disk_dataset = disk_dataset
        self.indices = list(indices)
        self.static_features = static_features
        self.label_ids = list(label_ids)
        self.input_mode = input_mode
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.static_by_local_idx = static_by_local_idx

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_idx = self.indices[idx]
        if self.input_mode == "legacy" or self.input_mode not in VALID_INPUT_MODES:
            text = self.disk_dataset.get_formatted_text(sample_idx, strip_boilerplate=True)
        else:
            ex = self.disk_dataset.get_sample(sample_idx, include_context=True)
            text, _ = format_codebert_input(
                ex.get("raw_code") or ex["code"],
                input_mode=self.input_mode,
                problem_description=ex.get("problem_description", ""),
                time_limit_ms=ex.get("time_limit_ms"),
                memory_limit_kb=ex.get("memory_limit_kb"),
                compiler_message=ex.get("compiler_message", ""),
                tokenizer=self.tokenizer,
                max_length=self.max_length,
            )
        static_idx = idx if self.static_by_local_idx else sample_idx
        return {
            "text": text,
            "static_features": np.asarray(self.static_features[static_idx], dtype=np.float32),
            "label": self.label_ids[idx],
        }


class LazyASTNNDataset(Dataset[dict[str, Any]]):
    """Disk-backed PyTorch Dataset for ASTNN that parses and encodes ASTs on the fly."""

    def __init__(
        self,
        disk_dataset: Any,
        indices: Sequence[int],
        vocabulary: dict[str, int],
        static_features: np.ndarray,
        label_ids: Sequence[int],
    ) -> None:
        if len(indices) != len(label_ids):
            raise ValueError("indices and label_ids must have equal length")
        self.disk_dataset = disk_dataset
        self.indices = list(indices)
        self.vocabulary = vocabulary
        self.static_features = static_features
        self.label_ids = list(label_ids)
        self._parser: Any = None

    @property
    def parser(self) -> Any:
        if self._parser is None:
            self._parser = create_cpp_parser()
        return self._parser

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_idx = self.indices[idx]
        code = self.disk_dataset.get_code(sample_idx)
        trees = encode_ast(code, self.vocabulary, self.parser, allow_empty=True)
        return {
            "ast_trees": trees,
            "static_features": np.asarray(self.static_features[sample_idx], dtype=np.float32),
            "label": self.label_ids[idx],
        }
