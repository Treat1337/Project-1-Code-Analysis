from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from app.services.code_preprocessing import (
    STATIC_FEATURE_NAMES,
    StaticFeatureScaler,
    safe_extract_static_features,
)
from scripts.codenet_dataset import format_model_text

CODEBERT_MODEL = "microsoft/codebert-base"
CODEBERT_BASELINE_VERSION = "codebert-v1-baseline"
CODEBERT_STATIC_VERSION = "codebert-v2-static"
VALID_POOLING_MODES = ("mean", "cls")


class CodeBERTWithStaticFeatures(nn.Module):
    """CodeBERT backbone + pooled hidden states concatenated with scaled 16 static features."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        num_classes: int,
        static_feature_dim: int = len(STATIC_FEATURE_NAMES),
        pooling: str = "mean",
        mlp_hidden_size: int = 256,
        dropout: float = 0.2,
        config: Any | None = None,
    ) -> None:
        super().__init__()
        if pooling not in VALID_POOLING_MODES:
            raise ValueError(f"pooling must be one of {VALID_POOLING_MODES}, got '{pooling}'")
        self.pooling = pooling
        self.num_classes = int(num_classes)
        self.static_feature_dim = int(static_feature_dim)
        self.mlp_hidden_size = int(mlp_hidden_size)

        if config is not None:
            self.encoder = AutoModel.from_config(config)
        else:
            self.encoder = AutoModel.from_pretrained(model_name_or_path)

        hidden_size = int(self.encoder.config.hidden_size)
        self.hidden_size = hidden_size
        combined_dim = hidden_size + self.static_feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, self.mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.mlp_hidden_size, self.num_classes),
        )

    def pool_hidden_states(self, last_hidden_state: Tensor, attention_mask: Tensor) -> Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0, :]
        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        static_features: Tensor,
        labels: Tensor | None = None,
    ) -> dict[str, Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        code_vec = self.pool_hidden_states(outputs.last_hidden_state, attention_mask)
        static_vec = static_features.to(device=code_vec.device, dtype=code_vec.dtype)
        if static_vec.ndim == 1:
            static_vec = static_vec.unsqueeze(0)
        if static_vec.shape != (code_vec.shape[0], self.static_feature_dim):
            raise ValueError(
                f"Expected static_features shape {(code_vec.shape[0], self.static_feature_dim)}, "
                f"got {tuple(static_vec.shape)}"
            )
        combined = torch.cat([code_vec, static_vec], dim=-1)
        logits = self.classifier(combined)
        result: dict[str, Tensor] = {"logits": logits}
        if labels is not None:
            result["loss"] = nn.functional.cross_entropy(logits, labels)
        return result

    def save_checkpoint(self, save_dir: Path) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(save_dir)
        torch.save(self.state_dict(), save_dir / "model_static.pt")

    @classmethod
    def load_checkpoint(
        cls,
        model_dir: Path,
        metadata: dict[str, Any],
        device: torch.device,
    ) -> "CodeBERTWithStaticFeatures":
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        instance = cls(
            model_dir,
            num_classes=len(metadata["labels"]),
            static_feature_dim=int(metadata.get("static_feature_dim", len(STATIC_FEATURE_NAMES))),
            pooling=str(metadata.get("pooling", "mean")),
            mlp_hidden_size=int(metadata.get("mlp_hidden_size", 256)),
            config=config,
        )
        state_path = model_dir / "model_static.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Static CodeBERT weights not found at {state_path}")
        try:
            state = torch.load(state_path, map_location=device, weights_only=True)
            instance.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                f"Failed to load CodeBERT static checkpoint from {model_dir}: {exc}"
            ) from exc
        instance.to(device)
        instance.eval()
        return instance


class TrainedCodeBERTModel:
    def __init__(self, model_dir: Path, metadata: dict[str, Any], device: torch.device) -> None:
        self.device = device
        self.labels: list[str] = metadata["labels"]
        self.max_length = int(metadata["max_length"])
        self.use_static_features = bool(metadata.get("use_static_features", False))
        self.model_version = str(
            metadata.get(
                "model_version",
                CODEBERT_STATIC_VERSION if self.use_static_features else CODEBERT_BASELINE_VERSION,
            )
        )
        if self.model_version not in {CODEBERT_BASELINE_VERSION, CODEBERT_STATIC_VERSION}:
            raise ValueError(
                f"Incompatible CodeBERT checkpoint version '{self.model_version}'. "
                f"Supported: {CODEBERT_BASELINE_VERSION}, {CODEBERT_STATIC_VERSION}."
            )
        if self.model_version == CODEBERT_STATIC_VERSION:
            self.use_static_features = True

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.scaler: StaticFeatureScaler | None = None

        if self.use_static_features:
            expected_names = metadata.get("static_feature_names", list(STATIC_FEATURE_NAMES))
            if list(expected_names) != list(STATIC_FEATURE_NAMES):
                raise ValueError(
                    f"Checkpoint static_feature_names mismatch: {expected_names} != {list(STATIC_FEATURE_NAMES)}"
                )
            scaler_name = str(metadata.get("scaler_file", "scaler.json"))
            scaler_path = model_dir / scaler_name
            if not scaler_path.is_file():
                raise FileNotFoundError(
                    f"CodeBERT static-feature checkpoint requires scaler at {scaler_path}"
                )
            self.scaler = StaticFeatureScaler.load(scaler_path)
            self.model: nn.Module = CodeBERTWithStaticFeatures.load_checkpoint(
                model_dir, metadata, device
            )
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_dir, local_files_only=True
            )
            self.model.to(device)
            self.model.eval()

    def predict_batch(
        self,
        codes: list[str],
        compiler_messages: list[str] | None = None,
        problem_descriptions: list[str] | None = None,
        sample_inputs: list[str] | None = None,
        sample_outputs: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not codes:
            return []
        n = len(codes)
        cmsgs = compiler_messages or [""] * n
        descs = problem_descriptions or [""] * n
        s_ins = sample_inputs or [""] * n
        s_outs = sample_outputs or [""] * n

        texts = [
            format_model_text(
                codes[i] or "",
                cmsgs[i],
                descs[i],
                s_ins[i],
                s_outs[i],
                strip_boilerplate=True,
            )
            for i in range(n)
        ]
        with torch.no_grad():
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)
            if self.use_static_features and self.scaler is not None:
                raw_feats = [safe_extract_static_features(codes[i] or "") for i in range(n)]
                scaled = self.scaler.transform(raw_feats)
                static_tensor = torch.tensor(scaled, dtype=torch.float32, device=self.device)
                logits = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    static_features=static_tensor,
                )["logits"]
            else:
                logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)
            confidences, indices = torch.max(probabilities, dim=-1)
        return [
            {
                "available": True,
                "label": self.labels[int(idx)],
                "confidence": round(float(conf), 4),
                "model_version": self.model_version,
                "note": "Experimental prediction only; never overrides the compiler or test runner verdict.",
            }
            for conf, idx in zip(confidences.tolist(), indices.tolist())
        ]

    def predict(
        self,
        code: str,
        compiler_message: str = "",
        problem_description: str = "",
        sample_input: str = "",
        sample_output: str = "",
    ) -> dict[str, Any]:
        return self.predict_batch(
            [code],
            [compiler_message],
            [problem_description],
            [sample_input],
            [sample_output],
        )[0]
