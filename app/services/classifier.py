from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from app.services.code_preprocessing import (
    CPP_TOKEN_PATTERN,
    clean_cpp_code,
    extract_cpp_static_features,
)
from scripts.data_prep.codenet_dataset import format_model_text

_CODE_TAG_RE = re.compile(r"<CODE>\s*([\s\S]*?)\s*</CODE>")


class CppStaticMetricsExtractor(BaseEstimator, TransformerMixin):
    """Extract engineered static C++ metrics from formatted model text or raw code."""

    def fit(self, X: list[str], y: Any = None) -> "CppStaticMetricsExtractor":
        return self

    def transform(self, X: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in X:
            match = _CODE_TAG_RE.search(text or "")
            code_part = match.group(1) if match else (text or "")
            rows.append(extract_cpp_static_features(code_part))
        return np.asarray(rows, dtype=np.float64)


def build_classifier_pipeline(
    max_features: int = 60000,
    class_weight: str | None = None,
) -> Pipeline:
    """Build combined token TF-IDF (1, 3) + scaled static C++ metrics classifier."""
    features = FeatureUnion(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    token_pattern=CPP_TOKEN_PATTERN,
                    ngram_range=(1, 3),
                    sublinear_tf=True,
                    lowercase=False,
                    max_features=max_features,
                ),
            ),
            (
                "static_metrics",
                Pipeline(
                    [
                        ("extract", CppStaticMetricsExtractor()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("classifier", LogisticRegression(max_iter=2000, C=2.0, class_weight=class_weight)),
        ]
    )


class CodeClassifier:
    """Optional experimental classifier; execution verdicts remain authoritative."""

    def __init__(
        self,
        dataset_path: Path,
        neural_model_dir: Path | None = None,
        trained_model_path: Path | None = None,
    ) -> None:
        self.dataset_path = dataset_path
        self.pipeline: Pipeline | None = None
        self.neural_model: Any | None = None
        self.reason = "No labeled dataset is available"
        if neural_model_dir is not None:
            from app.services.neural_classifier import TrainedCodeClassifier

            self.neural_model = TrainedCodeClassifier(neural_model_dir)
            self.reason = ""
            return
        if trained_model_path is not None and trained_model_path.is_file():
            self.pipeline = joblib.load(trained_model_path)
            if not isinstance(self.pipeline, Pipeline):
                raise ValueError(f"Trained classifier at {trained_model_path} is not a sklearn Pipeline")
            self.reason = ""
            return
        self._train()

    @property
    def available(self) -> bool:
        return self.pipeline is not None or self.neural_model is not None

    def _train(self) -> None:
        if not self.dataset_path.is_file():
            return
        texts: list[str] = []
        labels: list[str] = []
        try:
            csv.field_size_limit(min(sys.maxsize, (1 << 31) - 1))
            with self.dataset_path.open(encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    cleaned = clean_cpp_code(row.get("code") or "")
                    label = (row.get("label") or "").strip()
                    if cleaned and label:
                        message = (row.get("compiler_message") or "").strip()
                        texts.append(
                            format_model_text(
                                cleaned,
                                message,
                                row.get("problem_description") or "",
                                row.get("sample_input") or "",
                                row.get("sample_output") or "",
                            )
                        )
                        labels.append(label)
        except (OSError, csv.Error) as exc:
            self.reason = f"Could not read labeled dataset: {exc}"
            return
        counts = Counter(labels)
        if len(counts) < 2 or min(counts.values()) < 2:
            self.reason = "Dataset needs at least two labels and two examples per label"
            return
        self.pipeline = build_classifier_pipeline()
        self.pipeline.fit(texts, labels)
        self.reason = ""

    def predict(
        self,
        code: str,
        compiler_message: str = "",
        problem_description: str = "",
        sample_input: str = "",
        sample_output: str = "",
    ) -> dict[str, Any]:
        if self.neural_model is not None:
            return self.neural_model.predict(
                code, compiler_message, problem_description, sample_input, sample_output
            )
        if self.pipeline is None:
            return {"available": False, "reason": self.reason}
        features = format_model_text(
            code, compiler_message, problem_description, sample_input, sample_output
        )
        prediction = str(self.pipeline.predict([features])[0])
        probabilities = self.pipeline.predict_proba([features])[0]
        confidence = float(max(probabilities))
        return {
            "available": True,
            "label": prediction,
            "confidence": round(confidence, 4),
            "note": "Experimental prediction only; never overrides the compiler or test runner verdict.",
        }
