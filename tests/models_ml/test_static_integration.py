from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, RobertaConfig

from app.services.astnn_model import (
    ASTNN_STATIC_VERSION,
    ASTNNClassifier,
    TrainedASTNNModel,
    build_ast_vocabulary,
    create_cpp_parser,
    encode_ast,
)
from app.services.code_preprocessing import (
    STATIC_FEATURE_NAMES,
    StaticFeatureScaler,
    safe_extract_static_features,
    sanitize_static_features,
)
from app.services.codebert_model import (
    CODEBERT_STATIC_VERSION,
    CodeBERTWithStaticFeatures,
    TrainedCodeBERTModel,
)
from scripts.data_prep.torch_datasets import (
    ASTNNDataset,
    CodeBERTDataset,
    collate_astnn_batch,
    extract_and_cache_static_features,
    make_codebert_collate_fn,
)


class StaticScalerTests(unittest.TestCase):
    def test_sanitize_handles_nan_inf_and_wrong_length(self) -> None:
        raw = [float("nan"), float("inf"), float("-inf"), 5.0]
        sanitized = sanitize_static_features(raw)
        self.assertEqual(len(sanitized), len(STATIC_FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(x) for x in sanitized))
        self.assertEqual(sanitized[3], 5.0)
        self.assertEqual(sanitize_static_features(None), [0.0] * len(STATIC_FEATURE_NAMES))

    def test_scaler_fit_transform_and_save_load(self) -> None:
        train_feats = np.array(
            [
                safe_extract_static_features("int main() { return 0; }"),
                safe_extract_static_features("int main() { for(int i=0;i<10;i++){} return 0; }"),
            ],
            dtype=np.float32,
        )
        scaler = StaticFeatureScaler().fit(train_feats)
        transformed = scaler.transform(train_feats)
        self.assertEqual(transformed.shape, (2, 16))
        self.assertTrue(np.all(np.isfinite(transformed)))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scaler.json"
            scaler.save(path)
            loaded = StaticFeatureScaler.load(path)
            np.testing.assert_allclose(loaded.transform(train_feats), transformed, atol=1e-6)


class ASTNNStaticIntegrationTests(unittest.TestCase):
    def test_astnn_static_train_save_load_and_edge_cases(self) -> None:
        parser = create_cpp_parser()
        codes = [
            "int main() { int a[100]; return 0; }",
            "int main() { for (int i = 0; i < 10; ++i) {} return 0; }",
        ]
        vocab = build_ast_vocabulary(codes, parser, min_count=1)
        encoded = [encode_ast(c, vocab, parser, allow_empty=True) for c in codes]
        raw_feats = np.array([safe_extract_static_features(c) for c in codes], dtype=np.float32)
        scaler = StaticFeatureScaler().fit(raw_feats)
        scaled = scaler.transform(raw_feats)

        ds = ASTNNDataset(encoded, scaled, [0, 1])
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_astnn_batch)
        batch = next(iter(loader))

        model = ASTNNClassifier(
            len(vocab),
            class_count=2,
            hidden_size=32,
            embedding_size=32,
            static_feature_dim=len(STATIC_FEATURE_NAMES),
            mlp_hidden_size=24,
        )
        logits = model(batch["ast_trees"], static_features=batch["static_features"])
        self.assertEqual(tuple(logits.shape), (2, 2))

        # Batch containing an empty AST sample should not crash
        logits_empty = model([[], encoded[0]], static_features=batch["static_features"])
        self.assertEqual(tuple(logits_empty.shape), (2, 2))

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "astnn"
            model_dir.mkdir(parents=True)
            torch.save(model.state_dict(), model_dir / "model.pt")
            scaler.save(model_dir / "scaler.json")
            meta = {
                "model_type": "astnn",
                "model_version": ASTNN_STATIC_VERSION,
                "use_static_features": True,
                "hidden_size": 32,
                "embedding_size": 32,
                "mlp_hidden_size": 24,
                "static_feature_dim": len(STATIC_FEATURE_NAMES),
                "static_feature_names": list(STATIC_FEATURE_NAMES),
                "scaler_file": "scaler.json",
                "labels": ["accepted", "defective"],
                "vocabulary": vocab,
            }
            (model_dir / "model.json").write_text(json.dumps(meta), encoding="utf-8")

            trained = TrainedASTNNModel(model_dir, meta, torch.device("cpu"))
            single_empty = trained.predict("")
            self.assertTrue(single_empty["available"])
            self.assertEqual(single_empty["model_version"], ASTNN_STATIC_VERSION)

            batch_preds = trained.predict_batch(["int main( {", codes[1]])
            self.assertEqual(len(batch_preds), 2)

            # Incompatible version must raise ValueError
            bad_meta = dict(meta, model_version="astnn-v99-unknown")
            with self.assertRaises(ValueError):
                TrainedASTNNModel(model_dir, bad_meta, torch.device("cpu"))


class CodeBERTStaticIntegrationTests(unittest.TestCase):
    def test_codebert_static_pooling_and_checkpoint_versioning(self) -> None:
        local_tok_dir = Path("models/codebert")
        if not local_tok_dir.is_dir():
            self.skipTest("Local CodeBERT tokenizer not present in models/codebert")

        tokenizer = AutoTokenizer.from_pretrained(local_tok_dir, local_files_only=True)
        tiny_cfg = RobertaConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=130,
            pad_token_id=tokenizer.pad_token_id,
        )
        codes = ["int main() { return 0; }", "int main() { int a[5]; return a[0]; }"]
        examples = [{"code": c, "raw_code": c, "label": "accepted"} for c in codes]

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "cache.json"
            feats_1 = extract_and_cache_static_features(examples, cache_path=cache_path)
            feats_2 = extract_and_cache_static_features(examples, cache_path=cache_path)
            np.testing.assert_allclose(feats_1, feats_2)

            scaler = StaticFeatureScaler().fit(feats_1)
            scaled = scaler.transform(feats_1)

            ds = CodeBERTDataset(codes, scaled, [0, 1])
            loader = DataLoader(
                ds,
                batch_size=2,
                shuffle=False,
                collate_fn=make_codebert_collate_fn(tokenizer, max_length=64),
            )
            batch = next(iter(loader))

            for pooling in ("mean", "cls"):
                model = CodeBERTWithStaticFeatures(
                    "unused",
                    num_classes=3,
                    static_feature_dim=len(STATIC_FEATURE_NAMES),
                    pooling=pooling,
                    mlp_hidden_size=24,
                    config=tiny_cfg,
                )
                self.assertEqual(model.hidden_size, 32)
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    static_features=batch["static_features"],
                    labels=batch["labels"],
                )
                self.assertEqual(tuple(out["logits"].shape), (2, 3))
                self.assertIn("loss", out)

            model_dir = Path(tmp) / "codebert_static"
            model.save_checkpoint(model_dir)
            tokenizer.save_pretrained(model_dir)
            scaler.save(model_dir / "scaler.json")
            meta = {
                "model_type": "codebert",
                "model_version": CODEBERT_STATIC_VERSION,
                "use_static_features": True,
                "pooling": "cls",
                "hidden_size": 32,
                "mlp_hidden_size": 24,
                "static_feature_dim": len(STATIC_FEATURE_NAMES),
                "static_feature_names": list(STATIC_FEATURE_NAMES),
                "scaler_file": "scaler.json",
                "labels": ["accepted", "runtime_or_tle", "wrong_answer"],
                "max_length": 64,
            }
            (model_dir / "model.json").write_text(json.dumps(meta), encoding="utf-8")

            trained = TrainedCodeBERTModel(model_dir, meta, torch.device("cpu"))
            self.assertTrue(trained.predict("")["available"])
            self.assertEqual(len(trained.predict_batch(["int main(){", codes[0]])), 2)

            # Missing scaler must raise FileNotFoundError
            (model_dir / "scaler.json").unlink()
            with self.assertRaises(FileNotFoundError):
                TrainedCodeBERTModel(model_dir, meta, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
