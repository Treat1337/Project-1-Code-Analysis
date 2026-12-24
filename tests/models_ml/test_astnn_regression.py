from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from app.services.astnn_model import (
    ASTNN_BASELINE_VERSION,
    ASTNN_MAX_NODES,
    ASTNN_UNKNOWN_TOKEN,
    ASTNNClassifier,
    TrainedASTNNModel,
    build_ast_vocabulary,
    create_cpp_parser,
    encode_ast,
    extract_ast_token_sequences,
)


class ASTNNRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.parser = create_cpp_parser()
        cls.base_codes = [
            "int main() { int a = 1; return a; }",
            "int main() { for (int i = 0; i < 3; ++i) { a += i; } return 0; }",
        ]
        cls.vocab = build_ast_vocabulary(cls.base_codes, cls.parser, min_count=1)

    def test_normal_ast_and_comments_and_empty_and_syntax_error(self) -> None:
        normal = encode_ast("int main() { int x = 2 + 3; return x; }", self.vocab, self.parser)
        self.assertGreater(len(normal), 0)

        with_comments = encode_ast(
            "// leading comment\nint main() { /* block */ int x = 2 + 3; return x; }\n",
            self.vocab,
            self.parser,
        )
        self.assertEqual(normal, with_comments)

        empty_allowed = encode_ast("", self.vocab, self.parser, allow_empty=True)
        self.assertEqual(empty_allowed, [])
        empty_fallback = encode_ast("", self.vocab, self.parser, allow_empty=False)
        self.assertEqual(empty_fallback, [(self.vocab[ASTNN_UNKNOWN_TOKEN], ())])

        broken = encode_ast("int main( { if (;; return ???;", self.vocab, self.parser, allow_empty=False)
        self.assertGreater(len(broken), 0)

    def test_unknown_node_type_maps_to_unk(self) -> None:
        tiny_vocab = {ASTNN_UNKNOWN_TOKEN: 0}
        trees = encode_ast("int main() { return 0; }", tiny_vocab, self.parser, allow_empty=False)
        self.assertGreater(len(trees), 0)
        self.assertEqual(trees[0][0], 0)

    def test_deeply_nested_ast_no_recursion_error(self) -> None:
        deep_expr = "int main() { int x = " + " + ".join(["1"] * 1200) + "; return x; }"
        seqs = extract_ast_token_sequences([deep_expr], self.parser)
        self.assertGreater(len(seqs[0]), 0)
        self.assertLessEqual(len(seqs[0]), ASTNN_MAX_NODES)

        trees = encode_ast(deep_expr, self.vocab, self.parser, allow_empty=False)
        self.assertGreater(len(trees), 0)

        from scripts.training.train_code_models import _deserialize_ast_trees, _serialize_ast_trees

        roundtrip = _deserialize_ast_trees(_serialize_ast_trees(trees))
        self.assertEqual(roundtrip, trees)

        model = ASTNNClassifier(len(self.vocab), 5)
        logits = model([trees])
        self.assertEqual(tuple(logits.shape), (1, 5))
        logits.sum().backward()

    def test_varying_batch_forward_backward_equivalence(self) -> None:
        codes = [
            "",
            "int main() { return 0; }",
            "int main() { int s = 0; for (int i = 0; i < 10; ++i) s += i; return s; }",
            "int main() { int x = " + " + ".join(["1"] * 600) + "; return x; }",
        ]
        batch = [encode_ast(c, self.vocab, self.parser, allow_empty=True) for c in codes]
        model = ASTNNClassifier(len(self.vocab), 3)
        model.eval()
        with torch.no_grad():
            batched_logits = model(batch)
            single_vecs = []
            for sample in batch:
                if not sample:
                    single_vecs.append(torch.zeros(model.hidden_size))
                    continue
                sv = torch.stack([model.tree_encoder.encode_tree(t)[0] for t in sample]).unsqueeze(0)
                enc, _ = model.statement_encoder(sv)
                w = torch.softmax(model.attention(enc).squeeze(-1), dim=-1)
                single_vecs.append(torch.sum(enc * w.unsqueeze(-1), dim=1).squeeze(0))
            single_logits = model.classifier(model.dropout(torch.stack(single_vecs)))
        self.assertLess((batched_logits - single_logits).abs().max().item(), 1e-5)

        model.train()
        out = model(batch)
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(model.tree_encoder.embedding.weight.grad)

    def test_checkpoint_save_resume_and_inference(self) -> None:
        labels = ["accepted", "wrong_answer"]
        model = ASTNNClassifier(len(self.vocab), len(labels))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = [encode_ast(c, self.vocab, self.parser, allow_empty=False) for c in self.base_codes]
        loss = torch.nn.functional.cross_entropy(model(batch), torch.tensor([0, 1]))
        loss.backward()
        opt.step()

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            ckpt_path = model_dir / "checkpoint_last.pt"
            torch.save(
                {
                    "epoch": 1,
                    "next_chunk": 0,
                    "model_state": model.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "vocabulary": self.vocab,
                    "classes": labels,
                },
                ckpt_path,
            )
            resumed_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            resumed_model = ASTNNClassifier(len(resumed_ckpt["vocabulary"]), len(resumed_ckpt["classes"]))
            resumed_model.load_state_dict(resumed_ckpt["model_state"])
            resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3)
            resumed_opt.load_state_dict(resumed_ckpt["optimizer_state"])

            torch.save(resumed_model.state_dict(), model_dir / "model.pt")
            meta = {
                "model_type": "astnn",
                "model_version": ASTNN_BASELINE_VERSION,
                "use_static_features": False,
                "hidden_size": model.hidden_size,
                "embedding_size": model.embedding_size,
                "labels": labels,
                "vocabulary": self.vocab,
                "unknown_token": ASTNN_UNKNOWN_TOKEN,
            }
            (model_dir / "model.json").write_text(json.dumps(meta), encoding="utf-8")

            trained = TrainedASTNNModel(model_dir, meta, torch.device("cpu"))
            preds = trained.predict_batch(self.base_codes)
            self.assertEqual(len(preds), 2)
            self.assertIn(preds[0]["label"], labels)
            self.assertTrue(preds[0]["available"])


if __name__ == "__main__":
    unittest.main()
