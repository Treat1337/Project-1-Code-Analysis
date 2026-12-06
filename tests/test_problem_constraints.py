from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer, RobertaConfig

from app.services.code_preprocessing import preprocess_cpp_preserving_semantics
from app.services.codebert_model import (
    CODEBERT_STATIC_VERSION,
    CodeBERTWithStaticFeatures,
    TrainedCodeBERTModel,
)
from app.services.problem_constraints import (
    extract_problem_constraints,
    format_codebert_input,
    resolve_problem_context,
)
from app.services.code_preprocessing import STATIC_FEATURE_NAMES, StaticFeatureScaler


class SemanticPreprocessingTests(unittest.TestCase):
    def test_preserves_macros_headers_typedefs_and_templates(self) -> None:
        raw = (
            "// header comment\n"
            "#include <bits/stdc++.h>\n"
            "#define ll long long\n"
            "typedef pair<int, int> pii;\n"
            "template <typename T> T sq(T x) { return x * x; }\n"
            "int main() { return 0; }\n"
        )
        processed, meta = preprocess_cpp_preserving_semantics(raw)
        self.assertNotIn("header comment", processed)
        self.assertIn("#include <bits/stdc++.h>", processed)
        self.assertIn("#define ll long long", processed)
        self.assertIn("typedef pair<int, int> pii;", processed)
        self.assertIn("template <typename T>", processed)
        self.assertTrue(meta["has_macros"])
        self.assertTrue(meta["has_type_aliases"])
        self.assertTrue(meta["has_templates"])


class ConstraintsExtractionTests(unittest.TestCase):
    def test_extracts_atcoder_constraints_and_limits(self) -> None:
        html = (
            '<span class="lang-ja"><h3>制約</h3><ul><li><var>1 \\leq N \\leq 10^5</var></li></ul></span>'
            '<span class="lang-en">'
            '<h3>Constraints</h3><ul>'
            '<li><var>1 \\leq N \\leq 10^{5}</var></li>'
            '<li><var>1 \\leq A_i \\leq 10^{9}</var></li>'
            '<li>All values in input are integers.</li>'
            '</ul>'
            '<h3>Sample Input 1</h3><pre>3\n1 2 3</pre>'
            '</span>'
        )
        res = extract_problem_constraints(html, time_limit_ms=2000, memory_limit_kb=262144)
        self.assertTrue(res["has_constraints"])
        self.assertIn("Time Limit: 2s (2000ms)", res["formatted"])
        self.assertIn("Memory Limit: 256MB (262144KB)", res["formatted"])
        self.assertIn("1 <= N <= 10^5", res["formatted"])
        self.assertIn("1 <= A_i <= 10^9", res["formatted"])
        self.assertIn("64-bit", res["integer_range_hint"])
        self.assertNotIn("1 2 3", res["formatted"])

    def test_never_invents_constraints_when_missing(self) -> None:
        res = extract_problem_constraints("<p>Simple problem with no numeric bounds.</p>")
        self.assertFalse(res["has_constraints"])
        self.assertEqual(res["formatted"], "")

    def test_resolve_problem_context_never_substitutes_wrong_problem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            desc_dir = Path(tmp)
            (desc_dir / "p00001.html").write_text("<h2>Constraints</h2><p>0 &le; N &le; 100</p>", encoding="utf-8")
            desc, tl, ml = resolve_problem_context("p99999", descriptions_dir=desc_dir, metadata_map={})
            self.assertEqual(desc, "")
            self.assertIsNone(tl)
            self.assertIsNone(ml)

            bad_desc, _, _ = resolve_problem_context("../p00001", descriptions_dir=desc_dir, metadata_map={})
            self.assertEqual(bad_desc, "")


class TokenAllocationAndInferenceTests(unittest.TestCase):
    def test_token_budget_preserves_head_and_tail_of_long_code(self) -> None:
        local_tok_dir = Path("models/codebert")
        if not local_tok_dir.is_dir():
            self.skipTest("Local CodeBERT tokenizer not present")
        tokenizer = AutoTokenizer.from_pretrained(local_tok_dir, local_files_only=True)

        long_body = "\n".join(f"    x += {i};" for i in range(180))
        code = (
            "#include <iostream>\n"
            "#define MOD 1000000007\n"
            "int main() {\n"
            "    long long x = 0;\n"
            f"{long_body}\n"
            "    std::cout << x % MOD << std::endl;\n"
            "    return 0;\n"
            "}\n"
        )
        html = "<h2>Constraints</h2><p>1 &le; N &le; 100000</p>"
        text, meta = format_codebert_input(
            code,
            input_mode="code_constraints",
            problem_description=html,
            time_limit_ms=1000,
            memory_limit_kb=131072,
            tokenizer=tokenizer,
            max_length=128,
        )
        self.assertIn("<PROBLEM_CONSTRAINTS>", text)
        self.assertIn("<CODE>", text)
        self.assertIn("#define MOD 1000000007", text)
        self.assertIn("return 0;", text)
        self.assertTrue(meta["token_usage"]["code_truncated"])
        self.assertLessEqual(meta["token_usage"]["total_tokens"], 128)

    def test_inference_fallback_without_problem_context(self) -> None:
        local_tok_dir = Path("models/codebert")
        if not local_tok_dir.is_dir():
            self.skipTest("Local CodeBERT tokenizer not present")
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
        model = CodeBERTWithStaticFeatures(
            "unused",
            num_classes=3,
            static_feature_dim=len(STATIC_FEATURE_NAMES),
            pooling="mean",
            mlp_hidden_size=24,
            config=tiny_cfg,
        )
        scaler = StaticFeatureScaler().fit([[0.0] * 16, [1.0] * 16])
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "codebert"
            model.save_checkpoint(model_dir)
            tokenizer.save_pretrained(model_dir)
            scaler.save(model_dir / "scaler.json")
            meta = {
                "model_type": "codebert",
                "model_version": CODEBERT_STATIC_VERSION,
                "input_mode": "code_constraints",
                "use_static_features": True,
                "pooling": "mean",
                "hidden_size": 32,
                "mlp_hidden_size": 24,
                "static_feature_dim": len(STATIC_FEATURE_NAMES),
                "static_feature_names": list(STATIC_FEATURE_NAMES),
                "scaler_file": "scaler.json",
                "labels": ["accepted", "runtime_or_tle", "wrong_answer"],
                "max_length": 128,
            }
            (model_dir / "model.json").write_text(json.dumps(meta), encoding="utf-8")
            trained = TrainedCodeBERTModel(model_dir, meta, torch.device("cpu"))
            res = trained.predict("int main() { return 0; }", problem_id="p99999")
            self.assertTrue(res["available"])
            self.assertEqual(res["input_mode"], "code_constraints")


if __name__ == "__main__":
    unittest.main()
