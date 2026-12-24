from __future__ import annotations

import unittest

import torch

from app.services.astnn_model import (
    ASTNNClassifier,
    build_ast_vocabulary,
    create_cpp_parser,
    encode_ast,
    extract_ast_token_sequences,
    pretrain_ast_word2vec,
)
from app.services.classifier import build_classifier_pipeline
from app.services.code_preprocessing import (
    STATIC_FEATURE_NAMES,
    clean_cpp_code,
    extract_cpp_static_features,
    strip_cpp_boilerplate,
    summarize_problem_context,
)
from scripts.data_prep.codenet_dataset import (
    balance_train_indices,
    format_model_text,
    split_dataset_indices,
)


class PreprocessingTests(unittest.TestCase):
    def test_clean_cpp_strips_comments_and_preserves_strings(self) -> None:
        raw = (
            '// top comment\n'
            'int main() {\n'
            '    /* block\n'
            '       comment */\n'
            '    const char* s = "http://example.com /* not comment */";\n\n\n\n'
            '    return 0;\n'
            '}\n'
        )
        cleaned = clean_cpp_code(raw)
        self.assertNotIn("top comment", cleaned)
        self.assertNotIn("block", cleaned)
        self.assertIn('"http://example.com /* not comment */"', cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_clean_cpp_rejects_corrupted_or_empty(self) -> None:
        self.assertEqual(clean_cpp_code("// only comment\n/* block */"), "")
        self.assertEqual(clean_cpp_code("int main() {}\x00\x00"), "")

    def test_strip_cpp_boilerplate_keeps_core_logic(self) -> None:
        raw = (
            "#include <bits/stdc++.h>\n"
            "#define rep(i, n) for (int i = 0; i < (n); ++i)\n"
            "using namespace std;\n"
            "typedef long long ll;\n"
            "int main() {\n"
            "    ios_base::sync_with_stdio(false);\n"
            "    cin.tie(NULL);\n"
            "    int n; cin >> n;\n"
            "    cout << n * 2 << endl;\n"
            "}\n"
        )
        stripped = strip_cpp_boilerplate(raw)
        self.assertNotIn("#include", stripped)
        self.assertNotIn("#define", stripped)
        self.assertNotIn("using namespace std", stripped)
        self.assertNotIn("sync_with_stdio", stripped)
        self.assertIn("int main()", stripped)
        self.assertIn("cin >> n", stripped)

    def test_summarize_problem_context_strips_html(self) -> None:
        html_desc = "<h1>Sum</h1><script>bad()</script><p>Given <b>N</b> &amp; M.</p>"
        desc, s_in, s_out = summarize_problem_context(html_desc, "1 2\n", "3\n")
        self.assertNotIn("<h1>", desc)
        self.assertNotIn("bad()", desc)
        self.assertIn("Given N & M.", desc)
        self.assertEqual(s_in, "1 2")
        self.assertEqual(s_out, "3")

    def test_static_features_extract_loops_alloc_and_recursion(self) -> None:
        code = (
            "#include <iostream>\n"
            "#include <vector>\n"
            "int dfs(int u) {\n"
            "    if (u <= 0) return 0;\n"
            "    return dfs(u - 1);\n"
            "}\n"
            "int main() {\n"
            "    int a[1000];\n"
            "    for (int i = 0; i < 10; ++i) {\n"
            "        for (int j = 0; j < 10; ++j) {\n"
            "            a[i] += j;\n"
            "        }\n"
            "    }\n"
            "    return dfs(5);\n"
            "}\n"
        )
        feats = extract_cpp_static_features(code)
        self.assertEqual(len(feats), len(STATIC_FEATURE_NAMES))
        by_name = dict(zip(STATIC_FEATURE_NAMES, feats))
        self.assertEqual(by_name["header_count"], 2.0)
        self.assertEqual(by_name["loop_count"], 2.0)
        self.assertEqual(by_name["max_loop_nesting_depth"], 2.0)
        self.assertGreater(by_name["max_alloc_size_log1p"], 0.0)
        self.assertEqual(by_name["recursion_present"], 1.0)


class SplittingAndModelsTests(unittest.TestCase):
    def test_split_and_balance_have_zero_overlap(self) -> None:
        examples = []
        for pid in range(12):
            for label in ("accepted", "wrong_answer", "compile_error"):
                examples.append(
                    {
                        "code": f"int main() {{ return {pid}; }}",
                        "label": label,
                        "problem_id": f"p{pid:05d}",
                    }
                )
        tr, va, te, split_name = split_dataset_indices(examples, val_size=0.15, test_size=0.25)
        self.assertEqual(split_name, "problem-disjoint")
        self.assertFalse(set(tr) & set(va))
        self.assertFalse(set(tr) & set(te))
        self.assertFalse(set(va) & set(te))
        tr_probs = {examples[i]["problem_id"] for i in tr}
        va_probs = {examples[i]["problem_id"] for i in va}
        te_probs = {examples[i]["problem_id"] for i in te}
        self.assertFalse(tr_probs & va_probs)
        self.assertFalse(tr_probs & te_probs)
        self.assertFalse(va_probs & te_probs)
        balanced = balance_train_indices(tr, examples)
        self.assertGreaterEqual(len(balanced), len(tr))

    def test_astnn_word2vec_and_empty_ast(self) -> None:
        parser = create_cpp_parser()
        codes = [
            "#include <iostream>\nusing namespace std;\nint main() { int x = 1; return x; }",
            "int main() { for (int i = 0; i < 5; ++i) {} return 0; }",
        ]
        vocab = build_ast_vocabulary(codes, parser, min_count=1)
        seqs = extract_ast_token_sequences(codes, parser)
        w2v = pretrain_ast_word2vec(seqs, vocab, epochs=2, device=torch.device("cpu"))
        self.assertEqual(w2v.shape[0], len(vocab))
        model = ASTNNClassifier(len(vocab), 2, pretrained_embeddings=w2v)
        encoded = [encode_ast(c, vocab, parser, allow_empty=True) for c in codes]
        self.assertTrue(all(len(t) > 0 for t in encoded))
        logits = model(encoded)
        self.assertEqual(tuple(logits.shape), (2, 2))
        empty_trees = encode_ast("#include <iostream>\n// only include", vocab, parser, allow_empty=True)
        self.assertEqual(len(empty_trees), 0)

    def test_classifier_pipeline_fits_and_predicts(self) -> None:
        texts = [
            format_model_text("int main() { return 0; }", problem_description="<p>Print 0</p>"),
            format_model_text("int main() { int x = 1; return x; }", problem_description="<p>Print 1</p>"),
            format_model_text("int main( { return 0; }", problem_description="<p>Print 0</p>"),
            format_model_text("int main( { int x = ; }", problem_description="<p>Print 1</p>"),
        ]
        labels = ["accepted", "accepted", "compile_error", "compile_error"]
        pipe = build_classifier_pipeline(max_features=500)
        pipe.fit(texts, labels)
        preds = pipe.predict(texts)
        self.assertEqual(len(preds), 4)


if __name__ == "__main__":
    unittest.main()
