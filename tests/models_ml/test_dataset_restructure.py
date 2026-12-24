from __future__ import annotations

import unittest
from collections import Counter

from scripts.data_prep.codenet_dataset import (
    apply_label_config,
    balance_train_indices,
    deduplicate_examples,
    map_verdict_label,
    resolve_label_config_name,
    split_dataset_indices,
    summarize_split,
)


class LabelConfigTests(unittest.TestCase):
    def test_resolve_label_config_aliases(self) -> None:
        self.assertEqual(resolve_label_config_name("binary"), "config_a")
        self.assertEqual(resolve_label_config_name("config_a"), "config_a")
        self.assertEqual(resolve_label_config_name("three_class"), "config_b")
        self.assertEqual(resolve_label_config_name("config_b"), "config_b")
        self.assertIsNone(resolve_label_config_name(None))
        self.assertIsNone(resolve_label_config_name("legacy"))

    def test_config_a_and_b_mapping_preserves_raw_status(self) -> None:
        samples = [
            {"code": "int main(){return 0;}", "raw_status": "Accepted", "problem_id": "p00001"},
            {"code": "int main(){return 1;}", "raw_status": "Wrong Answer", "problem_id": "p00001"},
            {"code": "int main(){return 2;}", "raw_status": "Runtime Error", "problem_id": "p00001"},
            {"code": "int main(){return 3;}", "raw_status": "Time Limit Exceeded", "problem_id": "p00001"},
            {"code": "int main(){return 4;}", "raw_status": "Memory Limit Exceeded", "problem_id": "p00001"},
            {"code": "int main(){", "raw_status": "Compile Error", "problem_id": "p00001"},
            {"code": "int main(){return 5;}", "raw_status": "WA: Presentation Error", "problem_id": "p00001"},
            {"code": "int main(){return 6;}", "raw_status": "Judge System Error", "problem_id": "p00001"},
        ]

        mapped_a, stats_a = apply_label_config(samples, "config_a")
        self.assertEqual(stats_a["kept_count"], 5)
        self.assertEqual(Counter(x["label"] for x in mapped_a), {"accepted": 1, "defective": 4})
        self.assertTrue(all(x["raw_status"] != x["label"] or x["raw_status"] == "Accepted" for x in mapped_a))
        self.assertEqual(mapped_a[1]["raw_status"], "Wrong Answer")

        mapped_b, stats_b = apply_label_config(samples, "config_b")
        self.assertEqual(stats_b["kept_count"], 4)
        self.assertEqual(
            Counter(x["label"] for x in mapped_b),
            {"accepted": 1, "wrong_answer": 1, "runtime_or_tle": 2},
        )
        self.assertIsNone(map_verdict_label("Compile Error", "config_a"))
        self.assertIsNone(map_verdict_label("Compile Error", "config_b"))
        self.assertIsNone(map_verdict_label("Memory Limit Exceeded", "config_b"))


class DeduplicationTests(unittest.TestCase):
    def test_deduplicate_removes_dups_and_conflicts_but_keeps_diverse_code(self) -> None:
        samples = [
            # Valid diverse solution 1
            {"submission_id": "s1", "problem_id": "p00001", "raw_status": "Accepted", "code": "int main(){int a=1;return 0;}"},
            # Same code with comment/whitespace difference in same problem -> duplicate
            {"submission_id": "s2", "problem_id": "p00001", "raw_status": "Accepted", "code": "// comment\nint main() {\n  int a = 1;\n  return 0;\n}"},
            # Duplicate submission_id
            {"submission_id": "s1", "problem_id": "p00001", "raw_status": "Accepted", "code": "int main(){int b=2;return 0;}"},
            # Structurally different valid solution in same problem -> MUST BE KEPT
            {"submission_id": "s3", "problem_id": "p00001", "raw_status": "Accepted", "code": "int f(){return 0;} int main(){return f();}"},
            # Conflicting labels for identical normalized code in same problem -> BOTH DROPPED
            {"submission_id": "s4", "problem_id": "p00002", "raw_status": "Accepted", "code": "int main(){return 1;}"},
            {"submission_id": "s5", "problem_id": "p00002", "raw_status": "Wrong Answer", "code": "int main() { return 1; }"},
            # Empty/corrupt code -> DROPPED
            {"submission_id": "s6", "problem_id": "p00002", "raw_status": "Accepted", "code": "// only comment"},
        ]
        deduped, stats = deduplicate_examples(samples)
        kept_ids = [x["submission_id"] for x in deduped]
        self.assertEqual(kept_ids, ["s1", "s3"])
        self.assertEqual(stats["dropped_within_problem_normalized_duplicate"], 1)
        self.assertEqual(stats["dropped_duplicate_submission_id"], 1)
        self.assertEqual(stats["dropped_conflicting_label_duplicate"], 2)
        self.assertEqual(stats["dropped_invalid_or_empty"], 1)


class SplitAndBalanceTests(unittest.TestCase):
    def _make_dataset(self) -> list[dict[str, str]]:
        examples = []
        idx = 0
        for pid in range(20):
            for label in ("accepted", "wrong_answer", "runtime_or_tle"):
                for rep in range(2):
                    idx += 1
                    examples.append(
                        {
                            "submission_id": f"s{idx:09d}",
                            "problem_id": f"p{pid:05d}",
                            "label": label,
                            "raw_status": label,
                            "code": f"int main() {{ int x = {idx}; return x % 2; }}",
                        }
                    )
        deduped, _ = deduplicate_examples(examples)
        return deduped

    def test_unseen_problem_split_has_zero_problem_and_hash_overlap(self) -> None:
        examples = self._make_dataset()
        tr, va, te, split_name = split_dataset_indices(
            examples, val_size=0.15, test_size=0.15, seed=42, eval_mode="unseen_problem"
        )
        self.assertEqual(split_name, "problem-disjoint")
        summary = summarize_split(examples, tr, va, te, split_name)
        self.assertEqual(summary["problem_stats"]["train_val_problem_overlap"], 0)
        self.assertEqual(summary["problem_stats"]["train_test_problem_overlap"], 0)
        self.assertEqual(summary["problem_stats"]["val_test_problem_overlap"], 0)
        self.assertEqual(summary["hash_overlap"]["train_test"], 0)

    def test_known_problem_split_has_zero_hash_overlap(self) -> None:
        examples = self._make_dataset()
        tr, va, te, split_name = split_dataset_indices(
            examples, val_size=0.15, test_size=0.15, seed=42, eval_mode="known_problem"
        )
        self.assertEqual(split_name, "known-problem")
        summary = summarize_split(examples, tr, va, te, split_name)
        self.assertEqual(summary["hash_overlap"]["train_val"], 0)
        self.assertEqual(summary["hash_overlap"]["train_test"], 0)
        self.assertEqual(summary["hash_overlap"]["val_test"], 0)
        self.assertGreater(summary["problem_stats"]["train_test_problem_overlap"], 0)

    def test_balance_strategies_respect_bounds(self) -> None:
        examples = (
            [{"label": "accepted", "code": f"int a{i};"} for i in range(100)]
            + [{"label": "wrong_answer", "code": f"int b{i};"} for i in range(40)]
            + [{"label": "runtime_or_tle", "code": f"int c{i};"} for i in range(10)]
        )
        indices = list(range(len(examples)))
        self.assertEqual(len(balance_train_indices(indices, examples, strategy="none")), 150)
        self.assertEqual(len(balance_train_indices(indices, examples, strategy="class_weight")), 150)

        under = balance_train_indices(indices, examples, strategy="mild_undersample", max_ratio=2.0)
        under_counts = Counter(examples[i]["label"] for i in under)
        self.assertEqual(under_counts["runtime_or_tle"], 10)
        self.assertLessEqual(under_counts["accepted"], 20)
        self.assertLessEqual(under_counts["wrong_answer"], 20)

        hybrid = balance_train_indices(indices, examples, strategy="mild_hybrid", max_ratio=2.0)
        hybrid_counts = Counter(examples[i]["label"] for i in hybrid)
        self.assertLessEqual(hybrid_counts["runtime_or_tle"], 15)  # capped at 1.5x original (10)
        self.assertLessEqual(hybrid_counts["accepted"], 80)


if __name__ == "__main__":
    unittest.main()
