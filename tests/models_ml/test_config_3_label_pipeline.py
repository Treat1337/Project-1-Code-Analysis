from __future__ import annotations

import time
from pathlib import Path

from scripts.data_prep.codenet_dataset import (
    filter_indices_by_label_config,
    load_label_configs,
    resolve_label_config_name,
    split_dataset_indices,
    summarize_split,
)
from scripts.evaluation.evaluation_utils import (
    build_confused_pair_report,
    capture_random_state,
    restore_random_state,
    validate_checkpoint_compatibility,
)
from scripts.training.training_budget import TrainingBudgetManager


def _make_sample_records() -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    labels = ["accepted", "compile_error", "wrong_answer", "runtime_error", "time_limit_exceeded"]
    for p in range(12):
        pid = f"p{p:05d}"
        for lbl in labels:
            records.append(
                {
                    "label": lbl,
                    "problem_id": pid,
                    "normalized_hash": f"{pid}_{lbl}",
                }
            )
    return records


def test_label_configs_have_tier_ownership_and_config_3_label():
    cfg = load_label_configs()
    assert "tier_ownership" in cfg
    assert "compile_error" in cfg["tier_ownership"]["compiler"]["labels"]
    assert "accepted" in cfg["tier_ownership"]["ai_candidates"]["never_include"]
    assert "compile_error" in cfg["tier_ownership"]["ai_candidates"]["never_include"]
    assert "config_3_label" in cfg["configs"]
    assert resolve_label_config_name("config_3_label") == "config_3_label"
    assert resolve_label_config_name("3_label") == "config_3_label"
    # Backward-compatible aliases for existing checkpoints
    assert resolve_label_config_name("ai_only") == "config_3_label"
    assert resolve_label_config_name("ai") == "config_3_label"
    assert resolve_label_config_name("ai_5class") == "config_5_label_non_tool"
    assert resolve_label_config_name("config_5_label_non_tool") == "config_5_label_non_tool"


def test_filter_indices_strictly_excludes_accepted_and_compile_error():
    records = _make_sample_records()
    kept, classes, stats = filter_indices_by_label_config(records, "config_3_label")
    assert classes == ["runtime_error", "time_limit_exceeded", "wrong_answer"]
    assert len(kept) == 36
    assert stats["dropped_by_label"]["accepted"] == 12
    assert stats["dropped_by_label"]["compile_error"] == 12
    for idx in kept:
        assert records[idx]["label"] not in {"accepted", "compile_error"}


def test_subset_split_is_problem_disjoint():
    records = _make_sample_records()
    kept, _, _ = filter_indices_by_label_config(records, "config_3_label")
    tr, va, te, split_name = split_dataset_indices(
        records, val_size=0.25, test_size=0.25, seed=42, eval_mode="unseen_problem", subset_indices=kept
    )
    assert split_name == "problem-disjoint"
    summary = summarize_split(records, tr, va, te, split_name)
    assert summary["problem_stats"]["train_val_problem_overlap"] == 0
    assert summary["problem_stats"]["train_test_problem_overlap"] == 0
    assert summary["problem_stats"]["val_test_problem_overlap"] == 0
    assert summary["hash_overlap"]["train_val"] == 0
    assert summary["hash_overlap"]["train_test"] == 0
    assert summary["hash_overlap"]["val_test"] == 0


def test_training_budget_manager_rebalance_and_resume(tmp_path: Path):
    state_path = tmp_path / "training_budget.json"
    mgr = TrainingBudgetManager.load_or_create(
        state_path, total_budget_sec=3600.0, reserve_sec=300.0, reset=True
    )
    assert 3290.0 <= mgr.remaining_total_sec() <= 3305.0

    alloc_cls = mgr.start_model("classifier")
    assert alloc_cls > 0
    mgr.finish_model("classifier", status="completed", elapsed_sec=10.0)

    mgr2 = TrainingBudgetManager.load_or_create(
        state_path, total_budget_sec=3600.0, reserve_sec=300.0, reset=False
    )
    assert mgr2.models["classifier"].status == "completed"
    alloc_cb = mgr2.start_model("codebert")
    assert alloc_cb > 1000.0

    can_go, _ = mgr2.should_start_next_epoch(
        model_deadline_monotonic=time.monotonic() + 500.0,
        estimated_epoch_sec=200.0,
        estimated_val_sec=50.0,
        checkpoint_buffer_sec=120.0,
    )
    assert can_go is True

    can_stop, _ = mgr2.should_start_next_epoch(
        model_deadline_monotonic=time.monotonic() + 100.0,
        estimated_epoch_sec=200.0,
        estimated_val_sec=50.0,
        checkpoint_buffer_sec=120.0,
    )
    assert can_stop is False


def test_confused_pair_report_and_checkpoint_compatibility():
    classes = ["runtime_error", "time_limit_exceeded", "wrong_answer"]
    cm = [
        [10, 4, 2],
        [6, 12, 1],
        [3, 1, 15],
    ]
    report = build_confused_pair_report(cm, classes)
    re_tle = report["target_pairs"]["runtime_error__vs__time_limit_exceeded"]
    assert re_tle["available"] is True
    assert re_tle["combined_errors"] == 10
    assert report["target_pairs"]["wrong_answer__vs__presentation_error"]["available"] is False
    assert report["top_confusion_pairs"][0]["true_label"] == "time_limit_exceeded"
    assert report["top_confusion_pairs"][0]["predicted_label"] == "runtime_error"

    ok, _ = validate_checkpoint_compatibility(
        {"classes": classes, "label_config": "config_3_label", "model_version": "codebert-v1"},
        expected_classes=classes,
        expected_label_config="config_3_label",
        expected_model_version="codebert-v1",
    )
    assert ok is True

    # Backward compatibility: legacy checkpoint tagged 'ai_only' matches 'config_3_label'
    ok_alias, _ = validate_checkpoint_compatibility(
        {"classes": classes, "label_config": "ai_only", "model_version": "codebert-v2-static"},
        expected_classes=classes,
        expected_label_config="config_3_label",
        expected_model_version="codebert-v2-static",
    )
    assert ok_alias is True

    bad, reason = validate_checkpoint_compatibility(
        {"classes": ["accepted", *classes], "label_config": "legacy"},
        expected_classes=classes,
        expected_label_config="config_3_label",
    )
    assert bad is False
    assert "mismatch" in reason.lower()

    rng_state = capture_random_state()
    restore_random_state(rng_state)
