"""Shared wall-clock time budget manager for sequential 3-model training."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Initial relative weights based on observed RTX 4050 Laptop throughput:
# - CodeClassifier (SGD partial_fit over sparse hashing + static features): fastest (~5%)
# - CodeBERT (RoBERTa-base 125M, AMP + dynamic padding + grad accum): medium-heavy (~45%)
# - ASTNN (ChildSumTreeLSTM + BiGRU + AST parsing): slowest per sample (~50%)
DEFAULT_MODEL_WEIGHTS: dict[str, float] = {
    "classifier": 0.05,
    "codebert": 0.45,
    "astnn": 0.50,
}

DEFAULT_TOTAL_BUDGET_SEC = 24.0 * 3600.0  # 24 hours
DEFAULT_RESERVE_SEC = 30.0 * 60.0  # 30 minutes reserve for checkpointing/eval/reports


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class ModelBudgetState:
    status: str = "pending"  # pending | running | completed | stopped_budget | failed
    allocated_sec: float = 0.0
    elapsed_sec: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    epochs_completed: int = 0
    avg_epoch_sec: float = 0.0
    last_val_sec: float = 0.0
    stop_reason: str = ""


@dataclass
class TrainingBudgetManager:
    state_path: Path
    total_budget_sec: float = DEFAULT_TOTAL_BUDGET_SEC
    reserve_sec: float = DEFAULT_RESERVE_SEC
    model_order: list[str] = field(default_factory=lambda: ["classifier", "codebert", "astnn"])
    model_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MODEL_WEIGHTS))
    started_at: float = field(default_factory=time.time)
    models: dict[str, ModelBudgetState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.state_path = Path(self.state_path)
        for name in self.model_order:
            if name not in self.models:
                self.models[name] = ModelBudgetState()
        self._rebalance_remaining_allocations()

    @classmethod
    def load_or_create(
        cls,
        state_path: Path,
        *,
        total_budget_sec: float = DEFAULT_TOTAL_BUDGET_SEC,
        reserve_sec: float = DEFAULT_RESERVE_SEC,
        model_order: list[str] | None = None,
        model_weights: dict[str, float] | None = None,
        reset: bool = False,
    ) -> "TrainingBudgetManager":
        state_path = Path(state_path)
        if not reset and state_path.is_file():
            try:
                raw = json.loads(state_path.read_text(encoding="utf-8"))
                models = {
                    k: ModelBudgetState(**v)
                    for k, v in (raw.get("models") or {}).items()
                }
                mgr = cls(
                    state_path=state_path,
                    total_budget_sec=float(raw.get("total_budget_sec", total_budget_sec)),
                    reserve_sec=float(raw.get("reserve_sec", reserve_sec)),
                    model_order=list(raw.get("model_order") or model_order or ["classifier", "codebert", "astnn"]),
                    model_weights=dict(raw.get("model_weights") or model_weights or DEFAULT_MODEL_WEIGHTS),
                    started_at=float(raw.get("started_at", time.time())),
                    models=models,
                )
                mgr.save()
                return mgr
            except (OSError, ValueError, TypeError):
                pass
        mgr = cls(
            state_path=state_path,
            total_budget_sec=float(total_budget_sec),
            reserve_sec=float(reserve_sec),
            model_order=list(model_order or ["classifier", "codebert", "astnn"]),
            model_weights=dict(model_weights or DEFAULT_MODEL_WEIGHTS),
        )
        mgr.save()
        return mgr

    def elapsed_total_sec(self, now: float | None = None) -> float:
        cur = time.time() if now is None else now
        return max(0.0, cur - self.started_at)

    def remaining_total_sec(self, now: float | None = None) -> float:
        """Usable remaining time excluding the final reserve."""
        usable = max(0.0, self.total_budget_sec - self.reserve_sec)
        return max(0.0, usable - self.elapsed_total_sec(now))

    def _rebalance_remaining_allocations(self, now: float | None = None) -> None:
        remaining = self.remaining_total_sec(now)
        active = [
            name
            for name in self.model_order
            if self.models[name].status in {"pending", "running"}
        ]
        if not active:
            return
        total_w = sum(max(1e-6, self.model_weights.get(name, 1.0)) for name in active)
        for name in active:
            share = remaining * (max(1e-6, self.model_weights.get(name, 1.0)) / total_w)
            self.models[name].allocated_sec = round(self.models[name].elapsed_sec + share, 2)

    def start_model(self, name: str) -> float:
        """Mark model as running and return its allocated seconds for this run."""
        now = time.time()
        self._rebalance_remaining_allocations(now)
        st = self.models[name]
        st.status = "running"
        st.started_at = now
        remaining_for_model = max(0.0, st.allocated_sec - st.elapsed_sec)
        self.save()
        return remaining_for_model

    def record_epoch(self, name: str, epoch_sec: float, val_sec: float = 0.0, epochs_completed: int | None = None) -> None:
        st = self.models[name]
        if epochs_completed is not None:
            st.epochs_completed = epochs_completed
        else:
            st.epochs_completed += 1
        if st.avg_epoch_sec <= 0:
            st.avg_epoch_sec = round(epoch_sec, 3)
        else:
            st.avg_epoch_sec = round(0.6 * epoch_sec + 0.4 * st.avg_epoch_sec, 3)
        if val_sec > 0:
            st.last_val_sec = round(val_sec, 3)
        self.save()

    def finish_model(
        self,
        name: str,
        *,
        status: str = "completed",
        elapsed_sec: float | None = None,
        stop_reason: str = "",
    ) -> None:
        now = time.time()
        st = self.models[name]
        if elapsed_sec is not None:
            st.elapsed_sec = round(max(0.0, elapsed_sec), 3)
        elif st.started_at is not None:
            st.elapsed_sec = round(st.elapsed_sec + max(0.0, now - st.started_at), 3)
        st.finished_at = now
        st.status = status
        st.stop_reason = stop_reason
        self._rebalance_remaining_allocations(now)
        self.save()

    def should_start_next_epoch(
        self,
        *,
        model_deadline_monotonic: float,
        estimated_epoch_sec: float,
        estimated_val_sec: float = 0.0,
        checkpoint_buffer_sec: float = 120.0,
    ) -> tuple[bool, float]:
        """Return (can_continue, remaining_sec) before starting another epoch."""
        remaining = model_deadline_monotonic - time.monotonic()
        needed = max(0.0, estimated_epoch_sec) + max(0.0, estimated_val_sec) + max(0.0, checkpoint_buffer_sec)
        if estimated_epoch_sec <= 0:
            return remaining > checkpoint_buffer_sec, remaining
        return remaining >= needed, remaining

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_budget_sec": round(self.total_budget_sec, 2),
            "reserve_sec": round(self.reserve_sec, 2),
            "started_at": self.started_at,
            "elapsed_total_sec": round(self.elapsed_total_sec(), 2),
            "remaining_usable_sec": round(self.remaining_total_sec(), 2),
            "model_order": list(self.model_order),
            "model_weights": dict(self.model_weights),
            "models": {k: asdict(v) for k, v in self.models.items()},
        }

    def save(self) -> None:
        _atomic_write_json(self.state_path, self.to_dict())
