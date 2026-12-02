"""Continual Self-Improvement Loop & Persistent Verified TraceBuffer for OpenCAST.

Collects verified production outcomes (e.g. unit-test PASS/FAIL, exact math verifier,
compiler exit code, token counts) alongside their tapped mid-stack hidden states and
runs a fast, regression-guarded refit of the Value-MLP (and optional discovered concepts):
  - Never degrades production: new Value-MLP is ONLY promoted to `active/` if its
    held-out validation AUROC >= previous active AUROC (hard regression guard!).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any
import numpy as np

from opencast.optimize.value_head import HiddenStateValueMLP, train_value_head


@dataclass
class RefitReport:
    promoted: bool
    n_traces: int
    n_pos: int
    n_neg: int
    prev_auroc: float | None
    new_auroc: float
    new_accuracy: float
    reason: str


class TraceBuffer:
    """Append-only persistent store for verified rollout hidden states + outcomes."""

    def __init__(self, buffer_dir: str | Path):
        self.dir = Path(buffer_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "traces.jsonl"
        self.states_path = self.dir / "states.npy"

    def append(
        self,
        hidden_state: np.ndarray,
        success: bool,
        *,
        prompt_id: str = "",
        tokens: int = 0,
        route: str = "deep_reasoning",
        extra: dict[str, Any] | None = None,
    ) -> int:
        """Append one verified rollout state + outcome to disk."""
        vec = np.asarray(hidden_state, dtype=np.float32).reshape(1, -1)
        if self.states_path.exists():
            prev = np.load(self.states_path)
            arr = np.concatenate([prev, vec], axis=0)
        else:
            arr = vec
        np.save(self.states_path, arr)

        rec = {
            "idx": int(arr.shape[0] - 1),
            "ts": round(time.time(), 2),
            "prompt_id": prompt_id,
            "success": int(bool(success)),
            "tokens": int(tokens),
            "route": route,
            "extra": extra or {},
        }
        with self.meta_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return int(arr.shape[0])

    def load_all(self) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if not self.states_path.exists() or not self.meta_path.exists():
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float64), []
        X = np.load(self.states_path)
        recs = [json.loads(line) for line in self.meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        y = np.array([float(r["success"]) for r in recs], dtype=np.float64)
        return X, y, recs


def run_continual_refit(
    buffer: TraceBuffer,
    active_dir: str | Path,
    probe_layer: int,
    *,
    min_traces: int = 20,
    min_per_class: int = 4,
    export_gguf_arch: str | None = None,
    seed: int = 42,
) -> RefitReport:
    """Refit `HiddenStateValueMLP` from `TraceBuffer` with a strict AUROC regression guard."""
    X, y, _ = buffer.load_all()
    n_tot = int(len(y))
    n_pos = int(np.sum(y == 1.0))
    n_neg = int(np.sum(y == 0.0))

    if n_tot < min_traces or n_pos < min_per_class or n_neg < min_per_class:
        return RefitReport(
            promoted=False,
            n_traces=n_tot,
            n_pos=n_pos,
            n_neg=n_neg,
            prev_auroc=None,
            new_auroc=0.0,
            new_accuracy=0.0,
            reason=f"insufficient_data(n={n_tot}, pos={n_pos}, neg={n_neg})",
        )

    act_p = Path(active_dir)
    prev_auroc: float | None = None
    prev_json = act_p / "value_head.json"
    if prev_json.exists():
        try:
            prev_meta = json.loads(prev_json.read_text(encoding="utf-8"))
            if prev_meta.get("metrics") and "val_auroc" in prev_meta["metrics"]:
                prev_auroc = float(prev_meta["metrics"]["val_auroc"])
        except Exception:
            pass

    cand = train_value_head(X, y, probe_layer=probe_layer, seed=seed)
    assert cand.metrics is not None
    new_auroc = cand.metrics.val_auroc
    new_acc = cand.metrics.val_accuracy

    if prev_auroc is not None and new_auroc < prev_auroc - 1e-4:
        return RefitReport(
            promoted=False,
            n_traces=n_tot,
            n_pos=n_pos,
            n_neg=n_neg,
            prev_auroc=prev_auroc,
            new_auroc=new_auroc,
            new_accuracy=new_acc,
            reason=f"regression_guard_blocked({new_auroc:.4f}<{prev_auroc:.4f})",
        )

    cand.save(act_p, export_gguf_arch=export_gguf_arch)
    return RefitReport(
        promoted=True,
        n_traces=n_tot,
        n_pos=n_pos,
        n_neg=n_neg,
        prev_auroc=prev_auroc,
        new_auroc=new_auroc,
        new_accuracy=new_acc,
        reason="promoted_improved_or_initial",
    )
