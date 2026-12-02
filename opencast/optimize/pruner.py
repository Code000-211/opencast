"""Automated Leave-One-Out Pruner & Pareto Gate (CAST v3 Discipline).

Hard rule enforced before any bundle export:
  A steering component (expert, gate, or auxiliary vector) is kept ONLY if removing
  it reduces target performance AND keeping it causes zero control-gate regression
  (KL <= kl_max and control_score >= baseline_control - control_tol).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class EvalOutcome:
    target_score: float
    control_score: float
    kl_div: float


@dataclass
class PruneReport:
    kept_components: list[str]
    pruned_components: list[str]
    final_outcome: EvalOutcome
    history: list[dict]


def leave_one_out_prune(
    components: list[str],
    evaluate_fn: Callable[[list[str]], EvalOutcome],
    baseline_control: float,
    kl_max: float = 0.05,
    control_tol: float = 0.005,
    min_gain: float = 1e-4,
) -> PruneReport:
    """Iteratively prune components that violate KL/control gates or add no net target gain."""
    active = list(components)
    pruned: list[str] = []
    history: list[dict] = []

    def is_safe(out: EvalOutcome) -> bool:
        return (out.kl_div <= kl_max) and (out.control_score >= baseline_control - control_tol)

    cur = evaluate_fn(active)
    history.append({"step": "init", "active": list(active), "outcome": cur.__dict__})

    changed = True
    while changed and active:
        changed = False
        best_drop = None
        best_drop_out = None
        for comp in list(active):
            trial = [c for c in active if c != comp]
            out = evaluate_fn(trial)
            cur_safe = is_safe(cur)
            trial_safe = is_safe(out)

            # Drop if:
            # 1) current violates safety gate and dropping fixes or improves KL/control, OR
            # 2) dropping maintains safety AND target_score does not drop by more than min_gain
            should_drop = False
            if not cur_safe and (trial_safe or out.kl_div < cur.kl_div):
                should_drop = True
            elif trial_safe and (cur.target_score - out.target_score) < min_gain:
                should_drop = True

            if should_drop:
                if best_drop_out is None or out.target_score > best_drop_out.target_score:
                    best_drop = comp
                    best_drop_out = out

        if best_drop is not None and best_drop_out is not None:
            active.remove(best_drop)
            pruned.append(best_drop)
            cur = best_drop_out
            history.append({"step": f"pruned:{best_drop}", "active": list(active), "outcome": cur.__dict__})
            changed = True

    return PruneReport(
        kept_components=active,
        pruned_components=pruned,
        final_outcome=cur,
        history=history,
    )
