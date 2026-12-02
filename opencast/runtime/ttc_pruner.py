"""Learned Shared-KV TTC Early-Pruning & Mini-MCTS Branch Scheduler.

Uses a trained `HiddenStateValueMLP` (`gemma4-value-head.gguf` / `value_head.npz`)
to score parallel TTC decode branches mid-`<think>` (~64-128 tokens) and:
  1. Immediately prune dead-end / looping branches (`V(h_t) < tau_prune` or trailing
     the best peer branch by `> peer_margin`), saving decode tokens & KV memory.
  2. Reallocate freed KV slots to fork from the highest-value surviving branch at
     high-entropy decision points (Learned Beam-Pruning / Mini-MCTS).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from opencast.optimize.value_head import HiddenStateValueMLP, ValueController


@dataclass
class BranchState:
    branch_id: int
    tokens_generated: int = 0
    alive: bool = True
    finished: bool = False
    value_score: float = 0.5
    prune_reason: str = ""
    forked_from: int | None = None


@dataclass
class TTCPruneDecision:
    pruned_ids: list[int] = field(default_factory=list)
    kept_ids: list[int] = field(default_factory=list)
    fork_parent_id: int | None = None
    scores: dict[int, float] = field(default_factory=dict)
    estimated_tokens_saved: int = 0


class LearnedTTCPruner:
    """Mid-`<think>` Learned Branch Pruner & Mini-MCTS Slot Reallocator."""

    def __init__(
        self,
        value_head: HiddenStateValueMLP,
        *,
        tau_prune: float = 0.25,
        peer_margin: float = 0.35,
        min_alive: int = 1,
        max_tokens_budget: int = 2048,
        enable_refork: bool = True,
    ):
        self.controller = ValueController(value_head, tau_prune=tau_prune, peer_margin=peer_margin)
        self.min_alive = max(1, int(min_alive))
        self.max_tokens_budget = int(max_tokens_budget)
        self.enable_refork = enable_refork

    def evaluate_checkpoint(
        self,
        branches: list[BranchState],
        hidden_by_branch: dict[int, np.ndarray],
    ) -> TTCPruneDecision:
        """Score all alive branches at a mid-`<think>` checkpoint and prune weak branches."""
        alive = [b for b in branches if b.alive and not b.finished and b.branch_id in hidden_by_branch]
        if not alive:
            return TTCPruneDecision()

        # 1. Score every alive branch with the Value-MLP (< 0.05 ms on CPU/GPU)
        scores: dict[int, float] = {}
        for b in alive:
            v = float(self.controller.value_head.predict(hidden_by_branch[b.branch_id]))
            b.value_score = round(v, 4)
            scores[b.branch_id] = b.value_score

        # Sort descending so the top `min_alive` branches are always protected
        ranked = sorted(alive, key=lambda b: b.value_score, reverse=True)
        all_vals = [b.value_score for b in ranked]
        pruned_ids: list[int] = []
        kept_ids: list[int] = []
        tokens_saved = 0

        for rank_idx, b in enumerate(ranked):
            if rank_idx < self.min_alive:
                kept_ids.append(b.branch_id)
                continue
            prune, _, reason = self.controller.should_prune(hidden_by_branch[b.branch_id], peer_scores=all_vals)
            if prune:
                b.alive = False
                b.prune_reason = reason
                pruned_ids.append(b.branch_id)
                tokens_saved += max(0, self.max_tokens_budget - b.tokens_generated)
            else:
                kept_ids.append(b.branch_id)

        fork_parent = ranked[0].branch_id if (self.enable_refork and pruned_ids and ranked) else None
        return TTCPruneDecision(
            pruned_ids=pruned_ids,
            kept_ids=kept_ids,
            fork_parent_id=fork_parent,
            scores=scores,
            estimated_tokens_saved=tokens_saved,
        )
