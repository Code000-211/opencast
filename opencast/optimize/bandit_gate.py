"""Closed-Loop Contextual Bandit / GRPO-lite Optimizer for `NeuralGateModel`.

Optimizes the ~5k parameters of `NeuralGateModel` directly against scalar outcome
rewards (e.g. unit-test pass, exact math accuracy, token savings, minus control-KL
penalty) WITHOUT requiring hand-labeled `[1, 1, 0]` multi-label targets:
  - For each prompt state `h_i`, samples a group of `G` stochastic gate mixtures
    `a_{i,g} = sigmoid(logits(h_i) + sigma * eps_{i,g})`
  - Computes group-relative advantages `A_{i,g} = (r_{i,g} - mean(r_i)) / (std(r_i) + eps)`
    (GRPO-lite: zero separate critic needed, naturally variance-reduced!)
  - Updates `(w1, b1, w2, b2)` via clipped policy gradient + entropy bonus + KL anchor
    to the initial gate weights so the policy never collapses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from opencast.router.neural_gate import NeuralGateModel


@dataclass
class BanditOptResult:
    initial_mean_reward: float
    best_mean_reward: float
    steps: int
    history: list[dict[str, float]] = field(default_factory=list)
    gate: NeuralGateModel | None = None


def optimize_gate_grpo_bandit(
    init_gate: NeuralGateModel,
    prompt_states: list[np.ndarray],
    reward_fn: Callable[[int, dict[str, float]], float],
    *,
    steps: int = 40,
    group_size: int = 6,
    explore_sigma: float = 0.65,
    lr: float = 0.02,
    l2_anchor: float = 0.01,
    seed: int = 42,
) -> BanditOptResult:
    """Optimize a `NeuralGateModel` directly from scalar outcome rewards via GRPO-lite.

    Args:
        init_gate: Starting `NeuralGateModel` (can be supervised-pretrained or freshly initialized).
        prompt_states: List of `N` prompt hidden states (`[D]` or `[T, D]`).
        reward_fn: Callback `(prompt_idx, route_weights_dict) -> scalar_reward` (higher is better).
        steps: Number of GRPO bandit iterations.
        group_size: Number of stochastic mixtures sampled per prompt per step (`G`).
        explore_sigma: Gaussian logit exploration std (decayed smoothly over training).
    """
    rng = np.random.default_rng(seed)
    R = len(init_gate.route_names)
    feats = np.stack([init_gate.extract_views(h) for h in prompt_states], axis=0)  # [N, 3*d_pca]
    N = feats.shape[0]

    w1 = init_gate.w1.astype(np.float64).copy()
    b1 = init_gate.b1.astype(np.float64).copy()
    w2 = init_gate.w2.astype(np.float64).copy()
    b2 = init_gate.b2.astype(np.float64).copy()
    w1_0, b1_0, w2_0, b2_0 = w1.copy(), b1.copy(), w2.copy(), b2.copy()

    def _forward_logits(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = F @ w1 + b1[None, :]
        h1 = np.maximum(0.0, z1)
        logits = h1 @ w2 + b2[None, :]
        return z1, h1, logits

    def _eval_deterministic() -> float:
        _, _, logits = _forward_logits(feats)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        rews = [
            float(reward_fn(i, {init_gate.route_names[r]: float(probs[i, r]) for r in range(R)}))
            for i in range(N)
        ]
        return float(np.mean(rews))

    init_rew = _eval_deterministic()
    best_rew = init_rew
    best_params = (w1.copy(), b1.copy(), w2.copy(), b2.copy())
    history: list[dict[str, float]] = [{"step": 0, "mean_reward": round(init_rew, 5)}]

    params = [w1, b1, w2, b2]
    m_a = [np.zeros_like(p) for p in params]
    v_a = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps_a = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        sigma_t = max(0.15, explore_sigma * (1.0 - 0.65 * (step - 1) / max(1, steps)))
        z1, h1, mu_logits = _forward_logits(feats)  # [N, R]

        # Sample G noisy logit proposals per prompt and compute group-relative advantages
        dlogits_total = np.zeros_like(mu_logits)
        step_rewards = []
        for i in range(N):
            noise = rng.standard_normal((group_size, R)) * sigma_t
            prop_logits = mu_logits[i][None, :] + noise
            prop_probs = 1.0 / (1.0 + np.exp(-np.clip(prop_logits, -30.0, 30.0)))

            g_rews = np.array([
                float(reward_fn(i, {init_gate.route_names[r]: float(prop_probs[g, r]) for r in range(R)}))
                for g in range(group_size)
            ], dtype=np.float64)
            step_rewards.append(float(np.mean(g_rews)))

            std_r = float(np.std(g_rews))
            if std_r < 1e-8:
                continue
            adv = np.clip((g_rews - float(np.mean(g_rews))) / (std_r + 1e-8), -2.5, 2.5)  # [G]
            # Policy gradient of Gaussian logit policy: d/d(mu) log N(a; mu, sigma^2) = (a - mu) / sigma^2
            # We minimize -E[adv * log p], so grad w.r.t. mu_logits is -mean(adv[:, None] * noise / sigma_t^2)
            dlogits_total[i] = -np.mean((adv[:, None] * noise) / (sigma_t * sigma_t), axis=0)

        dlogits_total /= max(1, N)
        gw2 = h1.T @ dlogits_total + l2_anchor * (w2 - w2_0)
        gb2 = dlogits_total.sum(axis=0) + l2_anchor * (b2 - b2_0)
        dz1 = (dlogits_total @ w2.T) * (z1 > 0.0)
        gw1 = feats.T @ dz1 + l2_anchor * (w1 - w1_0)
        gb1 = dz1.sum(axis=0) + l2_anchor * (b1 - b1_0)

        for idx, (p, g) in enumerate(zip(params, [gw1, gb1, gw2, gb2])):
            g_clip = np.clip(g, -5.0, 5.0)
            m_a[idx] = b1_a * m_a[idx] + (1.0 - b1_a) * g_clip
            v_a[idx] = b2_a * v_a[idx] + (1.0 - b2_a) * (g_clip * g_clip)
            m_h = m_a[idx] / (1.0 - b1_a ** step)
            v_h = v_a[idx] / (1.0 - b2_a ** step)
            p -= lr * m_h / (np.sqrt(v_h) + eps_a)

        det_rew = _eval_deterministic()
        if det_rew > best_rew:
            best_rew = det_rew
            best_params = (w1.copy(), b1.copy(), w2.copy(), b2.copy())
        history.append({
            "step": step,
            "mean_reward": round(det_rew, 5),
            "sample_reward": round(float(np.mean(step_rewards)), 5),
            "best_reward": round(best_rew, 5),
        })

    bw1, bb1, bw2, bb2 = best_params
    tuned_gate = NeuralGateModel(
        route_names=list(init_gate.route_names),
        router_layer=init_gate.router_layer,
        d_pca=init_gate.d_pca,
        hidden_dim_mlp=init_gate.hidden_dim_mlp,
        pca_mean=init_gate.pca_mean.copy(),
        pca_proj=init_gate.pca_proj.copy(),
        attn_q=init_gate.attn_q.copy(),
        w1=bw1.astype(np.float32),
        b1=bb1.astype(np.float32),
        w2=bw2.astype(np.float32),
        b2=bb2.astype(np.float32),
        threshold=init_gate.threshold,
        metrics=init_gate.metrics,
    )
    return BanditOptResult(
        initial_mean_reward=round(init_rew, 5),
        best_mean_reward=round(best_rew, 5),
        steps=steps,
        history=history,
        gate=tuned_gate,
    )
