"""CAST v3+ Runtime Primitives & Native Bundle Exporter for OpenCAST v0.5.

Brings all 3 production runtime upgrades into OpenCAST's cross-model pipeline:
  1. Phase-Split Routing (`route_map: [prefill, think, answer]`):
       - Prefill:  -1 (off — zero prompt-comprehension distortion)
       - <think>:  `anti_overthink` (brevity) only
       - Answer:   specialist vector (`code_rigor`, `anti_slop`, `structured_format`,
                   `factual_grounded`, `concise_direct`, `step_by_step`, `creative_voice`)
       - Control/OOD: `[-1, -1, -1]` (clean bypass)
  2. Delayed Ramping (`think_ramp_start` -> `think_ramp_end`) + Leaky-PID Loop-Breaker
     with gentle `</think>` exit bias when a thinking loop is detected.
  3. Rank-32 Subspace OOD-Abstention (`Rank32OODGate`): projects L2-normalized activations
     onto the top-k (default 32) SVD subspace of in-distribution prompts and checks BOTH
     orthogonal residual distance `||(I - U U^T) h_u||_2` and Mahalanobis radius in-subspace.

Exports a single verified `CAST v3+` bundle (`.gguf` + `.json` sidecar + zero-dependency
C++17 runtime header `cast_v3plus_runtime.h`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np

from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.router.dataset import EXTENDED_8_ROUTES


@dataclass
class Rank32OODGate:
    """Rank-k (default 32) SVD Subspace OOD-Abstention Gate."""

    rank: int
    mean_u: np.ndarray        # [D] float32
    basis: np.ndarray         # [D, k] float32 orthonormal columns
    sub_std: np.ndarray       # [k] float32 std along each principal axis
    max_orth_res: float       # calibrated 99th-pct orthogonal residual threshold
    max_sub_maha: float       # calibrated 99th-pct in-subspace Mahalanobis threshold

    @classmethod
    def fit(cls, X_in_dist: np.ndarray, rank: int = 32, quantile: float = 0.99, margin: float = 1.15) -> "Rank32OODGate":
        X = np.asarray(X_in_dist, dtype=np.float64)
        norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        X_u = X / norms
        mu = np.mean(X_u, axis=0)
        centered = X_u - mu[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(int(rank), vt.shape[0], X.shape[1])
        U = vt[:k].T  # [D, k]
        Z = centered @ U  # [N, k]
        recon = Z @ U.T
        orth_res = np.linalg.norm(centered - recon, axis=1)
        sub_std = np.maximum(np.std(Z, axis=0), 1e-3)
        sub_maha = np.sqrt(np.mean((Z / sub_std[None, :]) ** 2, axis=1))
        return cls(
            rank=k,
            mean_u=mu.astype(np.float32),
            basis=U.astype(np.float32),
            sub_std=sub_std.astype(np.float32),
            max_orth_res=round(float(np.quantile(orth_res, quantile) * margin + 0.02), 5),
            max_sub_maha=round(float(np.quantile(sub_maha, quantile) * margin + 0.25), 5),
        )

    def score(self, h: np.ndarray) -> tuple[float, float, bool]:
        """Return `(orth_residual, sub_mahalanobis, is_ood)` for a single hidden state `[D]`."""
        x = np.asarray(h, dtype=np.float64).ravel()
        x_u = x / max(float(np.linalg.norm(x)), 1e-8)
        c = x_u - self.mean_u.astype(np.float64)
        U = self.basis.astype(np.float64)
        z = c @ U
        orth = float(np.linalg.norm(c - z @ U.T))
        maha = float(np.sqrt(np.mean((z / np.maximum(self.sub_std.astype(np.float64), 1e-3)) ** 2)))
        is_ood = (orth > self.max_orth_res) or (maha > self.max_sub_maha)
        return round(orth, 5), round(maha, 5), bool(is_ood)


@dataclass
class DelayedRampConfig:
    """Delayed ramping schedule for `<think>` anti-overthink steering."""

    think_ramp_start: int = 384
    think_ramp_end: int = 2048
    answer_scale_mult: float = 1.0

    def think_multiplier(self, think_step: int) -> float:
        """Return smooth ramp multiplier in `[0, 1]` at decode step `think_step` inside `<think>`."""
        if think_step <= self.think_ramp_start:
            return 0.0
        if think_step >= self.think_ramp_end:
            return 1.0
        span = max(1, self.think_ramp_end - self.think_ramp_start)
        t = (think_step - self.think_ramp_start) / span
        # Smoothstep 3t^2 - 2t^3 for zero-jerk ramp-in
        return float(t * t * (3.0 - 2.0 * t))


@dataclass
class LeakyPIDLoopBreaker:
    """Leaky-PID Loop-Breaker for detecting circular `<think>` loops and triggering `</think>` exit."""

    kp: float = 0.65
    ki: float = 0.25
    kd: float = 0.10
    decay: float = 0.85
    loop_threshold: float = 0.72
    exit_logit_bias: float = 4.5

    _integral: float = 0.0
    _prev_err: float = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_err = 0.0

    def step(self, repetition_signal: float) -> tuple[float, float]:
        """Update PID state with current loop/repetition signal in `[0, 1]`.

        Returns `(control_mult_boost, think_exit_logit_bias)`.
        """
        err = max(0.0, float(repetition_signal) - 0.35)
        self._integral = self.decay * self._integral + err
        deriv = err - self._prev_err
        self._prev_err = err
        u = self.kp * err + self.ki * self._integral + self.kd * deriv
        if u >= self.loop_threshold:
            boost = min(1.5, 1.0 + 0.5 * (u - self.loop_threshold))
            bias = self.exit_logit_bias * min(1.5, u / max(1e-4, self.loop_threshold))
            return round(float(boost), 4), round(float(bias), 4)
        return 1.0, 0.0


def build_default_phase_route_map(route_names: list[str] | tuple[str, ...] = EXTENDED_8_ROUTES) -> dict[str, list[int]]:
    """Build `[prefill_expert, think_expert, answer_expert]` phase-split route map.

    `-1` means bypass (no steering).
    - Prefill is ALWAYS `-1` (zero prompt-encoding distortion).
    - `<think>` uses `anti_overthink` (index 0) on all active reasoning/coding/format routes.
    - Answer uses the domain specialist vector.
    - `bypass` / `neutral_strict` uses `[-1, -1, -1]`.
    """
    names = list(route_names)
    ao_idx = names.index("anti_overthink") if "anti_overthink" in names else 0
    rmap: dict[str, list[int]] = {"neutral_strict": [-1, -1, -1]}
    for i, r in enumerate(names):
        if r == "anti_overthink":
            rmap[r] = [-1, ao_idx, -1]
        elif r in ("creative_voice", "anti_slop"):
            # Prose/creative routes: light brevity in think, specialist in answer
            rmap[r] = [-1, ao_idx, i]
        else:
            # code_rigor, structured_format, factual_grounded, concise_direct, step_by_step
            rmap[r] = [-1, ao_idx, i]
    return rmap


def export_cast_v3plus_cpp_header(
    out_path: str | Path,
    route_names: list[str],
    route_map: dict[str, list[int]],
    ramp: DelayedRampConfig,
    pid: LeakyPIDLoopBreaker,
    ood_gate: Rank32OODGate,
) -> Path:
    """Export zero-dependency C++17 runtime header for phase-split routing, delayed ramp, PID & Rank-32 OOD."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    R = len(route_names)
    # Build dense [R+1][3] route_map table (index R = neutral_strict / bypass)
    rmap_rows = [route_map.get(r, [-1, 0, i]) for i, r in enumerate(route_names)]
    rmap_rows.append([-1, -1, -1])

    lines = [
        "// Auto-generated by OpenCAST v0.5 CAST v3+ Exporter (zero-dependency C++17)",
        "#pragma once",
        "#include <cmath>",
        "",
        "namespace opencast_cast_v3plus {",
        f"static constexpr int kNumExperts = {R};",
        f"static constexpr int kOodRank = {ood_gate.rank};",
        f"static constexpr float kOodMaxOrthRes = {ood_gate.max_orth_res:.6f}f;",
        f"static constexpr float kOodMaxSubMaha = {ood_gate.max_sub_maha:.6f}f;",
        f"static constexpr int kThinkRampStart = {ramp.think_ramp_start};",
        f"static constexpr int kThinkRampEnd = {ramp.think_ramp_end};",
        f"static constexpr float kPidKp = {pid.kp:.6f}f;",
        f"static constexpr float kPidKi = {pid.ki:.6f}f;",
        f"static constexpr float kPidKd = {pid.kd:.6f}f;",
        f"static constexpr float kPidDecay = {pid.decay:.6f}f;",
        f"static constexpr float kPidLoopThreshold = {pid.loop_threshold:.6f}f;",
        f"static constexpr float kPidExitLogitBias = {pid.exit_logit_bias:.6f}f;",
        "",
        "// Phase enum: 0 = PREFILL, 1 = THINK, 2 = ANSWER",
        f"static constexpr int kRouteMap[{R + 1}][3] = {{",
    ]
    for row in rmap_rows:
        lines.append(f"    {{{row[0]}, {row[1]}, {row[2]}}},")
    lines.extend([
        "};",
        "",
        "inline int active_expert_for_phase(int route_id, int phase) {",
        f"    if (route_id < 0 || route_id >= {R + 1} || phase < 0 || phase > 2) return -1;",
        "    return kRouteMap[route_id][phase];",
        "}",
        "",
        "inline float think_ramp_multiplier(int think_step) {",
        "    if (think_step <= kThinkRampStart) return 0.0f;",
        "    if (think_step >= kThinkRampEnd) return 1.0f;",
        "    float t = float(think_step - kThinkRampStart) / float(kThinkRampEnd - kThinkRampStart);",
        "    return t * t * (3.0f - 2.0f * t);",
        "}",
        "",
        "struct LeakyPidState {",
        "    float integral = 0.0f;",
        "    float prev_err = 0.0f;",
        "    inline void step(float rep_signal, float& out_boost, float& out_exit_bias) {",
        "        float err = rep_signal > 0.35f ? (rep_signal - 0.35f) : 0.0f;",
        "        integral = kPidDecay * integral + err;",
        "        float deriv = err - prev_err;",
        "        prev_err = err;",
        "        float u = kPidKp * err + kPidKi * integral + kPidKd * deriv;",
        "        if (u >= kPidLoopThreshold) {",
        "            float b = 1.0f + 0.5f * (u - kPidLoopThreshold);",
        "            out_boost = b < 1.5f ? b : 1.5f;",
        "            float r = u / (kPidLoopThreshold > 1e-4f ? kPidLoopThreshold : 1e-4f);",
        "            out_exit_bias = kPidExitLogitBias * (r < 1.5f ? r : 1.5f);",
        "        } else {",
        "            out_boost = 1.0f;",
        "            out_exit_bias = 0.0f;",
        "        }",
        "    }",
        "};",
        "} // namespace opencast_cast_v3plus",
        "",
    ])
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def export_cast_v3plus_bundle(
    out_dir: str | Path,
    *,
    arch: str,
    base_model: str,
    route_names: list[str],
    expert_vectors_by_layer: dict[str, dict[int, np.ndarray]],
    alpha_per_route: dict[str, float],
    router_layer: int,
    ood_gate: Rank32OODGate,
    ramp: DelayedRampConfig | None = None,
    pid: LeakyPIDLoopBreaker | None = None,
    steering_mode: str = "additive",
    gate_tau: float = 0.0,
) -> tuple[Path, Path, Path]:
    """Export a complete `CAST v3+` bundle (`.gguf` + `.json` sidecar + `cast_v3plus_runtime.h`)."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ramp_cfg = ramp or DelayedRampConfig()
    pid_cfg = pid or LeakyPIDLoopBreaker()
    rmap = build_default_phase_route_map(route_names)

    # Stack per-layer expert matrices `direction.<l>` with shape [D, E] (CAST v3+ flat layout)
    all_lids = sorted({lid for vecs in expert_vectors_by_layer.values() for lid in vecs.keys()})
    tensors: dict[str, np.ndarray] = {}
    for lid in all_lids:
        cols = []
        for r in route_names:
            v = expert_vectors_by_layer[r][lid].astype(np.float64)
            v = v / max(float(np.linalg.norm(v)), 1e-8)
            cols.append(v.astype(np.float32))
        tensors[f"direction.{lid}"] = np.stack(cols, axis=1)  # [D, E]

    # Store Rank-32 OOD subspace tensors directly in the GGUF bundle
    tensors["ood.mean_u"] = ood_gate.mean_u.astype(np.float32)
    tensors["ood.basis"] = ood_gate.basis.astype(np.float32)
    tensors["ood.sub_std"] = ood_gate.sub_std.astype(np.float32)

    sidecar: dict[str, Any] = {
        "schema": "opencast.cast_v3plus.v1",
        "mode": "cast",
        "arch": arch,
        "base_model": base_model,
        "router_layer": int(router_layer),
        "layer_range": [all_lids[0], all_lids[-1]] if all_lids else [0, 0],
        "experts": list(route_names),
        "expert_scales": {r: round(float(alpha_per_route.get(r, 0.025)), 5) for r in route_names},
        "route_map": rmap,
        "inject_mode": steering_mode,
        "gate_tau": float(gate_tau),
        "think_ramp": {
            "start_tokens": ramp_cfg.think_ramp_start,
            "end_tokens": ramp_cfg.think_ramp_end,
            "answer_scale_mult": ramp_cfg.answer_scale_mult,
        },
        "leaky_pid": {
            "kp": pid_cfg.kp,
            "ki": pid_cfg.ki,
            "kd": pid_cfg.kd,
            "decay": pid_cfg.decay,
            "loop_threshold": pid_cfg.loop_threshold,
            "exit_logit_bias": pid_cfg.exit_logit_bias,
        },
        "rank32_ood": {
            "rank": ood_gate.rank,
            "max_orth_res": ood_gate.max_orth_res,
            "max_sub_maha": ood_gate.max_sub_maha,
        },
    }
    gguf_path = od / f"{arch}-cast-v3plus.gguf"
    _, written_gguf = write_cast4_gguf(gguf_path, tensors, arch=arch, sidecar_meta=sidecar)
    json_path = written_gguf.with_suffix(".json")
    if not json_path.exists():
        json_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    hdr_path = export_cast_v3plus_cpp_header(
        od / "cast_v3plus_runtime.h", route_names, rmap, ramp_cfg, pid_cfg, ood_gate,
    )
    return written_gguf, json_path, hdr_path
