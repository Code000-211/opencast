"""OpenCAST v0.7 Automatic Calibrator (Zero Manual Tuning).

Replaces hand-tuned per-model hyperparameters with four fully automatic,
model-agnostic calibration primitives:

  1. `detect_think_end_id(base_url, model_name=None)`
     Queries Radiance `/tokenize` (stripping automatic BOS tokens if present) and
     validates with a live `/v1/chat/completions` probe so thinking models never
     silently fall back to `think_end_id = -1`.
  2. `select_fisher_layer_band(taps_by_layer, labels, band_width=6)`
     Computes multi-class Trace-Fisher separability + directional SNR + outlier/cliff
     guards across all tapped layers to pick `steering_band = (start_L, end_L)` and
     optimal `router_layer`.
  3. `compute_per_layer_target_cos(pos_taps_by_expert, neg_taps_by_expert, expert_vecs, percentile=65.0)`
     Computes HY4-Flash-grade per-expert per-layer geodesic cosine clamps
     `expert_target_cos[E, L]` clamped to `[0.04, 0.25]`.
  4. `extract_decode_contrastive_vectors(rollout_records, prefill_or_decode_taps, fallback_prompt_vecs=None)`
     Extracts per-layer unit directions for `anti_overthink`, `think_exit`, and
     `loop_brake` from real rollout outcomes + activations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable, Sequence
import urllib.request

import numpy as np

from opencast.extract.decode_contrastive import extract_decode_contrastive_direction


DEFAULT_THINK_END_MARKERS: tuple[str, ...] = (
    "</think>",
    "<channel|>",
    "<|end_of_thought|>",
    "[/THOUGHT]",
)


@dataclass(frozen=True)
class ThinkEndDetection:
    """Result of automatic `think_end_id` discovery against a live Radiance server."""

    token_id: int
    marker: str | None
    method: str
    candidates: dict[str, int] = field(default_factory=dict)
    is_thinking_model: bool = False

    def __int__(self) -> int:
        return self.token_id


@dataclass(frozen=True)
class FisherLayerSelection:
    """Result of multi-class Fisher + SNR layer-band and router-layer selection."""

    steering_band: tuple[int, int]
    router_layer: int
    band_layers: list[int]
    per_layer_scores: dict[int, dict[str, float]]
    outlier_layers: list[int] = field(default_factory=list)
    cliff_layer: int | None = None


@dataclass(frozen=True)
class DecodeContrastiveResult:
    """Per-layer decode-contrastive unit directions for v0.7 runtime hooks."""

    anti_overthink: dict[int, np.ndarray]
    think_exit: dict[int, np.ndarray]
    loop_brake: dict[int, np.ndarray]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def stack_for_band(self, band_layers: Sequence[int]) -> dict[str, np.ndarray]:
        """Stack `(len(band_layers), hidden_dim)` float32 arrays for `.ocv6` v3 export."""
        layers = [int(l) for l in band_layers]
        return {
            "anti_overthink": np.stack([self.anti_overthink[l] for l in layers], axis=0).astype(np.float32),
            "think_exit": np.stack([self.think_exit[l] for l in layers], axis=0).astype(np.float32),
            "loop_brake": np.stack([self.loop_brake[l] for l in layers], axis=0).astype(np.float32),
        }


# ---------------------------------------------------------------------------
# 1. Automatic `think_end_id` Detection
# ---------------------------------------------------------------------------

def _default_http_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_base_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url


def _extract_token_list(resp: dict[str, Any]) -> list[int]:
    raw = resp.get("tokens")
    if raw is None:
        raw = resp.get("ids")
    if not isinstance(raw, list):
        return []
    out: list[int] = []
    for item in raw:
        if isinstance(item, int):
            out.append(item)
        elif isinstance(item, dict) and "id" in item:
            out.append(int(item["id"]))
    return out


def _query_tokenize_single(
    root_url: str,
    marker: str,
    bos_prefix: list[int],
    *,
    timeout: float,
    post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]],
) -> int | None:
    tok_url = f"{root_url}/tokenize"
    for body in ({"content": marker, "add_special": False}, {"content": marker}):
        try:
            resp = post_fn(tok_url, body, timeout)
        except Exception:  # noqa: BLE001
            continue
        toks = _extract_token_list(resp)
        if not toks:
            continue
        if len(toks) == 1:
            return int(toks[0])
        if bos_prefix and len(toks) == len(bos_prefix) + 1 and toks[: len(bos_prefix)] == bos_prefix:
            return int(toks[-1])
    return None


def _preferred_marker_order(model_name: str | None, markers: Sequence[str]) -> list[str]:
    ordered = list(markers)
    if model_name and "gemma" in model_name.lower() and "<channel|>" in ordered:
        ordered.remove("<channel|>")
        ordered.insert(0, "<channel|>")
    return ordered


def detect_think_end_id(
    base_url: str,
    model_name: str | None = None,
    *,
    markers: tuple[str, ...] = DEFAULT_THINK_END_MARKERS,
    timeout: float = 30.0,
    http_post: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
) -> ThinkEndDetection:
    """Auto-detect and validate the single-token `think_end_id` from a Radiance server.

    Queries `/tokenize` for standard closing-thought markers (`</think>`, `<channel|>`,
    `<|end_of_thought|>`, `[/THOUGHT]`), strips any automatic BOS prefix, and verifies
    against a live `/v1/chat/completions` probe with `logprobs=True`.
    """
    post_fn = http_post or _default_http_post
    root_url = _normalize_base_url(base_url)
    ordered_markers = _preferred_marker_order(model_name, markers)

    # Detect whether `/tokenize` automatically prepends a BOS token
    bos_prefix: list[int] = []
    try:
        empty_resp = post_fn(f"{root_url}/tokenize", {"content": ""}, timeout)
        bos_prefix = _extract_token_list(empty_resp)
    except Exception:  # noqa: BLE001
        bos_prefix = []

    candidates: dict[str, int] = {}
    for m in ordered_markers:
        tid = _query_tokenize_single(root_url, m, bos_prefix, timeout=timeout, post_fn=post_fn)
        if tid is not None and tid >= 0:
            candidates[m] = tid

    # Live chat probe (verifies both whether model emits reasoning AND exact closing token)
    probe_prompts = (
        "Compute 17 * 23 and answer with only the final integer.",
        "What is the capital of France? Reply in one word.",
    )
    chat_url = f"{root_url}/v1/chat/completions"
    req_model = model_name or "target"
    saw_reasoning = False
    observed_marker_from_text: str | None = None
    observed_logprob_id_for_marker: tuple[str, int] | None = None

    for prompt in probe_prompts:
        try:
            resp = post_fn(
                chat_url,
                {
                    "model": req_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "logprobs": True,
                },
                timeout,
            )
        except Exception:  # noqa: BLE001
            continue

        choices = resp.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        msg = ch.get("message") or {}
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        content = str(msg.get("content") or "")

        if reasoning.strip():
            saw_reasoning = True
        for m in ordered_markers:
            if m in content or m in reasoning:
                saw_reasoning = True
                observed_marker_from_text = m
                break

        lp_entries = ((ch.get("logprobs") or {}).get("content")) or []
        ids_seen = {int(e["id"]) for e in lp_entries if isinstance(e, dict) and "id" in e}
        tok_entries = [e for e in lp_entries if isinstance(e, dict)]

        # 1. Exact ID match in live logprobs (highest confidence)
        for m in ordered_markers:
            cid = candidates.get(m)
            if cid is not None and cid in ids_seen:
                return ThinkEndDetection(
                    token_id=cid,
                    marker=m,
                    method="live_logprobs_id_verified",
                    candidates=candidates,
                    is_thinking_model=True,
                )

        # 2. Exact marker token text in live logprobs (covers servers where /tokenize failed or omitted id)
        for e in tok_entries:
            t_str = str(e.get("token") or "")
            for m in ordered_markers:
                if t_str == m:
                    if "id" in e:
                        observed_logprob_id_for_marker = (m, int(e["id"]))
                        return ThinkEndDetection(
                            token_id=int(e["id"]),
                            marker=m,
                            method="live_logprobs_text_verified",
                            candidates={**candidates, m: int(e["id"])},
                            is_thinking_model=True,
                        )
                    if m in candidates:
                        return ThinkEndDetection(
                            token_id=candidates[m],
                            marker=m,
                            method="live_logprobs_text_matched_tokenize",
                            candidates=candidates,
                            is_thinking_model=True,
                        )

        if saw_reasoning and candidates:
            break

    # 3. Chat probe confirmed reasoning (e.g. Radiance stripped reasoning from logprobs)
    if saw_reasoning and candidates:
        if observed_marker_from_text and observed_marker_from_text in candidates:
            m = observed_marker_from_text
            return ThinkEndDetection(
                token_id=candidates[m],
                marker=m,
                method="tokenize_plus_text_marker_verified",
                candidates=candidates,
                is_thinking_model=True,
            )
        for m in ordered_markers:
            if m in candidates:
                return ThinkEndDetection(
                    token_id=candidates[m],
                    marker=m,
                    method="tokenize_plus_reasoning_probe",
                    candidates=candidates,
                    is_thinking_model=True,
                )

    # 4. Fallback if chat probe failed/unavailable but /tokenize found a clean single-token marker
    if candidates:
        for m in ordered_markers:
            if m in candidates:
                return ThinkEndDetection(
                    token_id=candidates[m],
                    marker=m,
                    method="tokenize_only_single_token",
                    candidates=candidates,
                    is_thinking_model=saw_reasoning,
                )

    if observed_logprob_id_for_marker is not None:
        m, tid = observed_logprob_id_for_marker
        return ThinkEndDetection(
            token_id=tid,
            marker=m,
            method="chat_probe_logprobs_fallback",
            candidates={m: tid},
            is_thinking_model=True,
        )

    return ThinkEndDetection(
        token_id=-1,
        marker=None,
        method="not_found",
        candidates=candidates,
        is_thinking_model=saw_reasoning,
    )


# ---------------------------------------------------------------------------
# 2. Automatic Multi-Class Fisher Layer-Band & Router-Layer Selection
# ---------------------------------------------------------------------------

def _normalize_class_labels(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim == 2:
        # Multi-label [N, R] -> class index (argmax of active routes, or R for bypass)
        row_sums = np.sum(arr, axis=1)
        cls = np.argmax(arr, axis=1).astype(np.int64)
        cls = np.where(row_sums > 0, cls, arr.shape[1])
        return cls
    if arr.ndim != 1:
        raise ValueError(f"labels must be 1D or 2D, got shape {arr.shape}")
    return arr.astype(np.int64)


def select_fisher_layer_band(
    taps_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    band_width: int = 6,
    *,
    mid_lo_frac: float = 0.20,
    mid_hi_frac: float = 0.80,
    outlier_sigma: float = 3.5,
    cliff_cos_thresh: float = 0.85,
) -> FisherLayerSelection:
    """Select optimal contiguous `steering_band` and `router_layer` via multi-class Fisher + SNR.

    Computes between-class / within-class variance trace ratio (`fisher`) and directional
    signal-to-noise ratio (`snr`) at every tapped layer, guards against MAD activation
    outliers and upper-stack unembedding cliffs, and returns the best contiguous band.
    """
    if not taps_by_layer:
        raise ValueError("taps_by_layer must not be empty")
    if band_width < 1:
        raise ValueError(f"band_width must be >= 1, got {band_width}")

    cls = _normalize_class_labels(labels)
    unique_classes = [int(c) for c in np.unique(cls) if np.sum(cls == c) >= 2]
    if len(unique_classes) < 2:
        raise ValueError("Need at least 2 classes with >= 2 samples each to compute Fisher separability")

    layer_ids = sorted(int(l) for l in taps_by_layer.keys())
    n_layers = max(layer_ids) + 1
    w_eff = min(int(band_width), len(layer_ids))

    per_layer: dict[int, dict[str, float]] = {}
    max_abs_by_l: dict[int, float] = {}
    mean_dir_by_l: dict[int, np.ndarray] = {}

    for lid in layer_ids:
        X = np.asarray(taps_by_layer[lid], dtype=np.float64)
        if X.ndim != 2 or X.shape[0] != cls.shape[0]:
            raise ValueError(
                f"Layer {lid}: taps shape {X.shape} incompatible with labels shape {cls.shape}"
            )
        valid_mask = np.isin(cls, unique_classes)
        Xv = X[valid_mask]
        yv = cls[valid_mask]
        n_tot = float(Xv.shape[0])
        mu_all = np.mean(Xv, axis=0)

        sb = 0.0
        sw = 0.0
        for c in unique_classes:
            Xc = Xv[yv == c]
            nc = float(Xc.shape[0])
            mu_c = np.mean(Xc, axis=0)
            sb += (nc / n_tot) * float(np.sum((mu_c - mu_all) ** 2))
            sw += (nc / n_tot) * float(np.mean(np.sum((Xc - mu_c) ** 2, axis=1)))

        fisher = sb / (sw + 1e-12)
        snr = float(np.sqrt(max(sb, 0.0)) / np.sqrt(sw + 1e-12))
        combined = fisher * (1.0 + snr)
        med_norm = float(np.median(np.linalg.norm(Xv, axis=1)))

        per_layer[lid] = {
            "fisher": round(fisher, 6),
            "snr": round(snr, 6),
            "combined": round(combined, 6),
            "median_norm": round(med_norm, 4),
        }
        max_abs_by_l[lid] = float(np.max(np.abs(Xv)))
        m_norm = float(np.linalg.norm(mu_all))
        mean_dir_by_l[lid] = mu_all / m_norm if m_norm > 1e-12 else mu_all

    # Outlier layer detection (MAD on max channel magnitude)
    mag_vals = np.array([max_abs_by_l[l] for l in layer_ids], dtype=np.float64)
    mag_med = float(np.median(mag_vals))
    mag_mad = float(np.median(np.abs(mag_vals - mag_med))) + 1e-6
    outlier_layers = [
        l for l in layer_ids if (max_abs_by_l[l] - mag_med) > outlier_sigma * 1.4826 * mag_mad
    ]
    outlier_set = set(outlier_layers)

    # Unembedding-cliff detection in upper third of stack
    cliff_layer: int | None = None
    upper_start = int(0.65 * n_layers)
    for i in range(1, len(layer_ids)):
        prev_l, curr_l = layer_ids[i - 1], layer_ids[i]
        if curr_l == prev_l + 1 and curr_l >= upper_start:
            cos_adj = float(np.dot(mean_dir_by_l[prev_l], mean_dir_by_l[curr_l]))
            if cos_adj < cliff_cos_thresh:
                cliff_layer = curr_l
                break

    # Safe mid-stack window for steering band
    lo_bound = int(np.floor(mid_lo_frac * (n_layers - 1)))
    hi_bound = int(np.ceil(mid_hi_frac * (n_layers - 1)))
    if cliff_layer is not None:
        hi_bound = min(hi_bound, cliff_layer - 1)

    candidate_windows: list[list[int]] = []
    for i in range(0, len(layer_ids) - w_eff + 1):
        win = layer_ids[i : i + w_eff]
        # Prefer contiguous integer bands inside [lo_bound, hi_bound]
        if win[-1] - win[0] == w_eff - 1 and win[0] >= lo_bound and win[-1] <= hi_bound:
            candidate_windows.append(win)

    if not candidate_windows:
        # Fallback: any contiguous window of width w_eff, or sliding slice over tapped layers
        for i in range(0, len(layer_ids) - w_eff + 1):
            win = layer_ids[i : i + w_eff]
            if win[-1] - win[0] == w_eff - 1:
                candidate_windows.append(win)
    if not candidate_windows:
        candidate_windows = [layer_ids[i : i + w_eff] for i in range(0, len(layer_ids) - w_eff + 1)]

    def _window_score(win: list[int]) -> float:
        vals = [
            per_layer[l]["combined"] * (0.75 if l in outlier_set else 1.0)
            for l in win
        ]
        return float(np.mean(vals))

    best_win = max(candidate_windows, key=_window_score)
    steering_band = (best_win[0], best_win[-1])

    # Router layer: highest Fisher separability among non-outlier, pre-cliff layers
    router_candidates = [
        l for l in layer_ids
        if (cliff_layer is None or l < cliff_layer) and l not in outlier_set
    ]
    if not router_candidates:
        router_candidates = list(layer_ids)
    router_layer = max(
        router_candidates,
        key=lambda l: (per_layer[l]["fisher"], per_layer[l]["snr"]),
    )

    return FisherLayerSelection(
        steering_band=steering_band,
        router_layer=int(router_layer),
        band_layers=list(best_win),
        per_layer_scores=per_layer,
        outlier_layers=outlier_layers,
        cliff_layer=cliff_layer,
    )


# ---------------------------------------------------------------------------
# 3. Per-Expert Per-Layer Geodesic Target Cosine (`expert_target_cos[E, L]`)
# ---------------------------------------------------------------------------

def _resolve_expert_taps(
    taps_by_expert: dict[Any, dict[int, np.ndarray]] | Sequence[dict[int, np.ndarray]],
    expert_idx: int,
    expert_names: Sequence[str] | None,
) -> dict[int, np.ndarray] | None:
    if isinstance(taps_by_expert, dict):
        if expert_idx in taps_by_expert:
            return taps_by_expert[expert_idx]
        if expert_names is not None and expert_idx < len(expert_names):
            name = expert_names[expert_idx]
            if name in taps_by_expert:
                return taps_by_expert[name]
        # Deterministic fallback by insertion order
        keys = list(taps_by_expert.keys())
        if expert_idx < len(keys):
            return taps_by_expert[keys[expert_idx]]
        return None
    if expert_idx < len(taps_by_expert):
        return taps_by_expert[expert_idx]
    return None


def compute_per_layer_target_cos(
    pos_taps_by_expert: dict[Any, dict[int, np.ndarray]] | Sequence[dict[int, np.ndarray]],
    neg_taps_by_expert: dict[Any, dict[int, np.ndarray]] | Sequence[dict[int, np.ndarray]],
    expert_vecs: dict[int, np.ndarray],
    percentile: float = 65.0,
    *,
    min_cos: float = 0.04,
    max_cos: float = 0.25,
    expert_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Compute per-expert, per-layer CNP target cosine matrix `expert_target_cos[E, L]`.

    Measures the empirical `percentile` (default p65, within HY4-Flash's p50–p75 sweet spot)
    of positive activation cosines along each expert's unit steering vector at each layer,
    clamped strictly to `[min_cos, max_cos]` (`[0.04, 0.25]`).
    """
    if not expert_vecs:
        raise ValueError("expert_vecs must not be empty")
    if not (0.0 < percentile <= 100.0):
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")

    layers = sorted(int(l) for l in expert_vecs.keys())
    first_mat = np.asarray(expert_vecs[layers[0]], dtype=np.float64)
    if first_mat.ndim != 2:
        raise ValueError(f"expert_vecs[{layers[0]}] must be 2D [E, D], got {first_mat.shape}")
    n_experts = int(first_mat.shape[0])
    out = np.full((n_experts, len(layers)), float(np.clip(0.14, min_cos, max_cos)), dtype=np.float32)

    for e in range(n_experts):
        pos_map = _resolve_expert_taps(pos_taps_by_expert, e, expert_names)
        neg_map = _resolve_expert_taps(neg_taps_by_expert, e, expert_names)
        for li, lid in enumerate(layers):
            v = np.asarray(expert_vecs[lid][e], dtype=np.float64)
            v_norm = float(np.linalg.norm(v))
            if v_norm < 1e-12 or pos_map is None or lid not in pos_map:
                continue
            v_unit = v / v_norm

            pos = np.asarray(pos_map[lid], dtype=np.float64)
            pos_norms = np.maximum(np.linalg.norm(pos, axis=1), 1e-8)
            c_pos = (pos @ v_unit) / pos_norms
            pos_q = float(np.percentile(c_pos, percentile))

            if neg_map is not None and lid in neg_map:
                neg = np.asarray(neg_map[lid], dtype=np.float64)
                neg_norms = np.maximum(np.linalg.norm(neg, axis=1), 1e-8)
                c_neg = (neg @ v_unit) / neg_norms
                neg_med = float(np.median(c_neg))
                # If positive and negative share a negative common-mode offset, use the contrast shift
                raw_target = pos_q if pos_q > 0.0 else (pos_q - neg_med)
            else:
                raw_target = pos_q

            out[e, li] = float(np.clip(raw_target, min_cos, max_cos))

    return out


# ---------------------------------------------------------------------------
# 4. Decode-Contrastive `anti_overthink`, `think_exit`, and `loop_brake`
# ---------------------------------------------------------------------------

def _record_loop_entropy(rec: dict[str, Any]) -> float:
    if "loop_entropy" in rec and rec["loop_entropy"] is not None:
        return float(rec["loop_entropy"])
    if "repetition_score" in rec and rec["repetition_score"] is not None:
        return float(np.clip(1.0 - float(rec["repetition_score"]), 0.0, 1.0))
    txt = str(rec.get("reasoning") or rec.get("reasoning_content") or rec.get("text") or "")
    if txt:
        m = re.search(r"<think>(.*?)(?:</think>|$)", txt, flags=re.DOTALL | re.IGNORECASE)
        body = m.group(1) if m else txt
        words = body.lower().split()
        if len(words) >= 8:
            ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            return float(len(set(ngrams)) / float(len(ngrams)))
    # Proxy from finish_reason + reasoning length when raw text is absent (e.g. stageB_ckpt.jsonl)
    if str(rec.get("finish_reason", "")).lower() == "length":
        return 0.35
    return 0.85


def _safe_extract_unit_dir(
    pos_acts: np.ndarray,
    neg_acts: np.ndarray,
    *,
    fallback: np.ndarray | None,
    lda_shrinkage: float,
    blend_with_fallback: float,
) -> tuple[np.ndarray, bool]:
    if pos_acts.shape[0] >= 4 and neg_acts.shape[0] >= 4:
        vec = extract_decode_contrastive_direction(
            pos_acts,
            neg_acts,
            prefill_dir=fallback,
            decode_blend=(1.0 - blend_with_fallback) if fallback is not None else 1.0,
            lda_shrinkage=lda_shrinkage,
        )
        return vec.astype(np.float32), False
    if pos_acts.shape[0] >= 1 and neg_acts.shape[0] >= 1:
        diff = np.mean(pos_acts.astype(np.float64), axis=0) - np.mean(neg_acts.astype(np.float64), axis=0)
        n = float(np.linalg.norm(diff))
        if n > 1e-8:
            u = (diff / n).astype(np.float32)
            if fallback is not None:
                fb = np.asarray(fallback, dtype=np.float32)
                fb /= max(float(np.linalg.norm(fb)), 1e-8)
                if float(np.dot(u, fb)) < 0.0:
                    u = -u
                mix = (1.0 - blend_with_fallback) * u + blend_with_fallback * fb
                return (mix / max(float(np.linalg.norm(mix)), 1e-8)).astype(np.float32), False
            return u, False
    if fallback is not None:
        fb = np.asarray(fallback, dtype=np.float32)
        return (fb / max(float(np.linalg.norm(fb)), 1e-8)).astype(np.float32), True
    raise ValueError("Insufficient positive/negative samples and no fallback vector provided.")


def extract_decode_contrastive_vectors(
    rollout_records: Sequence[dict[str, Any]],
    prefill_or_decode_taps: dict[int, np.ndarray],
    fallback_prompt_vecs: dict[str, dict[int, np.ndarray]] | dict[int, np.ndarray] | None = None,
    *,
    lda_shrinkage: float = 0.20,
    blend_with_fallback: float = 0.35,
    short_quantile: float = 0.35,
    long_quantile: float = 0.65,
) -> DecodeContrastiveResult:
    """Extract per-layer `anti_overthink`, `think_exit`, and `loop_brake` unit directions.

    Supports both rollout-level prefill/decode taps (`rollout_records` aligned with rows of
    `prefill_or_decode_taps[layer]`) and explicit decode-phase tags (`phase` in
    `"late_think" | "early_think" | "looping" | "productive"`).
    """
    if not prefill_or_decode_taps:
        raise ValueError("prefill_or_decode_taps must not be empty")
    layers = sorted(int(l) for l in prefill_or_decode_taps.keys())
    n_rows = int(np.asarray(prefill_or_decode_taps[layers[0]]).shape[0])

    # Normalize record metadata
    tokens_list: list[int] = []
    indices: list[int] = []
    censored: list[bool] = []
    entropies: list[float] = []
    phases: list[str] = []

    for i, rec in enumerate(rollout_records):
        b = rec.get("B") if isinstance(rec.get("B"), dict) else rec
        idx = int(rec.get("row_idx", b.get("row_idx", i)))
        if idx < 0 or idx >= n_rows:
            continue
        indices.append(idx)
        toks = int(b.get("completion_tokens", b.get("tokens", 0)))
        tokens_list.append(toks)
        fr = str(b.get("finish_reason", "")).lower()
        censored.append(fr == "length" or bool(b.get("censored", False)))
        entropies.append(_record_loop_entropy(b))
        phases.append(str(b.get("phase", rec.get("phase", ""))).lower())

    idx_arr = np.asarray(indices, dtype=np.int64)
    tok_arr = np.asarray(tokens_list, dtype=np.float64)
    cen_arr = np.asarray(censored, dtype=bool)
    ent_arr = np.asarray(entropies, dtype=np.float64)
    phase_arr = np.asarray(phases, dtype=object)

    # 1. anti_overthink split: short & clean vs long or censored
    if idx_arr.size > 0:
        q_lo = float(np.quantile(tok_arr, short_quantile))
        q_hi = float(np.quantile(tok_arr, long_quantile))
        ao_pos_idx = idx_arr[(~cen_arr) & (tok_arr <= q_lo)]
        ao_neg_idx = idx_arr[cen_arr | (tok_arr >= q_hi)]
        if ao_pos_idx.size < 4:
            order = np.argsort(tok_arr)
            k = max(1, idx_arr.size // 3)
            ao_pos_idx = idx_arr[order[:k]]
        if ao_neg_idx.size < 4:
            order = np.argsort(tok_arr)
            k = max(1, idx_arr.size // 3)
            ao_neg_idx = idx_arr[order[-k:]]
    else:
        ao_pos_idx = np.zeros(0, dtype=np.int64)
        ao_neg_idx = np.zeros(0, dtype=np.int64)

    # 2. think_exit split: explicit late_think vs early_think (or looping fallback), OR clean-exit vs censored/very-long
    late_mask = phase_arr == "late_think"
    early_only_mask = phase_arr == "early_think"
    early_mask = early_only_mask if np.sum(early_only_mask) >= 4 else (early_only_mask | (phase_arr == "looping"))
    if np.sum(late_mask) >= 4 and np.sum(early_mask) >= 4:
        te_pos_idx = idx_arr[late_mask]
        te_neg_idx = idx_arr[early_mask]
    elif idx_arr.size > 0:
        te_pos_idx = idx_arr[~cen_arr]
        te_neg_idx = idx_arr[cen_arr]
        if te_neg_idx.size < 4:
            q_top = float(np.quantile(tok_arr, 0.75))
            te_neg_idx = idx_arr[tok_arr >= q_top]
            te_pos_idx = idx_arr[tok_arr < q_top]
    else:
        te_pos_idx = np.zeros(0, dtype=np.int64)
        te_neg_idx = np.zeros(0, dtype=np.int64)

    # 3. loop_brake split: productive (high entropy / non-looping) vs looping (low entropy / censored)
    prod_mask = phase_arr == "productive"
    loop_mask = phase_arr == "looping"
    if np.sum(prod_mask) >= 4 and np.sum(loop_mask) >= 4:
        lb_pos_idx = idx_arr[prod_mask]
        lb_neg_idx = idx_arr[loop_mask]
    elif idx_arr.size > 0:
        lb_neg_idx = idx_arr[(ent_arr < 0.55) | cen_arr]
        lb_pos_idx = idx_arr[(ent_arr >= 0.65) & (~cen_arr)]
        if lb_neg_idx.size < 4 or lb_pos_idx.size < 4:
            ent_order = np.argsort(ent_arr)
            k = max(1, idx_arr.size // 3)
            lb_neg_idx = idx_arr[ent_order[:k]]
            lb_pos_idx = idx_arr[ent_order[-k:]]
    else:
        lb_pos_idx = np.zeros(0, dtype=np.int64)
        lb_neg_idx = np.zeros(0, dtype=np.int64)

    fb_raw = fallback_prompt_vecs or {}
    if fb_raw and all(isinstance(k, (int, np.integer)) for k in fb_raw.keys()):
        fb: dict[str, dict[int, np.ndarray]] = {
            "anti_overthink": {int(k): v for k, v in fb_raw.items()}
        }
    else:
        fb = fb_raw  # type: ignore[assignment]
    ao_out: dict[int, np.ndarray] = {}
    te_out: dict[int, np.ndarray] = {}
    lb_out: dict[int, np.ndarray] = {}
    used_fb = {"anti_overthink": False, "think_exit": False, "loop_brake": False}

    for lid in layers:
        X = np.asarray(prefill_or_decode_taps[lid], dtype=np.float32)

        ao_fb = (fb.get("anti_overthink") or {}).get(lid)
        ao_vec, fb_flag = _safe_extract_unit_dir(
            X[ao_pos_idx], X[ao_neg_idx],
            fallback=ao_fb,
            lda_shrinkage=lda_shrinkage,
            blend_with_fallback=blend_with_fallback,
        )
        ao_out[lid] = ao_vec
        used_fb["anti_overthink"] = used_fb["anti_overthink"] or fb_flag

        te_fb = (fb.get("think_exit") or {}).get(lid)
        te_vec, fb_flag = _safe_extract_unit_dir(
            X[te_pos_idx], X[te_neg_idx],
            fallback=te_fb if te_fb is not None else ao_vec,
            lda_shrinkage=lda_shrinkage,
            blend_with_fallback=blend_with_fallback if te_fb is not None else 0.0,
        )
        te_out[lid] = te_vec
        used_fb["think_exit"] = used_fb["think_exit"] or fb_flag

        lb_fb = (fb.get("loop_brake") or {}).get(lid)
        lb_vec, fb_flag = _safe_extract_unit_dir(
            X[lb_pos_idx], X[lb_neg_idx],
            fallback=lb_fb if lb_fb is not None else ao_vec,
            lda_shrinkage=lda_shrinkage,
            blend_with_fallback=blend_with_fallback if lb_fb is not None else 0.0,
        )
        lb_out[lid] = lb_vec
        used_fb["loop_brake"] = used_fb["loop_brake"] or fb_flag

    diagnostics = {
        "n_records": int(idx_arr.size),
        "n_layers": len(layers),
        "anti_overthink_split": (int(ao_pos_idx.size), int(ao_neg_idx.size)),
        "think_exit_split": (int(te_pos_idx.size), int(te_neg_idx.size)),
        "loop_brake_split": (int(lb_pos_idx.size), int(lb_neg_idx.size)),
        "used_fallback": used_fb,
    }
    return DecodeContrastiveResult(
        anti_overthink=ao_out,
        think_exit=te_out,
        loop_brake=lb_out,
        diagnostics=diagnostics,
    )
