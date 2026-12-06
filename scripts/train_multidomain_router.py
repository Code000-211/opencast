#!/usr/bin/env python3
"""OpenCAST v0.6.2 Multi-Domain + Long-Agentic Router Training & `.ocv6` Bundle Builder.

Pure-NumPy offline pipeline that:
  1. Loads per-model multi-domain prefill taps (all 8 `EXTENDED_8_ROUTES` + neutral/bypass)
     from `tap_hy4v2_<model>/layer_<L:02d>.bf16` (rows 160..279, user-only prompts).
  2. Loads per-model real long-context agentic prefill taps (~1,000 turns per model)
     from `long_gen/<model>/tap_L<L>.npy` + `stageA_meta.jsonl`, mapped to
     `anti_overthink` (0) + `code_rigor` (1) so long agentic turns never go OOD.
  3. Performs leak-free stratified train/val splitting (multi-domain stratified by exact
     label tuple; long-agentic grouped by task prefix when metadata is present) and
     class-balanced training (subsampling unique long-agentic training rows without
     duplication so routes 2..7 and bypass are never drowned out).
  4. Trains `opencast.router.linear_router.train_linear_router` (exact C++ `route_hidden()`
     compatible PCA+Ridge folded into dense `(R, E)` weights) across candidate fusion layers,
     selecting the best layer via held-out validation macro-F1 + long-agentic accuracy.
  5. Exports real-router `.ocv6` v2 bundles (both `routed` think+answer and `think_only`
     variants) reusing each model's existing 8 Lowdin-orthogonalized expert vectors and
     verified `think_end_id`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opencast.export.ocv6_bundle import OCV6_HEADER_FMT, Ocv6ExportConfig, export_ocv6_bundle
from opencast.router.dataset import EXTENDED_8_ROUTES, generate_multilabel_dataset_8v
from opencast.router.linear_router import LinearRouter, router_metrics, train_linear_router

OCV6_HEADER_V1_FMT = "<4sIiiiiiiiiiiifffffff"  # 80 bytes (version 1)
HEADER_V1_SIZE = struct.calcsize(OCV6_HEADER_V1_FMT)
HEADER_SIZE = struct.calcsize(OCV6_HEADER_FMT)
ROUTE_NAMES = list(EXTENDED_8_ROUTES)
THINK_ROUTES = {0, 1, 4, 5, 6}
ANSWER_ROUTES = {1, 5, 6}
DEFAULT_ALPHA_ANSWER = 0.016

DEFAULT_BACKUP_ROOT = Path("/root/.gemini/antigravity-cli/scratch/opencast_backup_iks")
DEFAULT_WORK_ROOT = DEFAULT_BACKUP_ROOT / "opencast_work_20261206"
DEFAULT_TMP_FULL = DEFAULT_BACKUP_ROOT / "tmp_full"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "v062_bundles"


@dataclass
class Ocv6BundleData:
    """Decoded contents of an `.ocv6` v2 binary bundle."""

    magic: bytes
    version: int
    n_layers: int
    hidden_dim: int
    n_routes: int
    n_experts: int
    router_layer: int
    lo_layer: int
    hi_layer: int
    ood_rank: int
    think_ramp_start: int
    think_ramp_end: int
    think_phase_cap: int
    alpha_think: float
    alpha_answer: float
    cnp_clamp: float
    pid_gain: float
    pid_decay: float
    ood_max_orth_res: float
    min_route_margin: float
    think_end_id: int
    reserved: int
    router_mu: np.ndarray
    router_W: np.ndarray
    router_b: np.ndarray
    route_map: np.ndarray
    ood_basis: np.ndarray
    expert_dirs: dict[int, np.ndarray]


def read_ocv6_bundle(path: str | Path) -> Ocv6BundleData:
    """Read and decode a binary `.ocv6` v1 or v2 bundle (exact parity with C++ `Ocv6Bundle::load_file`)."""
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_V1_SIZE:
        raise ValueError(f"{path}: truncated header ({len(raw)} < {HEADER_V1_SIZE} bytes)")
    magic, version = struct.unpack("<4sI", raw[:8])
    if magic != b"OCV6":
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version == 1:
        hdr = struct.unpack(OCV6_HEADER_V1_FMT, raw[:HEADER_V1_SIZE])
        think_end_id = -1
        reserved = 0
        off = HEADER_V1_SIZE
    elif version == 2:
        if len(raw) < HEADER_SIZE:
            raise ValueError(f"{path}: truncated v2 header ({len(raw)} < {HEADER_SIZE} bytes)")
        hdr = struct.unpack(OCV6_HEADER_FMT, raw[:HEADER_SIZE])
        think_end_id = int(hdr[20])
        reserved = int(hdr[21])
        off = HEADER_SIZE
    else:
        raise ValueError(f"{path}: unsupported ocv6 version {version}")

    E = int(hdr[3])
    R = int(hdr[4])
    X = int(hdr[5])
    lo = int(hdr[7])
    hi = int(hdr[8])
    K = max(0, int(hdr[9]))
    B = hi - lo + 1

    mu = np.frombuffer(raw, dtype=np.float32, count=E, offset=off).copy()
    off += E * 4
    W = np.frombuffer(raw, dtype=np.float32, count=R * E, offset=off).reshape(R, E).copy()
    off += R * E * 4
    b = np.frombuffer(raw, dtype=np.float32, count=R, offset=off).copy()
    off += R * 4
    rmap = np.frombuffer(raw, dtype=np.int32, count=R * 3, offset=off).reshape(R, 3).copy()
    off += R * 3 * 4
    if K > 0:
        ood = np.frombuffer(raw, dtype=np.float32, count=K * E, offset=off).reshape(K, E).copy()
        off += K * E * 4
    else:
        ood = np.zeros((0, E), dtype=np.float32)
    dirs_arr = np.frombuffer(raw, dtype=np.float32, count=B * X * E, offset=off).reshape(B, X, E).copy()
    off += B * X * E * 4
    if off != len(raw):
        raise ValueError(f"{path}: trailing/missing bytes (parsed {off}, file {len(raw)})")

    expert_dirs = {lo + bi: dirs_arr[bi] for bi in range(B)}
    return Ocv6BundleData(
        magic=magic,
        version=int(version),
        n_layers=int(hdr[2]),
        hidden_dim=E,
        n_routes=R,
        n_experts=X,
        router_layer=int(hdr[6]),
        lo_layer=lo,
        hi_layer=hi,
        ood_rank=K,
        think_ramp_start=int(hdr[10]),
        think_ramp_end=int(hdr[11]),
        think_phase_cap=int(hdr[12]),
        alpha_think=float(hdr[13]),
        alpha_answer=float(hdr[14]),
        cnp_clamp=float(hdr[15]),
        pid_gain=float(hdr[16]),
        pid_decay=float(hdr[17]),
        ood_max_orth_res=float(hdr[18]),
        min_route_margin=float(hdr[19]),
        think_end_id=think_end_id,
        reserved=reserved,
        router_mu=mu,
        router_W=W,
        router_b=b,
        route_map=rmap,
        ood_basis=ood,
        expert_dirs=expert_dirs,
    )


def cpp_route_hidden_ref(bundle: Ocv6BundleData, h: np.ndarray) -> int:
    """Bit-faithful Python reference of C++ `opencast_v06::Ocv6Bundle::route_hidden(const float* h)`."""
    h_f32 = np.asarray(h, dtype=np.float32).reshape(bundle.hidden_dim)
    hc = (h_f32 - bundle.router_mu.astype(np.float32)).astype(np.float32)
    norm2 = float(np.sum(hc.astype(np.float64) ** 2))
    h_norm = float(np.sqrt(max(norm2, 1e-12)))

    if bundle.ood_rank > 0 and bundle.ood_max_orth_res > 0.0:
        proj = bundle.ood_basis.astype(np.float64) @ hc.astype(np.float64)
        proj2 = float(np.sum(proj * proj))
        res2 = max(0.0, norm2 - proj2)
        if np.float32(np.sqrt(res2) / h_norm) > np.float32(bundle.ood_max_orth_res):
            return -1

    best_r = -1
    best_s = np.float32(-1e30)
    second_s = np.float32(-1e30)
    hc_f64 = hc.astype(np.float64)
    for r in range(bundle.n_routes):
        dot = float(bundle.router_b[r]) + float(np.dot(bundle.router_W[r].astype(np.float64), hc_f64))
        s = np.float32(dot)
        if s > best_s:
            second_s = best_s
            best_s = s
            best_r = r
        elif s > second_s:
            second_s = s

    if best_s <= np.float32(0.0) or (best_s - second_s) < np.float32(bundle.min_route_margin):
        return -1
    return int(best_r)


def build_8v_router_subset() -> list[Any]:
    """Exact 120-prompt multi-domain subset tapped in `tap_hy4v2_<model>` rows 160..279."""
    ds = generate_multilabel_dataset_8v()
    sel = []
    counts: dict[str, Any] = {"single": {}, "hybrid": {}, "bypass_ood": 0}
    for ex in ds:
        if ex.category == "single":
            key = tuple(ex.labels)
            if counts["single"].get(key, 0) < 6:
                counts["single"][key] = counts["single"].get(key, 0) + 1
                sel.append(ex)
        elif ex.category == "hybrid":
            key = tuple(ex.labels)
            if counts["hybrid"].get(key, 0) < 4:
                counts["hybrid"][key] = counts["hybrid"].get(key, 0) + 1
                sel.append(ex)
        elif ex.category == "bypass_ood":
            if counts["bypass_ood"] < 24:
                counts["bypass_ood"] += 1
                sel.append(ex)
    return sel


def load_bf16_rows(path: Path, hidden_dim: int) -> np.ndarray:
    """Decode raw bf16 binary tap rows into `(N, hidden_dim)` float32."""
    raw = np.fromfile(path, dtype=np.uint16)
    n_rows = raw.size // hidden_dim
    if n_rows * hidden_dim != raw.size:
        raise ValueError(f"{path}: size {raw.size} uint16 not divisible by hidden_dim={hidden_dim}")
    return (raw.reshape(n_rows, hidden_dim).astype(np.uint32) << 16).view(np.float32)


def stratified_multi_split(
    Y_multi: np.ndarray, val_frac: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/val split by exact multi-label tuple so all 8 routes + bypass appear in both."""
    rng = np.random.default_rng(seed)
    by_key: dict[tuple[int, ...], list[int]] = {}
    for idx, row in enumerate(Y_multi):
        key = tuple(int(v > 0.5) for v in row)
        by_key.setdefault(key, []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for key in sorted(by_key):
        idxs = list(by_key[key])
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_frac))) if len(idxs) >= 2 else 0
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(val_idx), dtype=np.int64)


def grouped_long_split(
    n_rows: int,
    task_groups: list[str] | None = None,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split long-agentic taps by task group (leak-free across multi-turn trajectories)."""
    rng = np.random.default_rng(seed)
    if task_groups is None or len(task_groups) != n_rows:
        perm = rng.permutation(n_rows)
        n_val = max(1, int(round(n_rows * val_frac)))
        return np.sort(perm[n_val:]), np.sort(perm[:n_val])

    by_task: dict[str, list[int]] = {}
    for idx, grp in enumerate(task_groups):
        by_task.setdefault(grp, []).append(idx)
    tasks = sorted(by_task)
    rng.shuffle(tasks)

    target_val = max(1, int(round(n_rows * val_frac)))
    val_idx: list[int] = []
    train_idx: list[int] = []
    for t in tasks:
        if len(val_idx) < target_val:
            val_idx.extend(by_task[t])
        else:
            train_idx.extend(by_task[t])
    if not train_idx:
        # Fallback if a single task group covered everything
        perm = rng.permutation(n_rows)
        n_val = max(1, int(round(n_rows * val_frac)))
        return np.sort(perm[n_val:]), np.sort(perm[:n_val])
    return np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(val_idx), dtype=np.int64)


def load_long_task_groups(stage_a_meta: Path, expected_rows: int) -> list[str] | None:
    """Extract task-group prefixes from `stageA_meta.jsonl` (only `ok: true` rows)."""
    if not stage_a_meta.exists():
        return None
    groups: list[str] = []
    for line in stage_a_meta.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("ok"):
            ex_id = str(rec.get("id", ""))
            groups.append(ex_id.split(":", 1)[0] if ":" in ex_id else ex_id)
    return groups if len(groups) == expected_rows else None


def make_long_agentic_labels(n_rows: int, n_routes: int = 8) -> np.ndarray:
    """Map long-context agentic coding turns to `anti_overthink` (0) + `code_rigor` (1)."""
    Y = np.zeros((n_rows, n_routes), dtype=np.float64)
    Y[:, 0] = 1.0  # anti_overthink
    Y[:, 1] = 1.0  # code_rigor
    return Y


def compute_detailed_metrics(
    router: LinearRouter,
    X_multi_val: np.ndarray,
    Y_multi_val: np.ndarray,
    X_long_val: np.ndarray,
    route_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute held-out multi-domain F1/recall/bypass + long-agentic routing accuracy."""
    names = list(route_names or router.route_names or ROUTE_NAMES)
    S_multi = router.scores(X_multi_val)
    m_multi = router_metrics(S_multi, Y_multi_val)

    pred_multi = S_multi > 0.0
    true_multi = Y_multi_val > 0.5
    per_route_recall: dict[str, float] = {}
    per_route_f1: dict[str, float] = {}
    for r, rname in enumerate(names):
        tp = float(np.sum(pred_multi[:, r] & true_multi[:, r]))
        fp = float(np.sum(pred_multi[:, r] & ~true_multi[:, r]))
        fn = float(np.sum(~pred_multi[:, r] & true_multi[:, r]))
        rec = tp / max(1e-9, tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2.0 * tp / max(1e-9, 2.0 * tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
        per_route_recall[rname] = round(rec, 4)
        per_route_f1[rname] = round(f1, 4)

    lg_routes = router.route(X_long_val)
    lg_acc = float(np.mean(np.isin(lg_routes, [0, 1]))) if len(lg_routes) > 0 else 0.0
    lg_non_bypass = float(np.mean(lg_routes >= 0)) if len(lg_routes) > 0 else 0.0
    lg_route_dist = {
        (names[int(r)] if r >= 0 else "bypass"): int(np.sum(lg_routes == r))
        for r in sorted(set(int(x) for x in lg_routes))
    }

    multi_routes = router.route(X_multi_val)
    unique_active_routes = sorted(set(int(x) for x in multi_routes if x >= 0))

    return {
        "multi_macro_f1": m_multi["macro_f1"],
        "multi_exact_match": m_multi["exact_match"],
        "multi_bypass_specificity": m_multi["bypass_specificity"],
        "multi_route_hit": m_multi["route_hit"],
        "per_route_recall": per_route_recall,
        "per_route_f1": per_route_f1,
        "long_agentic_routing_acc": round(lg_acc, 4),
        "long_agentic_non_bypass_rate": round(lg_non_bypass, 4),
        "long_agentic_route_dist": lg_route_dist,
        "n_multi_val": int(len(X_multi_val)),
        "n_long_val": int(len(X_long_val)),
        "n_active_multi_routes": int(len(unique_active_routes)),
    }


def train_combined_router_for_layer(
    X_multi: np.ndarray,
    Y_multi: np.ndarray,
    X_long: np.ndarray,
    *,
    long_task_groups: list[str] | None = None,
    long_train_ratio: float = 0.35,
    d_pca: int = 96,
    lambdas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    val_frac: float = 0.2,
    seed: int = 42,
    refit_all: bool = True,
) -> tuple[LinearRouter, dict[str, Any]]:
    """Train and validate a balanced Multi-Domain + Long-Agentic `LinearRouter` for one layer.

    Uses strictly leak-free splits:
      - `multi_train` / `multi_val` stratified by exact label tuple.
      - `long_train` / `long_val` grouped by task prefix.
      - Balances training by sampling `n_lg_sub = round(len(multi_train) * long_train_ratio)`
        unique long-agentic training rows (zero row duplication).
    """
    tr_m, va_m = stratified_multi_split(Y_multi, val_frac=val_frac, seed=seed)
    tr_lg, va_lg = grouped_long_split(len(X_long), task_groups=long_task_groups, val_frac=val_frac, seed=seed)

    rng = np.random.default_rng(seed + 17)
    n_lg_sub = max(12, min(len(tr_lg), int(round(len(tr_m) * long_train_ratio))))
    lg_sub_idx = np.sort(rng.choice(tr_lg, size=n_lg_sub, replace=False))

    X_tr = np.vstack([X_multi[tr_m], X_long[lg_sub_idx]])
    Y_tr = np.vstack([Y_multi[tr_m], make_long_agentic_labels(len(lg_sub_idx), Y_multi.shape[1])])

    val_router = train_linear_router(
        X_tr,
        Y_tr,
        route_names=ROUTE_NAMES,
        d_pca=d_pca,
        lambdas=lambdas,
        val_frac=0.2,
        seed=seed,
    )
    eval_metrics = compute_detailed_metrics(val_router, X_multi[va_m], Y_multi[va_m], X_long[va_lg], ROUTE_NAMES)
    best_lam = float(val_router.metrics["lambda"])
    eval_metrics["lambda"] = best_lam
    eval_metrics["n_multi_train"] = int(len(tr_m))
    eval_metrics["n_long_train_sampled"] = int(len(lg_sub_idx))
    eval_metrics["n_long_train_pool"] = int(len(tr_lg))

    if not refit_all:
        val_router.metrics = dict(eval_metrics)
        return val_router, eval_metrics

    # Refit final production router on 100% of multi-domain taps + proportionally balanced long-agentic taps
    n_lg_full = max(16, min(len(X_long), int(round(len(X_multi) * long_train_ratio))))
    rng_full = np.random.default_rng(seed + 99)
    lg_full_idx = np.sort(rng_full.choice(len(X_long), size=n_lg_full, replace=False))
    X_full = np.vstack([X_multi, X_long[lg_full_idx]])
    Y_full = np.vstack([Y_multi, make_long_agentic_labels(len(lg_full_idx), Y_multi.shape[1])])
    final_router = train_linear_router(
        X_full,
        Y_full,
        route_names=ROUTE_NAMES,
        d_pca=d_pca,
        lambdas=(best_lam,),
        val_frac=0.1,
        seed=seed,
    )
    final_router.metrics = dict(eval_metrics)
    return final_router, eval_metrics


def build_route_map(n_routes: int = 8, with_answer: bool = True) -> list[list[int]]:
    """Build `[prefill, think, answer]` route_map for `EXTENDED_8_ROUTES`."""
    rmap: list[list[int]] = []
    for r in range(n_routes):
        think = 0 if r in THINK_ROUTES else -1
        ans = r if (with_answer and r in ANSWER_ROUTES) else -1
        rmap.append([-1, think, ans])
    return rmap


def find_base_bundle(model_name: str, work_root: Path) -> Path:
    """Locate the existing base `.ocv6` bundle containing the 8 Lowdin-orthogonalized expert vectors."""
    candidates = [
        work_root / "opencast_v061" / model_name,
        work_root / "opencast_v06_10arch" / model_name,
        work_root / "long_gen" / model_name / "vec_bundles",
    ]
    for cdir in candidates:
        if cdir.is_dir():
            found = sorted(cdir.glob("*.ocv6"))
            if found:
                return found[0]
    raise FileNotFoundError(f"No base .ocv6 bundle found for {model_name} under {work_root}")


def resolve_steering_params(
    model_name: str,
    base: Ocv6BundleData,
    v061_state: dict[str, Any],
    stage_c_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve verified `think_end_id`, `alpha_think`, `think_ramp_start`, `think_ramp_end`."""
    rec061 = (v061_state.get("models") or {}).get(model_name)

    # 1. Verified think_end_id: v061_state > base bundle (>0) > -1 (step-cap fallback)
    if rec061 is not None and rec061.get("think_end_id") is not None:
        think_end_id = int(rec061["think_end_id"])
    elif base.think_end_id > 0:
        think_end_id = int(base.think_end_id)
    else:
        think_end_id = -1

    # 2. alpha_think and ramp: v061 steer winner > Stage C best arm > base bundle
    if rec061 is not None and rec061.get("decision") == "steer" and isinstance(rec061.get("winner"), dict):
        w = rec061["winner"]
        alpha_think = float(w["alpha_think"])
        ramp_start = int(w["ramp"])
        ramp_end = int(ramp_start + 768)
        source = "v061_winner"
    elif stage_c_summary and isinstance(stage_c_summary.get("arms"), dict):
        # Pick the arm with the largest token reduction (most negative delta_pct_vs_stock)
        best_arm = None
        best_delta = 1e9
        for arm_name, arm_data in stage_c_summary["arms"].items():
            dp = float(arm_data.get("delta_pct_vs_stock", 0.0))
            if dp < best_delta:
                best_delta = dp
                best_arm = (arm_name, arm_data)
        if best_arm is not None and isinstance(best_arm[1].get("params"), dict):
            p = best_arm[1]["params"]
            alpha_think = float(p.get("alpha_think", base.alpha_think))
            ramp_start = int(p.get("think_ramp_start", base.think_ramp_start))
            ramp_end = int(p.get("think_ramp_end", base.think_ramp_end))
            source = f"stageC_{best_arm[0]}"
        else:
            alpha_think = float(base.alpha_think)
            ramp_start = int(base.think_ramp_start)
            ramp_end = int(base.think_ramp_end)
            source = "base_bundle"
    else:
        alpha_think = float(base.alpha_think)
        ramp_start = int(base.think_ramp_start)
        ramp_end = int(base.think_ramp_end)
        source = "base_bundle"

    return {
        "think_end_id": think_end_id,
        "alpha_think": alpha_think,
        "think_ramp_start": ramp_start,
        "think_ramp_end": ramp_end,
        "think_phase_cap": 1600,
        "cnp_clamp": float(base.cnp_clamp) if base.cnp_clamp > 0 else 0.16,
        "pid_gain": 0.40,
        "pid_decay": 0.92,
        "params_source": source,
    }


def export_model_bundles(
    out_model_dir: Path,
    model_name: str,
    base: Ocv6BundleData,
    router: LinearRouter,
    router_layer: int,
    params: dict[str, Any],
    alpha_answer: float = DEFAULT_ALPHA_ANSWER,
) -> dict[str, str]:
    """Export both routed think+answer and routed think-only `.ocv6` v2 bundles + `.npz` weights."""
    out_model_dir.mkdir(parents=True, exist_ok=True)
    ood_empty = np.zeros((0, base.hidden_dim), dtype=np.float32)

    paths: dict[str, str] = {}
    for variant, with_answer in (("routed", True), ("think_only", False)):
        cfg = Ocv6ExportConfig(
            n_layers=base.n_layers,
            hidden_dim=base.hidden_dim,
            router_layer=int(router_layer),
            lo_layer=base.lo_layer,
            hi_layer=base.hi_layer,
            think_ramp_start=int(params["think_ramp_start"]),
            think_ramp_end=int(params["think_ramp_end"]),
            think_phase_cap=int(params["think_phase_cap"]),
            alpha_think=float(params["alpha_think"]),
            alpha_answer=float(alpha_answer if with_answer else 0.0),
            cnp_clamp=float(params["cnp_clamp"]),
            pid_gain=float(params["pid_gain"]),
            pid_decay=float(params["pid_decay"]),
            ood_max_orth_res=0.0,
            min_route_margin=0.0,
            think_end_id=int(params["think_end_id"]),
        )
        out_path = out_model_dir / f"{model_name}_v062_{variant}.ocv6"
        export_ocv6_bundle(
            out_path,
            cfg=cfg,
            router_mu=router.mu,
            router_W=router.W,
            router_b=router.b,
            route_map=build_route_map(base.n_routes, with_answer=with_answer),
            ood_basis=ood_empty,
            expert_dirs=base.expert_dirs,
        )
        paths[f"bundle_{variant}"] = str(out_path)

    npz_path = out_model_dir / "router_weights.npz"
    np.savez(
        npz_path,
        mu=router.mu,
        W=router.W,
        b=router.b,
        router_layer=np.int32(router_layer),
        route_names=np.array(ROUTE_NAMES),
    )
    paths["router_npz"] = str(npz_path)
    return paths


def train_model_pipeline(
    model_name: str,
    *,
    work_root: Path,
    tmp_full: Path,
    out_dir: Path,
    Y_multi: np.ndarray,
    v061_state: dict[str, Any],
    seed: int = 42,
    long_train_ratio: float = 0.35,
) -> dict[str, Any]:
    """Run the full multi-domain + long-agentic router training and `.ocv6` export for one model."""
    long_dir = work_root / "long_gen" / model_name
    hy_dir = tmp_full / f"tap_hy4v2_{model_name}"
    v05_manifest_path = work_root / "opencast_v05_2k_10arch_packs" / model_name / "v05_manifest.json"
    stage_c_path = long_dir / "stageC_summary.json"

    base_path = find_base_bundle(model_name, work_root)
    base = read_ocv6_bundle(base_path)
    E = base.hidden_dim

    # Candidate layers: fusion_layers from v05_manifest that exist in BOTH tap_hy4v2 and long_gen
    lg_layers = {int(p.stem.split("_L")[1]) for p in long_dir.glob("tap_L*.npy")}
    hy_layers = {int(p.stem.split("_")[1]) for p in hy_dir.glob("layer_*.bf16")}
    overlap = sorted(lg_layers & hy_layers)
    if not overlap:
        raise RuntimeError(f"{model_name}: no overlapping tap layers between {long_dir} and {hy_dir}")

    candidate_layers = list(overlap)
    if v05_manifest_path.exists():
        manifest = json.loads(v05_manifest_path.read_text(encoding="utf-8"))
        fl = [int(x) for x in manifest.get("fusion_layers", []) if int(x) in overlap]
        if fl:
            candidate_layers = fl

    # Load long task groups once
    first_lg = np.load(long_dir / f"tap_L{candidate_layers[0]}.npy", mmap_mode="r")
    task_groups = load_long_task_groups(long_dir / "stageA_meta.jsonl", expected_rows=int(first_lg.shape[0]))

    layer_results: dict[int, dict[str, Any]] = {}
    best_lid: int | None = None
    best_router: LinearRouter | None = None
    best_metrics: dict[str, Any] | None = None
    best_key: tuple[float, float, float, float] | None = None

    for lid in candidate_layers:
        X_lg = np.load(long_dir / f"tap_L{lid}.npy").astype(np.float32)
        hy_all = load_bf16_rows(hy_dir / f"layer_{lid:02d}.bf16", hidden_dim=E)
        if hy_all.shape[0] < 160 + len(Y_multi):
            raise ValueError(f"{model_name} L={lid}: expected >= {160 + len(Y_multi)} rows, got {hy_all.shape[0]}")
        X_multi = hy_all[160 : 160 + len(Y_multi)]

        router, metrics = train_combined_router_for_layer(
            X_multi,
            Y_multi,
            X_lg,
            long_task_groups=task_groups,
            long_train_ratio=long_train_ratio,
            seed=seed,
            refit_all=True,
        )
        layer_results[lid] = metrics
        # Rank by combined multi-domain F1, long-agentic routing accuracy, route_hit, bypass specificity
        score_key = (
            float(metrics["multi_macro_f1"]),
            float(metrics["long_agentic_routing_acc"]),
            float(metrics["multi_route_hit"]),
            float(metrics["multi_bypass_specificity"]),
        )
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_lid = lid
            best_router = router
            best_metrics = metrics

    assert best_lid is not None and best_router is not None and best_metrics is not None

    stage_c = json.loads(stage_c_path.read_text(encoding="utf-8")) if stage_c_path.exists() else None
    params = resolve_steering_params(model_name, base, v061_state, stage_c)
    out_model_dir = out_dir / model_name
    artifact_paths = export_model_bundles(
        out_model_dir,
        model_name,
        base,
        best_router,
        best_lid,
        params,
    )

    report = {
        "model": model_name,
        "hidden_dim": E,
        "n_layers": base.n_layers,
        "band": [base.lo_layer, base.hi_layer],
        "base_bundle": str(base_path),
        "candidate_layers": candidate_layers,
        "selected_router_layer": best_lid,
        "steering_params": params,
        "router_weight_l2": round(float(np.linalg.norm(best_router.W)), 4),
        "router_bias_range": [round(float(best_router.b.min()), 4), round(float(best_router.b.max()), 4)],
        "metrics": best_metrics,
        "per_layer_metrics": {str(k): v for k, v in layer_results.items()},
        "artifacts": artifact_paths,
    }
    (out_model_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_markdown_summary(reports: list[dict[str, Any]]) -> str:
    """Render a concise Markdown summary table of all trained models and metrics."""
    lines = [
        "# OpenCAST v0.6.2 Multi-Domain + Long-Agentic Router Bundles",
        "",
        "| Model | Layer | Multi F1 | Route Hit | Bypass Spec | Long-Agentic Acc | Non-Bypass | `think_end_id` | `alpha_think` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        m = r["metrics"]
        p = r["steering_params"]
        lines.append(
            f"| `{r['model']}` | L{r['selected_router_layer']} | "
            f"{m['multi_macro_f1']:.4f} | {m['multi_route_hit']:.4f} | "
            f"{m['multi_bypass_specificity']:.4f} | {m['long_agentic_routing_acc']:.4f} | "
            f"{m['long_agentic_non_bypass_rate']:.4f} | {p['think_end_id']} | {p['alpha_think']:.3f} |"
        )
    if reports:
        mean_f1 = float(np.mean([r["metrics"]["multi_macro_f1"] for r in reports]))
        mean_hit = float(np.mean([r["metrics"]["multi_route_hit"] for r in reports]))
        mean_byp = float(np.mean([r["metrics"]["multi_bypass_specificity"] for r in reports]))
        mean_lg = float(np.mean([r["metrics"]["long_agentic_routing_acc"] for r in reports]))
        mean_nb = float(np.mean([r["metrics"]["long_agentic_non_bypass_rate"] for r in reports]))
        lines.append(
            f"| **Mean ({len(reports)} models)** | — | "
            f"**{mean_f1:.4f}** | **{mean_hit:.4f}** | **{mean_byp:.4f}** | "
            f"**{mean_lg:.4f}** | **{mean_nb:.4f}** | — | — |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Multi-Domain + Long-Agentic routers and export .ocv6 v2 bundles.")
    ap.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    ap.add_argument("--tmp-full", type=Path, default=DEFAULT_TMP_FULL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset of model directory names")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--long-train-ratio", type=float, default=0.35)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    router_ds = build_8v_router_subset()
    Y_multi = np.array([ex.labels for ex in router_ds], dtype=np.float64)

    v061_path = args.work_root / "opencast_v061" / "v061_state.json"
    v061_state = json.loads(v061_path.read_text(encoding="utf-8")) if v061_path.exists() else {"models": {}}

    long_gen_root = args.work_root / "long_gen"
    available = sorted(p.name for p in long_gen_root.iterdir() if p.is_dir())
    wanted = set(args.models) if args.models else set(available)
    models = [m for m in available if m in wanted]

    reports: list[dict[str, Any]] = []
    for mn in models:
        rep = train_model_pipeline(
            mn,
            work_root=args.work_root,
            tmp_full=args.tmp_full,
            out_dir=args.out_dir,
            Y_multi=Y_multi,
            v061_state=v061_state,
            seed=args.seed,
            long_train_ratio=args.long_train_ratio,
        )
        reports.append(rep)
        m = rep["metrics"]
        p = rep["steering_params"]
        print(
            f"[OK] {mn:28s} L={rep['selected_router_layer']:2d} | "
            f"F1={m['multi_macro_f1']:.4f} hit={m['multi_route_hit']:.4f} byp={m['multi_bypass_specificity']:.4f} | "
            f"lg_acc={m['long_agentic_routing_acc']:.4f} lg_nb={m['long_agentic_non_bypass_rate']:.4f} | "
            f"te={p['think_end_id']:6d} a_th={p['alpha_think']:.3f}",
            flush=True,
        )

    summary = {
        "n_models": len(reports),
        "route_names": ROUTE_NAMES,
        "seed": args.seed,
        "long_train_ratio": args.long_train_ratio,
        "models": {r["model"]: r for r in reports},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = format_markdown_summary(reports)
    (args.out_dir / "README.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
