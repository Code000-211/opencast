"""Modular Multi-Route CAST Router Pack Builder, OOD-Gated Trainer & Serializer.

Supports:
  - Free composition of independent `.cast4` vectors from a library into a router pack
    (with explicit `bypass` support for unsteered routes like `general_qa`).
  - Single-layer or Multi-Layer Probe Fusion (L2-normalized dual Ridge with auto LOO lambda).
  - 3-Signal LOO-calibrated OOD Gate (Prototype Cosine + Subspace Orthogonal Residual d_perp^2
    + Temperature-Scaled Entropy) that safely falls back to `bypass` on unfamiliar prompts.
  - Hard argmax OR Soft Multi-Label Route Blending with pack-time Löwdin / Priority-GS
    orthogonalization and pairwise cosine conflict logging.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any
import numpy as np

from opencast.export.cast4_gguf import write_cast4_gguf
from opencast.extract.hygiene import orthogonalize_multi_attributes, symmetric_lowdin_orthogonalize
from opencast.io.cast4 import load_cast4_bundle
from opencast.security.guard import audit_cast_gguf


ROUTER_TRAIN_PROMPTS: dict[str, list[str]] = {
    "deep_reasoning": [
        "Prove that there are infinitely many primes congruent to 3 mod 4.",
        "Find all integer solutions to x^2 - 2y^2 = 1 for 0 < y < 100.",
        "Solve a_n = 5 a_{n-1} - 6 a_{n-2} with a_0=2, a_1=5 and find a_20 mod 1000.",
        "Compute 7^(7^7) mod 1000 using Euler's totient theorem.",
        "Find the number of ordered pairs (a, b) with lcm(a, b) = 2^4 * 3^3 * 5^2.",
        "Let r1, r2, r3 be roots of x^3 - 7x^2 + 11x - 3 = 0. Compute r1^4 + r2^4 + r3^4.",
        "How many 4-digit integers have strictly increasing digits and are divisible by 3?",
        "Prove that sqrt(2) + sqrt(3) is irrational.",
        "Find the sum of all positive integers n <= 100 divisible by 3 with gcd(n, 35) = 1.",
        "Prove that every finite integral domain is a field.",
        "Evaluate the integral of x^2 * e^(-x) from 0 to infinity.",
        "How many derangements exist for a set of 7 distinct elements?",
    ],
    "code_tech": [
        "Write a lock-free SPSC ring buffer in C++20 with acquire/release ordering.",
        "Implement Tarjan's strongly connected components algorithm in Python.",
        "Write a constant-time byte-comparison function in C avoiding compiler optimizations.",
        "Implement an iterative post-order binary tree traversal in Rust with O(h) space.",
        "Write a SQL query using window functions to compute a 7-day rolling median.",
        "Implement a thread-safe LRU cache in Go with O(1) get and put.",
        "Debug an ABA problem in a lock-free Treiber stack and show the tagged-pointer fix.",
        "Write a zero-copy CSV field tokenizer in C++20 using std::string_view.",
        "Implement binary search returning the leftmost insertion index without overflow.",
        "Write a Python async HTTP retry helper with exponential backoff and jitter.",
        "Implement Dijkstra's algorithm with lazy deletion on a binary min-heap.",
        "Write a C function that safely adds two signed 64-bit integers and detects overflow.",
    ],
    "prose": [
        "Explain why databases use B-trees instead of hash tables for range queries.",
        "What are the main tradeoffs between monolithic and microservice architectures?",
        "Explain how CPU branch prediction works and why mispredictions are expensive.",
        "Describe the difference between symmetric and asymmetric encryption.",
        "Why does Python have a Global Interpreter Lock (GIL) and what does it affect?",
        "Explain how virtual memory and page tables isolate processes.",
        "Summarize how the HTTPS TLS handshake establishes a secure session.",
        "Compare SQLite and PostgreSQL for a small production web service.",
        "Explain what a bloom filter does and its false-positive tradeoff.",
        "Explain the CAP theorem in distributed systems with concrete examples.",
        "How does Git store commits, trees, and blobs internally?",
        "Explain how a content delivery network (CDN) reduces latency.",
    ],
    "general_qa": [
        "What is the capital of Japan? Reply with only the city name.",
        "What is 17 * 23? Reply with only the integer.",
        "Which chemical element has symbol 'Au'? Reply with only the element name.",
        "List 3 prime numbers between 10 and 20.",
        "Translate 'Thank you' into German. Reply with only the translation.",
        "How many bytes are in one kibibyte (KiB)? Reply with only the integer.",
        "What is the capital of France?",
        "Name three planets in our solar system.",
        "What day comes after Thursday?",
        "Who wrote Hamlet?",
        "What is the boiling point of water in Celsius?",
        "What color do you get by mixing blue and yellow?",
    ],
}


@dataclass
class TrainedRouter:
    router_layer: int
    route_names: list[str]
    weights: np.ndarray  # [R, D_feat] float32
    bias: np.ndarray     # [R] float32
    loo_accuracy: float
    per_route_loo: dict[str, float]
    router_layers: list[int] = field(default_factory=list)
    ood_params: dict[str, np.ndarray] = field(default_factory=dict)
    ood_thresholds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.router_layers:
            self.router_layers = [self.router_layer]


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z)
    e = np.exp(z_shift)
    return e / np.maximum(np.sum(e), 1e-12)


def _fit_ridge_classifier(X: np.ndarray, y: np.ndarray, n_classes: int, ridge_lambda: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form L2-regularized multiclass linear probe via dual O(N^3) solve."""
    N = X.shape[0]
    Xc = _l2_normalize_rows(X.astype(np.float64))
    mean = Xc.mean(axis=0, keepdims=True)
    Z = Xc - mean

    Y = np.full((N, n_classes), -1.0, dtype=np.float64)
    for i, cls in enumerate(y):
        Y[i, int(cls)] = 1.0

    K = Z @ Z.T + ridge_lambda * np.eye(N, dtype=np.float64)
    alpha = np.linalg.solve(K, Y)  # [N, C]
    W = (Z.T @ alpha).T            # [C, D]
    b = -(W @ mean.T).ravel() + Y.mean(axis=0)
    return W.astype(np.float32), b.astype(np.float32)


def _fit_ood_detector(
    X: np.ndarray,
    y: np.ndarray,
    route_names: list[str],
    loo_logits: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit 3-signal OOD gate (prototype cosine + orthogonal subspace energy + calibrated entropy)."""
    Xc = _l2_normalize_rows(X.astype(np.float64))
    C = len(route_names)
    N = Xc.shape[0]

    # 1. Unit route centroids
    centroids = []
    for cls_idx in range(C):
        mu_c = Xc[y == cls_idx].mean(axis=0)
        mu_c /= max(1e-8, float(np.linalg.norm(mu_c)))
        centroids.append(mu_c)
    centroids_arr = np.stack(centroids, axis=0)  # [C, D]

    # 2. Economy SVD of centered features for orthogonal residual energy d_perp^2
    mean = Xc.mean(axis=0)
    Z = Xc - mean[None, :]
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(max(1, N - 1), Vt.shape[0])
    subspace_Vt = Vt[:k]
    subspace_var = (S[:k] ** 2) / max(1, N - 1)

    # 3. 1D temperature calibration on LOO logits (minimize NLL over grid)
    best_T, best_nll = 0.5, float("inf")
    for T in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5):
        nll = 0.0
        for i in range(N):
            p = _softmax(loo_logits[i] / T)
            nll -= float(np.log(max(1e-9, p[int(y[i])])))
        if nll < best_nll:
            best_nll = nll
            best_T = T

    # Calibrate safe in-distribution thresholds with slack from training/LOO stats
    cos_scores = np.max(Xc @ centroids_arr.T, axis=1)
    # Use leave-one-out proxy for orthogonal residual energy (in-sample is ~0 when N < D)
    d_perp_loo = []
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        Zm = Xc[mask] - Xc[mask].mean(axis=0, keepdims=True)
        _, _, Vm = np.linalg.svd(Zm, full_matrices=False)
        zi = Xc[i] - Xc[mask].mean(axis=0)
        proj = Vm @ zi
        d_perp_loo.append(max(0.0, float(np.dot(zi, zi) - np.dot(proj, proj))))
    d_perp_arr = np.array(d_perp_loo, dtype=np.float64)

    entropies = []
    ln_c = float(np.log(max(2, C)))
    for i in range(N):
        p = _softmax(loo_logits[i] / best_T)
        H = -float(np.sum(p * np.log(np.maximum(p, 1e-12)))) / ln_c
        entropies.append(H)

    ood_params = {
        "centroids": centroids_arr.astype(np.float32),
        "mean": mean.astype(np.float32),
        "subspace_Vt": subspace_Vt.astype(np.float32),
        "subspace_var": subspace_var.astype(np.float32),
        "temperature": np.array([best_T], dtype=np.float32),
    }
    ood_thresholds = {
        "min_proto_cos": round(max(0.10, float(np.quantile(cos_scores, 0.05)) * 0.75), 4),
        "max_d_perp": round(max(0.25, float(np.quantile(d_perp_arr, 0.95)) * 1.45), 4),
        "max_norm_entropy": round(min(0.95, max(0.65, float(np.quantile(entropies, 0.95)) * 1.15)), 4),
    }
    return ood_params, ood_thresholds


def train_router_probes(
    acts_by_route: dict[str, np.ndarray],
    router_layer: int,
    ridge_lambda: float | None = None,
    router_layers: list[int] | None = None,
) -> TrainedRouter:
    """Train L2-normalized Ridge router + 3-signal OOD gate with exact LOO cross-validation."""
    route_names = sorted(acts_by_route.keys())
    if len(route_names) < 2:
        raise ValueError("Need at least 2 routes to train a router")

    xs, ys = [], []
    for cls_idx, rname in enumerate(route_names):
        mat = np.asarray(acts_by_route[rname], dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] < 2:
            raise ValueError(f"Route '{rname}' needs at least 2 samples, got shape {mat.shape}")
        xs.append(mat)
        ys.extend([cls_idx] * mat.shape[0])

    X = np.concatenate(xs, axis=0)
    y = np.array(ys, dtype=np.int64)
    C = len(route_names)
    N = X.shape[0]

    lambdas = (float(ridge_lambda),) if ridge_lambda is not None else (0.01, 0.05, 0.1, 0.5)
    best_lam = lambdas[0]
    best_loo = -1.0
    best_per_route: dict[str, float] = {}
    best_loo_logits = np.zeros((N, C), dtype=np.float64)

    for lam in lambdas:
        correct_per_cls = {r: 0 for r in route_names}
        total_per_cls = {r: 0 for r in route_names}
        loo_logits = np.zeros((N, C), dtype=np.float64)
        for i in range(N):
            mask = np.ones(N, dtype=bool)
            mask[i] = False
            W_cv, b_cv = _fit_ridge_classifier(X[mask], y[mask], C, ridge_lambda=lam)
            xi = _l2_normalize_rows(X[i:i + 1])[0]
            logits_i = (W_cv.astype(np.float64) @ xi) + b_cv.astype(np.float64)
            loo_logits[i] = logits_i
            pred = int(np.argmax(logits_i))
            rname = route_names[int(y[i])]
            total_per_cls[rname] += 1
            if pred == int(y[i]):
                correct_per_cls[rname] += 1
        loo_acc = round(sum(correct_per_cls.values()) / max(1, N), 4)
        if loo_acc > best_loo:
            best_loo = loo_acc
            best_lam = lam
            best_loo_logits = loo_logits
            best_per_route = {
                r: round(correct_per_cls[r] / max(1, total_per_cls[r]), 4)
                for r in route_names
            }

    W_full, b_full = _fit_ridge_classifier(X, y, C, ridge_lambda=best_lam)
    ood_params, ood_thresholds = _fit_ood_detector(X, y, route_names, best_loo_logits)
    r_layers = list(router_layers) if router_layers else [router_layer]

    return TrainedRouter(
        router_layer=r_layers[-1],
        router_layers=r_layers,
        route_names=route_names,
        weights=W_full,
        bias=b_full,
        loo_accuracy=best_loo,
        per_route_loo=best_per_route,
        ood_params=ood_params,
        ood_thresholds=ood_thresholds,
    )


def train_multi_layer_router(
    acts_by_layer_and_route: dict[int, dict[str, np.ndarray]],
    router_layers: list[int],
    ridge_lambda: float | None = None,
) -> TrainedRouter:
    """Multi-Layer Probe Fusion: concatenates L2-normalized states across 2-3 mid-stack layers."""
    r_layers = sorted(router_layers)
    route_names = sorted(acts_by_layer_and_route[r_layers[0]].keys())
    fused: dict[str, np.ndarray] = {}
    for rname in route_names:
        parts = [_l2_normalize_rows(np.asarray(acts_by_layer_and_route[l][rname], dtype=np.float64)) for l in r_layers]
        fused[rname] = np.concatenate(parts, axis=1)
    return train_router_probes(fused, router_layer=r_layers[-1], ridge_lambda=ridge_lambda, router_layers=r_layers)


def route_hidden_state(
    h: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    route_names: list[str],
    min_margin: float = 0.05,
    fallback_route: str = "general_qa",
    routing_mode: str = "hard",
    top_k: int = 2,
    min_soft_weight: float = 0.15,
    ood_params: dict[str, np.ndarray] | None = None,
    ood_thresholds: dict[str, float] | None = None,
) -> tuple[str, float, dict[str, float], dict[str, float], bool]:
    """Classify a hidden state `h` into a hard or soft route decision with 3-signal OOD gating.

    Returns:
        (chosen_route, margin, raw_scores, active_route_weights, is_ood)
    """
    h64 = np.asarray(h, dtype=np.float64).ravel()
    h_unit = h64 / max(1e-8, float(np.linalg.norm(h64)))
    logits = (weights.astype(np.float64) @ h_unit) + bias.astype(np.float64)
    order = np.argsort(logits)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    margin = float(logits[top1_idx] - logits[top2_idx])
    scores = {route_names[i]: round(float(logits[i]), 4) for i in range(len(route_names))}

    # 3-Signal OOD check -> explicit "bypass" (zero steering)
    is_ood = False
    T = 0.5
    if ood_params and ood_thresholds:
        T = float(ood_params["temperature"].ravel()[0]) if "temperature" in ood_params else 0.5
        if "centroids" in ood_params:
            max_cos = float(np.max(ood_params["centroids"].astype(np.float64) @ h_unit))
            if max_cos < float(ood_thresholds.get("min_proto_cos", 0.0)):
                is_ood = True
        if not is_ood and "subspace_Vt" in ood_params and "mean" in ood_params:
            z = h_unit - ood_params["mean"].astype(np.float64)
            proj = ood_params["subspace_Vt"].astype(np.float64) @ z
            d_perp = max(0.0, float(np.dot(z, z) - np.dot(proj, proj)))
            if d_perp > float(ood_thresholds.get("max_d_perp", 1e9)):
                is_ood = True
        if not is_ood:
            p_cal = _softmax(logits / max(1e-4, T))
            ln_c = float(np.log(max(2, len(route_names))))
            norm_H = -float(np.sum(p_cal * np.log(np.maximum(p_cal, 1e-12)))) / ln_c
            if norm_H > float(ood_thresholds.get("max_norm_entropy", 1.0)):
                is_ood = True

    if is_ood:
        return "bypass", round(margin, 4), scores, {}, True

    chosen = route_names[top1_idx]
    if routing_mode == "soft":
        p = _softmax(logits / max(1e-4, T))
        top_indices = order[:min(top_k, len(route_names))]
        active = {route_names[int(i)]: float(p[int(i)]) for i in top_indices if p[int(i)] >= min_soft_weight}
        if not active:
            active = {chosen: 1.0}
        # Energy-preserving renormalization (sum of weights = 1.0)
        tot = sum(active.values())
        route_weights = {k: round(v / tot, 4) for k, v in active.items()}
        return chosen, round(margin, 4), scores, route_weights, False

    if margin < min_margin and fallback_route in route_names:
        chosen = fallback_route
    return chosen, round(margin, 4), scores, {chosen: 1.0}, False


def assemble_router_pack(
    out_dir: str | Path,
    trained_router: TrainedRouter,
    route_vector_map: dict[str, str | Path | None],
    *,
    arch: str,
    base_model: str,
    min_margin: float = 0.05,
    fallback_route: str = "general_qa",
    routing_mode: str = "hard",
    orthogonalize: str = "none",
    verify_vectors: bool = True,
) -> Path:
    """Assemble a self-contained, verified Multi-Route CAST Router Pack.

    Args:
        orthogonalize: "none" | "lowdin" (order-invariant symmetric) | "priority_gs".
            When enabled, orthogonalizes overlapping layer vectors across routes while
            preserving each route's calibrated norm, and logs the pre-orthogonalization
            pairwise cosine conflict matrix in `router.json`.
    """
    if orthogonalize not in ("none", "lowdin", "priority_gs"):
        raise ValueError(f"Unknown orthogonalize '{orthogonalize}'; expected none | lowdin | priority_gs")

    od = Path(out_dir)
    vec_dir = od / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)

    # Load all steered routes to compute conflict matrix & optional pack-time orthogonalization
    steered_bundles: dict[str, Any] = {}
    for rname in trained_router.route_names:
        src = route_vector_map.get(rname)
        if src is None or str(src).lower() in ("bypass", "none", "off", ""):
            continue
        src_p = Path(src)
        if not src_p.exists():
            raise FileNotFoundError(f"Vector for route '{rname}' not found: {src_p}")
        steered_bundles[rname] = (src_p, load_cast4_bundle(src_p, verify_security=verify_vectors))

    # Compute pre-orthogonalization pairwise cosine conflict matrix on shared layers
    conflict_matrix: dict[str, float] = {}
    steered_names = sorted(steered_bundles.keys())
    for i in range(len(steered_names)):
        for j in range(i + 1, len(steered_names)):
            ra, rb = steered_names[i], steered_names[j]
            va = steered_bundles[ra][1].vectors
            vb = steered_bundles[rb][1].vectors
            shared = sorted(set(va.keys()) & set(vb.keys()))
            if shared:
                cos_vals = [
                    abs(float(np.dot(va[l], vb[l]) / max(1e-12, float(np.linalg.norm(va[l]) * np.linalg.norm(vb[l])))))
                    for l in shared
                ]
                conflict_matrix[f"{ra}__vs__{rb}"] = round(float(np.mean(cos_vals)), 4)

    # Optional pack-time per-layer orthogonalization preserving each route's calibrated norms
    ortho_vectors_by_route: dict[str, dict[int, np.ndarray]] = {}
    if orthogonalize != "none" and len(steered_names) >= 2:
        all_layers = sorted({l for _, (_, b) in steered_bundles.items() for l in b.vectors.keys()})
        ortho_vectors_by_route = {r: {} for r in steered_names}
        for l in all_layers:
            present = {r: steered_bundles[r][1].vectors[l] for r in steered_names if l in steered_bundles[r][1].vectors}
            if len(present) <= 1:
                for r, v in present.items():
                    ortho_vectors_by_route[r][l] = v
                continue
            orig_norms = {r: float(np.linalg.norm(v)) for r, v in present.items()}
            if orthogonalize == "lowdin":
                orth = symmetric_lowdin_orthogonalize(present)
            else:
                orth = orthogonalize_multi_attributes(present, priority_order=list(present.keys()))
            for r, u in orth.items():
                ortho_vectors_by_route[r][l] = (u * orig_norms[r]).astype(np.float32)

    routes_manifest: dict[str, dict[str, Any]] = {}
    for rname in trained_router.route_names:
        if rname not in steered_bundles:
            routes_manifest[rname] = {"action": "bypass", "gguf": None, "sha256": None}
            continue

        src_p, bundle = steered_bundles[rname]
        dst_gguf = vec_dir / f"{rname}.gguf"
        if orthogonalize != "none" and rname in ortho_vectors_by_route:
            tensors = {f"direction.{l}": v for l, v in ortho_vectors_by_route[rname].items()}
            sidecar = dict(bundle.sidecar)
            sidecar["scale"] = bundle.scale
            sidecar["mode"] = bundle.mode
            sidecar["pack_orthogonalized"] = orthogonalize
            sha, _ = write_cast4_gguf(dst_gguf, tensors, arch=arch, sidecar_meta=sidecar)
            sidecar_rel = f"vectors/{rname}.json"
        else:
            if verify_vectors:
                audit = audit_cast_gguf(src_p)
                if not audit.ok:
                    raise ValueError(f"Security audit failed for route '{rname}' vector {src_p}: {audit.errors}")
            shutil.copy2(src_p, dst_gguf)
            sha = hashlib.sha256(dst_gguf.read_bytes()).hexdigest()
            src_json = src_p.with_suffix(".json")
            sidecar_rel = None
            if src_json.exists():
                shutil.copy2(src_json, vec_dir / f"{rname}.json")
                sidecar_rel = f"vectors/{rname}.json"

        routes_manifest[rname] = {
            "action": "steer",
            "gguf": f"vectors/{rname}.gguf",
            "sidecar": sidecar_rel,
            "sha256": sha,
        }

    # Save compact router weights + OOD detector parameters in router_weights.npz
    npz_path = od / "router_weights.npz"
    npz_payload = {"weights": trained_router.weights, "bias": trained_router.bias}
    npz_payload.update(trained_router.ood_params)
    np.savez(npz_path, **npz_payload)
    npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()

    pack_meta = {
        "schema": "opencast.router_pack.v2",
        "arch": arch,
        "base_model": base_model,
        "router_layer": trained_router.router_layer,
        "router_layers": trained_router.router_layers,
        "route_names": trained_router.route_names,
        "routing_mode": routing_mode,
        "orthogonalize": orthogonalize,
        "min_margin": float(min_margin),
        "fallback_route": fallback_route,
        "loo_accuracy": trained_router.loo_accuracy,
        "per_route_loo": trained_router.per_route_loo,
        "ood_thresholds": trained_router.ood_thresholds,
        "cosine_conflict_matrix": conflict_matrix,
        "router_weights_file": "router_weights.npz",
        "router_weights_sha256": npz_sha,
        "routes": routes_manifest,
    }
    manifest_path = od / "router.json"
    manifest_path.write_text(json.dumps(pack_meta, indent=2), encoding="utf-8")
    return manifest_path
