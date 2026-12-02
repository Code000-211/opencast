"""Modular Multi-Route CAST Router Pack Builder, Trainer & Serializer.

Allows users to maintain a library of independent `.cast4` control vectors
(e.g. `anti_overthink`, `code_rigor`, `anti_slop`, custom) and freely compose
which vectors are loaded into a dynamic runtime router (with `bypass` support
for routes like `general_qa` that should stay 100% unsteered).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any
import numpy as np

from opencast.security.guard import audit_cast_gguf


# Built-in universal prompt sets for training the dynamic prompt router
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
    weights: np.ndarray  # [R, D] float32
    bias: np.ndarray     # [R] float32
    loo_accuracy: float
    per_route_loo: dict[str, float]


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def _fit_ridge_classifier(X: np.ndarray, y: np.ndarray, n_classes: int, ridge_lambda: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form L2-regularized multiclass linear probe via dual (N x N) solve.

    Using the Woodbury/dual identity (X X^T + lambda I)^-1 works in O(N^3) instead of O(D^3),
    so fitting on hidden_dim=5376 with N=48 prompts takes < 2 milliseconds on CPU.
    """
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
    b = -(W @ mean.T).ravel() + Y.mean(axis=0)  # [C]
    return W.astype(np.float32), b.astype(np.float32)


def train_router_probes(
    acts_by_route: dict[str, np.ndarray],
    router_layer: int,
    ridge_lambda: float | None = None,
) -> TrainedRouter:
    """Train a lightweight L2-normalized Ridge linear router with exact Leave-One-Out CV.

    If `ridge_lambda` is None, automatically selects the best lambda from
    `(0.01, 0.05, 0.1, 0.5)` via exact LOO cross-validation (< 10 ms on CPU).
    """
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

    for lam in lambdas:
        correct_per_cls = {r: 0 for r in route_names}
        total_per_cls = {r: 0 for r in route_names}
        for i in range(N):
            mask = np.ones(N, dtype=bool)
            mask[i] = False
            W_cv, b_cv = _fit_ridge_classifier(X[mask], y[mask], C, ridge_lambda=lam)
            xi = _l2_normalize_rows(X[i:i + 1])[0]
            pred = int(np.argmax(W_cv @ xi + b_cv))
            rname = route_names[int(y[i])]
            total_per_cls[rname] += 1
            if pred == int(y[i]):
                correct_per_cls[rname] += 1
        loo_acc = round(sum(correct_per_cls.values()) / max(1, N), 4)
        if loo_acc > best_loo:
            best_loo = loo_acc
            best_lam = lam
            best_per_route = {
                r: round(correct_per_cls[r] / max(1, total_per_cls[r]), 4)
                for r in route_names
            }

    W_full, b_full = _fit_ridge_classifier(X, y, C, ridge_lambda=best_lam)
    return TrainedRouter(
        router_layer=router_layer,
        route_names=route_names,
        weights=W_full,
        bias=b_full,
        loo_accuracy=best_loo,
        per_route_loo=best_per_route,
    )


def route_hidden_state(
    h: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    route_names: list[str],
    min_margin: float = 0.05,
    fallback_route: str = "general_qa",
) -> tuple[str, float, dict[str, float]]:
    """Classify a single last-token hidden state vector `h` into a route with margin gating."""
    h64 = np.asarray(h, dtype=np.float64).ravel()
    h_unit = h64 / max(1e-8, float(np.linalg.norm(h64)))
    logits = (weights.astype(np.float64) @ h_unit) + bias.astype(np.float64)
    order = np.argsort(logits)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    margin = float(logits[top1_idx] - logits[top2_idx])
    scores = {route_names[i]: round(float(logits[i]), 4) for i in range(len(route_names))}

    chosen = route_names[top1_idx]
    if margin < min_margin and fallback_route in route_names:
        chosen = fallback_route
    return chosen, round(margin, 4), scores


def assemble_router_pack(
    out_dir: str | Path,
    trained_router: TrainedRouter,
    route_vector_map: dict[str, str | Path | None],
    *,
    arch: str,
    base_model: str,
    min_margin: float = 0.05,
    fallback_route: str = "general_qa",
    verify_vectors: bool = True,
) -> Path:
    """Assemble a self-contained, verified Multi-Route CAST Router Pack.

    Args:
        out_dir: Destination directory for the router pack.
        trained_router: Output of `train_router_probes(...)`.
        route_vector_map: User-selected mapping `{route_name: path_to_cast4_gguf_or_None_for_bypass}`.
        arch: Target model architecture hint (e.g. "gemma4", "llama").
        base_model: Base model name or HuggingFace repo ID.
    """
    od = Path(out_dir)
    vec_dir = od / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)

    routes_manifest: dict[str, dict[str, Any]] = {}
    for rname in trained_router.route_names:
        src = route_vector_map.get(rname)
        if src is None or str(src).lower() in ("bypass", "none", "off", ""):
            routes_manifest[rname] = {"action": "bypass", "gguf": None, "sha256": None}
            continue

        src_p = Path(src)
        if not src_p.exists():
            raise FileNotFoundError(f"Vector for route '{rname}' not found: {src_p}")
        if verify_vectors:
            audit = audit_cast_gguf(src_p)
            if not audit.ok:
                raise ValueError(f"Security audit failed for route '{rname}' vector {src_p}: {audit.errors}")

        dst_gguf = vec_dir / f"{rname}.gguf"
        shutil.copy2(src_p, dst_gguf)
        sha = hashlib.sha256(dst_gguf.read_bytes()).hexdigest()

        src_json = src_p.with_suffix(".json")
        sidecar_rel = None
        if src_json.exists():
            dst_json = vec_dir / f"{rname}.json"
            shutil.copy2(src_json, dst_json)
            sidecar_rel = f"vectors/{rname}.json"

        routes_manifest[rname] = {
            "action": "steer",
            "gguf": f"vectors/{rname}.gguf",
            "sidecar": sidecar_rel,
            "sha256": sha,
        }

    # Save compact router weights as float32 .npz
    npz_path = od / "router_weights.npz"
    np.savez(npz_path, weights=trained_router.weights, bias=trained_router.bias)
    npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()

    pack_meta = {
        "schema": "opencast.router_pack.v1",
        "arch": arch,
        "base_model": base_model,
        "router_layer": trained_router.router_layer,
        "route_names": trained_router.route_names,
        "min_margin": float(min_margin),
        "fallback_route": fallback_route,
        "loo_accuracy": trained_router.loo_accuracy,
        "per_route_loo": trained_router.per_route_loo,
        "router_weights_file": "router_weights.npz",
        "router_weights_sha256": npz_sha,
        "routes": routes_manifest,
    }
    manifest_path = od / "router.json"
    manifest_path.write_text(json.dumps(pack_meta, indent=2), encoding="utf-8")
    return manifest_path
