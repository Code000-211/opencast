"""Fast Proxy Scorers for Optuna-TPE & Automated Pruning Gates."""
from __future__ import annotations

import numpy as np


def teacher_forced_kl_np(base_logits: np.ndarray, steered_logits: np.ndarray) -> float:
    """Compute token-averaged KL(P_base || P_steered) in float64 from [N, V] logits."""
    b = np.asarray(base_logits, dtype=np.float64)
    s = np.asarray(steered_logits, dtype=np.float64)
    b = b - np.max(b, axis=-1, keepdims=True)
    s = s - np.max(s, axis=-1, keepdims=True)
    log_p = b - np.log(np.sum(np.exp(b), axis=-1, keepdims=True))
    log_q = s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(np.maximum(0.0, kl)))


def distinct_n(texts: list[str], n: int = 3) -> float:
    """Compute distinct-n lexical diversity ratio (detects prose slop & repetition)."""
    total = 0
    uniq: set[tuple[str, ...]] = set()
    for t in texts:
        toks = t.lower().split()
        if len(toks) < n:
            continue
        for i in range(len(toks) - n + 1):
            uniq.add(tuple(toks[i : i + n]))
            total += 1
    return (len(uniq) / total) if total > 0 else 1.0


def think_budget_efficiency(think_tokens: list[int], budget: int = 4096) -> float:
    """Fraction of generations that stayed cleanly within the reasoning budget."""
    if not think_tokens:
        return 1.0
    ok = sum(1 for t in think_tokens if t < budget)
    return ok / len(think_tokens)


def reverse_kl_np(base_logits: np.ndarray, steered_logits: np.ndarray) -> float:
    """Compute token-averaged reverse KL(P_steered || P_base) in nats (penalizes hallucinated mode shifts)."""
    return teacher_forced_kl_np(steered_logits, base_logits)


def detect_degeneration(text: str, min_bytes: int = 120) -> tuple[bool, str | None]:
    """Deterministic zero-judge collapse, repetition-loop, and gibberish detector.

    Checks:
      1. Unicode replacement characters (`\\ufffd`)
      2. Excessive non-alphanumeric symbol density (> 45% on long text)
      3. zlib compression ratio (< 0.24 catches paraphrased loops that exact n-grams miss)
      4. Lexical collapse (`distinct_n(3) < 0.30` on texts >= 30 words)
    """
    import zlib

    if not text:
        return False, None
    if "\ufffd" in text:
        return True, "unicode_replacement_char"

    raw = text.encode("utf-8", errors="ignore")
    if len(raw) >= min_bytes:
        non_alnum = sum(1 for ch in text if not (ch.isalnum() or ch.isspace() or ch in ".,;:!?-_()[]{}\"'`/*+=<>\\"))
        if (non_alnum / max(1, len(text))) > 0.45:
            return True, "symbol_gibberish"
        comp_ratio = len(zlib.compress(raw, level=6)) / len(raw)
        if comp_ratio < 0.24:
            return True, f"zlib_repetition_loop({comp_ratio:.2f})"

    words = text.split()
    if len(words) >= 30:
        d3 = distinct_n([text], n=3)
        if d3 < 0.30:
            return True, f"distinct3_collapse({d3:.2f})"
    return False, None


SLOP_REGEXES = [
    r"\bdelve\b", r"\btapestry\b", r"\bcertainly!?\b", r"\bof course!?\b",
    r"\bit'?s important to note\b", r"\bin conclusion\b", r"\bgreat question\b",
    r"\blet'?s break this down\b", r"\bseamlessly\b", r"\bfascinating\b",
]


def score_anti_slop_text(text: str) -> float:
    """Deterministic [0, 1] quality score for anti-slop prose (penalizes clichés, rewards lexical diversity)."""
    import re

    if not text or not text.strip():
        return 0.0
    low = text.lower()
    hits = sum(len(re.findall(pat, low)) for pat in SLOP_REGEXES)
    d3 = distinct_n([text], n=3)
    return max(0.0, min(1.0, d3 - 0.15 * hits))


def verify_python_code_probe(response_text: str, test_snippet: str, timeout_s: float = 2.0) -> bool:
    """Extract Python code block from response, verify syntax via ast.parse, and run unit assertions."""
    import ast
    import re
    import subprocess
    import sys

    m = re.search(r"```(?:python)?\s*\n(.*?)```", response_text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else response_text
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    full_src = f"{code}\n\n{test_snippet}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_src],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False
