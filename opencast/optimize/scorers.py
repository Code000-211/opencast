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


def compute_steering_utility(steered: dict, stock: dict) -> dict[str, float]:
    """Smooth, stock-relative 9-component Multi-Objective Steering Utility for LightGBM SMAC.

    Stock baseline always has exact utility `0.0` regardless of model size (2B vs 120B),
    so cross-model LightGBM learns *what improves any LLM over stock* rather than model scale.

    Components:
      1. delta_math_acc        (+0.40): reasoning accuracy delta vs stock
      2. delta_code_pass       (+0.25): unit-tested code Pass@1 delta vs stock
      3. delta_prose_stop      (+0.10): clean EOS stop-rate delta on prose
      4. delta_prose_qual      (+0.08): anti-slop lexical quality delta
      5. math_tok_saving       (+0.20): relative token reduction on math (anti-overthink)
      6. code_tok_saving       (+0.07): relative token reduction on code
      7. degeneration_penalty  (-0.60): penalty for repetition loops / gibberish / collapse
      8. ctrl_regression_pen   (-0.55): smooth proportional control-gate regression penalty
      9. truncation_penalty    (-0.12): penalty for hitting max_tokens truncation more than stock
    """
    m_tot = max(1, int(stock.get("math_total", 6)))
    c_tot = max(1, int(stock.get("code_total", 3)))
    p_tot = max(1, int(stock.get("prose_total", 3)))
    k_tot = max(1, int(stock.get("ctrl_total", 3)))

    d_math = (float(steered.get("math_pass", 0)) - float(stock.get("math_pass", 0))) / m_tot
    d_code = (float(steered.get("code_pass", 0)) - float(stock.get("code_pass", 0))) / c_tot
    d_pstop = (float(steered.get("prose_stop", 0)) - float(stock.get("prose_stop", 0))) / p_tot
    d_pqual = float(steered.get("prose_qual", 0.0)) - float(stock.get("prose_qual", 0.0))

    s_mtok = max(1.0, float(stock.get("math_toks", 1)))
    m_save = max(-0.4, min(0.6, (s_mtok - float(steered.get("math_toks", s_mtok))) / s_mtok))
    s_ctok = max(1.0, float(stock.get("code_toks", 1)))
    c_save = max(-0.4, min(0.6, (s_ctok - float(steered.get("code_toks", s_ctok))) / s_ctok))

    degen_rate = float(steered.get("degen_rate", 0.0))
    ctrl_drop = max(0.0, float(stock.get("ctrl_pass", k_tot)) - float(steered.get("ctrl_pass", k_tot))) / k_tot
    trunc_inc = max(0.0, float(steered.get("trunc_rate", 0.0)) - float(stock.get("trunc_rate", 0.0)))

    utility = (
        0.40 * d_math
        + 0.25 * d_code
        + 0.10 * d_pstop
        + 0.08 * d_pqual
        + 0.20 * m_save
        + 0.07 * c_save
        - 0.60 * degen_rate
        - 0.55 * ctrl_drop
        - 0.12 * trunc_inc
    )
    return {
        "utility": round(float(utility), 4),
        "d_math": round(d_math, 4),
        "d_code": round(d_code, 4),
        "d_pstop": round(d_pstop, 4),
        "d_pqual": round(d_pqual, 4),
        "m_save": round(m_save, 4),
        "c_save": round(c_save, 4),
        "degen_rate": round(degen_rate, 4),
        "ctrl_drop": round(ctrl_drop, 4),
        "trunc_inc": round(trunc_inc, 4),
    }
