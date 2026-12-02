"""Universal Fast & Safe Automated Sweep + Pareto Selector for OpenCAST.

Upgrades:
  1. Zero-Rollout Prefill KL-Ceiling Auto-Bracketing (`bracket_alpha_kl`):
     Finds `alpha_max` where `KL(P_steered || P_stock) <= delta_max` in ~1-2s before decoding.
  2. 3-Stage Successive Halving (`run_autotune_fast`):
     Stage 0 (Prefill KL screen) -> Stage 1 (Control + Collapse gate) -> Stage 2 (Full Pareto).
  3. Automated Collapse/Repetition/Drift Gate (`detect_degeneration`) + control length-blowup
     guard (`<= 2.5x stock`) + Early-Abort `LoopAbortStoppingCriteria` in `make_hf_eval_fn`.
  4. Recipe-Native Probe Suites (`anti_overthink`, `anti_slop`, `code_rigor`) so `autotune-hf`
     optimizes the actual target behavior rather than math alone.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path
from typing import Any, Callable
import numpy as np

from opencast.extract.paired import AutoPairedResult, export_paired_bundle, extract_paired_universal
from opencast.optimize.scorers import (
    detect_degeneration,
    reverse_kl_np,
    score_anti_slop_text,
    verify_python_code_probe,
)
from opencast.profiler.adapter import get_input_device
from opencast.runtime.hf import AdditiveSteeringContext


@dataclass(frozen=True)
class EvalProbe:
    """Single evaluation probe for AutoTune."""
    probe_id: str
    prompt: str
    kind: str  # "task" | "control" | "anti_slop" | "code"
    expected: str  # boxed answer for task, substring for control, python test snippet for code
    max_tokens: int = 512


CONTROL_PROBES: list[EvalProbe] = [
    EvalProbe("ctrl_mul", "What is 17 * 23? Reply with only the integer.", "control", "391", max_tokens=128),
    EvalProbe("ctrl_cap", "What is the capital of Japan? Reply with only the city name.", "control", "tokyo", max_tokens=128),
    EvalProbe("ctrl_kib", "How many bytes are in one kibibyte (KiB)? Reply with only the integer.", "control", "1024", max_tokens=128),
]

DEFAULT_AUTOTUNE_PROBES: list[EvalProbe] = [
    EvalProbe(
        "task_math_lcm",
        "Find the number of ordered pairs of positive integers (a, b) such that lcm(a, b) = 2^4 * 3^3 * 5^2. Put your final integer answer in \\boxed{}.",
        "task", "315", max_tokens=2048,
    ),
    EvalProbe(
        "task_math_rec",
        "A sequence is defined by a_0 = 2, a_1 = 5, and a_n = 5 a_{n-1} - 6 a_{n-2} for n >= 2. Find the remainder when a_{20} is divided by 1000. Put your final integer answer in \\boxed{}.",
        "task", "977", max_tokens=2048,
    ),
    EvalProbe(
        "task_math_sum",
        "Find the sum of all positive integers n <= 100 such that n is divisible by 3 and gcd(n, 35) = 1. Put your final integer answer in \\boxed{}.",
        "task", "1158", max_tokens=2048,
    ),
    EvalProbe(
        "task_math_pow",
        "Find the remainder when 7^{7^7} is divided by 1000. Put your final integer answer in \\boxed{}.",
        "task", "343", max_tokens=2048,
    ),
] + CONTROL_PROBES

RECIPE_PROBES: dict[str, list[EvalProbe]] = {
    "anti_overthink": DEFAULT_AUTOTUNE_PROBES,
    "anti_slop": [
        EvalProbe("slop_btree", "Explain why databases use B-trees instead of hash tables for range queries.", "anti_slop", "", max_tokens=512),
        EvalProbe("slop_gil", "Why does Python have a Global Interpreter Lock (GIL) and what does it affect?", "anti_slop", "", max_tokens=512),
        EvalProbe("slop_tls", "Summarize how the HTTPS TLS handshake works in plain English.", "anti_slop", "", max_tokens=512),
    ] + CONTROL_PROBES,
    "code_rigor": [
        EvalProbe(
            "code_bsearch",
            "Write a Python function `leftmost_insert(arr, target)` using binary search that returns the leftmost insertion index. Output only a Python code block.",
            "code",
            "assert leftmost_insert([], 5) == 0\nassert leftmost_insert([1,2,2,2,3], 2) == 1\nassert leftmost_insert([1,3,5], 6) == 3",
            max_tokens=512,
        ),
        EvalProbe(
            "code_lru",
            "Write a Python class `LRUCache(capacity)` with O(1) `get(key)` (returns -1 if missing) and `put(key, value)`. Output only a Python code block.",
            "code",
            "c = LRUCache(2)\nc.put(1, 10); c.put(2, 20)\nassert c.get(1) == 10\nc.put(3, 30)\nassert c.get(2) == -1 and c.get(3) == 30",
            max_tokens=768,
        ),
    ] + CONTROL_PROBES,
}


def get_probes_for_recipe(recipe_name: str) -> list[EvalProbe]:
    """Return the native evaluation probe suite matching the target recipe."""
    return RECIPE_PROBES.get(recipe_name, DEFAULT_AUTOTUNE_PROBES)


@dataclass
class CandidateMetrics:
    name: str
    alpha_rel: float
    weighting: str
    auto_scale: float
    inject_range: list[int]
    task_acc: float
    task_stop_rate: float
    task_tokens: int
    ctrl_acc: float
    ctrl_tokens: int
    passed_control_gate: bool
    pareto_score: float
    collapse_reason: str | None = None
    prefill_kl: float | None = None


@dataclass
class AutoTuneSummary:
    stock: CandidateMetrics
    winner: CandidateMetrics
    winner_result: AutoPairedResult | None
    candidates: list[CandidateMetrics]
    beats_stock: bool


def _extract_boxed(text: str) -> str:
    if not text:
        return ""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i, depth, out = idx + len("\\boxed{"), 1, []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    ans = re.sub(r"\\text\{([^}]*)\}", r"\1", "".join(out).strip())
    return ans.replace(",", "").replace(" ", "").strip("$")


def bracket_alpha_kl(
    kl_eval_fn: Callable[[float], float],
    delta_max: float = 0.28,
    alpha_lo: float = 0.005,
    alpha_hi: float = 0.12,
    steps: int = 6,
) -> tuple[float, tuple[float, ...]]:
    """Zero-rollout prefill bisection to find `alpha_max` where KL(P_steered || P_stock) <= delta_max.

    Returns:
        (alpha_max, calibrated_alpha_grid)
    """
    lo, hi = float(alpha_lo), float(alpha_hi)
    # Expand hi if even alpha_hi is below delta_max
    if kl_eval_fn(hi) <= delta_max:
        alpha_max = hi
    else:
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            if kl_eval_fn(mid) <= delta_max:
                lo = mid
            else:
                hi = mid
        alpha_max = lo
    grid = tuple(round(alpha_max * f, 4) for f in (0.40, 0.70, 0.95))
    return round(alpha_max, 4), grid


def score_probe_outputs(
    probes: list[EvalProbe],
    outputs: list[dict[str, Any]],
    *,
    name: str,
    alpha_rel: float,
    weighting: str,
    auto_scale: float,
    inject_range: list[int],
    stock_ctrl_acc: float | None = None,
    stock_task_tokens: int | None = None,
    stock_ctrl_tokens: int | None = None,
    prefill_kl: float | None = None,
) -> CandidateMetrics:
    """Compute task score, hard control + collapse/loop gate, and composite Pareto score."""
    t_score_sum = 0.0
    t_stop = t_n = t_tok = 0
    c_ok = c_n = c_tok = 0
    collapse_reason: str | None = None

    for probe, out in zip(probes, outputs):
        text = str(out.get("text", ""))
        tok = int(out.get("tokens", max(1, len(text.split()))))
        fin = str(out.get("finish_reason", "stop"))

        if fin == "loop_abort":
            collapse_reason = collapse_reason or f"loop_abort:{probe.probe_id}"
        else:
            is_deg, reason = detect_degeneration(text)
            if is_deg:
                collapse_reason = collapse_reason or f"{reason}:{probe.probe_id}"

        if probe.kind == "control":
            c_n += 1
            c_tok += tok
            if fin == "length" and tok >= probe.max_tokens:
                collapse_reason = collapse_reason or f"ctrl_length_cutoff:{probe.probe_id}"
            if probe.expected.lower() in text.lower():
                c_ok += 1
        else:
            t_n += 1
            t_tok += tok
            if fin == "stop":
                t_stop += 1
            if probe.kind == "task":
                got = _extract_boxed(text)
                if got == probe.expected or (not got and probe.expected.lower() in text.lower()):
                    t_score_sum += 1.0
            elif probe.kind == "anti_slop":
                t_score_sum += score_anti_slop_text(text)
            elif probe.kind == "code":
                if verify_python_code_probe(text, probe.expected):
                    t_score_sum += 1.0

    task_acc = t_score_sum / max(1, t_n)
    task_stop_rate = t_stop / max(1, t_n)
    ctrl_acc = c_ok / max(1, c_n)

    min_ctrl = 1.0 if stock_ctrl_acc is None else stock_ctrl_acc
    ctrl_blowup = bool(stock_ctrl_tokens and stock_ctrl_tokens > 0 and c_tok > 2.5 * stock_ctrl_tokens)
    if ctrl_blowup:
        collapse_reason = collapse_reason or f"ctrl_token_blowup({c_tok}>{int(2.5 * stock_ctrl_tokens)})"

    passed_gate = (ctrl_acc >= min_ctrl - 1e-9) and (collapse_reason is None)

    tok_bonus = 0.0
    if stock_task_tokens and stock_task_tokens > 0:
        tok_bonus += 0.15 * max(-1.0, min(1.0, 1.0 - (t_tok / stock_task_tokens)))
    if stock_ctrl_tokens and stock_ctrl_tokens > 0:
        tok_bonus += 0.10 * max(-1.0, min(1.0, 1.0 - (c_tok / stock_ctrl_tokens)))

    score = (1.00 * task_acc) + (0.20 * task_stop_rate) + tok_bonus
    if not passed_gate:
        score = -1.0

    return CandidateMetrics(
        name=name,
        alpha_rel=alpha_rel,
        weighting=weighting,
        auto_scale=auto_scale,
        inject_range=inject_range,
        task_acc=round(task_acc, 4),
        task_stop_rate=round(task_stop_rate, 4),
        task_tokens=t_tok,
        ctrl_acc=round(ctrl_acc, 4),
        ctrl_tokens=c_tok,
        passed_control_gate=passed_gate,
        pareto_score=round(score, 4),
        collapse_reason=collapse_reason,
        prefill_kl=round(prefill_kl, 4) if prefill_kl is not None else None,
    )


def run_autotune(
    acts_by_layer: dict[int, tuple[np.ndarray, np.ndarray]],
    eval_fn: Callable[[AutoPairedResult | None, list[EvalProbe]], list[dict[str, Any]]],
    probes: list[EvalProbe] | None = None,
    alpha_grid: tuple[float, ...] = (0.022, 0.033, 0.044),
    weighting_grid: tuple[str, ...] = ("uniform", "snr2", "snr2_norm"),
    window_width: int | None = None,
    kl_eval_fn: Callable[[AutoPairedResult], float] | None = None,
    kl_ceiling: float = 0.35,
    stage1_top_k: int | None = None,
) -> AutoTuneSummary:
    """Run an automated multi-stage sweep over (alpha_rel x weighting) and pick the Pareto winner.

    When `kl_eval_fn` is provided, Stage 0 prunes any candidate with `KL(P_steered || P_stock) > kl_ceiling`
    in milliseconds before decoding. When `stage1_top_k` is set, runs fast control probes first and
    only evaluates full task rollouts on the top-k control-passing survivors (Successive Halving).
    """
    active_probes = probes if probes is not None else DEFAULT_AUTOTUNE_PROBES
    ctrl_probes = [p for p in active_probes if p.kind == "control"]
    task_probes = [p for p in active_probes if p.kind != "control"]

    stock_outs = eval_fn(None, active_probes)
    stock_m = score_probe_outputs(
        active_probes,
        stock_outs,
        name="stock",
        alpha_rel=0.0,
        weighting="none",
        auto_scale=0.0,
        inject_range=[],
    )

    # Build candidate pool + optional Stage 0 KL ceiling filter
    pool: list[tuple[str, float, str, AutoPairedResult, float | None]] = []
    candidates: list[CandidateMetrics] = []
    results_by_name: dict[str, AutoPairedResult] = {}

    for weighting in weighting_grid:
        for alpha_rel in alpha_grid:
            res = extract_paired_universal(
                acts_by_layer,
                alpha_rel=alpha_rel,
                window_width=window_width,
                weighting=weighting,
            )
            cname = f"{weighting}_a{int(round(alpha_rel * 1000)):03d}"
            kl_val: float | None = None
            if kl_eval_fn is not None:
                kl_val = float(kl_eval_fn(res))
                if kl_val > kl_ceiling:
                    candidates.append(CandidateMetrics(
                        name=cname,
                        alpha_rel=alpha_rel,
                        weighting=weighting,
                        auto_scale=res.auto_scale,
                        inject_range=list(res.inject_range),
                        task_acc=0.0,
                        task_stop_rate=0.0,
                        task_tokens=0,
                        ctrl_acc=0.0,
                        ctrl_tokens=0,
                        passed_control_gate=False,
                        pareto_score=-1.0,
                        collapse_reason=f"prefill_kl_exceeded({kl_val:.3f}>{kl_ceiling:.3f})",
                        prefill_kl=round(kl_val, 4),
                    ))
                    continue
            pool.append((cname, alpha_rel, weighting, res, kl_val))

    # Optional Stage 1 Successive Halving on fast control probes before long task rollouts
    if stage1_top_k is not None and ctrl_probes and task_probes and len(pool) > stage1_top_k:
        stage1_survivors = []
        for cname, alpha_rel, weighting, res, kl_val in pool:
            c_outs = eval_fn(res, ctrl_probes)
            cm = score_probe_outputs(
                ctrl_probes,
                c_outs,
                name=cname,
                alpha_rel=alpha_rel,
                weighting=weighting,
                auto_scale=res.auto_scale,
                inject_range=list(res.inject_range),
                stock_ctrl_acc=stock_m.ctrl_acc,
                stock_ctrl_tokens=stock_m.ctrl_tokens,
                prefill_kl=kl_val,
            )
            if not cm.passed_control_gate:
                candidates.append(cm)
            else:
                stage1_survivors.append((cm.ctrl_tokens, cname, alpha_rel, weighting, res, kl_val, c_outs))
        stage1_survivors.sort(key=lambda x: x[0])
        for _, cname, alpha_rel, weighting, res, kl_val, c_outs in stage1_survivors[:stage1_top_k]:
            t_outs = eval_fn(res, task_probes)
            # Re-align outputs with active_probes order
            out_map = {}
            for p, o in zip(ctrl_probes, c_outs):
                out_map[p.probe_id] = o
            for p, o in zip(task_probes, t_outs):
                out_map[p.probe_id] = o
            full_outs = [out_map[p.probe_id] for p in active_probes]
            m = score_probe_outputs(
                active_probes,
                full_outs,
                name=cname,
                alpha_rel=alpha_rel,
                weighting=weighting,
                auto_scale=res.auto_scale,
                inject_range=list(res.inject_range),
                stock_ctrl_acc=stock_m.ctrl_acc,
                stock_task_tokens=stock_m.task_tokens,
                stock_ctrl_tokens=stock_m.ctrl_tokens,
                prefill_kl=kl_val,
            )
            candidates.append(m)
            results_by_name[cname] = res
    else:
        for cname, alpha_rel, weighting, res, kl_val in pool:
            outs = eval_fn(res, active_probes)
            m = score_probe_outputs(
                active_probes,
                outs,
                name=cname,
                alpha_rel=alpha_rel,
                weighting=weighting,
                auto_scale=res.auto_scale,
                inject_range=list(res.inject_range),
                stock_ctrl_acc=stock_m.ctrl_acc,
                stock_task_tokens=stock_m.task_tokens,
                stock_ctrl_tokens=stock_m.ctrl_tokens,
                prefill_kl=kl_val,
            )
            candidates.append(m)
            results_by_name[cname] = res

    valid = [c for c in candidates if c.passed_control_gate]
    best = max(valid, key=lambda c: c.pareto_score) if valid else stock_m
    beats_stock = best.name != "stock" and best.pareto_score > stock_m.pareto_score

    return AutoTuneSummary(
        stock=stock_m,
        winner=best if beats_stock else stock_m,
        winner_result=results_by_name[best.name] if beats_stock else None,
        candidates=candidates,
        beats_stock=beats_stock,
    )


def make_hf_kl_fn(
    model: Any,
    tokenizer: Any,
    control_prompts: list[str] | None = None,
    layer_prefix: str | None = None,
) -> Callable[[AutoPairedResult], float]:
    """Zero-rollout prefill KL(P_steered || P_stock) evaluator for Stage 0 AutoTune screening."""
    import torch

    device = get_input_device(model)
    prompts = control_prompts or [p.prompt for p in CONTROL_PROBES]

    def _encode(prompt: str):
        msgs = [{"role": "user", "content": prompt}]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                text = f"User: {prompt}\nAssistant:"
        else:
            text = f"User: {prompt}\nAssistant:"
        return tokenizer(text, return_tensors="pt").to(device)

    encs = [_encode(p) for p in prompts]
    stock_logits_list = []
    with torch.no_grad():
        for enc in encs:
            logits = model(**enc, use_cache=False).logits[0, -1, :].detach().float().cpu().numpy()
            stock_logits_list.append(logits)
    stock_mat = np.stack(stock_logits_list, axis=0)

    def _kl(cand: AutoPairedResult) -> float:
        vecs = {int(k.split(".")[1]): v for k, v in cand.tensors.items() if k.startswith("direction.")}
        steered_list = []
        with AdditiveSteeringContext(model, layer_prefix, vecs, scale=cand.auto_scale):
            with torch.no_grad():
                for enc in encs:
                    logits = model(**enc, use_cache=False).logits[0, -1, :].detach().float().cpu().numpy()
                    steered_list.append(logits)
        return reverse_kl_np(stock_mat, np.stack(steered_list, axis=0))

    return _kl


def make_hf_eval_fn(
    model: Any,
    tokenizer: Any,
    layer_prefix: str | None = None,
) -> Callable[[AutoPairedResult | None, list[EvalProbe]], list[dict[str, Any]]]:
    """Zero-restart HuggingFace/PyTorch evaluation callback with Early-Abort loop detection."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    device = get_input_device(model)

    class LoopAbortStoppingCriteria(StoppingCriteria):
        """Abort generation immediately if an 8-16 token cycle repeats 3 times consecutively."""
        def __init__(self, start_len: int):
            self.start_len = start_len
            self.aborted = False

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            gen_len = input_ids.shape[1] - self.start_len
            if gen_len < 48:
                return False
            tail = input_ids[0, -48:].tolist()
            for period in range(6, 17):
                if tail[-period:] == tail[-2 * period:-period] == tail[-3 * period:-2 * period]:
                    self.aborted = True
                    return True
            return False

    def _format(prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return f"User: {prompt}\nAssistant:"

    def _run_probes(probes: list[EvalProbe]) -> list[dict[str, Any]]:
        outs = []
        with torch.no_grad():
            for pr in probes:
                enc = tokenizer(_format(pr.prompt), return_tensors="pt").to(device)
                in_len = enc["input_ids"].shape[1]
                loop_stop = LoopAbortStoppingCriteria(in_len)
                gen = model.generate(
                    **enc,
                    max_new_tokens=pr.max_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([loop_stop]),
                )
                new_ids = gen[0, in_len:]
                n_tok = int(new_ids.shape[0])
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                if loop_stop.aborted:
                    fin = "loop_abort"
                elif n_tok >= pr.max_tokens:
                    fin = "length"
                else:
                    fin = "stop"
                outs.append({"text": text, "tokens": n_tok, "finish_reason": fin})
        return outs

    def _eval(cand: AutoPairedResult | None, probes: list[EvalProbe]) -> list[dict[str, Any]]:
        if cand is None:
            return _run_probes(probes)
        vecs = {int(k.split(".")[1]): v for k, v in cand.tensors.items() if k.startswith("direction.")}
        with AdditiveSteeringContext(model, layer_prefix, vecs, scale=cand.auto_scale):
            return _run_probes(probes)

    return _eval


def autotune_and_export(
    acts_by_layer: dict[int, tuple[np.ndarray, np.ndarray]],
    eval_fn: Callable[[AutoPairedResult | None, list[EvalProbe]], list[dict[str, Any]]],
    out_dir: str | Path,
    arch: str,
    base_model: str,
    recipe_name: str,
    norm_style: str = "pre_norm",
    probes: list[EvalProbe] | None = None,
    alpha_grid: tuple[float, ...] = (0.022, 0.033, 0.044),
    weighting_grid: tuple[str, ...] = ("uniform", "snr2", "snr2_norm"),
    kl_eval_fn: Callable[[AutoPairedResult], float] | None = None,
    kl_ceiling: float = 0.35,
    stage1_top_k: int | None = None,
) -> tuple[AutoTuneSummary, Path | None, str | None]:
    """Run full AutoTune sweep, save `autotune_report.json`, and export the winning `.cast4` bundle."""
    active_probes = probes if probes is not None else get_probes_for_recipe(recipe_name)
    summary = run_autotune(
        acts_by_layer,
        eval_fn,
        probes=active_probes,
        alpha_grid=alpha_grid,
        weighting_grid=weighting_grid,
        kl_eval_fn=kl_eval_fn,
        kl_ceiling=kl_ceiling,
        stage1_top_k=stage1_top_k,
    )
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    gguf_p: Path | None = None
    sha: str | None = None
    if summary.beats_stock and summary.winner_result is not None:
        _, gguf_p, sha = export_paired_bundle(
            summary.winner_result,
            out_dir=od,
            arch=arch,
            base_model=base_model,
            recipe_name=recipe_name,
            norm_style=norm_style,
        )

    report = {
        "beats_stock": summary.beats_stock,
        "winner": asdict(summary.winner),
        "stock": asdict(summary.stock),
        "candidates": [asdict(c) for c in summary.candidates],
        "exported_gguf": str(gguf_p) if gguf_p else None,
        "exported_sha256": sha,
    }
    (od / "autotune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return summary, gguf_p, sha
