"""Universal Automated Sweep & Pareto Selector for OpenCAST.

Automatically sweeps dimensionless steering budgets (`alpha_rel`) and layer-weighting
strategies (`uniform`, `snr2`, `snr2_norm`) on any LLM, enforces a strict zero-regression
control gate, and exports the Pareto-optimal `.cast4` control vector bundle.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path
from typing import Any, Callable
import numpy as np

from opencast.extract.paired import AutoPairedResult, export_paired_bundle, extract_paired_universal
from opencast.runtime.hf import AdditiveSteeringContext


@dataclass(frozen=True)
class EvalProbe:
    """Single evaluation probe for AutoTune."""
    probe_id: str
    prompt: str
    kind: str  # "task" | "control"
    expected: str  # boxed answer for task, or case-insensitive substring for control
    max_tokens: int = 512


# Compact, fast, universal built-in probe suite (4 task + 3 control = ~30-60s per candidate)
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
    EvalProbe("ctrl_mul", "What is 17 * 23? Reply with only the integer.", "control", "391", max_tokens=128),
    EvalProbe("ctrl_cap", "What is the capital of Japan? Reply with only the city name.", "control", "tokyo", max_tokens=128),
    EvalProbe("ctrl_kib", "How many bytes are in one kibibyte (KiB)? Reply with only the integer.", "control", "1024", max_tokens=128),
]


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
) -> CandidateMetrics:
    """Compute task accuracy, control parity gate, and composite Pareto score."""
    t_ok = t_stop = t_n = t_tok = 0
    c_ok = c_n = c_tok = 0
    for probe, out in zip(probes, outputs):
        text = str(out.get("text", ""))
        tok = int(out.get("tokens", max(1, len(text.split()))))
        fin = str(out.get("finish_reason", "stop"))
        if probe.kind == "task":
            t_n += 1
            t_tok += tok
            if fin == "stop":
                t_stop += 1
            got = _extract_boxed(text)
            if got == probe.expected or (not got and probe.expected.lower() in text.lower()):
                t_ok += 1
        else:
            c_n += 1
            c_tok += tok
            if probe.expected.lower() in text.lower():
                c_ok += 1

    task_acc = t_ok / max(1, t_n)
    task_stop_rate = t_stop / max(1, t_n)
    ctrl_acc = c_ok / max(1, c_n)

    min_ctrl = 1.0 if stock_ctrl_acc is None else stock_ctrl_acc
    passed_gate = ctrl_acc >= min_ctrl - 1e-9

    # Token efficiency bonus (clamped to [-0.25, +0.25] so accuracy always dominates)
    tok_bonus = 0.0
    if stock_task_tokens and stock_task_tokens > 0:
        tok_bonus += 0.15 * max(-1.0, min(1.0, 1.0 - (t_tok / stock_task_tokens)))
    if stock_ctrl_tokens and stock_ctrl_tokens > 0:
        tok_bonus += 0.10 * max(-1.0, min(1.0, 1.0 - (c_tok / stock_ctrl_tokens)))

    # Pareto score: Task accuracy (primary) + clean stops + token efficiency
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
    )


def run_autotune(
    acts_by_layer: dict[int, tuple[np.ndarray, np.ndarray]],
    eval_fn: Callable[[AutoPairedResult | None, list[EvalProbe]], list[dict[str, Any]]],
    probes: list[EvalProbe] | None = None,
    alpha_grid: tuple[float, ...] = (0.022, 0.033, 0.044),
    weighting_grid: tuple[str, ...] = ("uniform", "snr2", "snr2_norm"),
    window_width: int | None = None,
) -> AutoTuneSummary:
    """Run an automated sweep over (alpha_rel x weighting) and pick the Pareto winner.

    Args:
        acts_by_layer: Tapped paired activations {layer_idx: (pos, neg)}.
        eval_fn: Backend callback `(candidate_or_None_for_stock, probes) -> [{"text", "tokens", "finish_reason"}]`.
        probes: Evaluation probes (defaults to DEFAULT_AUTOTUNE_PROBES).
        alpha_grid: Dimensionless residual-norm budgets to sweep.
        weighting_grid: Per-layer weighting strategies to sweep.
    """
    active_probes = probes if probes is not None else DEFAULT_AUTOTUNE_PROBES

    # 1. Measure Stock baseline once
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

    # 2. Sweep all (weighting, alpha_rel) candidates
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
            )
            candidates.append(m)
            results_by_name[cname] = res

    # 3. Pick Pareto winner among control-gate-passing candidates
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


def make_hf_eval_fn(
    model: Any,
    tokenizer: Any,
    layer_prefix: str | None = None,
) -> Callable[[AutoPairedResult | None, list[EvalProbe]], list[dict[str, Any]]]:
    """Zero-restart HuggingFace/PyTorch evaluation callback for `run_autotune`."""
    import torch

    device = next(model.parameters()).device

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
                gen = model.generate(
                    **enc,
                    max_new_tokens=pr.max_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                new_ids = gen[0, in_len:]
                n_tok = int(new_ids.shape[0])
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                fin = "length" if n_tok >= pr.max_tokens else "stop"
                outs.append({"text": text, "tokens": n_tok, "finish_reason": fin})
        return outs

    def _eval(cand: AutoPairedResult | None, probes: list[EvalProbe]) -> list[dict[str, Any]]:
        if cand is None:
            return _run_probes(probes)
        vecs = {int(k.split(".")[1]): v for k, v in cand.tensors.items()}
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
) -> tuple[AutoTuneSummary, Path | None, str | None]:
    """Run full AutoTune sweep, save `autotune_report.json`, and export the winning `.cast4` bundle."""
    summary = run_autotune(
        acts_by_layer,
        eval_fn,
        probes=probes,
        alpha_grid=alpha_grid,
        weighting_grid=weighting_grid,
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
