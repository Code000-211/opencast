"""OpenCAST CLI entry point (init / verify / recipes / build / auto-hf)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from opencast import __version__
from opencast.extract.paired import export_paired_bundle, extract_paired_universal
from opencast.profiler.radiance_tap import load_bf16_rows
from opencast.recipes import RECIPES, get_recipe
from opencast.security.guard import audit_cast_gguf

PRESETS_DIR = Path(__file__).parent / "presets"


def cmd_init(args: argparse.Namespace) -> int:
    preset_file = PRESETS_DIR / f"{args.preset.replace('-', '_')}.toml"
    if not preset_file.exists():
        avail = sorted(p.stem.replace("_", "-") for p in PRESETS_DIR.glob("*.toml"))
        print(f"Unknown preset '{args.preset}'. Available: {', '.join(avail)}")
        return 1
    text = preset_file.read_text(encoding="utf-8")
    if args.model:
        lines = []
        for line in text.splitlines():
            if line.strip().startswith("repo_or_path"):
                lines.append(f'repo_or_path = "{args.model}"')
            else:
                lines.append(line)
        text = "\n".join(lines) + "\n"
    out = Path(args.output)
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out} (preset={args.preset}, model={args.model or 'from-preset'})")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    res = audit_cast_gguf(args.path, expected_base_sha256=args.base_sha256)
    print(json.dumps({
        "ok": res.ok,
        "file_size": res.file_size,
        "expected_end": res.expected_end,
        "n_tensors": res.n_tensors,
        "n_kv": res.n_kv,
        "errors": res.errors,
    }, indent=2))
    return 0 if res.ok else 1


def cmd_recipes(_args: argparse.Namespace) -> int:
    for name, rec in sorted(RECIPES.items()):
        print(f"{name:16s} | pairs={len(rec.prompts):2d} | alpha_rel={rec.default_alpha_rel:.3f} | {rec.description}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    """Build a universally calibrated .cast4 bundle from tapped layer_*.bf16 files."""
    td = Path(args.tap_dir)
    files = sorted(td.glob("layer_*.bf16"))
    if not files:
        print(f"No layer_*.bf16 files found in {td}")
        return 1

    rec = get_recipe(args.recipe) if args.recipe else None
    n_pairs = args.n_pairs if args.n_pairs else (len(rec.prompts) if rec else 24)
    alpha_rel = args.alpha_rel if args.alpha_rel is not None else (rec.default_alpha_rel if rec else 0.033)

    acts_by_layer = {}
    for fp in files:
        lid = int(fp.stem.split("_")[1])
        mat = load_bf16_rows(fp, 2 * n_pairs)
        acts_by_layer[lid] = (mat[:n_pairs], mat[n_pairs:])

    res = extract_paired_universal(
        acts_by_layer,
        alpha_rel=alpha_rel,
        scale_override=args.scale,
        window_width=args.window_width,
        weighting=args.weighting,
    )
    sidecar, gguf_p, sha = export_paired_bundle(
        res,
        out_dir=args.output,
        arch=args.arch,
        base_model=args.base_model or args.arch,
        recipe_name=rec.name if rec else "custom",
        norm_style=args.norm_style,
    )
    print(json.dumps({
        "gguf": str(gguf_p),
        "sha256": sha,
        "inject_range": list(res.inject_range),
        "router_layer": res.router_layer,
        "auto_scale": res.auto_scale,
        "alpha_rel": res.alpha_rel,
        "weighting": res.weighting,
        "band_avg_snr": round(res.band_avg_snr, 4),
        "band_median_h_norm": round(res.band_median_h_norm, 2),
    }, indent=2))
    return 0


def cmd_auto_hf(args: argparse.Namespace) -> int:
    """One-command universal HF/PyTorch tap -> auto-calibrate -> .cast4 GGUF export."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from opencast.runtime.hf import tap_hf_paired

    rec = get_recipe(args.recipe)
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    acts, topo = tap_hf_paired(model, tok, rec)
    alpha_rel = args.alpha_rel if args.alpha_rel is not None else rec.default_alpha_rel
    res = extract_paired_universal(
        acts,
        alpha_rel=alpha_rel,
        scale_override=args.scale,
        window_width=args.window_width,
        weighting=args.weighting,
    )
    sidecar, gguf_p, sha = export_paired_bundle(
        res,
        out_dir=args.output,
        arch=topo.arch_family,
        base_model=args.model,
        recipe_name=rec.name,
        norm_style=topo.norm_style,
    )
    print(json.dumps({
        "gguf": str(gguf_p),
        "sha256": sha,
        "arch": topo.arch_family,
        "norm_style": topo.norm_style,
        "layer_prefix": topo.layer_prefix,
        "num_layers": topo.num_layers,
        "inject_range": list(res.inject_range),
        "router_layer": res.router_layer,
        "auto_scale": res.auto_scale,
        "weighting": res.weighting,
        "band_avg_snr": round(res.band_avg_snr, 4),
    }, indent=2))
    return 0


def cmd_autotune_hf(args: argparse.Namespace) -> int:
    """Zero-restart automated sweep (alpha_rel x weighting) + Pareto export for any HF LLM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from opencast.optimize.autotune import autotune_and_export, make_hf_eval_fn
    from opencast.runtime.hf import tap_hf_paired

    rec = get_recipe(args.recipe)
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    acts, topo = tap_hf_paired(model, tok, rec)
    eval_fn = make_hf_eval_fn(model, tok, layer_prefix=topo.layer_prefix)
    alpha_grid = tuple(float(x) for x in args.alpha_grid.split(","))
    weighting_grid = tuple(x.strip() for x in args.weighting_grid.split(","))

    summary, gguf_p, sha = autotune_and_export(
        acts,
        eval_fn,
        out_dir=args.output,
        arch=topo.arch_family,
        base_model=args.model,
        recipe_name=rec.name,
        norm_style=topo.norm_style,
        alpha_grid=alpha_grid,
        weighting_grid=weighting_grid,
    )
    print(json.dumps({
        "beats_stock": summary.beats_stock,
        "winner": summary.winner.name,
        "winner_pareto": summary.winner.pareto_score,
        "stock_pareto": summary.stock.pareto_score,
        "gguf": str(gguf_p) if gguf_p else None,
        "sha256": sha,
    }, indent=2))
    return 0 if summary.beats_stock else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="opencast", description="OpenCAST (CAST v4) Universal Steering Framework")
    ap.add_argument("--version", action="version", version=f"opencast {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create a cast.toml from a built-in preset")
    p_init.add_argument("--model", default="", help="HuggingFace repo ID or local model path")
    p_init.add_argument("--preset", default="code-rigor", help="Preset name (e.g. gemma4-31b, code-rigor)")
    p_init.add_argument("-o", "--output", default="cast.toml", help="Output TOML path")
    p_init.set_defaults(func=cmd_init)

    p_ver = sub.add_parser("verify", help="Run GGUF supply-chain security audit on a .cast4 pack")
    p_ver.add_argument("path", type=Path, help="Path to .cast4 / control-vector GGUF")
    p_ver.add_argument("--base-sha256", default=None, help="Expected base-model SHA256 pin")
    p_ver.set_defaults(func=cmd_verify)

    p_rec = sub.add_parser("recipes", help="List built-in topic-matched contrastive recipes")
    p_rec.set_defaults(func=cmd_recipes)

    p_bld = sub.add_parser("build", help="Auto-calibrate and export .cast4 GGUF from tapped BF16 layers")
    p_bld.add_argument("--tap-dir", required=True, help="Directory containing layer_XX.bf16 files")
    p_bld.add_argument("--arch", required=True, help="Target architecture hint (e.g. llama, qwen2, gemma4)")
    p_bld.add_argument("--base-model", default="", help="Base model identifier for cast-reproduce.json")
    p_bld.add_argument("--recipe", default="anti_overthink", help="Built-in recipe name or JSON path")
    p_bld.add_argument("--n-pairs", type=int, default=0, help="Number of prompt pairs (defaults to recipe size)")
    p_bld.add_argument("--alpha-rel", type=float, default=None, help="Dimensionless residual budget (default from recipe)")
    p_bld.add_argument("--scale", type=float, default=None, help="Optional explicit scale override")
    p_bld.add_argument("--window-width", type=int, default=None, help="Optional layer window width override")
    p_bld.add_argument("--weighting", choices=["uniform", "snr2", "snr2_norm"], default="uniform")
    p_bld.add_argument("--norm-style", default="pre_norm", help="pre_norm | post_norm_w | post_norm_1pw")
    p_bld.add_argument("-o", "--output", required=True, help="Output directory for .cast4 bundle")
    p_bld.set_defaults(func=cmd_build)

    p_hf = sub.add_parser("auto-hf", help="End-to-end tap + auto-calibrate + export for any HuggingFace LLM")
    p_hf.add_argument("--model", required=True, help="HuggingFace model repo ID or local path")
    p_hf.add_argument("--recipe", default="anti_overthink", help="Built-in recipe name or custom JSON path")
    p_hf.add_argument("--alpha-rel", type=float, default=None, help="Dimensionless residual budget")
    p_hf.add_argument("--scale", type=float, default=None, help="Optional explicit scale override")
    p_hf.add_argument("--window-width", type=int, default=None, help="Optional layer window width override")
    p_hf.add_argument("--weighting", choices=["uniform", "snr2", "snr2_norm"], default="uniform")
    p_hf.add_argument("--dtype", default="bfloat16", help="Torch dtype (bfloat16, float16, float32)")
    p_hf.add_argument("--trust-remote-code", action="store_true")
    p_hf.add_argument("-o", "--output", required=True, help="Output directory for .cast4 bundle")
    p_hf.set_defaults(func=cmd_auto_hf)

    p_at = sub.add_parser("autotune-hf", help="Automated sweep (alpha_rel x weighting) + Pareto selection on any HF LLM")
    p_at.add_argument("--model", required=True, help="HuggingFace model repo ID or local path")
    p_at.add_argument("--recipe", default="anti_overthink", help="Built-in recipe name or custom JSON path")
    p_at.add_argument("--alpha-grid", default="0.022,0.033,0.044", help="Comma-separated alpha_rel grid")
    p_at.add_argument("--weighting-grid", default="uniform,snr2,snr2_norm", help="Comma-separated weighting methods")
    p_at.add_argument("--dtype", default="bfloat16", help="Torch dtype (bfloat16, float16, float32)")
    p_at.add_argument("--trust-remote-code", action="store_true")
    p_at.add_argument("-o", "--output", required=True, help="Output directory for winning .cast4 + autotune_report.json")
    p_at.set_defaults(func=cmd_autotune_hf)

    ns = ap.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
