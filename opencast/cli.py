"""OpenCAST CLI entry point (init / verify / recipes / build / auto-hf / autotune-hf / pack-router / pack-router-hf / inspect-pack)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from opencast import __version__
from opencast.extract.paired import export_paired_bundle, extract_paired_universal
from opencast.hub import compute_base_model_sha256
from opencast.profiler.adapter import load_hf_model_and_tokenizer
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
        method=args.method,
        mode=args.mode,
    )
    base_sha = compute_base_model_sha256(args.base_model) if args.base_model else ""
    _, gguf_p, sha = export_paired_bundle(
        res,
        out_dir=args.output,
        arch=args.arch,
        base_model=args.base_model or args.arch,
        recipe_name=rec.name if rec else "custom",
        norm_style=args.norm_style,
        base_model_sha256=base_sha,
        compat=args.compat,
        bake_scale=args.bake_scale,
    )
    print(json.dumps({
        "gguf": str(gguf_p),
        "sha256": sha,
        "compat": args.compat,
        "method": res.method,
        "mode": res.mode,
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
    """One-command universal HF/PyTorch (CausalLM or VLM) tap -> auto-calibrate -> .cast4 GGUF export."""
    from opencast.runtime.hf import tap_hf_paired

    rec = get_recipe(args.recipe)
    model, tok = load_hf_model_and_tokenizer(args.model, dtype=args.dtype, trust_remote_code=args.trust_remote_code)

    acts, topo = tap_hf_paired(model, tok, rec)
    alpha_rel = args.alpha_rel if args.alpha_rel is not None else rec.default_alpha_rel
    res = extract_paired_universal(
        acts,
        alpha_rel=alpha_rel,
        scale_override=args.scale,
        window_width=args.window_width,
        weighting=args.weighting,
        method=args.method,
        mode=args.mode,
    )
    base_sha = compute_base_model_sha256(args.model)
    _, gguf_p, sha = export_paired_bundle(
        res,
        out_dir=args.output,
        arch=topo.arch_family,
        base_model=args.model,
        recipe_name=rec.name,
        norm_style=topo.norm_style,
        base_model_sha256=base_sha,
        compat=args.compat,
        bake_scale=args.bake_scale,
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
    """Zero-restart automated sweep (KL-ceiling + Successive Halving + Pareto) for any HF LLM/VLM."""
    from opencast.optimize.autotune import autotune_and_export, make_hf_eval_fn, make_hf_kl_fn
    from opencast.runtime.hf import tap_hf_paired

    rec = get_recipe(args.recipe)
    model, tok = load_hf_model_and_tokenizer(args.model, dtype=args.dtype, trust_remote_code=args.trust_remote_code)

    acts, topo = tap_hf_paired(model, tok, rec)
    eval_fn = make_hf_eval_fn(model, tok, layer_prefix=topo.layer_prefix)
    kl_fn = make_hf_kl_fn(model, tok, layer_prefix=topo.layer_prefix) if args.kl_ceiling > 0 else None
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
        kl_eval_fn=kl_fn,
        kl_ceiling=args.kl_ceiling,
        stage1_top_k=args.stage1_top_k if args.stage1_top_k > 0 else None,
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


def cmd_pack_router(args: argparse.Namespace) -> int:
    """Train OOD-gated router probes and compose user-selected vectors into a Multi-Route CAST Pack."""
    from opencast.router.pack import assemble_router_pack, train_router_probes

    order = [r.strip() for r in args.routes_order.split(",") if r.strip()]
    n_per = int(args.samples_per_route)
    mat = load_bf16_rows(args.router_tap_file, len(order) * n_per)
    acts_by_route = {
        rname: mat[i * n_per:(i + 1) * n_per]
        for i, rname in enumerate(order)
    }

    route_map: dict[str, str | None] = {}
    for spec in args.route:
        if "=" not in spec:
            print(f"Invalid --route '{spec}'; expected route_name=path_or_bypass")
            return 1
        rname, target = spec.split("=", 1)
        route_map[rname.strip()] = None if target.strip().lower() in ("bypass", "none", "off") else target.strip()

    trained = train_router_probes(acts_by_route, router_layer=args.router_layer)
    manifest_p = assemble_router_pack(
        args.output,
        trained,
        route_map,
        arch=args.arch,
        base_model=args.base_model or args.arch,
        min_margin=args.min_margin,
        routing_mode=args.routing_mode,
        orthogonalize=args.orthogonalize,
    )
    print(json.dumps({
        "manifest": str(manifest_p),
        "router_layer": trained.router_layer,
        "loo_accuracy": trained.loo_accuracy,
        "per_route_loo": trained.per_route_loo,
        "ood_thresholds": trained.ood_thresholds,
        "routing_mode": args.routing_mode,
        "orthogonalize": args.orthogonalize,
        "routes": {k: (v if v else "bypass") for k, v in route_map.items()},
    }, indent=2))
    return 0


def cmd_pack_router_hf(args: argparse.Namespace) -> int:
    """One-command HF/VLM Multi-Route CAST Pack builder from `router_pack.toml`."""
    import torch
    import numpy as np
    from opencast.profiler.adapter import get_input_device, inspect_hf_model
    from opencast.router.library import load_router_pack_toml
    from opencast.router.pack import ROUTER_TRAIN_PROMPTS, assemble_router_pack, train_multi_layer_router
    from opencast.runtime.hf import _resolve_layer_module

    spec = load_router_pack_toml(args.config, lib_dir=args.library_dir)
    model_id = args.model or spec["base_model"]
    if not model_id:
        print("Specify --model or set base_model in router_pack.toml")
        return 1

    model, tok = load_hf_model_and_tokenizer(model_id, dtype=args.dtype, trust_remote_code=args.trust_remote_code)
    topo = inspect_hf_model(model)
    device = get_input_device(model)

    if spec["router_layers"] == "auto":
        rl = [max(0, round(0.45 * topo.num_layers))]
    else:
        rl = [int(x) for x in spec["router_layers"]]

    acts_by_layer_and_route: dict[int, dict[str, np.ndarray]] = {l: {} for l in rl}
    for rname in spec["routes"].keys():
        prompts = ROUTER_TRAIN_PROMPTS.get(rname)
        if not prompts:
            raise KeyError(f"No built-in router training prompts for route '{rname}'")
        buf = {l: [] for l in rl}
        handles = []
        for l in rl:
            mod = _resolve_layer_module(model, topo.layer_prefix, l)

            def _make(lid: int):
                def _h(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    buf[lid].append(h[0, -1, :].detach().float().cpu().numpy())
                return _h

            handles.append(mod.register_forward_hook(_make(l)))
        try:
            with torch.no_grad():
                for p_txt in prompts:
                    msgs = [{"role": "user", "content": p_txt}]
                    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) if getattr(tok, "chat_template", None) else f"User: {p_txt}\nAssistant:"
                    enc = tok(text, return_tensors="pt").to(device)
                    model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        for l in rl:
            acts_by_layer_and_route[l][rname] = np.stack(buf[l], axis=0)

    trained = train_multi_layer_router(acts_by_layer_and_route, router_layers=rl)
    manifest_p = assemble_router_pack(
        args.output,
        trained,
        spec["routes"],
        arch=topo.arch_family,
        base_model=model_id,
        min_margin=spec["min_margin"],
        fallback_route=spec["fallback_route"],
        routing_mode=spec["routing_mode"],
        orthogonalize=spec["orthogonalize"],
    )
    print(json.dumps({
        "manifest": str(manifest_p),
        "router_layers": trained.router_layers,
        "loo_accuracy": trained.loo_accuracy,
        "ood_thresholds": trained.ood_thresholds,
    }, indent=2))
    return 0


def cmd_inspect_pack(args: argparse.Namespace) -> int:
    """Verify and display a Multi-Route CAST Router Pack."""
    p = Path(args.pack_dir)
    meta = json.loads((p / "router.json").read_text(encoding="utf-8"))
    all_ok = True
    checks = {}
    for rname, rinfo in meta["routes"].items():
        if rinfo.get("action") == "bypass":
            checks[rname] = "bypass (unsteered)"
            continue
        res = audit_cast_gguf(p / rinfo["gguf"])
        checks[rname] = "ok" if res.ok else f"FAIL: {res.errors}"
        if not res.ok:
            all_ok = False
    print(json.dumps({
        "ok": all_ok,
        "schema": meta.get("schema", "opencast.router_pack.v1"),
        "arch": meta["arch"],
        "base_model": meta["base_model"],
        "router_layer": meta["router_layer"],
        "router_layers": meta.get("router_layers", [meta["router_layer"]]),
        "routing_mode": meta.get("routing_mode", "hard"),
        "orthogonalize": meta.get("orthogonalize", "none"),
        "loo_accuracy": meta["loo_accuracy"],
        "per_route_loo": meta["per_route_loo"],
        "ood_thresholds": meta.get("ood_thresholds"),
        "cosine_conflict_matrix": meta.get("cosine_conflict_matrix"),
        "routes": checks,
    }, indent=2))
    return 0 if all_ok else 1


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
    p_bld.add_argument("--base-model", default="", help="Base model identifier or local path for SHA256 pinning")
    p_bld.add_argument("--recipe", default="anti_overthink", help="Built-in recipe name or JSON path")
    p_bld.add_argument("--n-pairs", type=int, default=0, help="Number of prompt pairs (defaults to recipe size)")
    p_bld.add_argument("--alpha-rel", type=float, default=None, help="Dimensionless residual budget")
    p_bld.add_argument("--scale", type=float, default=None, help="Optional explicit scale override")
    p_bld.add_argument("--window-width", type=int, default=None, help="Optional layer window width override")
    p_bld.add_argument("--weighting", choices=["uniform", "snr2", "snr2_norm"], default="uniform")
    p_bld.add_argument("--method", choices=["u_ca", "shrinkage_lda"], default="u_ca")
    p_bld.add_argument("--mode", choices=["add", "geodesic_smooth", "subspace"], default="add")
    p_bld.add_argument("--compat", choices=["radiance", "llama.cpp"], default="radiance")
    p_bld.add_argument("--bake-scale", action="store_true", help="Pre-multiply scale into tensors for llama-cli")
    p_bld.add_argument("--norm-style", default="pre_norm", help="pre_norm | post_norm_w | post_norm_1pw")
    p_bld.add_argument("-o", "--output", required=True, help="Output directory for .cast4 bundle")
    p_bld.set_defaults(func=cmd_build)

    p_hf = sub.add_parser("auto-hf", help="End-to-end tap + auto-calibrate + export for any HuggingFace LLM/VLM")
    p_hf.add_argument("--model", required=True, help="HuggingFace model repo ID or local path")
    p_hf.add_argument("--recipe", default="anti_overthink", help="Built-in recipe name or custom JSON path")
    p_hf.add_argument("--alpha-rel", type=float, default=None, help="Dimensionless residual budget")
    p_hf.add_argument("--scale", type=float, default=None, help="Optional explicit scale override")
    p_hf.add_argument("--window-width", type=int, default=None, help="Optional layer window width override")
    p_hf.add_argument("--weighting", choices=["uniform", "snr2", "snr2_norm"], default="uniform")
    p_hf.add_argument("--method", choices=["u_ca", "shrinkage_lda"], default="u_ca")
    p_hf.add_argument("--mode", choices=["add", "geodesic_smooth", "subspace"], default="add")
    p_hf.add_argument("--compat", choices=["radiance", "llama.cpp"], default="radiance")
    p_hf.add_argument("--bake-scale", action="store_true")
    p_hf.add_argument("--dtype", default="bfloat16", help="Torch dtype (bfloat16, float16, float32)")
    p_hf.add_argument("--trust-remote-code", action="store_true")
    p_hf.add_argument("-o", "--output", required=True, help="Output directory for .cast4 bundle")
    p_hf.set_defaults(func=cmd_auto_hf)

    p_at = sub.add_parser("autotune-hf", help="Automated sweep (KL-ceiling + Successive Halving + Pareto) on any HF LLM/VLM")
    p_at.add_argument("--model", required=True, help="HuggingFace model repo ID or local path")
    p_at.add_argument("--recipe", default="anti_overthink", help="Built-in recipe name or custom JSON path")
    p_at.add_argument("--alpha-grid", default="0.022,0.033,0.044", help="Comma-separated alpha_rel grid")
    p_at.add_argument("--weighting-grid", default="uniform,snr2,snr2_norm", help="Comma-separated weighting methods")
    p_at.add_argument("--kl-ceiling", type=float, default=0.35, help="Stage 0 prefill KL ceiling in nats (0 disables)")
    p_at.add_argument("--stage1-top-k", type=int, default=3, help="Stage 1 Successive Halving survivors (0 disables)")
    p_at.add_argument("--dtype", default="bfloat16", help="Torch dtype (bfloat16, float16, float32)")
    p_at.add_argument("--trust-remote-code", action="store_true")
    p_at.add_argument("-o", "--output", required=True, help="Output directory for winning .cast4 + autotune_report.json")
    p_at.set_defaults(func=cmd_autotune_hf)

    p_pk = sub.add_parser("pack-router", help="Compose selected .cast4 vectors into a Multi-Route CAST Router Pack")
    p_pk.add_argument("--router-tap-file", required=True, help="BF16 tap file for the router layer")
    p_pk.add_argument("--router-layer", type=int, required=True, help="Router layer index")
    p_pk.add_argument("--routes-order", default="deep_reasoning,code_tech,prose,general_qa")
    p_pk.add_argument("--samples-per-route", type=int, default=12)
    p_pk.add_argument("--route", action="append", required=True, help="Mapping route_name=path/to/vec.gguf (or bypass)")
    p_pk.add_argument("--arch", required=True, help="Target architecture hint")
    p_pk.add_argument("--base-model", default="", help="Base model identifier")
    p_pk.add_argument("--min-margin", type=float, default=0.05)
    p_pk.add_argument("--routing-mode", choices=["hard", "soft"], default="hard")
    p_pk.add_argument("--orthogonalize", choices=["none", "lowdin", "priority_gs"], default="none")
    p_pk.add_argument("-o", "--output", required=True, help="Output directory for CAST Router Pack")
    p_pk.set_defaults(func=cmd_pack_router)

    p_pkhf = sub.add_parser("pack-router-hf", help="One-command HF/VLM Multi-Route CAST Pack from router_pack.toml")
    p_pkhf.add_argument("--config", required=True, type=Path, help="Path to router_pack.toml")
    p_pkhf.add_argument("--library-dir", default=None, type=Path, help="Optional vector library root for lib:<name>")
    p_pkhf.add_argument("--model", default="", help="Optional model override")
    p_pkhf.add_argument("--dtype", default="bfloat16")
    p_pkhf.add_argument("--trust-remote-code", action="store_true")
    p_pkhf.add_argument("-o", "--output", required=True, help="Output directory for CAST Router Pack")
    p_pkhf.set_defaults(func=cmd_pack_router_hf)

    p_ip = sub.add_parser("inspect-pack", help="Inspect and verify a Multi-Route CAST Router Pack")
    p_ip.add_argument("pack_dir", type=Path, help="Path to CAST Router Pack directory")
    p_ip.set_defaults(func=cmd_inspect_pack)

    ns = ap.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
