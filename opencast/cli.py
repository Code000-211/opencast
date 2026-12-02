"""OpenCAST CLI entry point (init / verify)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from opencast import __version__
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="opencast", description="OpenCAST (CAST v4) Steering Framework")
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

    ns = ap.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
