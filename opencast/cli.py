"""OpenCAST CLI entry point (init / profile / verify)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from opencast import __version__
from opencast.security.guard import audit_cast_gguf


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

    p_ver = sub.add_parser("verify", help="Run GGUF supply-chain security audit on a .cast4 pack")
    p_ver.add_argument("path", type=Path, help="Path to .cast4 / control-vector GGUF")
    p_ver.add_argument("--base-sha256", default=None, help="Expected base-model SHA256 pin")
    p_ver.set_defaults(func=cmd_verify)

    ns = ap.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
