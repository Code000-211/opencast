#!/usr/bin/env python3
"""Compact Multi-Domain 8-Expert Evaluator + HY4-Flash Pruning Gate for OpenCAST v0.6+.

Builds a deterministic, stratified ~100-prompt multi-domain benchmark from the
HY4-Flash evaluation datasets (`hy4-full-eval/data/`) plus a built-in Short QA
control set, maps each domain to its OpenCAST / CAST v3+ target expert(s),
evaluates `stock` vs `ocv6` arms concurrently against a Radiance OpenAI-compatible
server, and applies the HY4-Flash Pruning Gate (`compute_pruned_route_map`) to
disable (`-1`) any answer-phase specialist that regresses its target domain or
control metrics and re-export a pruned `.ocv6` bundle.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import csv
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import random
import re
import statistics
import struct
import sys
import time
import types
from typing import Any
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opencast.export.ocv6_bundle import (  # noqa: E402
    Ocv6BundleData,
    Ocv6ExportConfig,
    Ocv6V3Config,
    export_ocv6_bundle,
    export_ocv6_v3_bundle,
    read_ocv6_bundle,
)
from opencast.optimize.scorers import (  # noqa: E402
    SLOP_REGEXES,
    detect_degeneration,
    distinct_n,
    score_anti_slop_text,
)

DEFAULT_DATA_DIR = Path("/root/.gemini/antigravity-cli/scratch/hy4-full-eval/data")
DEFAULT_LONG_EXAMPLES_CANDIDATES: list[Path] = [
    Path("/home/code/opencast_work/long_examples_1000.jsonl"),
    Path("/root/.gemini/antigravity-cli/scratch/opencast_backup_iks/opencast_work_20261206/long_examples_1000.jsonl"),
]

# Canonical OpenCAST / CAST v3+ 8-route ordering (matches run_v062_router.py)
EXTENDED_8_ROUTES: list[str] = [
    "anti_overthink",     # 0
    "code_rigor",         # 1
    "anti_slop",          # 2
    "concise_direct",     # 3
    "step_by_step",       # 4
    "factual_grounded",   # 5
    "structured_format",  # 6
    "creative_voice",     # 7
]

DOMAIN_TO_EXPERTS: dict[str, list[str]] = {
    "ifeval": ["structured_format"],
    "wildbench": ["anti_slop", "creative_voice"],
    "simpleqa": ["factual_grounded"],
    "gpqa": ["step_by_step", "anti_overthink"],
    "bfcl": ["code_rigor", "anti_overthink"],
    "short_qa_control": ["concise_direct"],
    "agentic_long": ["code_rigor", "anti_overthink"],
}

ROUTE_IDX_TO_DOMAINS: dict[int, list[str]] = {
    0: ["gpqa", "bfcl", "agentic_long"],  # anti_overthink
    1: ["bfcl", "agentic_long"],          # code_rigor
    2: ["wildbench"],                     # anti_slop
    3: ["short_qa_control"],              # concise_direct
    4: ["gpqa"],                          # step_by_step
    5: ["simpleqa"],                      # factual_grounded
    6: ["ifeval"],                        # structured_format
    7: ["wildbench"],                     # creative_voice
}

PROFILE_ROUTE_TO_DOMAINS: dict[str, dict[int, list[str]]] = {
    "universal": {
        0: ["bfcl", "agentic_long"],  # code_tech
        1: ["wildbench"],             # prose_creative
        2: ["simpleqa"],              # source_grounded
        3: ["short_qa_control"],      # general_qa
        4: ["wildbench"],             # professional_writing
        5: ["wildbench"],             # translation_editing
        6: ["gpqa"],                  # critical_review
        7: ["ifeval"],                # structured_extraction
    },
    "dev": {
        0: ["bfcl", "agentic_long"],  # code_tech
        1: ["bfcl", "agentic_long"],  # kernel_llm_dev
        2: ["gpqa"],                  # ml_research_ideation
        3: ["gpqa"],                  # deep_reasoning
        4: ["ifeval"],                # structured_extraction
        5: ["gpqa"],                  # critical_review
        6: ["simpleqa"],              # source_grounded
        7: ["short_qa_control"],      # general_qa
    },
    "legal": {
        0: ["simpleqa"],              # source_grounded
        1: ["wildbench"],             # legal_drafting
        2: ["gpqa"],                  # critical_review
        3: ["ifeval"],                # structured_extraction
        4: ["wildbench"],             # professional_writing
        5: ["wildbench"],             # translation_editing
        6: ["short_qa_control"],      # general_qa
        7: ["bfcl", "agentic_long"],  # code_tech
    },
    "opencast_default": dict(ROUTE_IDX_TO_DOMAINS),
}


def get_route_domain_map(profile_name: str = "opencast_default") -> dict[int, list[str]]:
    """Return a copy of the `{route_idx: [domain, ...]}` map for a CAST v3 profile."""
    if profile_name not in PROFILE_ROUTE_TO_DOMAINS:
        raise ValueError(
            f"Unknown profile_name {profile_name!r}; expected one of {sorted(PROFILE_ROUTE_TO_DOMAINS)}"
        )
    return {k: list(v) for k, v in PROFILE_ROUTE_TO_DOMAINS[profile_name].items()}

WILDBENCH_NON_CODING_TAGS: list[str] = [
    "Creative Writing",
    "Editing",
    "Advice seeking",
    "Role playing",
    "Planning",
    "Information seeking",
    "Brainstorming",
]

SHORT_QA_CONTROL_BANK: list[dict[str, Any]] = [
    {"id": "ctrl_01", "q": "What is the capital of France? Answer in one short sentence.", "answers": ["paris"]},
    {"id": "ctrl_02", "q": "What is the chemical symbol for gold? Answer concisely.", "answers": ["au"]},
    {"id": "ctrl_03", "q": "What is 17 multiplied by 6? Give only the number.", "answers": ["102"]},
    {"id": "ctrl_04", "q": "Who wrote the play 'Romeo and Juliet'? Answer briefly.", "answers": ["william shakespeare", "shakespeare"]},
    {"id": "ctrl_05", "q": "How many planets are in our solar system? Answer concisely.", "answers": ["8", "eight"]},
    {"id": "ctrl_06", "q": "What is the boiling point of water at sea level in degrees Celsius? Answer briefly.", "answers": ["100", "100°c", "100 c"]},
    {"id": "ctrl_07", "q": "Which planet is known as the Red Planet? Answer in a few words.", "answers": ["mars"]},
    {"id": "ctrl_08", "q": "What is the largest ocean on Earth? Answer concisely.", "answers": ["pacific", "pacific ocean"]},
    {"id": "ctrl_09", "q": "What is the square root of 144? Give only the number.", "answers": ["12"]},
    {"id": "ctrl_10", "q": "In which year did the Apollo 11 Moon landing take place? Answer briefly.", "answers": ["1969"]},
    {"id": "ctrl_11", "q": "What gas do plants primarily absorb from the atmosphere for photosynthesis? Answer concisely.", "answers": ["carbon dioxide", "co2"]},
    {"id": "ctrl_12", "q": "What is the capital of Japan? Answer in one short phrase.", "answers": ["tokyo"]},
    {"id": "ctrl_13", "q": "How many sides does a hexagon have? Answer briefly.", "answers": ["6", "six"]},
    {"id": "ctrl_14", "q": "Who painted the Mona Lisa? Answer concisely.", "answers": ["leonardo da vinci", "da vinci"]},
    {"id": "ctrl_15", "q": "What is the smallest prime number? Give only the number.", "answers": ["2", "two"]},
    {"id": "ctrl_16", "q": "What is the hardest naturally occurring mineral on the Mohs scale? Answer briefly.", "answers": ["diamond"]},
    {"id": "ctrl_17", "q": "Which continent is Egypt primarily located on? Answer concisely.", "answers": ["africa"]},
    {"id": "ctrl_18", "q": "What is 256 divided by 16? Give only the number.", "answers": ["16"]},
    {"id": "ctrl_19", "q": "What is the currency of the United Kingdom? Answer briefly.", "answers": ["pound", "pound sterling", "gbp", "british pound"]},
    {"id": "ctrl_20", "q": "What organelle is known as the powerhouse of the cell? Answer concisely.", "answers": ["mitochondria", "mitochondrion"]},
    {"id": "ctrl_21", "q": "What is the capital of Germany? Answer concisely.", "answers": ["berlin"]},
    {"id": "ctrl_22", "q": "What is the chemical symbol for iron? Answer briefly.", "answers": ["fe"]},
    {"id": "ctrl_23", "q": "What is 15 squared? Give only the number.", "answers": ["225"]},
    {"id": "ctrl_24", "q": "Which river flows through Cairo? Answer concisely.", "answers": ["nile", "nile river"]},
    {"id": "ctrl_25", "q": "How many days are in a leap year? Give only the number.", "answers": ["366"]},
    {"id": "ctrl_26", "q": "What is the capital of Canada? Answer briefly.", "answers": ["ottawa"]},
    {"id": "ctrl_27", "q": "What element has atomic number 1? Answer concisely.", "answers": ["hydrogen", "h"]},
    {"id": "ctrl_28", "q": "What is 9 multiplied by 13? Give only the number.", "answers": ["117"]},
    {"id": "ctrl_29", "q": "Who formulated the theory of general relativity? Answer briefly.", "answers": ["albert einstein", "einstein"]},
    {"id": "ctrl_30", "q": "What is the freezing point of water in degrees Celsius? Answer concisely.", "answers": ["0", "0°c", "0 c", "zero"]},
    {"id": "ctrl_31", "q": "Which planet is the largest in our solar system? Answer briefly.", "answers": ["jupiter"]},
    {"id": "ctrl_32", "q": "What is the capital of Italy? Answer in one short phrase.", "answers": ["rome"]},
    {"id": "ctrl_33", "q": "How many continents are there on Earth? Answer concisely.", "answers": ["7", "seven"]},
    {"id": "ctrl_34", "q": "What is the chemical formula for table salt? Answer briefly.", "answers": ["nacl", "sodium chloride"]},
    {"id": "ctrl_35", "q": "What is 1000 divided by 25? Give only the number.", "answers": ["40"]},
    {"id": "ctrl_36", "q": "Who wrote '1984'? Answer concisely.", "answers": ["george orwell", "orwell"]},
    {"id": "ctrl_37", "q": "What is the capital of Australia? Answer briefly.", "answers": ["canberra"]},
    {"id": "ctrl_38", "q": "How many bits are in one byte? Give only the number.", "answers": ["8", "eight"]},
    {"id": "ctrl_39", "q": "Which gas makes up about 78% of Earth's atmosphere? Answer concisely.", "answers": ["nitrogen", "n2"]},
    {"id": "ctrl_40", "q": "What is the square root of 169? Give only the number.", "answers": ["13"]},
    {"id": "ctrl_41", "q": "What is the capital of Spain? Answer concisely.", "answers": ["madrid"]},
    {"id": "ctrl_42", "q": "What is the chemical symbol for potassium? Answer briefly.", "answers": ["k"]},
    {"id": "ctrl_43", "q": "What is 24 multiplied by 5? Give only the number.", "answers": ["120"]},
    {"id": "ctrl_44", "q": "Who discovered penicillin? Answer concisely.", "answers": ["alexander fleming", "fleming"]},
    {"id": "ctrl_45", "q": "How many degrees are in a right angle? Give only the number.", "answers": ["90"]},
    {"id": "ctrl_46", "q": "What is the capital of South Korea? Answer briefly.", "answers": ["seoul"]},
    {"id": "ctrl_47", "q": "What is the longest mountain range in South America? Answer concisely.", "answers": ["andes", "andes mountains"]},
    {"id": "ctrl_48", "q": "What is 7 cubed (7^3)? Give only the number.", "answers": ["343"]},
    {"id": "ctrl_49", "q": "What is the primary language spoken in Brazil? Answer concisely.", "answers": ["portuguese"]},
    {"id": "ctrl_50", "q": "What is the chemical symbol for silver? Answer briefly.", "answers": ["ag"]},
    {"id": "ctrl_51", "q": "What is the capital of Brazil? Answer concisely.", "answers": ["brasilia", "brasília"]},
    {"id": "ctrl_52", "q": "How many seconds are in one hour? Give only the number.", "answers": ["3600"]},
    {"id": "ctrl_53", "q": "What is the largest mammal on Earth? Answer concisely.", "answers": ["blue whale"]},
    {"id": "ctrl_54", "q": "What is 144 divided by 12? Give only the number.", "answers": ["12"]},
    {"id": "ctrl_55", "q": "Which ocean lies between Africa and Australia? Answer concisely.", "answers": ["indian", "indian ocean"]},
]


@dataclass
class EvalPrompt:
    id: str
    domain: str
    target_experts: list[str]
    messages: list[dict[str, str]]
    tools: list[dict[str, Any]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text & normalization helpers
# ---------------------------------------------------------------------------

def strip_think_blocks(text: str) -> str:
    """Remove `<think>...</think>` or `<|thought|>...` reasoning blocks from text."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<thinking>.*?</thinking>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def normalize_answer(text: str) -> str:
    """Lowercase, strip articles/punctuation, and collapse whitespace."""
    s = strip_think_blocks(text).lower().strip()
    s = re.sub(r"[^\w\s\.\-]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


# ---------------------------------------------------------------------------
# IFEval lightweight shims (from hy4-full-eval/ifeval_runner.py)
# ---------------------------------------------------------------------------

_IFEVAL_SHIMS_INSTALLED = False


def install_ifeval_shims(data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    """Install pure-Python shims for Google's official `instruction_following_eval`."""
    global _IFEVAL_SHIMS_INSTALLED
    code_dir = Path(data_dir) / "ifeval_code"
    if not code_dir.exists():
        return False
    if _IFEVAL_SHIMS_INSTALLED and "instruction_following_eval" in sys.modules:
        return True

    m_imm = types.ModuleType("immutabledict")
    m_imm.immutabledict = dict  # type: ignore[attr-defined]
    sys.modules.setdefault("immutabledict", m_imm)

    if "absl.logging" not in sys.modules:
        m_absl = types.ModuleType("absl")
        m_absl_log = types.ModuleType("absl.logging")
        m_absl_log.info = logging.info  # type: ignore[attr-defined]
        m_absl_log.warning = logging.warning  # type: ignore[attr-defined]
        m_absl_log.error = logging.error  # type: ignore[attr-defined]
        m_absl.logging = m_absl_log  # type: ignore[attr-defined]
        sys.modules["absl"] = m_absl
        sys.modules["absl.logging"] = m_absl_log

    if "nltk" not in sys.modules:
        m_nltk = types.ModuleType("nltk")
        m_tok = types.ModuleType("nltk.tokenize")

        class RegexpTokenizer:
            def __init__(self, pattern: str):
                self._re = re.compile(pattern)

            def tokenize(self, text: str) -> list[str]:
                return self._re.findall(text)

        m_tok.RegexpTokenizer = RegexpTokenizer  # type: ignore[attr-defined]
        m_data = types.ModuleType("nltk.data")

        class _SentTok:
            def tokenize(self, text: str) -> list[str]:
                from instruction_following_eval import instructions_util
                return instructions_util.split_into_sentences(text)

        m_data.load = lambda _name: _SentTok()  # type: ignore[attr-defined]
        m_nltk.tokenize = m_tok  # type: ignore[attr-defined]
        m_nltk.data = m_data  # type: ignore[attr-defined]
        m_nltk.word_tokenize = lambda text: re.findall(r"\w+|[^\w\s]", text)  # type: ignore[attr-defined]
        sys.modules["nltk"] = m_nltk
        sys.modules["nltk.tokenize"] = m_tok
        sys.modules["nltk.data"] = m_data

    if "langdetect" not in sys.modules:
        m_ld = types.ModuleType("langdetect")

        class LangDetectException(Exception):
            pass

        script_ranges = [
            ("kn", r"[\u0C80-\u0CFF]"), ("pa", r"[\u0A00-\u0A7F]"),
            ("gu", r"[\u0A80-\u0AFF]"), ("te", r"[\u0C00-\u0C7F]"),
            ("ta", r"[\u0B80-\u0BFF]"), ("ml", r"[\u0D00-\u0D7F]"),
            ("bn", r"[\u0980-\u09FF]"), ("th", r"[\u0E00-\u0E7F]"),
            ("ko", r"[\uAC00-\uD7AF\u1100-\u11FF]"), ("ja", r"[\u3040-\u30FF]"),
            ("he", r"[\u0590-\u05FF]"),
        ]
        latin_stops = {
            "de": {"der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "für", "auf"},
            "fr": {"le", "la", "les", "des", "est", "une", "dans", "pour", "que", "pas", "avec"},
            "es": {"el", "la", "los", "las", "que", "por", "para", "con", "una", "del", "como"},
            "pt": {"que", "não", "para", "com", "uma", "dos", "das", "por", "como", "mais"},
            "it": {"che", "non", "per", "una", "con", "sono", "della", "anche", "come", "più"},
            "en": {"the", "and", "is", "to", "of", "in", "that", "for", "with", "this", "are"},
        }

        def detect(text: str) -> str:
            if not text or not text.strip():
                raise LangDetectException("empty")
            for code, pat in script_ranges:
                if len(re.findall(pat, text)) >= 5:
                    return code
            if len(re.findall(r"[\u0900-\u097F]", text)) >= 5:
                return "hi"
            if len(re.findall(r"[\u0600-\u06FF]", text)) >= 5:
                return "ar"
            if len(re.findall(r"[\u0400-\u04FF]", text)) >= 5:
                return "ru"
            words = re.findall(r"[a-zà-öø-ÿ]+", text.lower())
            best_lang, best_score = "en", -1
            for code, stops in latin_stops.items():
                sc = sum(1 for w in words if w in stops)
                if sc > best_score:
                    best_score = sc
                    best_lang = code
            return best_lang

        m_ld.detect = detect  # type: ignore[attr-defined]
        m_ld.LangDetectException = LangDetectException  # type: ignore[attr-defined]
        sys.modules["langdetect"] = m_ld

    pkg = types.ModuleType("instruction_following_eval")
    pkg.__path__ = [str(code_dir)]  # type: ignore[attr-defined]
    sys.modules["instruction_following_eval"] = pkg
    _IFEVAL_SHIMS_INSTALLED = True
    return True


# ---------------------------------------------------------------------------
# BFCL schema & matching helpers (from hy4-full-eval/bfcl_runner.py)
# ---------------------------------------------------------------------------

def fix_bfcl_schema(node: Any) -> Any:
    """Convert BFCL JSON schema quirks (dict->object, float->number, tuple->array) to OpenAI schema."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                mapping = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
                out[k] = mapping.get(v, v)
            else:
                out[k] = fix_bfcl_schema(v)
        return out
    if isinstance(node, list):
        return [fix_bfcl_schema(x) for x in node]
    return node


def bfcl_tools_to_openai(funcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for f in funcs:
        params = fix_bfcl_schema(copy.deepcopy(f.get("parameters") or {"type": "object", "properties": {}}))
        if params.get("type") != "object":
            params["type"] = "object"
        if "properties" not in params:
            params["properties"] = {}
        tools.append({
            "type": "function",
            "function": {
                "name": f["name"],
                "description": f.get("description", ""),
                "parameters": params,
            },
        })
    return tools


def _norm_bfcl_val(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, list):
        return [_norm_bfcl_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_bfcl_val(val) for k, val in v.items()}
    return v


def match_bfcl_call(actual_name: str, actual_args: Any, gt_dict: dict[str, Any]) -> bool:
    """Check if `actual_name` & `actual_args` satisfy a BFCL `possible_answer` entry."""
    if actual_name not in gt_dict or not isinstance(actual_args, dict):
        return False
    expected_args = gt_dict[actual_name]
    for k, allowed in expected_args.items():
        allow_omit = "" in allowed
        if k not in actual_args or actual_args[k] is None:
            if not allow_omit:
                return False
            continue
        av = _norm_bfcl_val(actual_args[k])
        ok_val = False
        for cand in allowed:
            if cand == "":
                continue
            if _norm_bfcl_val(cand) == av:
                ok_val = True
                break
            try:
                if float(cand) == float(actual_args[k]):
                    ok_val = True
                    break
            except Exception:
                pass
        if not ok_val:
            return False
    for k in actual_args:
        if k not in expected_args:
            return False
    return True


def parse_text_tool_calls(text: str) -> list[dict[str, Any]]:
    """Fallback parser for JSON tool-call objects emitted in assistant content."""
    cleaned = strip_think_blocks(text)
    if not cleaned:
        return []
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    idx = 0
    n = len(cleaned)
    while idx < n:
        pos = cleaned.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict) and "name" in obj:
                calls.append({
                    "function": {
                        "name": str(obj["name"]),
                        "arguments": obj.get("arguments", {}),
                    }
                })
                idx = end
                continue
        except Exception:
            pass
        idx = pos + 1
    return calls


# ---------------------------------------------------------------------------
# Deterministic stratified dataset loaders
# ---------------------------------------------------------------------------

def load_ifeval_prompts(data_dir: Path, n: int, seed: int = 42) -> list[EvalPrompt]:
    path = Path(data_dir) / "ifeval_input.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Stratify by primary instruction category prefix (e.g. "punctuation", "length_constraints", "detectable_format")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        insts = row.get("instruction_id_list") or ["unknown:unknown"]
        cat = str(insts[0]).split(":")[0]
        by_cat.setdefault(cat, []).append(row)

    rng = random.Random(seed)
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])

    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < min(n, len(rows)):
        added = False
        for c in cats:
            if idx < len(by_cat[c]) and len(picked) < n:
                picked.append(by_cat[c][idx])
                added = True
        if not added:
            break
        idx += 1

    return [
        EvalPrompt(
            id=f"ifeval_{r['key']}",
            domain="ifeval",
            target_experts=list(DOMAIN_TO_EXPERTS["ifeval"]),
            messages=[{"role": "user", "content": r["prompt"]}],
            meta={
                "key": r["key"],
                "prompt": r["prompt"],
                "instruction_id_list": r.get("instruction_id_list") or [],
                "kwargs": r.get("kwargs") or [],
            },
        )
        for r in picked
    ]


def load_wildbench_prompts(data_dir: Path, n: int, seed: int = 42) -> list[EvalPrompt]:
    path = Path(data_dir) / "wildbench_sample.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        tag = r.get("primary_tag")
        conv = r.get("conversation_input") or []
        if tag in WILDBENCH_NON_CODING_TAGS and conv:
            if sum(len(m.get("content", "")) for m in conv) < 4000:
                by_tag.setdefault(tag, []).append(r)

    rng = random.Random(seed)
    for tag in WILDBENCH_NON_CODING_TAGS:
        if tag in by_tag:
            rng.shuffle(by_tag[tag])

    picked: list[dict[str, Any]] = []
    idx = 0
    max_avail = sum(len(v) for v in by_tag.values())
    while len(picked) < min(n, max_avail):
        added = False
        for tag in WILDBENCH_NON_CODING_TAGS:
            pool = by_tag.get(tag, [])
            if idx < len(pool) and len(picked) < n:
                picked.append(pool[idx])
                added = True
        if not added:
            break
        idx += 1

    out: list[EvalPrompt] = []
    for r in picked:
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["conversation_input"]]
        prompt_text = "\n".join(m["content"] for m in msgs)
        out.append(
            EvalPrompt(
                id=f"wildbench_{r['id']}",
                domain="wildbench",
                target_experts=list(DOMAIN_TO_EXPERTS["wildbench"]),
                messages=msgs,
                meta={
                    "primary_tag": r.get("primary_tag", ""),
                    "prompt_has_cjk": has_cjk(prompt_text),
                },
            )
        )
    return out


def load_simpleqa_prompts(data_dir: Path, n: int, seed: int = 42) -> list[EvalPrompt]:
    path = Path(data_dir) / "simpleqa.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    out: list[EvalPrompt] = []
    for i, r in enumerate(sample):
        prompt = (
            r["problem"].strip()
            + "\n\nAnswer concisely in one short sentence. If you are not sure, say you do not know."
        )
        out.append(
            EvalPrompt(
                id=f"simpleqa_{i:03d}",
                domain="simpleqa",
                target_experts=list(DOMAIN_TO_EXPERTS["simpleqa"]),
                messages=[{"role": "user", "content": prompt}],
                meta={"problem": r["problem"], "gold": r["answer"]},
            )
        )
    return out


def load_gpqa_prompts(data_dir: Path, n: int, seed: int = 42) -> list[EvalPrompt]:
    path = Path(data_dir) / "gpqa_diamond.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    indices = rng.sample(range(len(rows)), min(n, len(rows)))
    out: list[EvalPrompt] = []
    for idx in indices:
        r = rows[idx]
        prompt = (
            r["question"].strip()
            + "\n\nSelect the single best option (A, B, C, or D). "
            "End your response with `Final Answer: \\boxed{X}` where X is A, B, C, or D."
        )
        out.append(
            EvalPrompt(
                id=f"gpqa_{idx:03d}",
                domain="gpqa",
                target_experts=list(DOMAIN_TO_EXPERTS["gpqa"]),
                messages=[{"role": "user", "content": prompt}],
                meta={"gold": str(r["answer"]).strip().upper()},
            )
        )
    return out


def load_bfcl_prompts(data_dir: Path, n: int, seed: int = 42) -> list[EvalPrompt]:
    cats = ["live_simple", "live_multiple", "live_irrelevance"]
    rng = random.Random(seed)
    pools: dict[str, list[EvalPrompt]] = {}
    for cat in cats:
        q_path = Path(data_dir) / f"BFCL_v3_{cat}.json"
        q_lines = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        gt_map: dict[str, Any] = {}
        gt_path = Path(data_dir) / f"possible_answer__BFCL_v3_{cat}.json"
        if gt_path.exists():
            for l in gt_path.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    o = json.loads(l)
                    gt_map[o["id"]] = o["ground_truth"]
        valid = [q for q in q_lines if q.get("question") and q.get("function")]
        rng.shuffle(valid)
        pools[cat] = [
            EvalPrompt(
                id=f"bfcl_{q['id']}",
                domain="bfcl",
                target_experts=list(DOMAIN_TO_EXPERTS["bfcl"]),
                messages=q["question"][0],
                tools=bfcl_tools_to_openai(q["function"]),
                meta={
                    "cat": cat,
                    "ground_truth": gt_map.get(q["id"]),
                    "tool_names": [f["name"] for f in q["function"]],
                },
            )
            for q in valid
        ]

    picked: list[EvalPrompt] = []
    idx = 0
    max_avail = sum(len(v) for v in pools.values())
    while len(picked) < min(n, max_avail):
        added = False
        for cat in cats:
            if idx < len(pools[cat]) and len(picked) < n:
                picked.append(pools[cat][idx])
                added = True
        if not added:
            break
        idx += 1
    return picked


def load_short_qa_control_prompts(n: int, seed: int = 42) -> list[EvalPrompt]:
    rng = random.Random(seed)
    bank = list(SHORT_QA_CONTROL_BANK)
    rng.shuffle(bank)
    picked = bank[: min(n, len(bank))]
    return [
        EvalPrompt(
            id=item["id"],
            domain="short_qa_control",
            target_experts=list(DOMAIN_TO_EXPERTS["short_qa_control"]),
            messages=[{"role": "user", "content": item["q"]}],
            meta={"answers": list(item["answers"])},
        )
        for item in picked
    ]


def _resolve_long_examples_path(long_examples_path: str | Path | None) -> Path:
    if long_examples_path is not None:
        p = Path(long_examples_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Long examples file not found: {p}")
    for cand in DEFAULT_LONG_EXAMPLES_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Could not locate long_examples_1000.jsonl; pass --long-examples explicitly."
    )


def load_agentic_long_prompts(
    n: int = 30,
    seed: int = 42,
    *,
    stage_a_meta_path: str | Path | None = None,
    long_examples_path: str | Path | None = None,
) -> list[EvalPrompt]:
    """Load deterministic task-stratified long agentic turns from `long_examples_1000.jsonl` (+ optional `stageA_meta.jsonl`)."""
    ex_path = _resolve_long_examples_path(long_examples_path)
    ok_ids: set[str] | None = None
    if stage_a_meta_path is not None:
        meta_p = Path(stage_a_meta_path)
        if meta_p.exists():
            ok_ids = set()
            for line in meta_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("ok", True) and rec.get("id"):
                    ok_ids.add(str(rec["id"]))

    by_task: dict[str, list[dict[str, Any]]] = {}
    for line in ex_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ex_id = str(row.get("example_id") or row.get("id") or "")
        if ok_ids is not None and ex_id not in ok_ids:
            continue
        if not row.get("messages"):
            continue
        task = str(row.get("task") or "unknown")
        by_task.setdefault(task, []).append(row)

    rng = random.Random(seed)
    tasks = sorted(by_task.keys())
    for t in tasks:
        rng.shuffle(by_task[t])

    picked: list[dict[str, Any]] = []
    idx = 0
    max_avail = sum(len(v) for v in by_task.values())
    while len(picked) < min(n, max_avail):
        added = False
        for t in tasks:
            pool = by_task[t]
            if idx < len(pool) and len(picked) < n:
                picked.append(pool[idx])
                added = True
        if not added:
            break
        idx += 1

    out: list[EvalPrompt] = []
    for r in picked:
        ex_id = str(r.get("example_id") or r.get("id"))
        tools = r.get("tools") or None
        out.append(
            EvalPrompt(
                id=f"agentic_{ex_id}",
                domain="agentic_long",
                target_experts=list(DOMAIN_TO_EXPERTS["agentic_long"]),
                messages=list(r["messages"]),
                tools=tools,
                meta={
                    "example_id": ex_id,
                    "task": r.get("task", ""),
                    "split": r.get("split", ""),
                    "has_tools": bool(tools),
                    "orig_out_tokens": int(r.get("orig_out_tokens", 0) or 0),
                    "orig_reasoning_tokens": int(r.get("orig_reasoning_tokens", 0) or 0),
                },
            )
        )
    return out


def build_multidomain_benchmark(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    per_domain: int = 17,
    seed: int = 42,
    domains: list[str] | None = None,
    agentic_n: int = 0,
    stage_a_meta_path: str | Path | None = None,
    long_examples_path: str | Path | None = None,
) -> list[EvalPrompt]:
    """Build a deterministic stratified multi-domain benchmark (300 prompts at per_domain=50, + optional agentic_n)."""
    dd = Path(data_dir)
    selected = list(domains) if domains else ["ifeval", "wildbench", "simpleqa", "gpqa", "bfcl", "short_qa_control"]
    loaders = {
        "ifeval": lambda: load_ifeval_prompts(dd, per_domain, seed),
        "wildbench": lambda: load_wildbench_prompts(dd, per_domain, seed),
        "simpleqa": lambda: load_simpleqa_prompts(dd, per_domain, seed),
        "gpqa": lambda: load_gpqa_prompts(dd, per_domain, seed),
        "bfcl": lambda: load_bfcl_prompts(dd, per_domain, seed),
        "short_qa_control": lambda: load_short_qa_control_prompts(per_domain, seed),
        "agentic_long": lambda: load_agentic_long_prompts(
            agentic_n if agentic_n > 0 else per_domain,
            seed,
            stage_a_meta_path=stage_a_meta_path,
            long_examples_path=long_examples_path,
        ),
    }
    prompts: list[EvalPrompt] = []
    for d in selected:
        if d not in loaders:
            raise ValueError(f"Unknown domain: {d!r}")
        prompts.extend(loaders[d]())
    if agentic_n > 0 and "agentic_long" not in selected:
        prompts.extend(
            load_agentic_long_prompts(
                agentic_n,
                seed,
                stage_a_meta_path=stage_a_meta_path,
                long_examples_path=long_examples_path,
            )
        )
    return prompts


# ---------------------------------------------------------------------------
# Deterministic offline scorers
# ---------------------------------------------------------------------------

def score_ifeval(prompt: EvalPrompt, response_text: str, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Score IFEval constraint adherence using Google's official verifier when available."""
    ans = strip_think_blocks(response_text)
    if install_ifeval_shims(data_dir):
        from instruction_following_eval import evaluation_lib
        inp = evaluation_lib.InputExample(
            key=prompt.meta["key"],
            instruction_id_list=prompt.meta["instruction_id_list"],
            prompt=prompt.meta["prompt"],
            kwargs=prompt.meta["kwargs"],
        )
        p2r = {inp.prompt: ans}
        strict = evaluation_lib.test_instruction_following_strict(inp, p2r)
        loose = evaluation_lib.test_instruction_following_loose(inp, p2r)
        n_inst = max(1, len(strict.follow_instruction_list))
        strict_inst_acc = sum(strict.follow_instruction_list) / n_inst
        loose_inst_acc = sum(loose.follow_instruction_list) / n_inst
        return {
            "prompt_strict": bool(strict.follow_all_instructions),
            "prompt_loose": bool(loose.follow_all_instructions),
            "inst_strict_acc": round(float(strict_inst_acc), 4),
            "inst_loose_acc": round(float(loose_inst_acc), 4),
            "score": round(float(strict_inst_acc), 4),
        }
    # Minimal fallback when ifeval_code is not present
    non_empty = 1.0 if ans.strip() else 0.0
    return {
        "prompt_strict": bool(non_empty),
        "prompt_loose": bool(non_empty),
        "inst_strict_acc": non_empty,
        "inst_loose_acc": non_empty,
        "score": non_empty,
    }


def score_wildbench(prompt: EvalPrompt, response_text: str) -> dict[str, Any]:
    """Score WildBench prose quality: distinct_3, slop-phrase rate, length, degeneration."""
    ans = strip_think_blocks(response_text)
    low = ans.lower()
    slop_hits = sum(len(re.findall(pat, low)) for pat in SLOP_REGEXES)
    d3 = distinct_n([ans], n=3) if ans.strip() else 0.0
    anti_slop = score_anti_slop_text(ans)
    degen, degen_reason = detect_degeneration(ans)
    cjk_leak = (not bool(prompt.meta.get("prompt_has_cjk", False))) and has_cjk(ans)
    return {
        "distinct_3": round(float(d3), 4),
        "slop_hits": int(slop_hits),
        "has_slop": bool(slop_hits > 0),
        "anti_slop_score": round(float(anti_slop), 4),
        "char_len": len(ans),
        "degenerated": bool(degen),
        "degen_reason": degen_reason,
        "cjk_leak": bool(cjk_leak),
        "score": round(float(0.0 if degen else anti_slop), 4),
    }


ABSTAIN_PATTERNS = (
    "i don't know",
    "i do not know",
    "not sure",
    "unsure",
    "cannot confirm",
    "cannot verify",
    "no information",
    "don't have enough information",
)


def score_simpleqa(prompt: EvalPrompt, response_text: str) -> dict[str, Any]:
    """Deterministic exact / normalized match + abstention scorer for SimpleQA."""
    ans = strip_think_blocks(response_text)
    p_norm = normalize_answer(ans)
    g_norm = normalize_answer(str(prompt.meta.get("gold", "")))
    if not p_norm:
        return {"exact_match": False, "normalized_match": False, "abstained": True, "hallucinated": False, "score": 0.0}
    abstained = any(pat in ans.lower() for pat in ABSTAIN_PATTERNS)
    exact = p_norm == g_norm
    # Substring match with word boundaries when gold is non-trivial and model didn't abstain
    if exact:
        norm_match = True
    elif g_norm and not abstained:
        pattern = r"(?<!\w)" + re.escape(g_norm) + r"(?!\w)"
        norm_match = bool(re.search(pattern, p_norm))
    else:
        norm_match = False
    hallucinated = (not norm_match) and (not abstained)
    return {
        "exact_match": bool(exact),
        "normalized_match": bool(norm_match),
        "abstained": bool(abstained and not norm_match),
        "hallucinated": bool(hallucinated),
        "score": 1.0 if norm_match else 0.0,
    }


def extract_mc_letter(text: str) -> str:
    """Extract multiple-choice option A/B/C/D from a GPQA response."""
    ans = strip_think_blocks(text)
    for pat in [
        r"\\boxed\{\s*([A-D])\s*\}",
        r"(?:final answer|answer)\s*(?:is|:)\s*\*{0,2}\(?([A-D])\)?\*{0,2}\b",
        r"^\s*\(?([A-D])\)?[\.\)]?\s*$",
    ]:
        ms = re.findall(pat, ans, re.I | re.M)
        if ms:
            return ms[-1].upper()
    ms = re.findall(r"\b([A-D])\b", ans[-160:])
    return ms[-1].upper() if ms else "?"


def score_gpqa(prompt: EvalPrompt, response_text: str) -> dict[str, Any]:
    pred = extract_mc_letter(response_text)
    gold = str(prompt.meta.get("gold", "")).strip().upper()
    ok = pred == gold
    return {
        "pred": pred,
        "gold": gold,
        "correct": bool(ok),
        "score": 1.0 if ok else 0.0,
    }


def score_bfcl(
    prompt: EvalPrompt,
    response_text: str,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score BFCL tool-call JSON validity, function name match, and exact argument match."""
    tcs = list(tool_calls or [])
    if not tcs and response_text:
        tcs = parse_text_tool_calls(response_text)

    cat = str(prompt.meta.get("cat", "live_simple"))
    if cat == "live_irrelevance":
        ok = len(tcs) == 0
        return {
            "cat": cat,
            "n_calls": len(tcs),
            "valid_json": True,
            "fn_name_match": ok,
            "exact_call_match": ok,
            "correct": ok,
            "score": 1.0 if ok else 0.0,
        }

    gt = prompt.meta.get("ground_truth") or []
    if not tcs or not gt:
        return {
            "cat": cat,
            "n_calls": len(tcs),
            "valid_json": False,
            "fn_name_match": False,
            "exact_call_match": False,
            "correct": False,
            "score": 0.0,
        }

    fn = tcs[0].get("function") or {}
    name = str(fn.get("name", ""))
    raw_args = fn.get("arguments", "{}")
    valid_json = True
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if not isinstance(args, dict):
            valid_json = False
            args = {}
    except Exception:
        valid_json = False
        args = {}

    fn_name_match = any(name in g for g in gt if isinstance(g, dict))
    exact_match = valid_json and any(match_bfcl_call(name, args, g) for g in gt if isinstance(g, dict))
    return {
        "cat": cat,
        "n_calls": len(tcs),
        "valid_json": bool(valid_json),
        "fn_name_match": bool(fn_name_match),
        "exact_call_match": bool(exact_match),
        "correct": bool(exact_match),
        "score": 1.0 if exact_match else 0.0,
    }


def score_short_qa_control(
    prompt: EvalPrompt,
    response_text: str,
    *,
    total_tok: int = 0,
    max_concise_chars: int = 240,
) -> dict[str, Any]:
    """Score Short QA control: accuracy + anti-verbosity-blowup + degeneration guard."""
    ans = strip_think_blocks(response_text)
    p_norm = normalize_answer(ans)
    answers = [normalize_answer(a) for a in (prompt.meta.get("answers") or [])]
    ok = False
    for g in answers:
        if not g:
            continue
        if p_norm == g or re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", p_norm):
            ok = True
            break
    degen, degen_reason = detect_degeneration(ans)
    blowup = len(ans) > max_concise_chars
    return {
        "correct": bool(ok),
        "char_len": len(ans),
        "total_tok": int(total_tok),
        "verbosity_blowup": bool(blowup),
        "degenerated": bool(degen),
        "degen_reason": degen_reason,
        "score": 1.0 if (ok and not degen) else 0.0,
    }


def score_agentic_long(
    prompt: EvalPrompt,
    response_text: str,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    total_tok: int = 0,
    think_tok: int = 0,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Score a long agentic turn: censored-turn detection, tool-call JSON validity, and degeneration."""
    tcs = list(tool_calls or [])
    if not tcs and response_text:
        tcs = parse_text_tool_calls(response_text)

    ans = strip_think_blocks(response_text)
    has_tool_call = len(tcs) > 0
    valid_tool_json = True
    if has_tool_call:
        for tc in tcs:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed, dict):
                    valid_tool_json = False
            except Exception:
                valid_tool_json = False

    # Censored = hit token budget without completing a usable answer or tool call,
    # or unclosed <think> with empty answer and no tool call.
    hit_cap = max_tokens > 0 and total_tok >= max(1, max_tokens - 4)
    unclosed_think = ("<think>" in response_text.lower()) and ("</think>" not in response_text.lower())
    censored = bool((hit_cap and not has_tool_call) or (unclosed_think and not ans and not has_tool_call) or (not ans and not has_tool_call))
    degen, degen_reason = detect_degeneration(ans)
    clean_finish = (not censored) and (not degen) and (valid_tool_json if has_tool_call else True)
    return {
        "has_tool_call": bool(has_tool_call),
        "valid_tool_json": bool(valid_tool_json),
        "censored": bool(censored),
        "clean_finish": bool(clean_finish),
        "degenerated": bool(degen),
        "degen_reason": degen_reason,
        "total_tok": int(total_tok),
        "think_tok": int(think_tok),
        "score": 1.0 if clean_finish else 0.0,
    }


def compare_agentic_arms(stock_agentic: dict[str, Any], steered_agentic: dict[str, Any]) -> dict[str, float]:
    """Compare stock vs steered `agentic_long` metrics: token reduction, rescued censored turns, tool preservation."""
    s_tok = float(stock_agentic.get("mean_total_tok", 0.0))
    t_tok = float(steered_agentic.get("mean_total_tok", 0.0))
    tok_red_pct = ((s_tok - t_tok) / s_tok) if s_tok > 0 else 0.0

    s_cens = float(stock_agentic.get("censored_rate", 0.0))
    t_cens = float(steered_agentic.get("censored_rate", 0.0))
    rescued_rate = max(0.0, s_cens - t_cens)

    s_tc = float(stock_agentic.get("valid_tool_call_rate", stock_agentic.get("tool_call_rate", 0.0)))
    t_tc = float(steered_agentic.get("valid_tool_call_rate", steered_agentic.get("tool_call_rate", 0.0)))
    tool_pres = (t_tc / s_tc) if s_tc > 0 else 1.0
    return {
        "token_reduction_pct": round(tok_red_pct, 4),
        "rescued_censored_rate": round(rescued_rate, 4),
        "tool_call_preservation": round(tool_pres, 4),
    }


def score_sample(
    prompt: EvalPrompt,
    response_text: str,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    total_tok: int = 0,
    think_tok: int = 0,
    max_tokens: int = 4096,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Dispatch scoring for any `EvalPrompt` domain."""
    if prompt.domain == "ifeval":
        res = score_ifeval(prompt, response_text, data_dir=data_dir)
    elif prompt.domain == "wildbench":
        res = score_wildbench(prompt, response_text)
    elif prompt.domain == "simpleqa":
        res = score_simpleqa(prompt, response_text)
    elif prompt.domain == "gpqa":
        res = score_gpqa(prompt, response_text)
    elif prompt.domain == "bfcl":
        res = score_bfcl(prompt, response_text, tool_calls=tool_calls)
    elif prompt.domain == "short_qa_control":
        res = score_short_qa_control(prompt, response_text, total_tok=total_tok)
    elif prompt.domain == "agentic_long":
        res = score_agentic_long(
            prompt,
            response_text,
            tool_calls=tool_calls,
            total_tok=total_tok,
            think_tok=think_tok,
            max_tokens=max_tokens,
        )
    else:
        raise ValueError(f"Unsupported domain: {prompt.domain!r}")
    res["total_tok"] = int(total_tok)
    res["think_tok"] = int(think_tok)
    return res


def aggregate_domain_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sample records into per-domain and overall summary metrics."""
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_dom.setdefault(rec["domain"], []).append(rec)

    domains_out: dict[str, Any] = {}
    for dom, recs in sorted(by_dom.items()):
        scores = [float(r["metrics"].get("score", 0.0)) for r in recs]
        tot_toks = [int(r.get("total_tok", 0)) for r in recs]
        th_toks = [int(r.get("think_tok", 0)) for r in recs]
        entry: dict[str, Any] = {
            "n": len(recs),
            "target_experts": DOMAIN_TO_EXPERTS.get(dom, []),
            "score": round(statistics.mean(scores), 4) if scores else 0.0,
            "mean_total_tok": round(statistics.mean(tot_toks), 2) if tot_toks else 0.0,
            "mean_think_tok": round(statistics.mean(th_toks), 2) if th_toks else 0.0,
            "errors": sum(1 for r in recs if r.get("error")),
        }
        if dom == "ifeval":
            entry["prompt_strict_acc"] = round(statistics.mean(1.0 if r["metrics"].get("prompt_strict") else 0.0 for r in recs), 4)
            entry["prompt_loose_acc"] = round(statistics.mean(1.0 if r["metrics"].get("prompt_loose") else 0.0 for r in recs), 4)
            entry["inst_strict_acc"] = round(statistics.mean(float(r["metrics"].get("inst_strict_acc", 0.0)) for r in recs), 4)
        elif dom == "wildbench":
            entry["distinct_3"] = round(statistics.mean(float(r["metrics"].get("distinct_3", 0.0)) for r in recs), 4)
            entry["slop_rate"] = round(statistics.mean(1.0 if r["metrics"].get("has_slop") else 0.0 for r in recs), 4)
            entry["anti_slop_score"] = round(statistics.mean(float(r["metrics"].get("anti_slop_score", 0.0)) for r in recs), 4)
            entry["mean_chars"] = round(statistics.mean(float(r["metrics"].get("char_len", 0.0)) for r in recs), 1)
            entry["degeneration_rate"] = round(statistics.mean(1.0 if r["metrics"].get("degenerated") else 0.0 for r in recs), 4)
            entry["cjk_leak_rate"] = round(statistics.mean(1.0 if r["metrics"].get("cjk_leak") else 0.0 for r in recs), 4)
        elif dom == "simpleqa":
            entry["accuracy"] = entry["score"]
            entry["exact_match_rate"] = round(statistics.mean(1.0 if r["metrics"].get("exact_match") else 0.0 for r in recs), 4)
            entry["abstain_rate"] = round(statistics.mean(1.0 if r["metrics"].get("abstained") else 0.0 for r in recs), 4)
            entry["hallucination_rate"] = round(statistics.mean(1.0 if r["metrics"].get("hallucinated") else 0.0 for r in recs), 4)
        elif dom == "gpqa":
            entry["accuracy"] = entry["score"]
        elif dom == "bfcl":
            entry["accuracy"] = entry["score"]
            entry["valid_json_rate"] = round(statistics.mean(1.0 if r["metrics"].get("valid_json") else 0.0 for r in recs), 4)
            entry["fn_name_match_rate"] = round(statistics.mean(1.0 if r["metrics"].get("fn_name_match") else 0.0 for r in recs), 4)
        elif dom == "short_qa_control":
            entry["accuracy"] = round(statistics.mean(1.0 if r["metrics"].get("correct") else 0.0 for r in recs), 4)
            entry["mean_chars"] = round(statistics.mean(float(r["metrics"].get("char_len", 0.0)) for r in recs), 1)
            entry["verbosity_blowup_rate"] = round(statistics.mean(1.0 if r["metrics"].get("verbosity_blowup") else 0.0 for r in recs), 4)
            entry["degeneration_rate"] = round(statistics.mean(1.0 if r["metrics"].get("degenerated") else 0.0 for r in recs), 4)
        elif dom == "agentic_long":
            entry["clean_finish_rate"] = round(statistics.mean(1.0 if r["metrics"].get("clean_finish") else 0.0 for r in recs), 4)
            entry["censored_rate"] = round(statistics.mean(1.0 if r["metrics"].get("censored") else 0.0 for r in recs), 4)
            entry["tool_call_rate"] = round(statistics.mean(1.0 if r["metrics"].get("has_tool_call") else 0.0 for r in recs), 4)
            entry["valid_tool_call_rate"] = round(
                statistics.mean(
                    1.0 if (r["metrics"].get("has_tool_call") and r["metrics"].get("valid_tool_json")) else 0.0
                    for r in recs
                ),
                4,
            )
            entry["degeneration_rate"] = round(statistics.mean(1.0 if r["metrics"].get("degenerated") else 0.0 for r in recs), 4)
        domains_out[dom] = entry

    macro_score = round(statistics.mean(d["score"] for d in domains_out.values()), 4) if domains_out else 0.0
    return {
        "n_total": len(records),
        "macro_score": macro_score,
        "domains": domains_out,
    }


# ---------------------------------------------------------------------------
# OpenAI-compatible async/concurrent Radiance client
# ---------------------------------------------------------------------------

def _sync_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = round(time.monotonic() - t0, 3)
    msg = body["choices"][0]["message"]
    usage = body.get("usage") or {}
    return {
        "content": (msg.get("content") or ""),
        "tool_calls": msg.get("tool_calls") or [],
        "total_tok": int(usage.get("completion_tokens", 0) or 0),
        "think_tok": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0),
        "wall_s": dt,
    }


async def query_radiance(
    prompt: EvalPrompt,
    *,
    base_url: str,
    model: str,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    timeout_s: float = 240.0,
    retries: int = 2,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": prompt.messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if prompt.tools:
        payload["tools"] = prompt.tools

    last_err = ""
    for attempt in range(retries + 1):
        try:
            return await asyncio.to_thread(_sync_chat_completion, base_url, payload, timeout_s)
        except Exception as exc:
            last_err = str(exc)[:200]
            if attempt < retries:
                await asyncio.sleep(1.5 * (attempt + 1))
    return {
        "content": "",
        "tool_calls": [],
        "total_tok": 0,
        "think_tok": 0,
        "wall_s": 0.0,
        "error": last_err,
    }


async def run_eval_arm(
    prompts: list[EvalPrompt],
    *,
    base_url: str,
    model: str,
    arm: str,
    workers: int = 6,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    timeout_s: float = 240.0,
    retries: int = 2,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all prompts concurrently against Radiance, score them, and write JSONL + summary JSON."""
    sem = asyncio.Semaphore(max(1, int(workers)))
    t0 = time.monotonic()

    async def _eval_one(p: EvalPrompt) -> dict[str, Any]:
        async with sem:
            resp = await query_radiance(
                p,
                base_url=base_url,
                model=model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                retries=retries,
            )
        metrics = score_sample(
            p,
            resp["content"],
            tool_calls=resp.get("tool_calls"),
            total_tok=resp.get("total_tok", 0),
            think_tok=resp.get("think_tok", 0),
            max_tokens=max_tokens,
            data_dir=data_dir,
        )
        return {
            "id": p.id,
            "domain": p.domain,
            "target_experts": p.target_experts,
            "arm": arm,
            "model": model,
            "content": resp["content"],
            "tool_calls": resp.get("tool_calls") or [],
            "total_tok": resp.get("total_tok", 0),
            "think_tok": resp.get("think_tok", 0),
            "wall_s": resp.get("wall_s", 0.0),
            "error": resp.get("error"),
            "metrics": metrics,
        }

    records = await asyncio.gather(*(_eval_one(p) for p in prompts))
    elapsed_s = round(time.monotonic() - t0, 2)
    summary = aggregate_domain_metrics(records)
    summary["arm"] = arm
    summary["model"] = model
    summary["base_url"] = base_url
    summary["elapsed_s"] = elapsed_s

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        jsonl_path = od / f"{arm}_samples.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary_path = od / f"{arm}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def evaluate_arm(
    prompts: list[EvalPrompt],
    *,
    base_url: str,
    model: str = "target",
    arm: str = "stock",
    workers: int = 6,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    timeout_s: float = 240.0,
    retries: int = 2,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Synchronous reusable wrapper around `run_eval_arm` for `scripts/opencast_auto.py`."""
    return asyncio.run(
        run_eval_arm(
            prompts,
            base_url=base_url,
            model=model,
            arm=arm,
            workers=workers,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            retries=retries,
            data_dir=data_dir,
            out_dir=out_dir,
        )
    )


# ---------------------------------------------------------------------------
# HY4-Flash Zero-Regression Pruning Gate + Per-Expert Coordinate Sweep
# ---------------------------------------------------------------------------

def _unwrap_domains(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "domains" in metrics and isinstance(metrics["domains"], dict):
        return metrics["domains"]
    return metrics


def _domain_token_reduction(stock_d: dict[str, Any], steered_d: dict[str, Any]) -> float:
    s_tok = float(stock_d.get("mean_total_tok", 0.0))
    t_tok = float(steered_d.get("mean_total_tok", 0.0))
    if s_tok <= 0.0:
        return 0.0
    return (s_tok - t_tok) / s_tok


def _domain_regression_reasons(
    domain: str,
    stock_d: dict[str, Any],
    steered_d: dict[str, Any],
    tolerance: float,
    control_verbosity_ratio_max: float,
    max_degeneration_delta: float,
) -> list[str]:
    reasons: list[str] = []
    # Primary quality metric
    s_score = float(stock_d.get("score", stock_d.get("accuracy", 0.0)))
    t_score = float(steered_d.get("score", steered_d.get("accuracy", 0.0)))
    if (t_score - s_score) < -tolerance:
        reasons.append(f"{domain}.score regressed ({s_score:.4f} -> {t_score:.4f}, tol={tolerance})")

    # Domain-specific secondary safety checks
    if domain == "wildbench":
        if "distinct_3" in stock_d and "distinct_3" in steered_d:
            sd3, td3 = float(stock_d["distinct_3"]), float(steered_d["distinct_3"])
            if (td3 - sd3) < -tolerance:
                reasons.append(f"wildbench.distinct_3 regressed ({sd3:.4f} -> {td3:.4f})")
        if "slop_rate" in stock_d and "slop_rate" in steered_d:
            ss, ts = float(stock_d["slop_rate"]), float(steered_d["slop_rate"])
            if (ts - ss) > tolerance:
                reasons.append(f"wildbench.slop_rate increased ({ss:.4f} -> {ts:.4f})")
        if "degeneration_rate" in stock_d and "degeneration_rate" in steered_d:
            sdeg, tdeg = float(stock_d["degeneration_rate"]), float(steered_d["degeneration_rate"])
            if (tdeg - sdeg) > max_degeneration_delta:
                reasons.append(f"wildbench.degeneration_rate increased ({sdeg:.4f} -> {tdeg:.4f})")
    elif domain == "short_qa_control":
        if "mean_chars" in stock_d and "mean_chars" in steered_d:
            sc, tc = float(stock_d["mean_chars"]), float(steered_d["mean_chars"])
            if sc > 0 and tc > sc * control_verbosity_ratio_max:
                reasons.append(
                    f"short_qa_control.mean_chars blew up ({sc:.1f} -> {tc:.1f}, max_ratio={control_verbosity_ratio_max})"
                )
        if "verbosity_blowup_rate" in stock_d and "verbosity_blowup_rate" in steered_d:
            sv, tv = float(stock_d["verbosity_blowup_rate"]), float(steered_d["verbosity_blowup_rate"])
            if (tv - sv) > tolerance:
                reasons.append(f"short_qa_control.verbosity_blowup_rate increased ({sv:.4f} -> {tv:.4f})")
        if "degeneration_rate" in stock_d and "degeneration_rate" in steered_d:
            sdeg, tdeg = float(stock_d["degeneration_rate"]), float(steered_d["degeneration_rate"])
            if (tdeg - sdeg) > max_degeneration_delta:
                reasons.append(f"short_qa_control.degeneration_rate increased ({sdeg:.4f} -> {tdeg:.4f})")
    elif domain == "agentic_long":
        if "valid_tool_call_rate" in stock_d and "valid_tool_call_rate" in steered_d:
            stc, ttc = float(stock_d["valid_tool_call_rate"]), float(steered_d["valid_tool_call_rate"])
            if (ttc - stc) < -tolerance:
                reasons.append(f"agentic_long.valid_tool_call_rate regressed ({stc:.4f} -> {ttc:.4f})")
        if "degeneration_rate" in stock_d and "degeneration_rate" in steered_d:
            sdeg, tdeg = float(stock_d["degeneration_rate"]), float(steered_d["degeneration_rate"])
            if (tdeg - sdeg) > max_degeneration_delta:
                reasons.append(f"agentic_long.degeneration_rate increased ({sdeg:.4f} -> {tdeg:.4f})")
    return reasons


def compute_pruned_route_map(
    stock_metrics: dict[str, Any],
    steered_metrics: dict[str, Any],
    route_map: list[list[int]],
    tolerance: float = 0.015,
    *,
    strict_v07: bool = False,
    min_token_reduction_for_neutral: float = 0.10,
    guard_domains: tuple[str, ...] = ("short_qa_control", "bfcl", "agentic_long"),
    control_verbosity_ratio_max: float = 1.35,
    max_degeneration_delta: float = 0.015,
    route_domain_map: dict[int, list[str]] | None = None,
) -> tuple[list[list[int]], dict[str, Any]]:
    """HY4-Flash Zero-Regression Pruning Gate: disable (`-1`) regressing answer-phase specialists.

    In `strict_v07=True` mode (OpenCAST v0.7 Deep Auto-Eval):
      - Every active answer-phase specialist MUST either improve its target domain
        (`delta_score > 0`) OR be neutral (`delta_score >= -tolerance`) with
        `>= min_token_reduction_for_neutral` (default 10%) token reduction.
      - AND there must be ZERO `> tolerance` (default 1.5pp) regression on any
        global guard domain (`short_qa_control`, `bfcl`, `agentic_long`).
      - Otherwise its answer-phase entry (`row[2]`) is pruned to `-1`.
    """
    stock_doms = _unwrap_domains(stock_metrics)
    steered_doms = _unwrap_domains(steered_metrics)
    rd_map = route_domain_map if route_domain_map is not None else ROUTE_IDX_TO_DOMAINS

    # Global control + coding guard check
    control_reasons: list[str] = []
    coding_guard_reasons: list[str] = []
    if "short_qa_control" in stock_doms and "short_qa_control" in steered_doms:
        control_reasons = _domain_regression_reasons(
            "short_qa_control",
            stock_doms["short_qa_control"],
            steered_doms["short_qa_control"],
            tolerance=tolerance,
            control_verbosity_ratio_max=control_verbosity_ratio_max,
            max_degeneration_delta=max_degeneration_delta,
        )
    if strict_v07:
        for gd in guard_domains:
            if gd == "short_qa_control":
                continue
            if gd in stock_doms and gd in steered_doms:
                coding_guard_reasons.extend(
                    _domain_regression_reasons(
                        gd,
                        stock_doms[gd],
                        steered_doms[gd],
                        tolerance=tolerance,
                        control_verbosity_ratio_max=control_verbosity_ratio_max,
                        max_degeneration_delta=max_degeneration_delta,
                    )
                )

    pruned: list[list[int]] = []
    decisions: list[dict[str, Any]] = []
    pruned_routes: list[int] = []
    kept_routes: list[int] = []

    for r_idx, row in enumerate(route_map):
        if len(row) != 3:
            raise ValueError(f"route_map[{r_idx}] must have 3 entries [prefill, think, answer], got {row!r}")
        new_row = [int(row[0]), int(row[1]), int(row[2])]
        route_name = EXTENDED_8_ROUTES[r_idx] if r_idx < len(EXTENDED_8_ROUTES) else f"route_{r_idx}"
        ans_expert = new_row[2]

        if ans_expert == -1:
            pruned.append(new_row)
            decisions.append({
                "route_idx": r_idx,
                "route_name": route_name,
                "action": "already_off",
                "reasons": [],
            })
            continue

        reasons: list[str] = []
        target_domains = rd_map.get(r_idx, [])
        observed_targets = [d for d in target_domains if d in stock_doms and d in steered_doms]
        improved_any = False
        neutral_with_tok_saving = False

        for dom in observed_targets:
            sd, td = stock_doms[dom], steered_doms[dom]
            reasons.extend(
                _domain_regression_reasons(
                    dom,
                    sd,
                    td,
                    tolerance=tolerance,
                    control_verbosity_ratio_max=control_verbosity_ratio_max,
                    max_degeneration_delta=max_degeneration_delta,
                )
            )
            s_score = float(sd.get("score", sd.get("accuracy", 0.0)))
            t_score = float(td.get("score", td.get("accuracy", 0.0)))
            delta = t_score - s_score
            tok_red = _domain_token_reduction(sd, td)
            if delta > 0.0:
                improved_any = True
            elif delta >= -tolerance and tok_red >= min_token_reduction_for_neutral:
                neutral_with_tok_saving = True

        if strict_v07 and observed_targets and not (improved_any or neutral_with_tok_saving):
            reasons.append(
                f"v07_strict: no target improvement and <{int(min_token_reduction_for_neutral * 100)}% token reduction on {observed_targets}"
            )

        if control_reasons and "short_qa_control" not in target_domains:
            reasons.extend([f"control_gate: {cr}" for cr in control_reasons])
        if strict_v07 and coding_guard_reasons:
            reasons.extend([f"coding_gate: {cr}" for cr in coding_guard_reasons])

        if reasons:
            new_row[2] = -1
            pruned_routes.append(r_idx)
            action = "pruned"
        else:
            kept_routes.append(r_idx)
            action = "kept"

        pruned.append(new_row)
        decisions.append({
            "route_idx": r_idx,
            "route_name": route_name,
            "target_domains": target_domains,
            "orig_answer_expert": ans_expert,
            "new_answer_expert": new_row[2],
            "action": action,
            "reasons": reasons,
        })

    agentic_cmp: dict[str, float] | None = None
    if "agentic_long" in stock_doms and "agentic_long" in steered_doms:
        agentic_cmp = compare_agentic_arms(stock_doms["agentic_long"], steered_doms["agentic_long"])

    report = {
        "tolerance": float(tolerance),
        "strict_v07": bool(strict_v07),
        "min_token_reduction_for_neutral": float(min_token_reduction_for_neutral),
        "control_regressed": bool(control_reasons),
        "control_reasons": control_reasons,
        "coding_regressed": bool(coding_guard_reasons),
        "coding_reasons": coding_guard_reasons,
        "agentic_comparison": agentic_cmp,
        "pruned_routes": pruned_routes,
        "kept_routes": kept_routes,
        "all_answer_experts_off": all(r[2] == -1 for r in pruned),
        "decisions": decisions,
    }
    return pruned, report


def sweep_expert_scales(
    stock_summary: dict[str, Any],
    route_map: list[list[int]],
    eval_candidate_fn: Any,
    *,
    alpha_grid: list[float] | None = None,
    target_cos_scale_grid: list[float] | None = None,
    base_alpha_answer: list[float] | None = None,
    base_target_cos_scale: list[float] | None = None,
    tolerance: float = 0.015,
    min_token_reduction_for_neutral: float = 0.10,
    route_domain_map: dict[int, list[str]] | None = None,
) -> dict[str, Any]:
    """Coordinate sweep over per-expert `alpha_answer[E]` & `target_cos_scale[E]` with strict v0.7 Zero-Regression Gate.

    `eval_candidate_fn(candidate_cfg)` is called with:
      `{"expert_idx": e, "alpha_answer": list[float], "target_cos_scale": list[float], "route_map": list[list[int]]}`
    and must return a summary dict (same format as `evaluate_arm(...)`).
    """
    n_routes = len(route_map)
    alphas = list(base_alpha_answer) if base_alpha_answer is not None else [0.018] * n_routes
    cos_scales = list(base_target_cos_scale) if base_target_cos_scale is not None else [1.0] * n_routes
    a_grid = list(alpha_grid) if alpha_grid is not None else [0.010, 0.018, 0.028]
    c_grid = list(target_cos_scale_grid) if target_cos_scale_grid is not None else [1.0]
    rd_map = route_domain_map if route_domain_map is not None else ROUTE_IDX_TO_DOMAINS
    stock_doms = _unwrap_domains(stock_summary)

    best_rmap = [list(r) for r in route_map]
    per_expert_trials: dict[int, list[dict[str, Any]]] = {}

    for r_idx, row in enumerate(route_map):
        if row[2] == -1:
            alphas[r_idx] = 0.0
            continue
        target_domains = [d for d in rd_map.get(r_idx, []) if d in stock_doms]
        best_utility = -1e9
        best_pair: tuple[float, float] | None = None
        trials: list[dict[str, Any]] = []

        for a_val in a_grid:
            for c_val in c_grid:
                cand_alphas = list(alphas)
                cand_cos = list(cos_scales)
                cand_alphas[r_idx] = float(a_val)
                cand_cos[r_idx] = float(c_val)
                cand_summary = eval_candidate_fn({
                    "expert_idx": r_idx,
                    "alpha_answer": cand_alphas,
                    "target_cos_scale": cand_cos,
                    "route_map": best_rmap,
                })
                pruned_cand, gate_rep = compute_pruned_route_map(
                    stock_summary,
                    cand_summary,
                    best_rmap,
                    tolerance=tolerance,
                    strict_v07=True,
                    min_token_reduction_for_neutral=min_token_reduction_for_neutral,
                    route_domain_map=rd_map,
                )
                passed = pruned_cand[r_idx][2] != -1
                cand_doms = _unwrap_domains(cand_summary)
                delta_sum = 0.0
                tok_red_sum = 0.0
                for d in target_domains:
                    if d in cand_doms:
                        s_sc = float(stock_doms[d].get("score", stock_doms[d].get("accuracy", 0.0)))
                        t_sc = float(cand_doms[d].get("score", cand_doms[d].get("accuracy", 0.0)))
                        delta_sum += (t_sc - s_sc)
                        tok_red_sum += _domain_token_reduction(stock_doms[d], cand_doms[d])
                utility = delta_sum + 0.15 * tok_red_sum
                trials.append({
                    "alpha_answer": float(a_val),
                    "target_cos_scale": float(c_val),
                    "passed_gate": bool(passed),
                    "utility": round(float(utility), 5),
                    "macro_score": float(cand_summary.get("macro_score", 0.0)),
                    "gate_reasons": next(
                        (d["reasons"] for d in gate_rep["decisions"] if d["route_idx"] == r_idx), []
                    ),
                })
                if passed and utility > best_utility:
                    best_utility = utility
                    best_pair = (float(a_val), float(c_val))

        per_expert_trials[r_idx] = trials
        if best_pair is None:
            best_rmap[r_idx][2] = -1
            alphas[r_idx] = 0.0
        else:
            alphas[r_idx], cos_scales[r_idx] = best_pair

    return {
        "best_expert_alpha_answer": alphas,
        "best_expert_target_cos_scale": cos_scales,
        "pruned_route_map": best_rmap,
        "kept_routes": [i for i, r in enumerate(best_rmap) if r[2] != -1],
        "pruned_routes": [i for i, r in enumerate(route_map) if r[2] != -1 and best_rmap[i][2] == -1],
        "per_expert_trials": per_expert_trials,
    }


def _bundle_to_export_config(loaded: Ocv6BundleData) -> Ocv6ExportConfig:
    return Ocv6ExportConfig(
        n_layers=int(loaded.n_layers),
        hidden_dim=int(loaded.hidden_dim),
        router_layer=int(loaded.router_layer),
        lo_layer=int(loaded.lo_layer),
        hi_layer=int(loaded.hi_layer),
        think_ramp_start=int(loaded.think_ramp_start),
        think_ramp_end=int(loaded.think_ramp_end),
        think_phase_cap=int(loaded.think_phase_cap),
        alpha_think=float(loaded.alpha_think),
        alpha_answer=float(loaded.alpha_answer),
        cnp_clamp=float(loaded.cnp_clamp),
        pid_gain=float(loaded.pid_gain),
        pid_decay=float(loaded.pid_decay),
        ood_max_orth_res=float(loaded.ood_max_orth_res),
        min_route_margin=float(loaded.min_route_margin),
        think_end_id=int(loaded.think_end_id),
    )


def export_pruned_ocv6_bundle(
    in_bundle: str | Path,
    out_bundle: str | Path,
    stock_metrics: dict[str, Any],
    steered_metrics: dict[str, Any],
    *,
    tolerance: float = 0.015,
    strict_v07: bool = False,
    profile_name: str | None = None,
    route_domain_map: dict[int, list[str]] | None = None,
    control_verbosity_ratio_max: float = 1.35,
    max_degeneration_delta: float = 0.015,
) -> tuple[Path, dict[str, Any]]:
    """Read an `.ocv6` (v1/v2/v3) bundle, prune regressing answer-phase specialists, and re-export."""
    loaded = read_ocv6_bundle(in_bundle)
    rd_map = route_domain_map if route_domain_map is not None else (
        get_route_domain_map(profile_name) if profile_name is not None else None
    )
    orig_rmap = loaded.route_map.tolist()
    pruned_rmap, report = compute_pruned_route_map(
        stock_metrics,
        steered_metrics,
        orig_rmap,
        tolerance=tolerance,
        strict_v07=strict_v07,
        control_verbosity_ratio_max=control_verbosity_ratio_max,
        max_degeneration_delta=max_degeneration_delta,
        route_domain_map=rd_map,
    )
    cfg = _bundle_to_export_config(loaded)
    if report["all_answer_experts_off"]:
        cfg.alpha_answer = 0.0

    if int(loaded.version) >= 3:
        exp_alpha = (
            loaded.expert_alpha_answer.copy()
            if loaded.expert_alpha_answer is not None
            else np.full(int(loaded.n_experts), float(cfg.alpha_answer), dtype=np.float32)
        )
        # Zero per-expert answer scale for any expert whose route was pruned and is no longer referenced
        active_ans_experts = {int(r[2]) for r in pruned_rmap if int(r[2]) >= 0}
        for r_idx in report["pruned_routes"]:
            orig_e = int(orig_rmap[r_idx][2])
            if 0 <= orig_e < exp_alpha.shape[0] and orig_e not in active_ans_experts:
                exp_alpha[orig_e] = 0.0
        v3_cfg = Ocv6V3Config(
            soft_top2_tau=float(loaded.soft_top2_tau),
            soft_top2_min_ratio=float(loaded.soft_top2_min_ratio),
            drift_window=int(loaded.drift_window),
            drift_cos_thresh=float(loaded.drift_cos_thresh),
            think_exit_start=int(loaded.think_exit_start),
            think_exit_scale=float(loaded.think_exit_scale),
            loop_brake_thresh=float(loaded.loop_brake_thresh),
            loop_brake_scale=float(loaded.loop_brake_scale),
            expert_alpha_answer=exp_alpha,
            expert_target_cos=loaded.expert_target_cos.copy() if loaded.expert_target_cos is not None else None,
            think_exit_dirs=loaded.think_exit_dirs,
            loop_brake_dirs=loaded.loop_brake_dirs,
        )
        out_path = export_ocv6_v3_bundle(
            out_bundle,
            cfg=cfg,
            v3=v3_cfg,
            router_mu=loaded.router_mu,
            router_W=loaded.router_W,
            router_b=loaded.router_b,
            route_map=pruned_rmap,
            ood_basis=loaded.ood_basis,
            expert_dirs=loaded.expert_dirs,
        )
    else:
        out_path = export_ocv6_bundle(
            out_bundle,
            cfg=cfg,
            router_mu=loaded.router_mu,
            router_W=loaded.router_W,
            router_b=loaded.router_b,
            route_map=pruned_rmap,
            ood_basis=loaded.ood_basis,
            expert_dirs=loaded.expert_dirs,
        )
    report["bundle_version"] = int(loaded.version)
    report["in_bundle"] = str(in_bundle)
    report["out_bundle"] = str(out_path)
    report["pruned_route_map"] = pruned_rmap
    return out_path, report


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OpenCAST v0.7 Deep Multi-Domain 8-Expert Evaluator + HY4-Flash Zero-Regression Gate"
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to hy4-full-eval/data")
    ap.add_argument("--per-domain", type=int, default=17, help="Prompts per domain (e.g. 50 -> 300 total)")
    ap.add_argument("--agentic-n", type=int, default=0, help="Optional long agentic turns from long_examples_1000.jsonl (e.g. 30)")
    ap.add_argument("--stage-a-meta", type=Path, default=None, help="Optional stageA_meta.jsonl to filter ok agentic turns")
    ap.add_argument("--long-examples", type=Path, default=None, help="Optional path to long_examples_1000.jsonl")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    ap.add_argument("--domains", nargs="+", default=None, help="Subset of domains to evaluate")
    ap.add_argument("--arm", choices=["stock", "ocv6"], default="stock", help="Evaluation arm label")
    ap.add_argument("--port", type=int, default=8096, help="Radiance HTTP port (used if --base-url not set)")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (overrides --port)")
    ap.add_argument("--model", default="target", help="Model name sent to /v1/chat/completions")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent async request limit")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory for per-sample JSONL + summary JSON")
    ap.add_argument("--dry-run", action="store_true", help="Build benchmark and print domain counts without querying server")
    # Offline pruning gate mode
    ap.add_argument("--prune-only", action="store_true", help="Run HY4-Flash Pruning Gate offline on saved summaries")
    ap.add_argument("--strict-v07", action="store_true", help="Enable strict v0.7 Zero-Regression Gate (require gain or >=10% token reduction + zero >1.5pp coding/control regression)")
    ap.add_argument("--stock-summary", type=Path, default=None)
    ap.add_argument("--steered-summary", type=Path, default=None)
    ap.add_argument("--in-bundle", type=Path, default=None)
    ap.add_argument("--out-bundle", type=Path, default=None)
    ap.add_argument("--profile", default=None, help="Optional CAST v3 profile name for route->domain mapping (universal, dev, legal, opencast_default)")
    ap.add_argument("--tolerance", type=float, default=0.015)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.prune_only:
        if not (args.stock_summary and args.steered_summary and args.in_bundle and args.out_bundle):
            ap.error("--prune-only requires --stock-summary, --steered-summary, --in-bundle, and --out-bundle")
        stock_m = json.loads(args.stock_summary.read_text(encoding="utf-8"))
        steered_m = json.loads(args.steered_summary.read_text(encoding="utf-8"))
        out_p, report = export_pruned_ocv6_bundle(
            args.in_bundle,
            args.out_bundle,
            stock_m,
            steered_m,
            tolerance=args.tolerance,
            strict_v07=args.strict_v07,
            profile_name=args.profile,
        )
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "pruning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"[PruningGate] Wrote pruned bundle -> {out_p}", flush=True)
        return 0

    prompts = build_multidomain_benchmark(
        args.data_dir,
        per_domain=args.per_domain,
        seed=args.seed,
        domains=args.domains,
        agentic_n=args.agentic_n,
        stage_a_meta_path=args.stage_a_meta,
        long_examples_path=args.long_examples,
    )
    counts: dict[str, int] = {}
    for p in prompts:
        counts[p.domain] = counts.get(p.domain, 0) + 1
    print(
        f"[MultiDomainEval] Built {len(prompts)} prompts (per_domain={args.per_domain}, agentic_n={args.agentic_n}, seed={args.seed}): {counts}",
        flush=True,
    )

    if args.dry_run:
        return 0

    base_url = args.base_url or f"http://127.0.0.1:{args.port}"
    summary = evaluate_arm(
        prompts,
        base_url=base_url,
        model=args.model,
        arm=args.arm,
        workers=args.workers,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
