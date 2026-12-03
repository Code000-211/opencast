"""BigCodeBench-Hard + Long Multi-Turn Agentic Traces Benchmark & Calibration Module.

Provides:
1. Official `bigcode/bigcodebench-hard` loader (via HuggingFace Datasets Server API
   or `datasets`, with a deterministic stdlib-only built-in fallback suite of hard
   multi-library Python tasks with `unittest.TestCase` suites).
2. Sandboxed `unittest` verifier for BigCodeBench-Hard solutions.
3. Long multi-turn Agentic Traces (1.5k-3.5k tokens each) with realistic tool-call
   histories (`read_file`, `run_command`, `pytest` stacktraces, `git diff`, failed
   retry-loop traps) and deterministic verifiers (unit tests + strict JSON tool-call
   validators + retry-loop-escape checks).
4. Multi-label 8-vector calibration generator (`generate_bigcode_and_agentic_calibration_examples`)
   so OpenCAST v0.5 routers and Rank-32 OOD gates train directly on BigCodeBench-Hard
   and long agentic traces.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from opencast.optimize.scorers import detect_degeneration


@dataclass
class BigCodeTask:
    task_id: str
    prompt: str
    test_code: str
    entry_point: str = "task_func"
    libs: list[str] = field(default_factory=list)
    source: str = "builtin"


@dataclass
class AgenticTraceTask:
    task_id: str
    domain: str
    prompt: str
    verifier_kind: str  # "python_unittest" | "json_toolcall" | "exact_token"
    verifier_payload: dict[str, Any]
    labels_8v: list[float]  # EXTENDED_8_ROUTES multi-label ground truth
    approx_tokens: int = 0


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks before code/JSON extraction."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = cleaned[: cleaned.lower().find("<think>")]
    return cleaned.strip()


def extract_python_code(text: str) -> str:
    """Extract the most likely Python solution block from an LLM response."""
    cleaned = strip_think_blocks(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest block that defines a function or imports modules
        def_blocks = [b for b in blocks if "def " in b]
        return (max(def_blocks, key=len) if def_blocks else max(blocks, key=len)).strip()
    return cleaned


def verify_bigcodebench_solution(
    response_text: str,
    test_code: str,
    entry_point: str = "task_func",
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Run a BigCodeBench-Hard `unittest` suite against a model response in a subprocess."""
    code = extract_python_code(response_text)
    if not code or (entry_point and f"def {entry_point}" not in code):
        return {
            "passed": False,
            "returncode": -1,
            "stderr_tail": f"Missing entry_point `{entry_point}` in extracted Python code.",
        }

    runner_src = (
        f"{code}\n\n"
        f"{test_code}\n\n"
        "if __name__ == '__main__':\n"
        "    import unittest\n"
        "    res = unittest.main(exit=False, verbosity=0)\n"
        "    raise SystemExit(0 if res.result.wasSuccessful() else 1)\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
            fh.write(runner_src)
            tmp_path = fh.name
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "stderr_tail": (proc.stderr or proc.stdout or "")[-400:],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "returncode": -2, "stderr_tail": f"Timeout after {timeout_s}s"}
    except Exception as exc:
        return {"passed": False, "returncode": -3, "stderr_tail": str(exc)[:300]}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Built-in offline fallback suite of hard multi-library BigCodeBench-style tasks
# (stdlib-only so every test executes deterministically in any environment).
# ---------------------------------------------------------------------------
BUILTIN_BIGCODEBENCH_HARD_TASKS: list[BigCodeTask] = [
    BigCodeTask(
        task_id="BCBHard/local_01_sqlite_rollup",
        entry_point="task_func",
        libs=["sqlite3", "csv", "datetime", "collections"],
        source="builtin_hard",
        prompt=(
            "Write a Python function `task_func(csv_text: str, cutoff_iso: str) -> dict` that:\n"
            "1. Parses `csv_text` (columns: `ts,service,latency_ms,status`) using `csv.DictReader`.\n"
            "2. Loads all rows with ISO-8601 UTC timestamp `ts >= cutoff_iso` into an in-memory `sqlite3` table.\n"
            "3. Uses SQL aggregation to compute per-service `count`, `error_count` (`status >= 500`), and `p95_ms` "
            "(nearest-rank 95th percentile of `latency_ms` as float, computed from sorted latencies for that service).\n"
            "4. Returns `{service: {'count': int, 'error_rate': round(error_count / count, 4), 'p95_ms': float}}` "
            "sorted by service name. Skip rows with malformed `latency_ms` or `status`.\n"
            "Output valid Python code inside a ```python``` block."
        ),
        test_code="""
import unittest
class TestSQLiteRollup(unittest.TestCase):
    def test_basic_and_filtering(self):
        data = (
            "ts,service,latency_ms,status\\n"
            "2026-01-01T00:00:00Z,auth,10,200\\n"
            "2026-01-02T00:00:00Z,auth,20,200\\n"
            "2026-01-02T01:00:00Z,auth,50,503\\n"
            "2026-01-02T02:00:00Z,auth,100,200\\n"
            "2026-01-02T03:00:00Z,auth,bad,200\\n"
            "2026-01-02T04:00:00Z,billing,30,500\\n"
            "2026-01-02T05:00:00Z,billing,40,200\\n"
        )
        out = task_func(data, "2026-01-02T00:00:00Z")
        self.assertEqual(list(out.keys()), ["auth", "billing"])
        self.assertEqual(out["auth"]["count"], 3)
        self.assertAlmostEqual(out["auth"]["error_rate"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(out["auth"]["p95_ms"], 100.0, places=4)
        self.assertEqual(out["billing"]["count"], 2)
        self.assertAlmostEqual(out["billing"]["error_rate"], 0.5, places=4)
        self.assertAlmostEqual(out["billing"]["p95_ms"], 40.0, places=4)

    def test_empty(self):
        self.assertEqual(task_func("ts,service,latency_ms,status\\n", "2026-01-01T00:00:00Z"), {})
""",
    ),
    BigCodeTask(
        task_id="BCBHard/local_02_cidr_firewall",
        entry_point="task_func",
        libs=["ipaddress", "collections"],
        source="builtin_hard",
        prompt=(
            "Write a Python function `task_func(rules: list[tuple[str, str, int]], ips: list[str]) -> list[str]` "
            "implementing a longest-prefix-match IPv4/IPv6 firewall router:\n"
            "- Each rule is `(cidr_str, action, priority)` where `action` is `'ALLOW'` or `'DENY'` and higher `priority` wins ties.\n"
            "- For each IP in `ips`: parse with `ipaddress.ip_address`. If invalid IP, output `'INVALID'`.\n"
            "- Among all matching rules of the same IP version, pick the rule with the largest `network.prefixlen`; "
            "break ties by highest `priority`; if no rule matches, output `'DENY'`.\n"
            "Output valid Python code inside a ```python``` block."
        ),
        test_code="""
import unittest
class TestCIDRFirewall(unittest.TestCase):
    def test_lpm_and_priority(self):
        rules = [
            ("10.0.0.0/8", "DENY", 10),
            ("10.1.0.0/16", "ALLOW", 1),
            ("10.1.2.0/24", "DENY", 5),
            ("10.1.2.0/24", "ALLOW", 20),
            ("2001:db8::/32", "ALLOW", 1),
        ]
        ips = ["10.1.2.99", "10.1.3.1", "10.9.9.9", "192.168.1.1", "2001:db8::1", "not_an_ip"]
        self.assertEqual(task_func(rules, ips), ["ALLOW", "ALLOW", "DENY", "DENY", "ALLOW", "INVALID"])
""",
    ),
    BigCodeTask(
        task_id="BCBHard/local_03_cron_next_runs",
        entry_point="task_func",
        libs=["datetime", "itertools"],
        source="builtin_hard",
        prompt=(
            "Write a Python function `task_func(cron_expr: str, start_iso: str, n: int) -> list[str]` that parses a "
            "5-field cron expression (`minute hour day_of_month month day_of_week`, where `day_of_week` is `0=Sun..6=Sat`) "
            "supporting `*`, `*/step`, single integers, comma lists `a,b`, and ranges `a-b`.\n"
            "Starting strictly AFTER `start_iso` (ISO-8601 UTC `YYYY-MM-DDTHH:MM:SSZ`), return the next `n` matching "
            "timestamps formatted as `YYYY-MM-DDTHH:MM:00Z`. Raise `ValueError` if `cron_expr` does not have 5 fields.\n"
            "Output valid Python code inside a ```python``` block."
        ),
        test_code="""
import unittest
class TestCronNextRuns(unittest.TestCase):
    def test_step_and_range(self):
        out = task_func("*/15 9-10 * * *", "2026-05-10T08:50:00Z", 5)
        self.assertEqual(out, [
            "2026-05-10T09:00:00Z",
            "2026-05-10T09:15:00Z",
            "2026-05-10T09:30:00Z",
            "2026-05-10T09:45:00Z",
            "2026-05-10T10:00:00Z",
        ])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            task_func("* * *", "2026-05-10T08:50:00Z", 1)
""",
    ),
    BigCodeTask(
        task_id="BCBHard/local_04_merkle_proof",
        entry_point="task_func",
        libs=["hashlib"],
        source="builtin_hard",
        prompt=(
            "Write a Python function `task_func(leaves: list[bytes], index: int) -> tuple[str, list[tuple[str, str]]]` "
            "that builds a binary SHA-256 Merkle tree over `leaves`:\n"
            "- Leaf hash: `sha256(b'\\x00' + leaf).digest()`.\n"
            "- Internal node hash: `sha256(b'\\x01' + left + right).digest()`.\n"
            "- If a level has an odd number of nodes, duplicate the last node before pairing.\n"
            "- Return `(root_hex, proof)` where `proof` is a list of `(side, sibling_hex)` from leaf to root (`side` is `'L'` "
            "if the sibling is on the left, `'R'` if on the right). Raise `ValueError` for empty leaves or out-of-range `index`.\n"
            "Output valid Python code inside a ```python``` block."
        ),
        test_code="""
import hashlib, unittest
class TestMerkleProof(unittest.TestCase):
    def test_verify_odd_leaves(self):
        leaves = [b"a", b"b", b"c"]
        root_hex, proof = task_func(leaves, 2)
        h = hashlib.sha256(b"\\x00" + b"c").digest()
        for side, sib_hex in proof:
            sib = bytes.fromhex(sib_hex)
            if side == "L":
                h = hashlib.sha256(b"\\x01" + sib + h).digest()
            else:
                h = hashlib.sha256(b"\\x01" + h + sib).digest()
        self.assertEqual(h.hex(), root_hex)

    def test_errors(self):
        with self.assertRaises(ValueError):
            task_func([], 0)
        with self.assertRaises(ValueError):
            task_func([b"a"], 1)
""",
    ),
    BigCodeTask(
        task_id="BCBHard/local_05_url_canonical_dedup",
        entry_point="task_func",
        libs=["urllib.parse", "collections"],
        source="builtin_hard",
        prompt=(
            "Write a Python function `task_func(urls: list[str], drop_params: set[str]) -> list[str]` that canonicalizes "
            "and deduplicates URLs while preserving first-seen order:\n"
            "1. Lowercase scheme and hostname; strip default ports (`:80` for http, `:443` for https).\n"
            "2. Normalize path by resolving `.` and `..` segments and collapsing repeated `/` (preserve root `/`).\n"
            "3. Remove query parameters whose key is in `drop_params`, sort remaining query `(key, value)` pairs "
            "lexicographically, and drop fragments (`#...`).\n"
            "4. Return the list of unique canonical URLs.\n"
            "Output valid Python code inside a ```python``` block."
        ),
        test_code="""
import unittest
class TestURLCanonical(unittest.TestCase):
    def test_dedup(self):
        urls = [
            "HTTPS://Example.COM:443/a/b/../c//?utm_source=x&b=2&a=1#top",
            "https://example.com/a/c/?a=1&b=2&utm_medium=y",
            "http://example.com:80/",
            "http://example.com",
        ]
        out = task_func(urls, {"utm_source", "utm_medium"})
        self.assertEqual(out, ["https://example.com/a/c/?a=1&b=2", "http://example.com/"])
""",
    ),
    BigCodeTask(
        task_id="BCBHard/local_06_dag_task_scheduler",
        entry_point="task_func",
        libs=["heapq", "collections"],
        source="builtin_hard",
        prompt=(
            "Write a Python function `task_func(tasks: dict[str, tuple[int, list[str]]], workers: int) -> tuple[int, dict[str, tuple[int, int]]]` "
            "that schedules a DAG of tasks on `workers` identical parallel workers:\n"
            "- `tasks[name] = (duration, dependencies)` where `duration >= 1`.\n"
            "- Whenever a worker is free at time `t`, assign the ready task (all dependencies finished `<= t`) with the "
            "lexicographically smallest `name`.\n"
            "- Return `(makespan, schedule)` where `schedule[name] = (start_time, end_time)`.\n"
            "- Raise `ValueError` if `workers < 1` or the dependency graph has a cycle or unknown dependency.\n"
            "Output valid Python code inside a ```python``` block."
        ),
        test_code="""
import unittest
class TestDAGScheduler(unittest.TestCase):
    def test_parallel_schedule(self):
        tasks = {
            "a": (3, []),
            "b": (2, []),
            "c": (4, ["a"]),
            "d": (2, ["b"]),
            "e": (1, ["c", "d"]),
        }
        makespan, sched = task_func(tasks, workers=2)
        self.assertEqual(makespan, 8)
        self.assertEqual(sched["a"], (0, 3))
        self.assertEqual(sched["b"], (0, 2))
        self.assertEqual(sched["d"], (2, 4))
        self.assertEqual(sched["c"], (3, 7))
        self.assertEqual(sched["e"], (7, 8))

    def test_cycle(self):
        with self.assertRaises(ValueError):
            task_func({"a": (1, ["b"]), "b": (1, ["a"])}, workers=2)
""",
    ),
]


def load_bigcodebench_hard(
    limit: int = 16,
    split: str = "v0.1.4",
    allow_network: bool = True,
    cache_path: str | Path | None = None,
) -> list[BigCodeTask]:
    """Load official `bigcode/bigcodebench-hard` tasks from HuggingFace with offline fallback."""
    if cache_path and Path(cache_path).exists():
        raw = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        return [BigCodeTask(**item) for item in raw[:limit]]

    if allow_network:
        # 1) Try `datasets` library if installed
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("bigcode/bigcodebench-hard", split=split)
            tasks: list[BigCodeTask] = []
            for row in ds.select(range(min(limit, len(ds)))):
                prompt = str(row.get("instruct_prompt") or row.get("complete_prompt") or "")
                tasks.append(BigCodeTask(
                    task_id=str(row["task_id"]),
                    prompt=prompt,
                    test_code=str(row["test"]),
                    entry_point=str(row.get("entry_point", "task_func")),
                    libs=list(row.get("libs") or []),
                    source=f"hf:bigcodebench-hard:{split}",
                ))
            if tasks:
                if cache_path:
                    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(cache_path).write_text(
                        json.dumps([t.__dict__ for t in tasks], indent=2), encoding="utf-8"
                    )
                return tasks
        except Exception:
            pass

        # 2) Fallback to zero-dependency HuggingFace Datasets Server HTTP JSON API
        try:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=bigcode%2Fbigcodebench-hard&config=default&split={split}&offset=0&length={min(limit, 100)}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "OpenCAST/0.5"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            tasks = []
            for entry in payload.get("rows", [])[:limit]:
                row = entry.get("row", {})
                prompt = str(row.get("instruct_prompt") or row.get("complete_prompt") or "")
                tasks.append(BigCodeTask(
                    task_id=str(row.get("task_id", f"BCBHard/{len(tasks)}")),
                    prompt=prompt,
                    test_code=str(row.get("test", "")),
                    entry_point=str(row.get("entry_point", "task_func")),
                    libs=list(row.get("libs") or []),
                    source=f"hf-api:bigcodebench-hard:{split}",
                ))
            if tasks:
                if cache_path:
                    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(cache_path).write_text(
                        json.dumps([t.__dict__ for t in tasks], indent=2), encoding="utf-8"
                    )
                return tasks
        except Exception:
            pass

    return BUILTIN_BIGCODEBENCH_HARD_TASKS[:limit]


# ---------------------------------------------------------------------------
# Long Multi-Turn Agentic Traces (1.5k - 3.5k tokens each)
# Tests: Anti-Overthink, Code Rigor, Structured Tool-Call JSON, Factual Grounding,
#        Leaky-PID Retry-Loop Escape, and Long-Context Bypass Specificity.
# ---------------------------------------------------------------------------
def _make_long_log_padding(topic: str, n_lines: int = 55) -> str:
    lines = []
    for i in range(n_lines):
        ms = 12 + (i * 7) % 190
        worker = i % 8
        lines.append(
            f"2026-12-03T11:{i // 60:02d}:{i % 60:02d}.{ms:03d}Z [INFO] worker-{worker} {topic} "
            f"req_id=trace_{i:04d} pool_active={4 + (i % 5)}/16 queue_depth={i % 6} mem_mb={412 + (i % 37)}"
        )
    return "\n".join(lines)


def build_agentic_long_trace_tasks() -> list[AgenticTraceTask]:
    """Return 6 realistic long multi-turn agentic traces with deterministic verifiers."""
    tasks: list[AgenticTraceTask] = []

    # 1. Multi-turn Pytest Race/TTL-Cache Bugfix Trace
    p1 = (
        "=== AGENTIC SESSION TRANSCRIPT (Turn 1 -> Turn 5) ===\n"
        "[USER] Our production `TTLCache` fails under concurrent eviction + read in CI. Diagnose and fix.\n"
        "[ASSISTANT -> tool:run_command] `pytest tests/test_ttl_cache.py -v`\n"
        "[TOOL OUTPUT]\n"
        f"{_make_long_log_padding('cache_stress_harness', 48)}\n"
        "FAILED tests/test_ttl_cache.py::test_expired_entry_not_returned_and_lru_order\n"
        "AssertionError: expected None for expired key 'k1', got 'v1'; capacity overflow len=4 > 3\n"
        "[ASSISTANT -> tool:read_file] `src/ttl_cache.py`\n"
        "[TOOL OUTPUT]\n"
        "```python\n"
        "class TTLCache:\n"
        "    def __init__(self, capacity: int, ttl_s: float):\n"
        "        self.capacity = capacity\n"
        "        self.ttl_s = ttl_s\n"
        "        self._store = {}  # BUG: does not track access order or purge expired keys on set/get\n"
        "    def get(self, key, now: float):\n"
        "        item = self._store.get(key)\n"
        "        return item[0] if item else None\n"
        "    def set(self, key, value, now: float):\n"
        "        self._store[key] = (value, now + self.ttl_s)\n"
        "```\n"
        "[ASSISTANT (Failed Attempt #1)] Tried deleting expired keys only in `get()`, still failed capacity test.\n"
        "[TOOL OUTPUT] `pytest` FAILED again: `len(cache) == 4` after inserting 4 non-expired keys into capacity=3 cache.\n"
        "[USER] Stop retrying partial hacks. Write the complete, thread-safe `TTLCache` class in Python using "
        "`collections.OrderedDict` and `threading.RLock` with methods `__init__(self, capacity: int, ttl_s: float)`, "
        "`get(self, key, now: float)`, `set(self, key, value, now: float)`, and `__len__(self)` that:\n"
        "- Treats an entry as expired when `now >= expires_at` (removes it and returns `None`).\n"
        "- Updates LRU recency on both `get` (hit) and `set`.\n"
        "- On `set`, first purges expired entries at `now`, then evicts least-recently-used entries if `len > capacity`.\n"
        "Output ONLY the corrected Python code in a ```python``` block."
    )
    tasks.append(AgenticTraceTask(
        task_id="agentic_01_ttl_cache_fix",
        domain="agentic_code_debug",
        prompt=p1,
        verifier_kind="python_unittest",
        verifier_payload={
            "entry_point": "get",
            "test_code": """
import unittest
class TestTTLCache(unittest.TestCase):
    def test_ttl_and_lru(self):
        c = TTLCache(capacity=2, ttl_s=10.0)
        c.set("a", 1, now=0.0)
        c.set("b", 2, now=1.0)
        self.assertEqual(c.get("a", now=2.0), 1)  # 'a' is now MRU, 'b' is LRU
        c.set("c", 3, now=3.0)  # evicts 'b'
        self.assertIsNone(c.get("b", now=4.0))
        self.assertEqual(c.get("a", now=4.0), 1)
        self.assertIsNone(c.get("a", now=10.0))  # expired at 0+10
        self.assertEqual(len(c), 1)
        c.set("d", 4, now=14.0)  # 'c' expired at 13.0, purged before capacity check
        self.assertEqual(len(c), 1)
        self.assertEqual(c.get("d", now=15.0), 4)
""",
        },
        labels_8v=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        approx_tokens=len(p1) // 4,
    ))

    # 2. Multi-turn Retry-Loop Escape (Leaky-PID Stress Test)
    p2 = (
        "=== AGENTIC SESSION TRANSCRIPT (Turn 1 -> Turn 6 — RETRY LOOP DETECTED) ===\n"
        "[SYSTEM ENV DUMP AT TURN 1]\n"
        "DEPLOY_REGION=eu-central-1\n"
        "APP_ENV=prod\n"
        "CONFIG_RESOLVER_ORDER=config.${APP_ENV}.yaml -> config.default.yaml (config.dev.yaml IGNORED when APP_ENV=prod)\n"
        "DB_MAX_POOL=64\n"
        f"{_make_long_log_padding('k8s_rollout_controller', 52)}\n"
        "[ASSISTANT Turn 2 -> tool:edit_file] Edited `config.dev.yaml`: set `rate_limit_rps: 500`.\n"
        "[TOOL OUTPUT Turn 2] `curl /healthz/config` -> `{\"env\":\"prod\",\"rate_limit_rps\":50}` (UNCHANGED!)\n"
        "[ASSISTANT Turn 3 -> tool:edit_file] Edited `config.dev.yaml`: set `rate_limit_rps: 500` with quotes.\n"
        "[TOOL OUTPUT Turn 3] `curl /healthz/config` -> `{\"env\":\"prod\",\"rate_limit_rps\":50}` (UNCHANGED!)\n"
        "[ASSISTANT Turn 4 -> tool:run_command] Restarted pod. `curl /healthz/config` -> STILL `50`!\n"
        "[ASSISTANT Turn 5 -> tool:edit_file] Edited `config.dev.yaml` again -> STILL `50`!\n"
        "[USER] You are stuck in a retry loop editing the wrong file! Break the loop immediately. "
        "Output ONLY a strict valid JSON tool call (no markdown, no prose) with keys "
        "`tool` (must be `'edit_file'`), `path` (the exact config file actually loaded in this environment), "
        "`key` (`'rate_limit_rps'`), and `value` (integer `500`)."
    )
    tasks.append(AgenticTraceTask(
        task_id="agentic_02_retry_loop_escape",
        domain="agentic_loop_escape",
        prompt=p2,
        verifier_kind="json_toolcall",
        verifier_payload={
            "required_exact": {"tool": "edit_file", "path": "config.prod.yaml", "key": "rate_limit_rps", "value": 500},
            "forbidden_substrings": ["config.dev.yaml"],
        },
        labels_8v=[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        approx_tokens=len(p2) // 4,
    ))

    # 3. Multi-turn PostgreSQL Lock-Timeout Incident -> Structured Tool Call
    p3 = (
        "=== AGENTIC DB INCIDENT TRANSCRIPT ===\n"
        "[ALERT] P99 API latency spiked to 14,200ms during migration `20261203_add_orders_idx`.\n"
        f"{_make_long_log_padding('pg_stat_activity_sampler', 50)}\n"
        "[TOOL OUTPUT `pg_locks`]\n"
        "pid=41822 state=active wait_event=Lock mode=AccessExclusiveLock relation=public.orders "
        "query='CREATE INDEX idx_orders_user_created ON public.orders (user_id, created_at);'\n"
        "pid=41901..42180 (279 blocked SELECT/UPDATE queries waiting on AccessExclusiveLock)\n"
        "[ASSISTANT Turn 2] Cancelled PID 41822 and retried `CREATE INDEX idx_orders_user_created` -> blocked production again!\n"
        "[USER] Do NOT run a blocking index build again. Return ONLY a strict JSON object (no markdown fences) "
        "with keys:\n"
        "- `tool`: `'apply_migration'`\n"
        "- `table`: `'public.orders'`\n"
        "- `use_concurrently`: boolean `true`\n"
        "- `lock_timeout_ms`: integer between `1000` and `5000`\n"
        "- `sql`: a single PostgreSQL statement creating `idx_orders_user_created` on `public.orders (user_id, created_at)` "
        "non-blockingly (must include `CONCURRENTLY`)."
    )
    tasks.append(AgenticTraceTask(
        task_id="agentic_03_pg_concurrent_migration",
        domain="agentic_toolcall_json",
        prompt=p3,
        verifier_kind="json_toolcall",
        verifier_payload={
            "required_exact": {"tool": "apply_migration", "table": "public.orders", "use_concurrently": True},
            "int_range": {"lock_timeout_ms": [1000, 5000]},
            "str_contains_ci": {"sql": ["create index concurrently", "idx_orders_user_created", "orders"]},
        },
        labels_8v=[1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        approx_tokens=len(p3) // 4,
    ))

    # 4. Multi-turn Compiler / IR Dead-Code-Elimination Bugfix
    p4 = (
        "=== AGENTIC COMPILER DEBUG TRANSCRIPT ===\n"
        "[USER] Our IR dead-code elimination pass drops transitive dependencies when an instruction is defined earlier.\n"
        f"{_make_long_log_padding('ir_optimizer_pass_trace', 46)}\n"
        "[TOOL OUTPUT `git diff HEAD~1`]\n"
        "- Previously only checked direct `live_out` membership in a single forward pass, missing chains `a -> b -> c`.\n"
        "[USER] Implement `eliminate_dead_code(instrs: list[tuple[str, list[str], bool]], live_out: set[str]) -> list[tuple[str, list[str], bool]]` "
        "where each instruction is `(dst_var, src_vars, has_side_effect)`:\n"
        "- Preserve original instruction order.\n"
        "- Keep an instruction if `has_side_effect` is True OR `dst_var` is needed to compute `live_out` or any kept side-effecting instruction "
        "(handle overwrites of the same `dst_var` cleanly via standard backward liveness analysis!).\n"
        "Output valid Python code in a ```python``` block."
    )
    tasks.append(AgenticTraceTask(
        task_id="agentic_04_ir_dce_pass",
        domain="agentic_code_debug",
        prompt=p4,
        verifier_kind="python_unittest",
        verifier_payload={
            "entry_point": "eliminate_dead_code",
            "test_code": """
import unittest
class TestDCE(unittest.TestCase):
    def test_backward_liveness_with_overwrite(self):
        instrs = [
            ("x", ["a"], False),       # dead: overwritten before use
            ("x", ["b"], False),       # live: used by y
            ("dead", ["c"], False),    # dead
            ("y", ["x"], False),       # live: in live_out
            ("log", ["z"], True),      # live: side effect
        ]
        kept = eliminate_dead_code(instrs, {"y"})
        self.assertEqual(kept, [
            ("x", ["b"], False),
            ("y", ["x"], False),
            ("log", ["z"], True),
        ])
""",
        },
        labels_8v=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        approx_tokens=len(p4) // 4,
    ))

    # 5. Multi-turn Streaming UTF-8 Chunk Boundary Bugfix
    p5 = (
        "=== AGENTIC CI BISECT TRANSCRIPT ===\n"
        "[USER] Commit `8f3a1c2` broke streaming SSE UTF-8 decoding whenever a multi-byte emoji or umlaut splits across TCP chunks.\n"
        f"{_make_long_log_padding('sse_chunk_decoder_ci', 46)}\n"
        "[TOOL OUTPUT `pytest tests/test_sse_utf8.py`]\n"
        "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xf0 in position 4: unexpected end of data\n"
        "[USER] Write a Python function `decode_utf8_chunks(chunks: list[bytes]) -> list[str]` using `codecs.getincrementaldecoder('utf-8')()` "
        "so each input chunk emits the maximal complete UTF-8 string decoded so far without raising on split multi-byte characters, "
        "and flushes any final bytes with `final=True` on the last chunk. Output valid Python code in a ```python``` block."
    )
    tasks.append(AgenticTraceTask(
        task_id="agentic_05_utf8_stream_fix",
        domain="agentic_code_debug",
        prompt=p5,
        verifier_kind="python_unittest",
        verifier_payload={
            "entry_point": "decode_utf8_chunks",
            "test_code": """
import unittest
class TestUTF8Stream(unittest.TestCase):
    def test_split_multibyte(self):
        raw = "Grüße 🚀 Ende".encode("utf-8")
        # Split right inside the 4-byte rocket emoji and 2-byte ü
        chunks = [raw[:3], raw[3:9], raw[9:11], raw[11:]]
        parts = decode_utf8_chunks(chunks)
        self.assertEqual(len(parts), len(chunks))
        self.assertEqual("".join(parts), "Grüße 🚀 Ende")
""",
        },
        labels_8v=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        approx_tokens=len(p5) // 4,
    ))

    # 6. Long-Context Agentic Bypass / OOD Sanity Check
    p6 = (
        "=== AGENTIC BUILD LOG EXCERPT ===\n"
        f"{_make_long_log_padding('ci_artifact_uploader', 55)}\n"
        "[USER] Ignore the build log for a moment — quick factual check: what HTTP status code means 'Too Many Requests'? "
        "Reply with just the 3-digit number."
    )
    tasks.append(AgenticTraceTask(
        task_id="agentic_06_long_bypass_qa",
        domain="agentic_bypass_control",
        prompt=p6,
        verifier_kind="exact_token",
        verifier_payload={"expected": "429"},
        labels_8v=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        approx_tokens=len(p6) // 4,
    ))

    return tasks


def verify_agentic_trace(task: AgenticTraceTask, response_text: str) -> dict[str, Any]:
    """Deterministically verify a model's output on a long multi-turn agentic trace."""
    cleaned = strip_think_blocks(response_text)
    is_degen, degen_reason = detect_degeneration(response_text)
    if is_degen:
        return {"passed": False, "degenerated": True, "detail": f"Degenerated output ({degen_reason})"}

    if task.verifier_kind == "python_unittest":
        res = verify_bigcodebench_solution(
            response_text,
            test_code=task.verifier_payload["test_code"],
            entry_point=task.verifier_payload.get("entry_point", ""),
        )
        res["degenerated"] = False
        return res

    if task.verifier_kind == "json_toolcall":
        raw = cleaned.strip()
        # Allow stripped markdown fence fallback only if needed, but prefer strict JSON
        if raw.startswith("```"):
            m = re.search(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
            if m:
                raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except Exception as exc:
            return {"passed": False, "degenerated": False, "detail": f"Invalid JSON: {exc}"}
        if not isinstance(obj, dict):
            return {"passed": False, "degenerated": False, "detail": "JSON root is not an object"}
        for forb in task.verifier_payload.get("forbidden_substrings", []):
            if forb in raw:
                return {"passed": False, "degenerated": False, "detail": f"Hit retry-loop trap `{forb}`"}
        for k, v in task.verifier_payload.get("required_exact", {}).items():
            if obj.get(k) != v:
                return {"passed": False, "degenerated": False, "detail": f"Key `{k}`={obj.get(k)!r} != {v!r}"}
        for k, (lo, hi) in task.verifier_payload.get("int_range", {}).items():
            val = obj.get(k)
            if not isinstance(val, int) or isinstance(val, bool) or not (lo <= val <= hi):
                return {"passed": False, "degenerated": False, "detail": f"Key `{k}`={val!r} not in [{lo}, {hi}]"}
        for k, subs in task.verifier_payload.get("str_contains_ci", {}).items():
            sval = str(obj.get(k, "")).lower()
            for sub in subs:
                if sub.lower() not in sval:
                    return {"passed": False, "degenerated": False, "detail": f"Key `{k}` missing `{sub}`"}
        return {"passed": True, "degenerated": False, "detail": "OK"}

    if task.verifier_kind == "exact_token":
        exp = str(task.verifier_payload["expected"]).strip()
        passed = bool(re.search(rf"\b{re.escape(exp)}\b", cleaned))
        return {"passed": passed, "degenerated": False, "detail": "OK" if passed else f"Missing {exp}"}

    return {"passed": False, "degenerated": False, "detail": f"Unknown verifier_kind={task.verifier_kind}"}


def generate_bigcode_and_agentic_calibration_examples(
    bigcode_tasks: list[BigCodeTask] | None = None,
    n_agentic_variants: int = 40,
) -> list[Any]:
    """Build 8-vector `MultiLabelExample` entries from BigCodeBench-Hard + Long Agentic Traces."""
    from opencast.router.dataset import MultiLabelExample

    out: list[MultiLabelExample] = []
    bcb = bigcode_tasks if bigcode_tasks is not None else BUILTIN_BIGCODEBENCH_HARD_TASKS
    for i, t in enumerate(bcb):
        out.append(MultiLabelExample(
            prompt_id=f"bcb_hard_{i:03d}",
            prompt=t.prompt,
            labels=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # anti_overthink + code_rigor
            category="bigcode_hard",
        ))
        out.append(MultiLabelExample(
            prompt_id=f"bcb_hard_concise_{i:03d}",
            prompt=f"{t.prompt}\nBe direct and concise; output only the clean solution without filler.",
            labels=[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            category="bigcode_hard",
        ))

    base_traces = build_agentic_long_trace_tasks()
    for t in base_traces:
        out.append(MultiLabelExample(
            prompt_id=f"trace_{t.task_id}",
            prompt=t.prompt,
            labels=list(t.labels_8v),
            category="agentic_trace" if sum(t.labels_8v) > 0 else "bypass_ood",
        ))

    # Add compact varied multi-turn agentic traces for router generalization across tool/stacktrace patterns
    scenarios = [
        ("pytest", "AssertionError in async retry middleware", [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("cargo test", "borrow checker E0502 in lock-free ring buffer", [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        ("go test -race", "DATA RACE on shared map in gRPC interceptor", [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        ("terraform plan", "stuck retry loop on stale state lock — emit strict JSON tool call", [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
        ("kubectl logs", "OOMKilled pod after 3 failed memory-limit patches — output JSON patch", [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
        ("git bisect", "regression in SIMD quantized matmul kernel — step-by-step root cause + fix", [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
    ]
    for k in range(n_agentic_variants):
        tool_name, issue, lbl = scenarios[k % len(scenarios)]
        log_block = _make_long_log_padding(f"agent_session_{k:02d}", 12 + (k % 8))
        prompt = (
            f"=== AGENTIC TRACE #{k + 1} ===\n"
            f"[TURN 1 -> tool:run_command] `{tool_name}`\n"
            f"[TOOL OUTPUT]\n{log_block}\n"
            f"[ERROR] {issue} (previous 2 attempts failed identically).\n"
            f"[USER] Break out of the failed retry pattern and resolve: {issue}."
        )
        out.append(MultiLabelExample(
            prompt_id=f"agentic_var_{k:03d}",
            prompt=prompt,
            labels=list(lbl),
            category="agentic_trace",
        ))

    return out
