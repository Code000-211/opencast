"""Long agentic prefill examples from real agent sessions (pi-bolt `pi.jsonl`, Terminal-Bench 2.1 style).

Each example is the conversation state right BEFORE one assistant turn: system prompt + user task + all earlier
assistant turns (text + tool calls) + tool results, rendered as OpenAI chat messages with native tools. These are
the prefills a deployed agent really sends (median ~12k tokens), unlike the 150-character prompts of the synthetic corpus.

Selection (`select_examples`):
  * stratified by prompt length (token bins) so short, mid and very long prefills are all present,
  * capped per task so no single task dominates,
  * deduplicated (turn-0 prefixes are identical between the stock and steered session of one task),
  * train / held-out split BY TASK (a task never appears on both sides), deterministic via a hash.

The text is model independent; labels measured on one model (tokens, think share, ...) are not.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# Minimal permissive schemas for the tools the pi-bolt harness exposes (names seen in the sessions).
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "read": {"description": "Read file contents", "properties": {"path": {"type": "string"}}},
    "bash": {"description": "Execute bash commands (ls, grep, find, etc.)", "properties": {"command": {"type": "string"}}},
    "edit": {"description": "Make precise file edits with exact text replacement", "properties": {"path": {"type": "string"}, "edits": {"type": "array"}}},
    "write": {"description": "Create or overwrite files", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
    "wait": {"description": "Wait for a background job to end", "properties": {"job": {"type": "string"}}},
}

DEFAULT_BINS = ((1500, 4000, 150), (4000, 8000, 250), (8000, 14000, 300), (14000, 22000, 300))


@dataclass
class PrefixExample:
    example_id: str
    task: str
    source: str                 # session directory name (arm / suite)
    turn_idx: int               # index of the assistant turn this prefix precedes
    split: str                  # "train" | "heldout"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    prompt_tokens_ref: int      # prompt tokens as measured by the original model (tokenizer reference)
    orig_out_tokens: int = 0
    orig_reasoning_tokens: int = 0
    orig_think_chars: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False)


def task_split(task: str, heldout_every: int = 5) -> str:
    h = int(hashlib.sha1(task.encode()).hexdigest(), 16)
    return "heldout" if h % heldout_every == 0 else "train"


def _text(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    return "".join(p.get("text", "") for p in parts or [] if isinstance(p, dict) and p.get("type") == "text")


def load_transcript(path: str | Path) -> list[dict[str, Any]]:
    """Full message list of a session: prefer `agent_end.messages`, else the ordered `message_end` events."""
    ended: list[dict[str, Any]] | None = None
    seq: list[dict[str, Any]] = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") == "agent_end" and o.get("messages"):
            ended = o["messages"]
        elif o.get("type") == "message_end" and isinstance(o.get("message"), dict):
            seq.append(o["message"])
    return ended if ended is not None else seq


def to_openai_messages(msgs: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int], set[str]]:
    """Convert pi messages to OpenAI chat messages. Returns (messages, assistant_indices, tool_names)."""
    out: list[dict[str, Any]] = []
    asst_idx: list[int] = []
    tools: set[str] = set()
    for m in msgs:
        role = m.get("role")
        if role == "system":
            secs = m.get("sections") or {}
            content = "\n\n".join(str(v) for v in secs.values()) if secs else _text(m.get("content"))
            out.append({"role": "system", "content": content})
        elif role == "user":
            out.append({"role": "user", "content": _text(m.get("content"))})
        elif role == "assistant":
            parts = m.get("content") if isinstance(m.get("content"), list) else []
            calls = []
            for p in parts:
                if isinstance(p, dict) and p.get("type") == "toolCall":
                    tools.add(p.get("name", ""))
                    calls.append({"id": p.get("id", f"call_{len(out)}_{len(calls)}"), "type": "function",
                                  "function": {"name": p.get("name", ""), "arguments": json.dumps(p.get("arguments", {}), ensure_ascii=False)}})
            msg: dict[str, Any] = {"role": "assistant", "content": _text(parts)}
            if calls:
                msg["tool_calls"] = calls
            asst_idx.append(len(out))
            out.append(msg)
        elif role == "toolResult":
            tools.add(m.get("toolName", ""))
            out.append({"role": "tool", "tool_call_id": m.get("toolCallId", ""), "content": _text(m.get("content"))})
    return out, asst_idx, {t for t in tools if t}


def tool_defs(names: set[str]) -> list[dict[str, Any]]:
    defs = []
    for n in sorted(names):
        s = TOOL_SCHEMAS.get(n, {"description": n, "properties": {}})
        defs.append({"type": "function", "function": {"name": n, "description": s["description"],
                     "parameters": {"type": "object", "properties": s["properties"], "additionalProperties": True}}})
    return defs


def session_examples(path: str | Path, task: str, source: str, *, min_tokens: int = 1500, max_tokens: int = 22000) -> list[PrefixExample]:
    raw = load_transcript(path)
    if not raw:
        return []
    msgs, asst_idx, names = to_openai_messages(raw)
    raw_asst = [m for m in raw if m.get("role") == "assistant"]
    tools = tool_defs(names | set(TOOL_SCHEMAS))
    out: list[PrefixExample] = []
    for k, mi in enumerate(asst_idx):
        if mi < 2 or k >= len(raw_asst):
            continue
        u = raw_asst[k].get("usage") or {}
        ref = int(u.get("input", 0) or 0) + int(u.get("cacheRead", 0) or 0)
        if ref <= 0:
            ref = int(sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs[:mi]) / 3.5)
        if not (min_tokens <= ref <= max_tokens):
            continue
        parts = raw_asst[k].get("content") if isinstance(raw_asst[k].get("content"), list) else []
        think_chars = sum(len(p.get("thinking", "")) for p in parts if isinstance(p, dict) and p.get("type") == "thinking")
        prefix = msgs[:mi]
        digest = hashlib.sha1(json.dumps(prefix, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        out.append(PrefixExample(
            example_id=f"{task}:{digest}", task=task, source=source, turn_idx=k, split=task_split(task),
            messages=prefix, tools=tools, prompt_tokens_ref=ref, orig_out_tokens=int(u.get("output", 0) or 0),
            orig_reasoning_tokens=int(u.get("reasoning", 0) or 0), orig_think_chars=think_chars,
        ))
    return out


def task_of_dir(dirname: str) -> str:
    return dirname.split("__")[0]


def collect(roots: Iterable[str | Path], force_heldout_tasks: Iterable[str] = (), **kw: Any) -> list[PrefixExample]:
    """Collect prefixes from all `pi.jsonl` under `roots`. Tasks in `force_heldout_tasks` (e.g. the evaluation
    tasks) are always `heldout`, so training can never see the tasks we later evaluate on."""
    forced = set(force_heldout_tasks)
    out: list[PrefixExample] = []
    for root in roots:
        for p in sorted(Path(root).rglob("pi.jsonl")):
            d = p.parent.name
            exs = session_examples(p, task_of_dir(d), f"{Path(root).name}/{d}", **kw)
            for e in exs:
                if e.task in forced:
                    e.split = "heldout"
            out.extend(exs)
    return out


def select_examples(
    cands: list[PrefixExample],
    n_total: int = 1000,
    bins: tuple[tuple[int, int, int], ...] = DEFAULT_BINS,
    per_task_cap: int = 25,
    seed: int = 42,
) -> list[PrefixExample]:
    """Stratified, deduplicated selection. Quotas are scaled to `n_total`; unused quota flows to the other bins."""
    import random

    rng = random.Random(seed)
    seen: set[str] = set()
    uniq = []
    for e in cands:
        if e.example_id not in seen:
            seen.add(e.example_id)
            uniq.append(e)
    rng.shuffle(uniq)
    scale = n_total / max(1, sum(q for _, _, q in bins))
    quotas = [max(1, round(q * scale)) for _, _, q in bins]
    per_task: dict[str, int] = {}
    chosen: list[PrefixExample] = []
    left: list[PrefixExample] = []
    for (lo, hi, _), quota in zip(bins, quotas):
        pool = [e for e in uniq if lo <= e.prompt_tokens_ref < hi]
        got = 0
        for e in pool:
            if got >= quota:
                left.append(e)
                continue
            if per_task.get(e.task, 0) >= per_task_cap:
                left.append(e)
                continue
            chosen.append(e)
            per_task[e.task] = per_task.get(e.task, 0) + 1
            got += 1
    for e in left:  # fill remaining slots from unused candidates
        if len(chosen) >= n_total:
            break
        if per_task.get(e.task, 0) < per_task_cap:
            chosen.append(e)
            per_task[e.task] = per_task.get(e.task, 0) + 1
    chosen.sort(key=lambda e: (e.split, e.task, e.turn_idx))
    return chosen[:n_total]


def write_jsonl(examples: list[PrefixExample], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(e.to_json() + "\n")
    return p
