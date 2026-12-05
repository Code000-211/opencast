# Copy of tb21-pilot/run_tb21_full.py. Env: TB21_THINKING (pi level, default high); TB21_HIGH_MAPS_TO (provider value sent for
# pi level "high", e.g. xhigh: qwen3.8 templates take only low/medium/xhigh and pi cannot send xhigh for custom models).
"""Full Terminal-Bench 2.1 (all 89 official tasks) Podman A/B runner for microPi / pi-bolt on Radiance.

Features:
- Reads every task's official `task.toml` for `docker_image`, `agent.timeout_sec`, and `verifier.timeout_sec`
  (with configurable cap/override).
- Supports resumable runs (`--resume`): skips `(task, model)` pairs already recorded in `results.jsonl`.
- Runs one arm at a time or interleaved (`--models local/hy4-flash local/hy4-flash:opt4`), with configurable
  parallel container workers (`--parallel`).
- Captures rich per-task diagnostics: solved, reward, wall_s, timed_out, turns, tool_calls, tool_errors,
  input/cache_read/output tokens, think_chars, zero_think_turns (turns where think <= 20 chars),
  api_error, and verifier_tail.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid
from pathlib import Path

HARNESS_HOST_DIR = "/root/.pi-bolt/pi-bolt-linux-x64"
TB21_TASKS_DIR = Path("/root/.gemini/antigravity-cli/scratch/tb21-pilot/tb21/tasks")


def load_all_tasks() -> list[dict]:
    tasks = []
    for p in sorted(TB21_TASKS_DIR.iterdir()):
        if not p.is_dir() or not (p / "instruction.md").exists():
            continue
        meta = tomllib.loads((p / "task.toml").read_text(encoding="utf-8"))
        env = meta.get("environment", {})
        ag = meta.get("agent", {})
        ver = meta.get("verifier", {})
        m = meta.get("metadata", {})
        tasks.append({
            "task": p.name,
            "docker_image": env.get("docker_image", "").strip(),
            "agent_timeout_s": int(float(ag.get("timeout_sec", 900))),
            "verifier_timeout_s": int(float(ver.get("timeout_sec", 300))),
            "difficulty": m.get("difficulty", "unknown"),
            "category": m.get("category", "unknown"),
        })
    return tasks


def parse_pi_jsonl(text: str) -> dict:
    turns = tool_calls = tool_errors = inp = cache_read = out = think_chars = 0
    zero_think_turns = 0
    cjk_chars = 0
    tools: dict[str, int] = {}
    last_err = None
    for line in text.splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") != "message_end":
            continue
        msg = ev.get("message") or {}
        role = msg.get("role")
        if role == "assistant":
            turns += 1
            u = msg.get("usage") or {}
            inp += u.get("input", 0) or 0
            cache_read += u.get("cacheRead", 0) or 0
            out += u.get("output", 0) or 0
            if msg.get("errorMessage"):
                last_err = str(msg["errorMessage"])[:240]
            turn_think = 0
            for c in msg.get("content") or []:
                if not isinstance(c, dict):
                    continue
                ctype = c.get("type")
                if ctype == "thinking":
                    th = c.get("thinking") or ""
                    think_chars += len(th)
                    turn_think += len(th)
                elif ctype == "text":
                    tx = c.get("text") or ""
                    cjk_chars += sum(1 for ch in tx if "\u4e00" <= ch <= "\u9fff")
                elif ctype == "toolCall":
                    tool_calls += 1
                    nm = c.get("name", "?")
                    tools[nm] = tools.get(nm, 0) + 1
            if turn_think <= 20:
                zero_think_turns += 1
        elif role == "toolResult" and msg.get("isError"):
            tool_errors += 1
    return {
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tools": tools,
        "input_tokens": inp,
        "cache_read_tokens": cache_read,
        "output_tokens": out,
        "think_chars": think_chars,
        "zero_think_turns": zero_think_turns,
        "cjk_chars": cjk_chars,
        "api_error": last_err,
    }


def qualify_image(img: str) -> str:
    img = img.strip()
    if not img:
        return ""
    first = img.split("/", 1)[0]
    if "." not in first and ":" not in first and first != "localhost":
        return f"docker.io/{img}"
    return img


def ensure_image(task_info: dict) -> str:
    img = qualify_image(task_info["docker_image"])
    if img:
        r = subprocess.run(["podman", "image", "exists", img], capture_output=True)
        if r.returncode == 0:
            return img
        p = subprocess.run(["podman", "pull", "-q", img], capture_output=True, text=True, timeout=600)
        if p.returncode == 0:
            return img
    # Fallback: local pre-built tag if present
    local_img = f"localhost/tb21-{task_info['task']}:latest"
    r = subprocess.run(["podman", "image", "exists", local_img], capture_output=True)
    if r.returncode == 0:
        return local_img
    raise RuntimeError(f"Image unavailable for {task_info['task']}: {img}")


def wait_for_health(port: int, timeout_s: int = 180) -> bool:
    import urllib.request
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def run_one_task(task_info: dict, model: str, port: int, out_dir: Path, max_agent_timeout_s: int, max_verifier_timeout_s: int) -> dict:
    for attempt in range(2):
        rec = _run_one_task_once(task_info, model, port, out_dir, max_agent_timeout_s, max_verifier_timeout_s)
        # If server restarted mid-task (0 output tokens & API connection error), wait for health & retry once!
        if rec["output_tokens"] == 0 and not rec["solved"] and not rec["timed_out"] and attempt == 0:
            if wait_for_health(port, timeout_s=240):
                continue
        return rec
    return rec


def _run_one_task_once(task_info: dict, model: str, port: int, out_dir: Path, max_agent_timeout_s: int, max_verifier_timeout_s: int) -> dict:
    wait_for_health(port, timeout_s=240)
    task = task_info["task"]
    task_dir = TB21_TASKS_DIR / task
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    agent_timeout = min(task_info["agent_timeout_s"], max_agent_timeout_s)
    verifier_timeout = min(task_info["verifier_timeout_s"], max_verifier_timeout_s)

    safe_model = model.replace("/", "_").replace(":", "_")
    cname = f"tb21-{task[:24]}-{safe_model[:16]}-{uuid.uuid4().hex[:6]}"
    run_log_dir = out_dir / f"{task}__{safe_model}"
    run_log_dir.mkdir(parents=True, exist_ok=True)

    try:
        image = ensure_image(task_info)
    except Exception as e:
        return {
            "task": task,
            "model": model,
            "difficulty": task_info["difficulty"],
            "category": task_info["category"],
            "solved": False,
            "reward": 0,
            "wall_s": 0.0,
            "timed_out": False,
            "infra_error": str(e)[:240],
            "turns": 0,
            "tool_calls": 0,
            "tool_errors": 0,
            "tools": {},
            "input_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": 0,
            "think_chars": 0,
            "zero_think_turns": 0,
            "cjk_chars": 0,
            "api_error": None,
            "verifier_tail": "",
        }

    agent_tmp = Path(tempfile.mkdtemp(prefix="tb21-agent-"))
    models_cfg = {
        "providers": {
            "local": {
                "baseUrl": f"http://127.0.0.1:{port}/v1",
                "api": "openai-completions",
                "apiKey": "local-radiance",
                "models": [
                    {
                        "id": model.split("/", 1)[1],
                        "name": model,
                        "reasoning": True,
                        "contextWindow": 32768,
                        "maxTokens": 12288,
                        **({"thinkingLevelMap": {"high": os.environ["TB21_HIGH_MAPS_TO"]}}
                           if os.environ.get("TB21_HIGH_MAPS_TO") else {}),
                    }
                ],
            }
        }
    }
    (agent_tmp / "models.json").write_text(json.dumps(models_cfg, indent=2), encoding="utf-8")

    timed_out = False
    wall = 0.0
    stdout_text = ""
    stderr_text = ""
    reward = 0
    verifier_tail = ""
    infra_error = None

    try:
        subprocess.run(
            [
                "podman", "run", "-d", "--name", cname,
                "--network=host",
                "-v", f"{HARNESS_HOST_DIR}:/opt/pi-harness:ro",
                "-v", f"{agent_tmp}:/opt/pi-agent",
                image, "sleep", "infinity",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )

        instr_file = agent_tmp / "instruction.txt"
        instr_file.write_text(instruction, encoding="utf-8")
        subprocess.run(["podman", "cp", str(instr_file), f"{cname}:/tmp/tb21_instruction.txt"], check=True, capture_output=True, timeout=60)

        # Ensure /opt/pi-harness/pi works even in minimal containers (e.g. missing bash? fallback to sh)
        has_bash = subprocess.run(["podman", "exec", cname, "which", "bash"], capture_output=True).returncode == 0
        shell_bin = "bash" if has_bash else "sh"

        agent_cmd = (
            'PI_CODING_AGENT_DIR=/opt/pi-agent /opt/pi-harness/pi '
            f'--mode json --no-session -ne -ns -np -nc --no-mcp --thinking {os.environ.get("TB21_THINKING", "high")} '
            f'--model {shlex.quote(model)} -- "$(cat /tmp/tb21_instruction.txt)" '
            '| grep --line-buffered -v \'"type":"message_update"\''
        )

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                ["podman", "exec", cname, shell_bin, "-c", agent_cmd],
                capture_output=True,
                text=True,
                timeout=agent_timeout,
            )
            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""
        except subprocess.TimeoutExpired as e:
            timed_out = True
            stdout_text = (e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            stderr_text = (e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
        wall = round(time.monotonic() - t0, 2)

        (run_log_dir / "pi.jsonl").write_text(stdout_text, encoding="utf-8")
        (run_log_dir / "pi.stderr").write_text(stderr_text, encoding="utf-8")

        subprocess.run(["podman", "exec", cname, "rm", "-f", "/tmp/tb21_instruction.txt"], capture_output=True, timeout=30)
        subprocess.run(["podman", "exec", cname, "mkdir", "-p", "/logs/verifier"], check=True, capture_output=True, timeout=30)
        subprocess.run(["podman", "cp", str(task_dir / "tests"), f"{cname}:/tests"], check=True, capture_output=True, timeout=60)

        try:
            vproc = subprocess.run(
                ["podman", "exec", cname, shell_bin, "/tests/test.sh"],
                capture_output=True,
                text=True,
                timeout=verifier_timeout,
            )
            v_out = (vproc.stdout or "") + "\n" + (vproc.stderr or "")
            v_rc = vproc.returncode
        except subprocess.TimeoutExpired as e:
            v_out = f"VERIFIER_TIMEOUT_{verifier_timeout}s\n" + (e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            v_rc = 124
        (run_log_dir / "verifier.log").write_text(v_out, encoding="utf-8")
        verifier_tail = v_out[-1200:]

        rproc = subprocess.run(
            ["podman", "exec", cname, "cat", "/logs/verifier/reward.txt"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if rproc.returncode == 0 and rproc.stdout.strip():
            try:
                reward = int(float(rproc.stdout.strip()))
            except ValueError:
                reward = 1 if v_rc == 0 else 0
        else:
            reward = 1 if v_rc == 0 else 0
    except Exception as e:
        infra_error = str(e)[:240]
    finally:
        subprocess.run(["podman", "rm", "-f", cname], capture_output=True, timeout=60)
        subprocess.run(["rm", "-rf", str(agent_tmp)], capture_output=True)

    stats = parse_pi_jsonl(stdout_text)
    return {
        "task": task,
        "model": model,
        "difficulty": task_info["difficulty"],
        "category": task_info["category"],
        "solved": bool(reward >= 1),
        "reward": reward,
        "wall_s": wall,
        "timed_out": timed_out,
        "infra_error": infra_error,
        **stats,
        "verifier_tail": verifier_tail,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--max-agent-timeout", type=int, default=600)
    ap.add_argument("--max-verifier-timeout", type=int, default=300)
    ap.add_argument("--models", nargs="+", default=["local/hy4-flash", "local/hy4-flash:opt4"])
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"

    all_tasks = load_all_tasks()
    if args.tasks:
        want = set(args.tasks)
        all_tasks = [t for t in all_tasks if t["task"] in want]

    existing: dict[tuple[str, str], dict] = {}
    if args.resume and results_file.exists():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                existing[(rec["task"], rec["model"])] = rec
            except Exception:
                pass
    elif results_file.exists():
        results_file.unlink()

    jobs = [(t, m) for t in all_tasks for m in args.models if (t["task"], m) not in existing]
    print(f"[TB2.1] Tasks={len(all_tasks)} Models={args.models} AlreadyDone={len(existing)} Remaining={len(jobs)} Parallel={args.parallel}", flush=True)

    results = list(existing.values())
    lock = threading.Lock()
    t_start = time.monotonic()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futs = [
            pool.submit(run_one_task, t, m, args.port, out_dir, args.max_agent_timeout, args.max_verifier_timeout)
            for t, m in jobs
        ]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            rec = fut.result()
            with lock:
                results.append(rec)
                with results_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            status = "PASS" if rec["solved"] else ("INFRA" if rec.get("infra_error") else ("TIMEOUT" if rec["timed_out"] else "FAIL"))
            print(
                f"[{done:3d}/{len(jobs)}] ({time.monotonic()-t_start:6.0f}s) {rec['model']:22s} {rec['task']:32s} "
                f"{status:7s} wall={rec['wall_s']:5.1f}s turns={rec['turns']:2d} "
                f"out={rec['output_tokens']:5d} th_ch={rec['think_chars']:6d} zth={rec['zero_think_turns']:2d} "
                f"cjk={rec['cjk_chars']} errs={rec['tool_errors']}",
                flush=True,
            )

    summary = {"models": {}}
    print("\n================ TB2.1 SUMMARY ================", flush=True)
    for m in args.models:
        rs = [r for r in results if r["model"] == m]
        ok = sum(r["solved"] for r in rs)
        to = sum(r["timed_out"] for r in rs)
        inf = sum(bool(r.get("infra_error")) for r in rs)
        w = round(sum(r["wall_s"] for r in rs), 1)
        ot = sum(r["output_tokens"] for r in rs)
        tc = sum(r["think_chars"] for r in rs)
        tu = sum(r["turns"] for r in rs)
        zth = sum(r["zero_think_turns"] for r in rs)
        cjk = sum(r["cjk_chars"] for r in rs)
        errs = sum(r["tool_errors"] for r in rs)
        pct = round(100.0 * ok / len(rs), 2) if rs else 0.0
        summary["models"][m] = {
            "solved": ok, "total": len(rs), "pass_pct": pct, "timeouts": to, "infra_errors": inf,
            "sum_wall_s": w, "sum_turns": tu, "sum_out_tok": ot, "sum_think_chars": tc,
            "zero_think_turns": zth, "cjk_chars": cjk, "tool_errors": errs,
        }
        print(
            f"{m:22s} | solved={ok:2d}/{len(rs)} ({pct:5.1f}%) | to={to:2d} infra={inf} | "
            f"wall={w:7.1f}s | turns={tu:4d} | out={ot:7d} | th_ch={tc:8d} | zth={zth:3d} | cjk={cjk} | errs={errs}",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
