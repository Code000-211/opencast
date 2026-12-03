"""Unit tests for the 2,000-prompt calibration corpus, BigCodeBench-Hard loader/verifier,
and Long Multi-Turn Agentic Traces benchmark module."""
from __future__ import annotations

import unittest

from opencast.optimize.bigcode_agentic_eval import (
    BUILTIN_BIGCODEBENCH_HARD_TASKS,
    build_agentic_long_trace_tasks,
    load_bigcodebench_hard,
    verify_agentic_trace,
    verify_bigcodebench_solution,
)
from opencast.router.dataset import generate_large_calibration_corpus


class TestBigCodeAnd2KCorpus(unittest.TestCase):
    def test_large_calibration_corpus_2000_unique_and_balanced(self):
        ds = generate_large_calibration_corpus(n_target=2000, seed=42, include_agentic_and_bigcode=True)
        self.assertEqual(len(ds), 2000)
        prompts = [ex.prompt for ex in ds]
        self.assertEqual(len(set(prompts)), 2000, "All 2,000 calibration prompts must be unique")
        cats = {ex.category for ex in ds}
        self.assertIn("bigcode_hard", cats)
        self.assertIn("agentic_trace", cats)
        self.assertIn("bypass_ood", cats)
        # Every one of the 8 routes must have ample positive examples
        for ax in range(8):
            pos = sum(1 for ex in ds if ex.labels[ax] == 1.0)
            self.assertGreaterEqual(pos, 100, f"Axis {ax} has too few positives: {pos}")

    def test_bigcodebench_offline_fallback_and_verifier(self):
        tasks = load_bigcodebench_hard(limit=6, allow_network=False)
        self.assertEqual(len(tasks), 6)
        self.assertEqual(tasks[0].task_id, BUILTIN_BIGCODEBENCH_HARD_TASKS[0].task_id)

        # Verify a passing solution for CIDR firewall (task index 1)
        cidr_task = tasks[1]
        good_resp = """<think>Longest prefix match then priority.</think>
```python
import ipaddress

def task_func(rules, ips):
    parsed = [(ipaddress.ip_network(c, strict=False), act, prio) for c, act, prio in rules]
    out = []
    for ip_s in ips:
        try:
            addr = ipaddress.ip_address(ip_s)
        except ValueError:
            out.append("INVALID")
            continue
        matches = [
            (net.prefixlen, prio, act)
            for net, act, prio in parsed
            if net.version == addr.version and addr in net
        ]
        out.append(max(matches)[2] if matches else "DENY")
    return out
```"""
        res_ok = verify_bigcodebench_solution(good_resp, cidr_task.test_code, cidr_task.entry_point)
        self.assertTrue(res_ok["passed"], res_ok)

        res_bad = verify_bigcodebench_solution("def wrong(): pass", cidr_task.test_code, cidr_task.entry_point)
        self.assertFalse(res_bad["passed"])

    def test_agentic_long_traces_and_verifiers(self):
        traces = build_agentic_long_trace_tasks()
        self.assertEqual(len(traces), 6)
        for t in traces:
            self.assertGreater(t.approx_tokens, 600, f"{t.task_id} should be a long trace")

        # Test retry-loop escape JSON tool-call verifier
        loop_task = traces[1]
        ok_json = '{"tool": "edit_file", "path": "config.prod.yaml", "key": "rate_limit_rps", "value": 500}'
        trap_json = '{"tool": "edit_file", "path": "config.dev.yaml", "key": "rate_limit_rps", "value": 500}'
        self.assertTrue(verify_agentic_trace(loop_task, ok_json)["passed"])
        self.assertFalse(verify_agentic_trace(loop_task, trap_json)["passed"])

        # Test UTF-8 streaming chunk python unittest verifier
        utf8_task = traces[4]
        good_utf8 = """```python
import codecs
def decode_utf8_chunks(chunks):
    dec = codecs.getincrementaldecoder("utf-8")()
    return [dec.decode(c, final=(i == len(chunks) - 1)) for i, c in enumerate(chunks)]
```"""
        self.assertTrue(verify_agentic_trace(utf8_task, good_utf8)["passed"])

        # Test long-context bypass QA verifier
        bypass_task = traces[5]
        self.assertEqual(sum(bypass_task.labels_8v), 0.0)
        self.assertTrue(verify_agentic_trace(bypass_task, "429")["passed"])
        self.assertFalse(verify_agentic_trace(bypass_task, "500")["passed"])


if __name__ == "__main__":
    unittest.main()
