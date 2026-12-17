#!/usr/bin/env python3
"""Test double for the Claude Code CLI (``claude -p``) used by the tests and the dry runs.

It mimics the JSON envelope of ``claude -p --output-format json`` and answers the
controller prompt with the rule policy, so the full claude_cli code path
(subprocess, flags, JSON schema, envelope parsing, caching) is exercised without
network access. Behaviour switches (env FAKE_CLAUDE_MODE):
  ok (default) | text (answer in "result" text instead of structured_output) |
  garbage (non-JSON answer) | error (is_error envelope) | auth (authentication error)
"""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> int:
    args = sys.argv[1:]
    if args[:2] == ["auth", "status"]:
        print(json.dumps({"loggedIn": True, "authMethod": "oauth_token"}))
        return 0
    if "--version" in args:
        print("0.0.0-fake (Claude Code)")
        return 0
    model = args[args.index("--model") + 1] if "--model" in args else "sonnet"
    schema = json.loads(args[args.index("--json-schema") + 1]) if "--json-schema" in args else None
    prompt = sys.stdin.read()
    mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
    if mode == "auth":
        print(json.dumps({"type": "result", "subtype": "error", "is_error": True, "result": "Invalid API key · Please run /login"}))
        return 1
    if mode == "error":
        print(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "boom"}))
        return 1
    if mode == "garbage":
        print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "I cannot decide."}))
        return 0
    from llm_mtd.llm.rule_policy import rule_decision

    record = None
    for line in reversed(prompt.splitlines()):
        line = line.strip()
        if line.startswith("{") and '"active"' in line:
            record = json.loads(line)
            break
    if record is None:
        print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "{}"}))
        return 0
    d = rule_decision(record)
    answer = {
        "context_tags": d.tags,
        "macro_policy": [{"strategy": k, "weight": round(v, 4)} for k, v in (d.sigma or {}).items()],
        "mutation": [{"from": a, "to": b, "rate": r} for (a, b), r in d.mutation.items()],
        "promote": d.promote or "none",
        "demote": d.demote or "none",
        "rationale": "fake-claude: " + d.rationale,
    }
    if record.get("theta_mutation_enabled") and record.get("trigger"):
        base = record["active"][0]["id"]
        answer["theta_mutation"] = {"base": base, "changes": {"a_r": 0.45}}
    time.sleep(float(os.environ.get("FAKE_CLAUDE_DELAY", "0")))
    envelope = {"type": "result", "subtype": "success", "is_error": False, "duration_ms": 12, "duration_api_ms": 10,
                "num_turns": 1, "total_cost_usd": 0.0, "usage": {"input_tokens": len(prompt) // 4, "output_tokens": 120},
                "modelUsage": {f"claude-fake-{model}": {"inputTokens": len(prompt) // 4}}}
    if schema is not None and mode == "ok":
        envelope["structured_output"] = answer
        envelope["result"] = ""
    else:
        envelope["result"] = "Here is the decision:\n```json\n" + json.dumps(answer) + "\n```"
    print(json.dumps(envelope))
    return 0


if __name__ == "__main__":
    sys.exit(main())
