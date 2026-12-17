#!/usr/bin/env python3
"""Check the LLM backend: authentication, one real controller decision, latency.

  python check_llm.py                      # provider/model from the config (claude_cli + primary model)
  python check_llm.py --model haiku
  python check_llm.py --provider ollama --model llama3.2
"""

from __future__ import annotations

import argparse
import json
import sys

from llm_mtd.conditions import get_condition
from llm_mtd.config import load_config
from llm_mtd.llm.client import LLMClient
from llm_mtd.llm.parser import parse_decision
from llm_mtd.llm.prompts import SYSTEM_PROMPT, output_schema, user_prompt
from llm_mtd.simulation import Simulation


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles (cp1252)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--trigger", action="store_true", help="test a library-trigger prompt (promote/demote)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    provider = args.provider or cfg["llm"]["provider"]
    model = args.model or cfg["llm"]["primary_model"]
    client = LLMClient(provider, model, timeout_seconds=float(cfg["llm"]["timeout_seconds"]),
                       effort=str(cfg["llm"].get("effort") or "") if provider == "claude_cli" else "")
    print("preflight:", json.dumps(client.preflight(), indent=1))

    # build a realistic stage summary from a few simulated episodes
    cfg["llm"]["provider"] = "mock"
    sim = Simulation(cfg, get_condition("rule_ctrl"), model, "sc3_dual_path", "A1", 0, 6)
    sim.run()
    from llm_mtd import game
    from llm_mtd.strategies import ATTACK_IDS
    sid = "P1.S2"
    A, B, grid = game.payoff_matrices(sim.security, ATTACK_IDS, sim.dstate.defenses(), sid, sim.klass.pi)
    summary = sim._summary(7, sid, args.trigger, A, B, grid, sim.attacker.p @ B)
    active = [a["id"] for a in summary["active"]]
    pool = [p["id"] for p in summary["pool"]]
    client.json_schema = output_schema(active, pool, args.trigger)
    prompt = user_prompt(summary)
    print(f"prompt: {len(SYSTEM_PROMPT)} + {len(prompt)} characters; active={active} pool={pool}")
    try:
        response = client.complete(SYSTEM_PROMPT, prompt)
    except Exception as error:
        print("CALL FAILED:", error)
        return 1
    print(f"latency: {response.latency_ms / 1000:.2f}s  resolved model: {response.resolved_model}  usage: {response.usage}")
    print("raw answer:", response.raw_text[:1500])
    decision = parse_decision(response.raw_text, active, pool, args.trigger)
    print("parsed:", json.dumps(decision.to_json(), indent=1, default=str))
    print("OK" if decision.sigma else "PARSE PROBLEM: " + decision.error)
    return 0 if decision.sigma else 1


if __name__ == "__main__":
    sys.exit(main())
