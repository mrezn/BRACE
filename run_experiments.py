#!/usr/bin/env python3
"""Run the LLM-MTD simulation experiments.

Examples
  python run_experiments.py --experiment main                     # Figs 4-8, 11, 12, Tables 3, 5
  python run_experiments.py --experiment models                   # Tables 4, 6 (haiku vs sonnet)
  python run_experiments.py --experiment ablation                 # baselines + ablations
  python run_experiments.py --experiment long                     # Figs 9, 10 (500 episodes)
  python run_experiments.py --all                                 # main + models + ablation + long
  python run_experiments.py --all --set llm.provider=mock         # dry run without any LLM call
  python run_experiments.py --experiment main --trials 1 --episodes 30   # quick trial

Finished runs are never recomputed: re-running the same command resumes.
"""

from __future__ import annotations

import argparse
import sys

from llm_mtd.config import load_config
from llm_mtd.conditions import get_condition
from llm_mtd.llm.client import LLMClient
from llm_mtd.runner import expand, run_experiments, run_stem

DEFAULT_ALL = ["main", "models", "ablation", "long"]


def preflight(cfg: dict, experiments: list[str]) -> bool:
    if cfg["llm"]["provider"] == "mock":
        return True
    models = set()
    for exp in experiments:
        for spec in expand(cfg, exp):
            if get_condition(spec.condition).uses_llm:
                models.add(spec.model)
    ok = True
    for model in sorted(models):
        client = LLMClient(cfg["llm"]["provider"], model, timeout_seconds=float(cfg["llm"]["timeout_seconds"]),
                           max_retries=1)
        result = client.preflight()
        print(f"[preflight] {model}: {result}")
        if result.get("ok"):
            try:   # one real call, so that a broken login cannot silently produce runs without the LLM
                response = client.complete('Reply with the JSON object {"ok": true} and nothing else.', "ping")
                print(f"[preflight] {model}: test call ok in {response.latency_ms / 1000:.1f}s "
                      f"(resolved model: {response.resolved_model})")
            except Exception as error:
                print(f"[preflight] {model}: test call FAILED: {error}")
                result["ok"] = False
        ok = ok and bool(result.get("ok"))
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles (cp1252)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", "-e", action="append", default=[], help="experiment name (repeatable)")
    ap.add_argument("--all", action="store_true", help=f"run {DEFAULT_ALL}")
    ap.add_argument("--config", "-c", default=None, help="YAML file merged over configs/default.yaml")
    ap.add_argument("--set", "-s", action="append", default=[], help="override, e.g. --set controller.lambda=0.5")
    ap.add_argument("--workers", "-w", type=int, default=None)
    ap.add_argument("--trials", type=int, default=None, help="override the number of trials")
    ap.add_argument("--episodes", type=int, default=None, help="override the number of episodes")
    ap.add_argument("--classes", nargs="*", default=None, help="restrict attacker classes, e.g. A1 A3")
    ap.add_argument("--scenarios", nargs="*", default=None, help="restrict scenarios")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only list the runs")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    experiments = (DEFAULT_ALL if args.all else []) + args.experiment
    if not experiments:
        ap.error("give --experiment NAME or --all")
    if args.dry_run:
        unique: dict[str, object] = {}
        for exp in experiments:
            specs = expand(cfg, exp, trials=args.trials, episodes=args.episodes, classes=args.classes, scenarios=args.scenarios)
            llm_runs = sum(get_condition(s.condition).uses_llm for s in specs)
            print(f"{exp}: {len(specs)} runs, {llm_runs} with the LLM")
            for s in specs:
                unique[run_stem(cfg, s)] = s
        decisions = sum(s.episodes for s in unique.values() if get_condition(s.condition).uses_llm)
        every = max(int(cfg["llm"].get("call_every", 1)), 1)
        estimate = decisions * 0.65 / every if cfg["llm"]["provider"] != "mock" else 0
        print(f"unique runs: {len(unique)}; LLM decisions: {decisions}; estimated real LLM calls: ~{estimate:.0f} "
              f"(assumes ~35% cache hits; call_every={every})")
        return 0
    if not args.skip_preflight and not preflight(cfg, experiments):
        print("[preflight] failed; fix the LLM setup (see RUN_GUIDE.md) or use --set llm.provider=mock", file=sys.stderr)
        return 2
    summary = run_experiments(cfg, experiments, workers=args.workers, trials=args.trials, episodes=args.episodes,
                              classes=args.classes, scenarios=args.scenarios)
    return 0 if summary.get("error", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
