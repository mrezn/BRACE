#!/usr/bin/env python3
"""Build all figures and tables of the evaluation section from finished runs.

  python evaluate.py                         # everything that has been run, into results/report/
  python evaluate.py --results results --experiments main models
  python evaluate.py --focus-scenario sc3_dual_path    # main figures for one scenario only
"""

from __future__ import annotations

import argparse
import sys

from llm_mtd.analysis.report import Report
from llm_mtd.config import load_config


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles (cp1252)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", "-c", default=None)
    ap.add_argument("--set", "-s", action="append", default=[])
    ap.add_argument("--results", default=None, help="results directory (default: results_dir of the config)")
    ap.add_argument("--experiments", nargs="*", default=None)
    ap.add_argument("--focus-scenario", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    report = Report(cfg, args.results or cfg["results_dir"], args.focus_scenario)
    path = report.build(args.experiments)
    print(f"[report] written: {path.parent}")
    print(path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
