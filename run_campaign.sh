#!/usr/bin/env bash
cd "$(dirname "$0")"
unset ANTHROPIC_API_KEY
echo "start $(date)  python=$(command -v python)"
for exp in main models ablation long; do
  python -u run_experiments.py --experiment "$exp" --workers 4
done
# second pass: re-runs only what failed in the first pass
python -u run_experiments.py --all --workers 4
python -u evaluate.py
echo "CAMPAIGN FINISHED $(date)"
