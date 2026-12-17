#!/usr/bin/env bash
# Full campaign on Linux / WSL / a compute node. Activate the Python env first, then either
#   bash scripts/run_all.sh                       (foreground)
#   mkdir -p logs && nohup setsid bash scripts/run_all.sh > logs/campaign.log 2>&1 < /dev/null &   (survives logout)
# Extra args are passed to run_experiments.py / evaluate.py, e.g. --config configs/budget.yaml
cd "$(dirname "$0")/.."
[ -f ~/.llm_mtd_claude.env ] && source ~/.llm_mtd_claude.env
unset ANTHROPIC_API_KEY || true
echo "start $(date)  python=$(command -v python)"
for exp in main models ablation long; do
  python -u run_experiments.py --experiment "$exp" --workers "${WORKERS:-4}" "$@"   # no 'set -e': one failed run must not stop the chain
done
# second pass: re-runs only what failed in the first pass (finished runs are skipped)
python -u run_experiments.py --all --workers "${WORKERS:-4}" "$@"
python -u evaluate.py "$@"
echo "CAMPAIGN FINISHED $(date)"
