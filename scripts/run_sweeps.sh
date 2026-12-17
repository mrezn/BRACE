#!/usr/bin/env bash
# Bounded-adaptation sweeps (lambda, trust region eps_q, mutation budget mu_max) + full report + archive.
# Activate the Python env and export CLAUDE_CODE_OAUTH_TOKEN first, then (survives logout):
#   mkdir -p logs && nohup setsid bash scripts/run_sweeps.sh > logs/sweeps.log 2>&1 < /dev/null &
# Options: WORKERS=6 bash scripts/run_sweeps.sh      (more parallel Claude calls; reaches usage limits sooner)
cd "$(dirname "$0")/.."
unset ANTHROPIC_API_KEY || true
echo "start $(date)  python=$(command -v python)"
EXPS="-e sweep_lambda -e sweep_trust -e sweep_mutation"
python -u run_experiments.py $EXPS --workers "${WORKERS:-4}" "$@"
# second pass: retries only runs that failed (finished runs are skipped)
python -u run_experiments.py $EXPS --workers "${WORKERS:-4}" --skip-preflight "$@"
python -u evaluate.py "$@"
python -u scripts/make_extra_tables.py results
tar -czf llm_mtd_mutate_results_v2.tgz results logs
echo "SWEEPS FINISHED $(date)"
