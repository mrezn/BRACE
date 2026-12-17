# Run guide: from installation to the evaluation section

Everything runs from the project folder (`LLM_MTD_Mutate`). Commands are given for **Windows PowerShell** and for
**Linux / WSL / a compute node** (bash). Python ≥ 3.9.

> **Status.** The code was tested with the unit tests, a full dry run with the scripted controller
> (`llm.provider=mock`) and with a test double of the Claude CLI (`tests/fake_claude.py`).
> Real Claude calls can only run on your machine with your token, so **no number in `results_mock/` is a paper
> result**. Run steps 4-6 to produce the real ones.

---

## 1. Python environment

PowerShell (Anaconda prompt):

```powershell
cd C:\Users\reza\Desktop\najafi\PHD\MTD\LLM_MTD_Mutate
conda create -n llmmtd python=3.11 -y
conda activate llmmtd
pip install -r requirements.txt
```

bash:

```bash
cd ~/LLM_MTD_Mutate
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Tests and a dry run (no LLM, about 1 minute)

```powershell
python -m pytest
python run_experiments.py --all --set llm.provider=mock --set results_dir=results_mock
python evaluate.py --results results_mock --set llm.provider=mock
```

`results_mock/report/` then contains every figure and table, produced with the **scripted** controller instead of
the LLM. Use it to check that the pipeline works on your machine and to see the layout of the outputs.

## 3. Claude Code and the OAuth token (same mechanism as LLM_MTD_AUG_IP_HOP)

1. Install the Claude Code CLI.
   * Windows (PowerShell): `irm https://claude.ai/install.ps1 | iex`
     (or `npm install -g @anthropic-ai/claude-code`). Native Windows may also need Git for Windows.
   * Linux: `curl -fsSL https://claude.ai/install.sh | bash` (or the npm command).
   * Check: `claude --version`.
2. Create a long-lived token (needs a browser and a Pro/Max/Team/Enterprise plan; you can do this on any machine):
   `claude setup-token`
3. Store it.
   * PowerShell, current window: `$env:CLAUDE_CODE_OAUTH_TOKEN = "sk-ant-oat01-..."`
     Permanently: `setx CLAUDE_CODE_OAUTH_TOKEN "sk-ant-oat01-..."` and open a new window.
   * bash: add `export CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-...` to `~/.llm_mtd_claude.env`, `chmod 600` it and
     `source` it (as in `DEPLOY_JOURNAL_RUNS.md` of LLM_MTD_AUG_IP_HOP).
4. Make sure `ANTHROPIC_API_KEY` is **not** set (it outranks the token in `-p` mode; the code also removes it from
   the subprocess environment). Do not use `--bare`.
5. Check: `claude auth status` should report `"authMethod": "oauth_token"`.
6. Test one real controller decision:

   ```powershell
   python check_llm.py --model haiku
   python check_llm.py --model sonnet --trigger      # a library-trigger prompt (promote / demote)
   ```

   It prints the latency, the resolved model ID, the raw answer and the parsed decision, and ends with `OK`.

Notes

* If `claude` is not on the PATH of the Python process, set `CLAUDE_CLI_PATH` to the full path
  (e.g. `C:\Users\reza\.local\bin\claude.exe`).
* Each call is a fresh `claude -p` subprocess in an empty temporary folder, with tools disabled and no session
  persistence; the system prompt is passed with `--system-prompt-file` and the record on stdin. With an npm
  `claude.cmd` wrapper on Windows the JSON schema is put into the prompt instead of `--json-schema`.
* Usage limits: when the subscription limit is reached the client waits (up to 3 h, `llm.rate_limit_max_wait_seconds`)
  and retries. If you stop the run, just start the same command again: finished runs are kept and answers are cached.
* Other backends: `--set llm.provider=ollama --set llm.primary_model=llama3.2` (local Ollama, as in the first paper
  version) or `--set llm.provider=anthropic` (API key, `pip install anthropic`).

## 4. How many calls? (plan before you start)

```powershell
python run_experiments.py --all --dry-run
python run_experiments.py --all --config configs/budget.yaml --dry-run
```

| Profile | Unique runs | LLM decisions | Estimated real Claude calls |
|---|---|---|---|
| `default.yaml` (5 trials everywhere, LLM every episode) | 544 | 32,000 | ~21,000 |
| `budget.yaml` (LLM every 2nd episode, coarser cache, 3 trials for models/ablation) | 352 | 22,400 | ~7,000 or fewer |

The estimate assumes ~35% cache hits (measured with the test double). Answers are cached in
`results/llm_cache.sqlite` by a discretised state, and every LLM-using run reuses them. To spend fewer calls:
run `main` + `models` first, use `--config configs/budget.yaml`, or set `--set llm.primary_model=haiku` for the
ablation. Use the same settings for all experiments that go into one table.

## 5. Run the experiments

Before any run that uses the LLM, `run_experiments.py` checks the login and makes one real test call per model
(skip with `--skip-preflight`). Use a terminal that stays open (tmux / screen on Linux). Start with a short trial:

```powershell
python run_experiments.py --experiment main --trials 1 --episodes 30 --classes A1 --workers 2
python evaluate.py --experiments main
```

Then the real campaign, one experiment at a time (each is resumable):

```powershell
python run_experiments.py --experiment main     --workers 4     # Figs 4-8, 11, 12; Tables 3, 5, 9, 10
python run_experiments.py --experiment models   --workers 4     # Table 4, Table 6, Fig 14 (haiku vs sonnet)
python run_experiments.py --experiment ablation --workers 4     # Table 7, Fig 13, Fig 15
python run_experiments.py --experiment long     --workers 4     # Figs 9, 10 (500 episodes)
# optional
python run_experiments.py --experiment sensitivity --workers 4  # lambda sweep, Fig 16, Table 8
python run_experiments.py --experiment extension   --workers 4  # LLM theta-mutation extension
```

`--workers` is the number of runs in parallel, i.e. parallel `claude -p` processes. 4 is a safe start; more is
faster but reaches the usage limit sooner. Any setting can be overridden with `--set key.path=value`
(e.g. `--set controller.lambda=0.5`); a changed setting gets its own run files (the file name ends with a
fingerprint of the settings), so results from different settings never mix.

## 6. Build the figures and tables

```powershell
python evaluate.py
```

Output in `results/report/`:

| File | Paper item |
|---|---|
| `figures/fig04_active_pool_size` | Fig. 4 active-set and pool size |
| `figures/fig05_defender_mixture` | Fig. 5 q̄(k) per strategy |
| `figures/fig06_attacker_mixture` | Fig. 6 attacker p(k) and entry-path shares (dual-path scenario) |
| `figures/fig07_sal_sap`, `fig08_utilities` | Fig. 7, Fig. 8 |
| `figures/fig09_lateral_spread_payoffs`, `fig10_costs` | Fig. 9, Fig. 10 (long run) |
| `figures/fig11_salcum_by_class`, `fig12_sal_vs_ac` | Fig. 11, Fig. 12 |
| `figures/fig13_ablation`, `fig14_llm_latency`, `fig15_promotions`, `fig16_sensitivity_lambda` | new |
| `tables/table2_attacker_classes` … `table6_action_mix` | Tables 2-6 |
| `tables/table7_ablation`, `table7_ablation_tests` | new: baselines, ablations, paired tests |
| `tables/table9_llm_context_tags`, `table10_llm_promotions`, `table_main_by_scenario_class` | new: what the LLM did |
| `SUMMARY.md`, `key_numbers.json` | numbers quoted in the text (E[SAL], P95, ξ, λ̂, overrides, ...) |

Every figure has a `.csv` with the plotted data (pgfplots) and every table a `.tex`.

## 6b. Bounded-adaptation sweeps (lambda, trust region, mutation budget)

Three one-parameter sweeps on the dual-path scenario (A1-A4, 3 trials, 100 episodes, primary model). The default
value of each sweep reuses the existing main / ablation runs.

| Experiment | Parameter | Values | Conditions |
|---|---|---|---|
| `sweep_lambda` | `controller.lambda` (Eq. 23) | 0, 0.15, 0.30, 0.50, 0.75, 1.0 | llm_mtd |
| `sweep_trust` | `controller.epsilon_q` (Eq. 31) | 0.05, 0.15, 0.30, 0.60, 1.0, 2.0 (2.0 = no trust region) | llm_mtd |
| `sweep_mutation` | `controller.mutation_max` (Eq. 27) | 0, 0.05, 0.10, 0.20, 0.35, 0.50 (0 = no mutation) | llm_mtd, llm_mtd_noexp |

About 240 new runs (≈ 24,000 decisions, ≈ 15,000 Claude calls, ≈ 4-5 h with Sonnet and 4 workers):

```bash
mkdir -p logs && nohup setsid bash scripts/run_sweeps.sh > logs/sweeps.log 2>&1 < /dev/null &
tail -f logs/sweeps.log        # first line: "runs=264 pending=240" (24 default runs are reused)
```

New outputs in `results/report/`:

| File | Content |
|---|---|
| `tables/table11_sweep_<param>.csv/.tex` | SAL, U_D, DC, NC, ξ, success, mutation mass, λ̂, policy shift, promotions per value (mean ± 95% CI) |
| `tables/table11_sweep_<param>_tests.csv/.tex` | paired Wilcoxon vs the default value (Holm) and Spearman trend |
| `tables/table11_sweep_<param>_numeric.csv` | numeric means/CI for your own plots |
| `figures/fig16_sweep_<param>` | metric-vs-parameter panels |
| `tables/table12_bounded_guarantees` | every controller bound with its limit and the observed worst case |
| `tables/table13_cost_efficiency` | cost/risk/QoS vs static MTD, Pareto optimality, adaptation yield |
| `figures/fig17_cost_risk_frontier` | DC vs SAL of all conditions and sweep settings with the Pareto front |
| `SUMMARY.md` | a verdict per sweep (e.g. whether any mutation budget beats μ_max = 0) |

## 7. What to report in the paper

* The LLM model and resolved model IDs (Table 4 "resolved model"; see `results/runs/*.calls.jsonl.gz`), the provider
  (Claude Code CLI with OAuth), `claude -p` has no temperature setting, and the cache (discretised state key,
  hit rate from Table 4).
* The modelling choices listed in README.md ("Choices the paper leaves open").
* Statistics: per-run means, paired over common random numbers, Wilcoxon signed-rank with Holm correction and
  bootstrap 95% CIs (Table 7 tests).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `[preflight] failed` / `claude CLI not found` | install Claude Code or set `CLAUDE_CLI_PATH` |
| `authMethod` is not `oauth_token` | set `CLAUDE_CODE_OAUTH_TOKEN`, unset `ANTHROPIC_API_KEY` |
| `Claude CLI authentication failed` | token expired or wrong: run `claude setup-token` again |
| `[llm] failure #...` lines | the run continues with q̄ = q for that episode (no LLM influence); the failure rate is in Table 4. After 10 consecutive failures (or an authentication error) the run is aborted, not saved, and retried by the next invocation |
| many errors `unknown option` | old CLI: unsupported flags are dropped automatically; update with `claude update` |
| `UnicodeEncodeError` on Windows | use Windows Terminal, or `set PYTHONIOENCODING=utf-8` |
| want to recompute a run | delete its files in `results/runs/` (the `.csv.gz` marks a finished run) |
