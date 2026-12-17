# LLM-MTD with a dynamic defender strategy space (simulation)

Python simulation of the paper *"LLM-MTD: LLM-Driven Evolutionary Moving Target Defense for Edge-cloud"*: an
evolutionary game between an adaptive attacker population and a moving-target defender on a four-layer
edge-cloud system, where an LLM acts as a **bounded high-level controller** that

1. shapes the defender's mixed strategy (macro policy σ_LLM, blended with weight λ, Eq. 23),
2. **expands** the active strategy set by promoting strategies from a dormant library pool (and demoting weak ones),
3. **mutates** the population through a state-dependent mutation matrix M_k (Eqs. 27-28),

all under bounded controllability (trust region, row-bounded mutation, active-set budget, feasible set Ω(S_k); Eqs. 30-32).

The LLM is **Claude through your subscription OAuth token** (`claude -p` + `CLAUDE_CODE_OAUTH_TOKEN`), the same
mechanism as `LLM_MTD_AUG_IP_HOP`. Ollama (e.g. `llama3.2`) and the Anthropic API are also supported.

> Step-by-step instructions (Windows and Linux, Claude login, commands, costs): **[RUN_GUIDE.md](RUN_GUIDE.md)**.

```text
python -m pytest                                              # unit + pipeline tests, no network
python run_experiments.py --all --set llm.provider=mock --set results_dir=results_mock   # dry run, ~1 min
python evaluate.py --results results_mock --set llm.provider=mock
python check_llm.py --model haiku                             # one real Claude decision
python run_experiments.py --all                               # the real experiments (resumable)
python evaluate.py                                            # figures + tables -> results/report/
```

## Project layout

| Path | Content |
|---|---|
| `configs/default.yaml` | **every parameter** (paper values tagged `# paper`, calibration values `# model`), experiments |
| `configs/budget.yaml` | profile with ~3× fewer Claude calls |
| `llm_mtd/environment/topology.py` | 24-node, 4-layer topology (Fig. 2), R_e(t), b_i(t), simple paths, ξ_z, ξ_total, reachability |
| `llm_mtd/environment/security.py` | β_y, θ_xy, SAL, SAP, AC, G_p, DC = ASSC+NC+AIC, R_α, U_A, U_D (Eqs. 5-14) |
| `llm_mtd/strategies.py` | attacker strategies GA1-GA3, attack paths P1/P2 with states S1/S2 (Fig. 3), defender library GD1-GD8 with θ_Dj (Eq. 19) |
| `llm_mtd/attacker.py` | adaptive attacker population + entry-path mixture, classes A1-A4 (Table 2) |
| `llm_mtd/game.py` | payoff matrices, fitness (Eq. 18), replicator (Eq. 17), blend, trust region, replicator-mutator (Eqs. 23-29) |
| `llm_mtd/controller.py` | active/pool library, demotion rule, promotion budget, feasible set Ω(S_k), θ-variants (Eqs. 30-32) |
| `llm_mtd/llm/client.py` | Claude CLI (OAuth) / Anthropic API / Ollama backends (adapted from `LLM_MTD_AUG_IP_HOP`) |
| `llm_mtd/llm/prompts.py`, `parser.py` | system prompt, state record ζ_k (Eq. 20), dynamic JSON schema, robust parsing |
| `llm_mtd/llm/policy.py`, `cache.py` | Π_LLM(H_k, x_k) (Eq. 21), answer cache (sqlite), call log |
| `llm_mtd/llm/rule_policy.py` | scripted controller with the same interface (`rule_ctrl` baseline, `mock` provider) |
| `llm_mtd/simulation.py` | the episode loop |
| `llm_mtd/conditions.py` | LLM-MTD, ablations and baselines |
| `llm_mtd/runner.py` | experiments → runs, multiprocessing, resume, loaders |
| `llm_mtd/analysis/` | figures, tables (CSV + LaTeX), paired statistics, `SUMMARY.md` |
| `run_experiments.py`, `evaluate.py`, `check_llm.py` | command-line entry points |
| `tests/` | unit + pipeline tests; `tests/fake_claude.py` is a test double of the Claude CLI |

## Paper → code

| Paper | Code |
|---|---|
| Eq. (1)-(2) b_i(t), r_ij(t), c_ij(t) | `SecurityModel.link_node_probabilities`, sampled in `SecurityModel.realize` |
| Eq. (3)-(4), (33) ξ_1, ξ_z, ξ_total (γ=0.6, z_max=3) | `PathTable.xi_by_hop` (exact expectation over simple paths; realised value per episode) |
| Eq. (5)-(6) β_y, θ_xy | `SecurityModel.metrics` |
| Eq. (7) SAL, (8) AC, (9) G_p, (10) SAP, (11)-(12) DC, NC, (13) R_α, (14) U_A, U_D | `SecurityModel.metrics`, `SecurityModel.defense_cost` |
| Eq. (16), (24), (25) expected payoffs | `simulation.py` (`A @ q_bar`, `p @ B`) |
| Eq. (17)-(18) replicator, bounded rationality ω_A=0.7, ω_D=0.8 | `game.replicator`, `game.fitness` |
| Eq. (19) θ_Dj = (c*, a_r, h, ℓ, κ, σ, δ, φ) | `DefenseStrategy` (+ ρ_cred for GD7 and ψ for GD8) |
| Eq. (20) ζ_k, history H_k | `Simulation._summary` |
| Eq. (21)-(22) Π_LLM, σ_LLM, L_k | `ControllerPolicy.decide` → `LLMDecision` (L_k = multi-hot context tags) |
| Eq. (23) q̄ = (1-λ)q + λσ | `game.blend` |
| Eq. (26)-(29) selection, mutation, update (η=0.25) | `game.replicator_mutator`, `game.bound_mutation` |
| Eq. (30) Ω(S_k) | `BoundedController.feasible`, `project_variant` |
| Eq. (31) trust region ‖σ−q‖₁ ≤ ε_q | `game.trust_region` |
| Eq. (32) T = (T_q, T_I), B_act=5, promote every 6, q_new=0.01, demote q<0.05 for 4 episodes or DC>9 | `BoundedController.effective_mixture`, `update_q`, `apply_pool`, `mark_low` |
| Eq. (34)-(35) EA_mean, ED_mean | columns `EA_mean`, `ED_mean` |

## Choices the paper leaves open (all in `configs/default.yaml`)

* **Fitness normalisation.** Utilities are negative (U_A ≈ −10, U_D ≈ −5) but Eq. (26) needs positive fitness, so payoffs
  are mapped to (0, 1) with a logistic around the population mean (temperature 1.0) before Eq. (18).
* **Eq. (5).** The text says β_y *decreases* with π, so x = c*·a_r·cov/π (the PDF layout is ambiguous).
* **Eq. (12).** The text says NC *increases* with a_r; the increasing logistic SQ·σ((a_r − k_s)/w) is used.
* **Eq. (14).** R_α is a reward, so `U_D = SAP − DC + R_α` (`utility.r_alpha_sign: 1`; set −1 for the printed sign).
* **Eq. (10).** SAP uses (1 − ξ) as printed, so SAP is negative when ξ > 1 (as in the paper's Table 4);
  `utility.sap_spread_discount: bounded` uses 1/(1+ξ) instead.
* **Mechanisms of θ_Dj.** Hopping (c*, a_r, h) raises β and invalidates attacker-known links; κ lowers effective π;
  σ removes lateral links; δ raises detection and attacker cost; φ attenuates availability success of GA1;
  ρ_cred (GD7) lowers π on credential-based states (path P2); ψ (GD8) takes the threatened node off-line and
  lowers its C_r at a service cost. Strategies outside the attacked layer act with `coverage_off_layer` = 0.35.
* **Security states.** Each path has S1/S2 (Fig. 3). A stage succeeds when the attribute attack succeeds (θ̄) *and*
  the attacker can route to its next objective in the realised topology; a failed attack at S2 evicts the foothold
  with probability β_y. One episode = one stage decision.
* **Attacker.** Population p over GA1-GA3 and path mixture s over {P1, P2}; actions are drawn from a logit-tilted
  population (τ_BR) with exploration ρ_A; C_switch is added to AC on a strategy or path switch.
* **Grace period.** A promoted strategy enters with q = 0.01 and is exempt from the low-q demotion rule for 12 episodes
  (otherwise it is demoted before it can grow).
* **Calibration.** Node values, costs and mechanism strengths were set so that magnitudes match the paper
  (E[DC] ≈ 4.5-4.9, E[AC] ≈ 11-12, E[ξ] ≈ 1.2-1.5, θ ≈ 0.83). They are model choices, not measurements.

## Conditions

| Condition | Macro σ | Mutation M | Library | Purpose |
|---|---|---|---|---|
| `static_uniform` | – | – | fixed {GD1,GD2,GD3}, q uniform, no learning | static MTD |
| `egt` | – | – | fixed | pure EGT (λ=0, M=I) |
| `egt_pool` | – | – | model-based greedy promotion | expansion without the LLM |
| `rule_ctrl` | rules | rules | rules | controller architecture without LLM reasoning |
| `llm_macro` | LLM | – | fixed | role 1 only |
| `llm_mtd_noexp` | LLM | LLM | fixed | ablation: no expansion |
| `llm_mtd_nomut` | LLM | – | LLM | ablation: no mutation |
| `llm_mtd` | LLM | LLM | LLM | **full LLM-MTD** |
| `llm_mtd_theta` | LLM | LLM | LLM + θ-variants | extension: the LLM also mutates θ (projected into Ω) |

All conditions use common random numbers (same seed per scenario × class × trial), so comparisons are paired.

## Experiments and outputs (`results/report/`)

| Experiment | Runs (default) | Produces |
|---|---|---|
| `main` | LLM-MTD, primary model (sonnet), 3 scenarios × A1-A4 × 5 trials × 100 episodes | Fig. 4-8, 11, 12; Tables 2, 3, 5, 9, 10, per-class table |
| `models` | LLM-MTD with haiku and sonnet | Table 4 (incl. latency, cache hit rate, failure rate), Table 6, Fig. 14 |
| `ablation` | the eight conditions above | Table 7 (+ paired Wilcoxon/Holm/bootstrap), Fig. 13, Fig. 15 |
| `long` | 500 episodes, dual path, A1 and A3 | Fig. 9, 10 |
| `sensitivity` (optional) | λ ∈ {0 … 1}, haiku | Fig. 16, Table 8 |
| `extension` (optional) | `llm_mtd` vs `llm_mtd_theta` | Table 7 (extension), θ-variant list |

Each figure is saved as PDF + PNG with the plotted data as CSV (for pgfplots); each table as CSV + LaTeX.
Runs are shared between experiments (e.g. the ablation reuses the main LLM-MTD runs) and never recomputed.
