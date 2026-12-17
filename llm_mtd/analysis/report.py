"""Build every figure and table of the evaluation section from finished runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..conditions import CONDITIONS
from ..runner import load_experiment as _load_experiment, load_side
from . import figures as F
from . import tables as T

ABLATION_ORDER = ["static_uniform", "egt", "egt_pool", "rule_ctrl", "llm_macro", "llm_mtd_noexp", "llm_mtd_nomut",
                  "llm_mtd", "llm_mtd_theta"]
SHORT = {"static_uniform": "Static", "egt": "EGT", "egt_pool": "EGT+pool", "rule_ctrl": "Rule ctrl",
         "llm_macro": "LLM macro", "llm_mtd_noexp": "LLM-MTD −exp", "llm_mtd_nomut": "LLM-MTD −mut",
         "llm_mtd": "LLM-MTD", "llm_mtd_theta": "LLM-MTD+θ"}


def _fmt(v: float, d: int = 3) -> str:
    return f"{v:.{d}f}"


class Report:
    def _load(self, experiment: str) -> pd.DataFrame:
        df = _load_experiment(self.results, experiment)
        if not df.empty and df["model"].astype(str).str.startswith("mock:").any():
            self.mock_seen = True
        return df

    def __init__(self, cfg: dict[str, Any], results_dir: str | Path, focus_scenario: str | None = None):
        self.cfg = cfg
        self.results = Path(results_dir)
        self.out = self.results / "report"
        self.fig_dir = self.out / "figures"
        self.tab_dir = self.out / "tables"
        self.focus = focus_scenario
        self.lines: list[str] = ["# LLM-MTD (dynamic strategy space): simulation results", ""]
        self.numbers: dict[str, Any] = {}
        self.mock_seen = False
        self._sweep_points: list[dict[str, Any]] = []
        F.setup()

    def _has(self, exp: str) -> bool:
        return (self.results / exp / "manifest.json").exists()

    def _calls(self, exp: str) -> pd.DataFrame:
        calls = pd.DataFrame(load_side(self.results, exp, "calls"))
        if not calls.empty:
            calls["model"] = calls["model"].astype(str)
            calls["ok"] = calls.get("ok", pd.Series(True, index=calls.index)).fillna(False).astype(bool)
            calls["cache_hit"] = calls["cache_hit"].fillna(False).astype(bool)
        return calls

    # ------------------------------------------------------------------ main
    def main(self) -> None:
        df = self._load("main")
        if df.empty:
            return
        if self.focus:
            df = df[df.scenario == self.focus]
        self.lines += ["## Main results (LLM-MTD, primary model)", "",
                       f"Runs: {df.groupby(['scenario', 'attacker_class', 'trial']).ngroups}, episodes per run: "
                       f"{df.episode.max()}, model: {', '.join(sorted(df.model.unique()))}.", ""]
        F.fig_active_pool(df, self.fig_dir)
        F.fig_qbar(df, self.fig_dir)
        dual = df[df.scenario == "sc3_dual_path"]
        F.fig_attacker(dual if not dual.empty else df, self.fig_dir)
        F.fig_sal_sap(df, self.fig_dir)
        F.fig_utilities(df, self.fig_dir)
        F.fig_salcum_box(df, self.fig_dir)
        _, fit = F.fig_sal_vs_ac(df, self.fig_dir)
        T.write_table(T.table_attacker_classes(self.cfg), self.tab_dir, "table2_attacker_classes",
                      "Attacker classes used for robustness evaluation (A1--A4).")
        ep = int(df.episode.max())
        windows = [(1, 10), (ep // 2, ep // 2 + 10), (ep - 9, ep)]
        T.write_table(T.table_windows(df, windows), self.tab_dir, "table3_ac_sal_windows",
                      "Attacker cost and SAL over training windows (mean ± std over runs).")
        by = df.groupby(["scenario", "attacker_class"]).agg(
            SAL=("SAL", "mean"), SAL_P95=("SAL", lambda v: np.quantile(v, 0.95)), SAP=("SAP", "mean"), U_D=("U_D", "mean"),
            U_A=("U_A", "mean"), DC=("DC", "mean"), AC=("AC", "mean"), xi=("xi_total", "mean"),
            success=("success", "mean"), active=("active_size", "mean")).reset_index().round(3)
        T.write_table(by, self.tab_dir, "table_main_by_scenario_class", "LLM-MTD per scenario and attacker class.")
        if "llm_tags" in df:
            tags = df["llm_tags"].fillna("").str.split("|").explode()
            tags = tags[tags != ""].value_counts().rename_axis("context tag").reset_index(name="episodes")
            tags["share (%)"] = (100 * tags["episodes"] / len(df)).round(2)
            T.write_table(tags, self.tab_dir, "table9_llm_context_tags", "Context tags $L_k$ emitted by the LLM.")
            promo = df[df["llm_promote"].fillna("") != ""].copy()
            if not promo.empty:
                promo["dominant attacker"] = promo[["p_GA1", "p_GA2", "p_GA3"]].idxmax(axis=1).str.replace("p_", "")
                cross = pd.crosstab(promo["llm_promote"], [promo["path"], promo["dominant attacker"]])
                cross.columns = [f"{a}/{b}" for a, b in cross.columns]
                T.write_table(cross.reset_index().rename(columns={"llm_promote": "promoted"}), self.tab_dir,
                              "table10_llm_promotions", "Strategies the LLM asked to promote, by entry path and dominant attacker strategy.")
        ov, info = T.table_overrides(df)
        T.write_table(ov, self.tab_dir, "table5_llm_overrides",
                      "Impact when the LLM changes the executed defender action (common random numbers).")
        sal, xi = df["SAL"], df["xi_total"]
        n = {
            "E_SAL": sal.mean(), "median_SAL": sal.median(), "P95_SAL": np.quantile(sal, 0.95), "max_SAL": sal.max(),
            "E_xi": xi.mean(), "P95_xi": np.quantile(xi, 0.95), "max_xi": xi.max(), "E_DC": df.DC.mean(),
            "E_AC": df.AC.mean(), "attack_success": df.success.mean(), "slope_SAL_AC": fit["slope"], "r_SAL_AC": fit["r"],
            "p_SAL_AC": fit["p"], "promotions_per_run": None, **info,
        }
        events = pd.DataFrame(load_side(self.results, "main", "events"))
        if not events.empty:
            runs = df.groupby(["scenario", "attacker_class", "trial"]).ngroups
            n["promotions_per_run"] = float((events.kind == "promote").sum() / runs)
            n["demotions_per_run"] = float((events.kind == "demote").sum() / runs)
            n["rejections_per_run"] = float((events.kind == "reject").sum() / runs)
        self.numbers["main"] = n
        self.lines += [
            f"- E[SAL] = {_fmt(n['E_SAL'])} (median {_fmt(n['median_SAL'])}, P95 {_fmt(n['P95_SAL'])}, max {_fmt(n['max_SAL'])}).",
            f"- Lateral spread: E[ξ] = {_fmt(n['E_xi'])}, P95 {_fmt(n['P95_xi'])}, max {_fmt(n['max_xi'])}.",
            f"- E[DC] = {_fmt(n['E_DC'])}, E[AC] = {_fmt(n['E_AC'])}, attack-stage success rate = {_fmt(n['attack_success'])}.",
            f"- SAL vs AC (episode means): slope {_fmt(n['slope_SAL_AC'])}, r = {_fmt(n['r_SAL_AC'], 2)}, p = {n['p_SAL_AC']:.2g}.",
            f"- q̄ = q in {100 * n['share_qbar_eq_q']:.2f}% of episodes; executed action changed by the LLM (override) in "
            f"{100 * n['share_override']:.2f}%; λ̂ = {_fmt(n['lambda_hat_mean'])} ± {_fmt(n['lambda_hat_std'])} when the LLM contributes; "
            f"trust region active in {100 * n['trust_region_clipped_share']:.1f}% of those.",
            f"- Expected effect of the LLM blend per episode: ΔE[U_D] = {n['mean_dED_llm']:+.4f}, ΔE[SAL] = {n['mean_dSAL_llm']:+.4f}.",
        ]
        if n.get("promotions_per_run") is not None:
            self.lines.append(f"- Library control: {n['promotions_per_run']:.2f} promotions, {n['demotions_per_run']:.2f} "
                              f"demotions, {n['rejections_per_run']:.2f} rejected proposals per run.")
        self.lines += ["", "Figures: fig04–fig08, fig11, fig12. Tables: table2, table3, table5, table9, table10, table_main_by_scenario_class.", ""]

    # ---------------------------------------------------------------- models
    def models(self) -> None:
        df = self._load("models")
        if df.empty:
            return
        calls = self._calls("models")
        T.write_table(T.table_models(df, calls), self.tab_dir, "table4_model_comparison",
                      "LLM model comparison (final 20 episodes, all scenarios, attacker classes and trials).")
        T.write_table(T.table_action_mix(df), self.tab_dir, "table6_action_mix",
                      "Empirical defender action mix (chosen $G_D$) in the final 20 episodes.")
        if not calls.empty and (calls["cache_hit"] == False).any():  # noqa: E712
            F.fig_latency(calls[calls["cache_hit"] == False], self.fig_dir)  # noqa: E712
        tail = df[df.episode > df.episode.max() - 20]
        self.lines += ["## LLM model comparison", ""]
        for m, g in tail.groupby("model"):
            self.lines.append(f"- {m}: SAL {_fmt(g.SAL.mean())} ± {_fmt(g.SAL.std())}, U_D {_fmt(g.U_D.mean())}, "
                              f"DC {_fmt(g.DC.mean())}")
        self.lines += ["", "Tables: table4, table6. Figure: fig14 (latency ECDF).", ""]

    # -------------------------------------------------------------- ablation
    def ablation(self, experiment: str = "ablation") -> None:
        df = self._load(experiment)
        if df.empty:
            return
        runs = T.per_run(df)
        order = [c for c in ABLATION_ORDER if c in set(runs.condition)]
        labels = {c: SHORT.get(c, c) for c in order}
        summary, tests = T.table_ablation(runs, "llm_mtd" if "llm_mtd" in order else order[-1], order, labels)
        T.write_table(summary, self.tab_dir, f"table7_{experiment}",
                      "Baselines and ablations (mean ± std over runs; all conditions share seeds).")
        if not tests.empty:
            T.write_table(tests, self.tab_dir, f"table7_{experiment}_tests",
                          "Paired comparison of LLM-MTD with each baseline (Wilcoxon signed-rank, Holm-corrected; "
                          "bootstrap 95% CI of the mean per-run difference).")
        F.fig_ablation(runs, order, labels, self.fig_dir)
        events = pd.DataFrame(load_side(self.results, experiment, "events"))
        if not events.empty:
            F.fig_promotions(events, self.fig_dir)
        self.lines += [f"## Baselines and ablations ({experiment})", "", "| condition | SAL | SAL_cum | U_D | DC | ξ |",
                       "|---|---|---|---|---|---|"]
        for c in order:
            g = runs[runs.condition == c]
            self.lines.append(f"| {labels[c]} | {_fmt(g.SAL.mean())} | {_fmt(g.SAL_cum.mean(), 1)} | {_fmt(g.U_D.mean())} | "
                              f"{_fmt(g.DC.mean())} | {_fmt(g.xi_total.mean())} |")
        self.lines += ["", f"Tables: table7_{experiment} (+ _tests). Figures: fig13, fig15.", ""]
        self.numbers[experiment] = {c: runs[runs.condition == c][["SAL", "SAL_cum", "U_D", "DC", "xi_total"]].mean().to_dict()
                                    for c in order}

    # ------------------------------------------------------------------ long
    def long(self) -> None:
        df = self._load("long")
        if df.empty:
            return
        F.fig_xi_payoffs(df, self.fig_dir)
        F.fig_costs(df, self.fig_dir)
        self.lines += ["## Long horizon", "", f"{df.episode.max()} episodes; ξ mean {_fmt(df.xi_total.mean())}, "
                       f"P95 {_fmt(np.quantile(df.xi_total, 0.95))}. Figures: fig09, fig10.", ""]

    def sensitivity(self) -> None:
        df = self._load("sensitivity")
        if df.empty or "sweep_key" not in df:
            return
        for key, g in df.groupby("sweep_key"):
            F.fig_sweep(g, key, self.fig_dir)
            table = g.groupby("sweep_value")[["SAL", "U_D", "DC", "xi_total"]].mean().reset_index().round(4)
            T.write_table(table, self.tab_dir, "table8_sensitivity_" + key.split(".")[-1], f"Sensitivity to {key}.")
        self.lines += ["## Sensitivity", "", "Figure fig16, table8.", ""]

    def extension(self) -> None:
        if not self._has("extension"):
            return
        self.ablation("extension")
        variants = []
        for path in (self.results / "runs").glob("llm_mtd_theta__*.meta.json"):
            meta = json.loads(path.read_text(encoding="utf-8"))
            for sid, theta in (meta.get("variants") or {}).items():
                variants.append({"run": meta["stem"], "variant": sid, **{k: theta[k] for k in ("parent", "c_star", "a_r", "h", "kappa",
                                                                                             "sigma", "delta", "phi", "rho_cred", "psi")}})
        if variants:
            pd.DataFrame(variants).to_csv(self.tab_dir / "theta_variants.csv", index=False)

    # ------------------------------------------------------- bounded-adaptation sweeps
    def sweep(self, experiment: str) -> None:
        from . import sweeps as S
        df = self._load(experiment)
        if df.empty or "sweep_key" not in df:
            return
        key = str(df["sweep_key"].dropna().iloc[0])
        default = float(self.cfg["controller"][key.split(".")[-1]])
        runs = S.per_run(df)
        num, fmt, tests = S.summarise(runs, default)
        short = key.split(".")[-1]
        T.write_table(fmt, self.tab_dir, f"table11_sweep_{short}",
                      f"Sweep of {short} (sc3 dual path, A1-A4, 3 trials each; mean ± 95% CI over runs).")
        if not tests.empty:
            shown = tests.copy()
            for col in ("diff_vs_default", "CI95_lo", "CI95_hi"):
                shown[col] = shown[col].map(lambda v: "" if pd.isna(v) else f"{v:+.4f}")
            for col in ("p", "p_holm"):
                shown[col] = shown[col].map(lambda v: f"{v:.2e}")
            T.write_table(shown, self.tab_dir, f"table11_sweep_{short}_tests",
                          f"Paired tests of each {short} value against the default {default:g} (Wilcoxon, Holm); "
                          "rows 'trend' give Spearman rho of metric vs parameter.")
        S.figure(num, key, self.fig_dir)
        num.to_csv(self.tab_dir / f"table11_sweep_{short}_numeric.csv", index=False)
        lines = S.verdict(key, num, tests, default)
        self.lines += [f"## Sweep: {key} (default {default:g})", ""] + lines + ["", f"Table table11_sweep_{short} (+ _tests, _numeric); figure fig16_sweep_{short}.", ""]
        self.numbers[experiment] = num.round(4).to_dict(orient="records")
        self._sweep_points.extend(
            {"label": f"{c} {short}={x:g}", "group": experiment, "DC": dc, "SAL": sal}
            for c, x, dc, sal in num[["condition", "x", "DC_mean", "SAL_mean"]].itertuples(index=False))

    def reframe(self) -> None:
        """Cost-efficient, bounded adaptation: guarantees, efficiency table, cost-risk frontier."""
        from . import bounded as B
        if self._has("main"):
            df = self._load("main")
            events = pd.DataFrame(load_side(self.results, "main", "events"))
            g = B.guarantees(df, events, self.cfg)
            T.write_table(g, self.tab_dir, "table12_bounded_guarantees",
                          "Bounded controllability: configured limits and the observed worst case (main experiment, 6,000 episodes).")
            self.lines += ["## Bounded adaptation (guarantees)", ""] + [
                f"- {r['bound']}: limit {r['limit']}, observed max {r['observed max']}" for r in g.to_dict(orient="records")] + [""]
        points = []
        if self._has("ablation"):
            ab = self._load("ablation")
            ev = pd.DataFrame(load_side(self.results, "ablation", "events"))
            eff = B.efficiency(ab, ev)
            eff["condition"] = eff["condition"].map(lambda c: SHORT.get(c, c))
            T.write_table(eff, self.tab_dir, "table13_cost_efficiency",
                          "Cost-efficiency of each condition: position relative to static MTD, Pareto optimality and adaptation yield.")
            self.lines += ["## Cost efficiency", ""] + [
                f"- {r['condition']}: SAL {r['SAL']:.3f}, DC {r['DC']:.3f} ({r['ΔDC vs static (%)']:+.1f}% vs static), NC {r['NC']:.3f}, "
                f"U_D {r['U_D']:.3f}, Pareto(DC,SAL)={r['Pareto (DC,SAL)']}, final mass on promoted {r['final mass on promoted']:.2f}, "
                f"promotions/run {r['promotions / run']:.2f}" for r in eff.to_dict(orient="records")] + [""]
            points += [{"label": r["condition"], "group": "condition", "DC": r["DC"], "SAL": r["SAL"]} for r in eff.to_dict(orient="records")]
        points += self._sweep_points
        if points:
            B.frontier_figure(pd.DataFrame(points), self.fig_dir)
            self.lines += ["Figure fig17_cost_risk_frontier (conditions and sweep settings, Pareto front). Tables table12, table13.", ""]

    # --------------------------------------------------------------------
    def build(self, experiments: list[str] | None = None) -> Path:
        steps = {"main": self.main, "models": self.models, "ablation": self.ablation, "long": self.long,
                 "sensitivity": self.sensitivity, "extension": self.extension,
                 "sweep_lambda": lambda: self.sweep("sweep_lambda"), "sweep_trust": lambda: self.sweep("sweep_trust"),
                 "sweep_mutation": lambda: self.sweep("sweep_mutation"), "reframe": self.reframe}
        for name in experiments or list(steps):
            if name == "reframe" or self._has(name):
                print(f"[report] {name}", flush=True)
                steps[name]()
        self.out.mkdir(parents=True, exist_ok=True)
        if self.mock_seen:
            self.lines[1:1] = ["", "> **WARNING: these results were produced with the scripted controller (`llm.provider=mock`), "
                               "not with an LLM. Use them only to check the pipeline.**", ""]
        (self.out / "SUMMARY.md").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        with open(self.out / "key_numbers.json", "w", encoding="utf-8") as handle:
            json.dump(self.numbers, handle, indent=1, default=lambda v: None if v != v else float(v))
        return self.out / "SUMMARY.md"
