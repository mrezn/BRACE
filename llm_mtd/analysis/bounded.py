"""Evidence for "cost-efficient, bounded adaptation of the strategy space".

* guarantees(): every bound of the controller (Eqs. 30-32) with its configured value and the observed worst case;
* efficiency(): cost/risk/QoS position of every condition, Pareto optimality, and adaptation yield
  (how much of the final defence comes from promoted strategies per promotion);
* frontier figure: DC vs SAL for all conditions and sweep points with the Pareto front.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import figures as F

INITIAL = ("GD1", "GD2", "GD3")


def guarantees(df: pd.DataFrame, events: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    c = cfg["controller"]
    moved = (df["lambda_hat"].fillna(0) * df["sigma_dist"].fillna(0))
    rows = [
        ("LLM proposal distance ||sigma-q||_1 (unbounded input)", "-", df["sigma_dist"].max(), df["sigma_dist"].quantile(0.99), df["sigma_dist"].mean()),
        ("Applied policy shift ||q_bar-q||_1 per episode", f"<= lambda*eps_q = {c['lambda'] * c['epsilon_q']:.3f}", moved.max(), moved.quantile(0.99), moved.mean()),
        ("Active-set size |A_k|", f"<= B_act = {c['max_active']}", df["active_size"].max(), df["active_size"].quantile(0.99), df["active_size"].mean()),
        ("Applied mutation mass per episode (sum of rows)", f"<= |A_k|*mu_max = {c['max_active'] * c['mutation_max']:.2f}", df["mut_mass"].max(), df["mut_mass"].quantile(0.99), df["mut_mass"].mean()),
        ("Defence cost DC of executed action", f"<= DC_max = {c['dc_max']}", df["DC"].max(), df["DC"].quantile(0.99), df["DC"].mean()),
        ("Service impact NC of executed action", f"<= NC_max = {c['nc_max']}", df["NC"].max(), df["NC"].quantile(0.99), df["NC"].mean()),
    ]
    out = [{"bound": r[0], "limit": r[1], "observed max": round(float(r[2]), 4), "P99": round(float(r[3]), 4),
            "mean": round(float(r[4]), 4)} for r in rows]
    if not events.empty:
        run_keys = [k for k in ("condition", "model", "scenario", "attacker_class", "trial", "sweep_value") if k in events]
        per_trigger = events.groupby(run_keys + ["episode", "kind"]).size().unstack(fill_value=0)
        for kind, limit in (("promote", 1), ("demote", 1)):
            if kind in per_trigger:
                v = per_trigger[kind]
                out.append({"bound": f"{kind}s per library trigger", "limit": f"<= {limit} (+1 budget swap-out)",
                            "observed max": int(v.max()), "P99": float(v.quantile(0.99)), "mean": round(float(v.mean()), 3)})
        out.append({"bound": "infeasible proposals rejected (Omega)", "limit": "reported", "observed max": int((events.kind == "reject").sum()),
                    "P99": "", "mean": ""})
    return pd.DataFrame(out)


def pareto_mask(cost: np.ndarray, risk: np.ndarray) -> np.ndarray:
    keep = np.ones(len(cost), dtype=bool)
    for i in range(len(cost)):
        dominated = (cost <= cost[i]) & (risk <= risk[i]) & ((cost < cost[i]) | (risk < risk[i]))
        keep[i] = not dominated.any()
    return keep


def efficiency(df: pd.DataFrame, events: pd.DataFrame, reference: str = "static_uniform") -> pd.DataFrame:
    keys = ["condition", "scenario", "attacker_class", "trial"]
    runs = df.groupby(keys, as_index=False).agg(SAL=("SAL", "mean"), DC=("DC", "mean"), NC=("NC", "mean"),
                                               U_D=("U_D", "mean"), xi=("xi_total", "mean"))
    final = df[df.episode > df.episode.max() - 20]
    qcols = [c for c in df.columns if c.startswith("qbar_GD")]
    promoted_cols = [c for c in qcols if c.replace("qbar_", "") not in INITIAL]
    yield_mass = final.groupby("condition")[promoted_cols].mean().sum(axis=1)
    n_runs = runs.groupby("condition").size()
    promos = events[events.kind == "promote"].groupby("condition").size() if not events.empty else pd.Series(dtype=float)
    m = runs.groupby("condition")[["SAL", "DC", "NC", "U_D", "xi"]].mean()
    ref = m.loc[reference] if reference in m.index else m.iloc[0]
    m["ΔSAL vs static (%)"] = 100 * (m.SAL / ref.SAL - 1)
    m["ΔDC vs static (%)"] = 100 * (m.DC / ref.DC - 1)
    m["ΔNC vs static (%)"] = 100 * (m.NC / ref.NC - 1)
    m["U_D per unit DC"] = m.U_D / m.DC
    m["final mass on promoted"] = yield_mass.reindex(m.index).fillna(0.0)
    m["promotions / run"] = (promos.reindex(m.index).fillna(0) / n_runs.reindex(m.index)).fillna(0)
    m["adaptation yield (mass per promotion)"] = np.where(m["promotions / run"] > 0, m["final mass on promoted"] / m["promotions / run"], np.nan)
    m["Pareto (DC,SAL)"] = pareto_mask(m.DC.values, m.SAL.values)
    m["Pareto (DC,SAL,NC)"] = [not ((m.DC <= r.DC) & (m.SAL <= r.SAL) & (m.NC <= r.NC) &
                                    ((m.DC < r.DC) | (m.SAL < r.SAL) | (m.NC < r.NC))).any() for r in m.itertuples()]
    return m.round(4).reset_index()


def frontier_figure(points: pd.DataFrame, out: Path, name: str = "fig17_cost_risk_frontier") -> list[str]:
    """points: columns label, group, DC, SAL (one row per condition or sweep setting)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    markers = {"condition": "o", "sweep_lambda": "s", "sweep_trust": "^", "sweep_mutation": "D"}
    for k, (grp, g) in enumerate(points.groupby("group", sort=False)):
        ax.scatter(g.DC, g.SAL, s=26, marker=markers.get(grp, "o"), color=F.SLOTS[k % 8], edgecolors="white",
                   linewidths=0.6, label=grp, zorder=3)
    mask = pareto_mask(points.DC.values, points.SAL.values)
    front = points[mask].sort_values("DC")
    ax.plot(front.DC, front.SAL, color=F.TEXT2, lw=1.0, ls="--", zorder=2, label="Pareto front")
    for r in front.itertuples():
        ax.annotate(r.label, (r.DC, r.SAL), fontsize=5.8, xytext=(3, 2), textcoords="offset points", color=F.TEXT)
    ax.set_xlabel("mean defence cost DC")
    ax.set_ylabel("mean SAL")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.5)
    points = points.assign(pareto=mask)
    return F.save(fig, out, name, points)
