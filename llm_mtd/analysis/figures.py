"""Paper figures (PDF + PNG) and the CSV data behind each figure (for pgfplots)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .stats import linregress  # noqa: E402

# Categorical palette in fixed order (validated adjacent-pair CVD-safe order); colour follows the entity.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]


def strategy_color(sid: str) -> str:
    base = sid.split("v")[0]
    try:
        return SLOTS[int(base.replace("GD", "")) - 1]
    except ValueError:
        return TEXT2


def setup() -> None:
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4, "legend.frameon": False,
        "figure.dpi": 110, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig: plt.Figure, out: Path, name: str, data: pd.DataFrame | None = None) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out / f"{name}.{ext}"
        fig.savefig(path, dpi=220 if ext == "png" else None)
        paths.append(str(path))
    plt.close(fig)
    if data is not None:
        data.to_csv(out / f"{name}.csv", index=False)
    return paths


def _mean_ci(df: pd.DataFrame, col: str, by: str = "episode") -> pd.DataFrame:
    g = df.groupby(by)[col]
    mean, std, n = g.mean(), g.std(ddof=1).fillna(0.0), g.count().clip(lower=1)
    half = 1.96 * std / np.sqrt(n)
    return pd.DataFrame({by: mean.index, f"{col}_mean": mean.values, f"{col}_lo": (mean - half).values,
                         f"{col}_hi": (mean + half).values})


def line_panel(ax, df: pd.DataFrame, cols: Sequence[str], labels: Sequence[str], colors: Sequence[str],
               styles: Sequence | None = None, band: bool = True) -> pd.DataFrame:
    data = None
    for k, (col, label, color) in enumerate(zip(cols, labels, colors)):
        stat = _mean_ci(df, col)
        ls = styles[k] if styles else "-"
        ax.plot(stat["episode"], stat[f"{col}_mean"], color=color, ls=ls, label=label)
        if band:
            ax.fill_between(stat["episode"], stat[f"{col}_lo"], stat[f"{col}_hi"], color=color, alpha=0.14, lw=0)
        data = stat if data is None else data.merge(stat, on="episode")
    ax.set_xlabel("episode")
    return data


# ---------------------------------------------------------------------- figures
def fig_active_pool(df: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    data = line_panel(ax, df, ["active_size", "pool_size", "n_eff"],
                      [r"active $|A_k|$", r"pool $|P_k|$", r"effective $N_{eff}=1/\Sigma q_j^2$"],
                      [SLOTS[0], SLOTS[1], SLOTS[2]], ["-", "-", "--"])
    ax.set_ylabel("size")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.2), columnspacing=0.8, handlelength=1.6)
    return save(fig, out, "fig04_active_pool_size", data)


def fig_qbar(df: pd.DataFrame, out: Path) -> list[str]:
    cols = sorted([c for c in df.columns if c.startswith("qbar_GD") and df[c].max() > 0.005],
                  key=lambda c: (int(c[7:].split("v")[0]), c))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    labels = [c.replace("qbar_", "") for c in cols]
    styles = ["--" if "v" in lab else "-" for lab in labels]
    data = line_panel(ax, df, cols, labels, [strategy_color(l) for l in labels], styles, band=False)
    ax.set_ylabel(r"$\bar q_j(k)$")
    ax.set_ylim(bottom=0)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28), handlelength=1.6, columnspacing=0.8)
    return save(fig, out, "fig05_defender_mixture", data)


def fig_attacker(df: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    cols = ["p_GA1", "p_GA2", "p_GA3"]
    labels = ["$p_{GA1}$ Overflow", "$p_{GA2}$ DestroyData", "$p_{GA3}$ Recon+Lateral"]
    colors = SLOTS[:3]
    styles = ["-", "-", "-"]
    if df["s_P1"].between(0.001, 0.999).any():
        cols += ["s_P1", "s_P2"]
        labels += ["path P1 (sensor)", "path P2 (cloud)"]
        colors += [SLOTS[6], SLOTS[7]]
        styles += ["--", "--"]
    data = line_panel(ax, df, cols, labels, colors, styles)
    ax.set_ylabel("probability")
    ax.set_ylim(0, 1)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    return save(fig, out, "fig06_attacker_mixture", data)


def fig_sal_sap(df: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    data = line_panel(ax, df, ["SAL", "SAP"], ["SAL", "SAP"], SLOTS[:2])
    ax.set_ylabel("value")
    ax.legend(ncol=2)
    return save(fig, out, "fig07_sal_sap", data)


def fig_utilities(df: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    data = line_panel(ax, df, ["U_A", "U_D"], ["$U_A$ attacker", "$U_D$ defender"], SLOTS[:2])
    ax.set_ylabel("utility")
    ax.legend(ncol=2)
    return save(fig, out, "fig08_utilities", data)


def fig_xi_payoffs(df: pd.DataFrame, out: Path) -> list[str]:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 3.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    d1 = line_panel(ax1, df, ["xi_total"], [r"$\xi_{total}$"], [SLOTS[6]], band=True)
    ax1.set_ylabel(r"$\xi_{total}$")
    ax1.set_xlabel("")
    d2 = line_panel(ax2, df, ["EA_mean", "ED_mean"], [r"$EA_{mean}$", r"$ED_{mean}$"], SLOTS[:2])
    ax2.set_ylabel("mean payoff")
    ax2.legend(ncol=2)
    return save(fig, out, "fig09_lateral_spread_payoffs", d1.merge(d2, on="episode"))


def fig_costs(df: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    data = line_panel(ax, df, ["ASSC", "NC", "AIC", "AC"], ["ASSC", "NC", "AIC", "AC (attacker)"], SLOTS[:4])
    ax.set_ylabel("cost")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18), columnspacing=0.8)
    return save(fig, out, "fig10_costs", data)


def fig_salcum_box(df: pd.DataFrame, out: Path) -> list[str]:
    runs = df.groupby(["attacker_class", "scenario", "trial"], as_index=False)["SAL"].sum().rename(columns={"SAL": "SAL_cum"})
    classes = sorted(runs["attacker_class"].unique())
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    values = [runs.loc[runs.attacker_class == c, "SAL_cum"].values for c in classes]
    bp = ax.boxplot(values, patch_artist=True, widths=0.5, medianprops={"color": TEXT, "lw": 1.2},
                    whiskerprops={"color": TEXT2}, capprops={"color": TEXT2},
                    flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEXT2, "markeredgecolor": "none"})
    ax.set_xticks(range(1, len(classes) + 1), classes)
    for patch in bp["boxes"]:
        patch.set_facecolor(SLOTS[0] + "55")
        patch.set_edgecolor(SLOTS[0])
    worst = max(np.quantile(v, 0.95) for v in values if len(v))
    ax.axhline(worst, color=SLOTS[5], ls="--", lw=1.1, label=f"worst-case P95 = {worst:.1f}")
    ax.set_xlabel("attacker class")
    ax.set_ylabel(r"$SAL_{cum}$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16))
    return save(fig, out, "fig11_salcum_by_class", runs)


def fig_sal_vs_ac(df: pd.DataFrame, out: Path) -> tuple[list[str], dict[str, float]]:
    per_ep = df.groupby("episode", as_index=False)[["AC", "SAL"]].mean()
    fit = linregress(per_ep["AC"], per_ep["SAL"])
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.scatter(per_ep["AC"], per_ep["SAL"], s=10, color=SLOTS[0], alpha=0.8, edgecolors="white", linewidths=0.4,
               label="episode means")
    xs = np.linspace(per_ep["AC"].min(), per_ep["AC"].max(), 50)
    ax.plot(xs, fit["intercept"] + fit["slope"] * xs, color=SLOTS[1], lw=1.4,
            label=f"linear fit (slope {fit['slope']:.3f}, r={fit['r']:.2f})")
    ax.set_xlabel("AC")
    ax.set_ylabel("SAL")
    ax.legend(loc="best")
    return save(fig, out, "fig12_sal_vs_ac", per_ep), fit


def fig_ablation(runs: pd.DataFrame, order: list[str], labels: dict[str, str], out: Path) -> list[str]:
    """Per-run cumulative SAL by condition (box) and the cost-security trade-off (mean DC vs mean SAL)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    vals = [runs.loc[runs.condition == c, "SAL_cum"].values for c in order]
    bp = ax1.boxplot(vals, patch_artist=True, widths=0.55, medianprops={"color": TEXT, "lw": 1.2},
                     whiskerprops={"color": TEXT2}, capprops={"color": TEXT2},
                     flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": TEXT2, "markeredgecolor": "none"})
    for k, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(SLOTS[k % 8] + "66")
        patch.set_edgecolor(SLOTS[k % 8])
    ax1.set_xticks(range(1, len(order) + 1), [labels.get(c, c) for c in order], rotation=35, ha="right")
    ax1.set_ylabel(r"$SAL_{cum}$ per run")
    means = runs.groupby("condition")[["SAL", "DC"]].mean()
    markers = ["o", "s", "^", "D", "v", "P", "X", "p", "h"]
    for k, c in enumerate(order):
        if c in means.index:
            ax2.scatter(means.loc[c, "DC"], means.loc[c, "SAL"], s=38, color=SLOTS[k % 8], marker=markers[k % 9],
                        edgecolors="white", linewidths=0.8, zorder=3, label=labels.get(c, c))
    ax2.set_xlabel("mean defence cost DC")
    ax2.set_ylabel("mean SAL")
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6.5, handletextpad=0.3)
    fig.tight_layout()
    return save(fig, out, "fig13_ablation", runs)


def fig_latency(calls: pd.DataFrame, out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    data = []
    for k, (model, g) in enumerate(sorted(calls.groupby("model"))):
        lat = np.sort(g["latency_ms"].values / 1000.0)
        if lat.size == 0:
            continue
        ecdf = np.arange(1, lat.size + 1) / lat.size
        ax.step(lat, ecdf, where="post", color=SLOTS[k % 8], label=f"{model} (median {np.median(lat):.1f}s)")
        data.append(pd.DataFrame({"model": model, "latency_s": lat, "ecdf": ecdf}))
    ax.set_xlabel("macro-decision latency (s)")
    ax.set_ylabel("ECDF")
    ax.legend(loc="lower right")
    return save(fig, out, "fig14_llm_latency", pd.concat(data) if data else None)


def fig_promotions(events: pd.DataFrame, out: Path) -> list[str]:
    promo = events[events["kind"] == "promote"].copy()
    if promo.empty:
        return []
    promo["base"] = promo["strategy"].str.split("v").str[0]
    table = promo.groupby(["condition", "base"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    conds = list(table.index)
    bottom = np.zeros(len(conds))
    for sid in sorted(table.columns, key=lambda s: int(s.replace("GD", ""))):
        ax.bar(range(len(conds)), table[sid].values, bottom=bottom, color=strategy_color(sid), label=sid, width=0.6,
               edgecolor="white", linewidth=1.0)
        bottom += table[sid].values
    ax.set_xticks(range(len(conds)), conds, rotation=25, ha="right")
    ax.set_ylabel("promotions (all runs)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    return save(fig, out, "fig15_promotions", table.reset_index())


def fig_sweep(df: pd.DataFrame, key: str, out: Path) -> list[str]:
    runs = df.groupby(["sweep_value", "scenario", "attacker_class", "trial"], as_index=False)[["SAL", "U_D", "DC"]].mean()
    runs["x"] = runs["sweep_value"].astype(float)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    data = []
    for ax, col, color in zip(axes, ["SAL", "U_D", "DC"], SLOTS[:3]):
        g = runs.groupby("x")[col]
        mean, half = g.mean(), 1.96 * g.std(ddof=1).fillna(0) / np.sqrt(g.count())
        ax.plot(mean.index, mean.values, color=color, marker="o", ms=3.5)
        ax.fill_between(mean.index, mean - half, mean + half, color=color, alpha=0.15, lw=0)
        ax.set_xlabel(key.split(".")[-1])
        ax.set_ylabel(col)
        data.append(pd.DataFrame({"x": mean.index, f"{col}_mean": mean.values, f"{col}_ci": half.values}))
    fig.tight_layout()
    merged = data[0]
    for d in data[1:]:
        merged = merged.merge(d, on="x")
    return save(fig, out, "fig16_sensitivity_" + key.split(".")[-1], merged)
