"""One-at-a-time sweeps of the bounded-controllability parameters (lambda, eps_q, mu_max).

For every sweep value and condition: per-run means of the outcome metrics, 95% CIs, paired Wilcoxon tests against
the default value (same seeds), Spearman trend across values, and a verdict on whether the parameter helps.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import figures as F
from .stats import bootstrap_ci, holm, wilcoxon_signed_rank

METRICS = ("SAL", "U_D", "DC", "NC", "xi_total", "success", "mut_mass", "lambda_hat_eff", "moved", "promotions")
LABEL = {"SAL": "SAL", "U_D": "$U_D$", "DC": "DC", "NC": "NC (QoS impact)", "xi_total": r"$\xi_{total}$",
         "success": "attack-stage success", "mut_mass": "applied mutation mass", "lambda_hat_eff": r"$\hat\lambda$",
         "moved": r"$\|\bar q-q\|_1$", "promotions": "promotions / run"}
PARAM = {"controller.lambda": r"$\lambda$", "controller.epsilon_q": r"$\epsilon_q$", "controller.mutation_max": r"$\mu_{max}$"}
KEYS = ["condition", "scenario", "attacker_class", "trial"]


def per_run(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["x"] = d["sweep_value"].astype(float)
    d["moved"] = d["lambda_hat"].fillna(0) * d["sigma_dist"].fillna(0)
    d["lambda_hat_eff"] = np.where(d["sigma_dist"] > 1e-9, d["lambda_hat"], np.nan)
    d["promotions"] = d["events"].fillna("").str.count("promote:")
    agg = {m: "mean" for m in METRICS if m in d and m != "promotions"}
    agg["promotions"] = "sum"
    return d.groupby(KEYS + ["x"], as_index=False).agg(agg)


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rx, ry = pd.Series(x).rank().values, pd.Series(y).rank().values
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan"), float("nan")
    r = float(np.corrcoef(rx, ry)[0, 1])
    n = len(x)
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    p = math.erfc(abs(t) / math.sqrt(2.0))       # normal approximation (n >= 40 here)
    return r, p


def summarise(runs: pd.DataFrame, default: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(numeric summary for plots, formatted table, paired tests vs the default value)."""
    num_rows, fmt_rows, tests = [], [], []
    for cond, g in runs.groupby("condition"):
        ref = g[g.x == default].set_index(KEYS)
        for x, gx in g.groupby("x"):
            num = {"condition": cond, "x": x, "runs": len(gx)}
            fmt = {"condition": cond, "value": f"{x:g}", "runs": len(gx)}
            for m in METRICS:
                if m not in gx:
                    continue
                v = gx[m].dropna()
                half = 1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0
                num[f"{m}_mean"], num[f"{m}_lo"], num[f"{m}_hi"] = v.mean(), v.mean() - half, v.mean() + half
                fmt[LABEL[m]] = f"{v.mean():.3f} ± {half:.3f}"
            num_rows.append(num)
            fmt_rows.append(fmt)
            if x == default or ref.empty:
                continue
            other = gx.set_index(KEYS)
            idx = ref.index.intersection(other.index)
            for m in ("SAL", "U_D", "DC", "NC", "xi_total", "success"):
                if len(idx) < 5:
                    continue
                diff = (other.loc[idx, m] - ref.loc[idx, m]).values
                _, p = wilcoxon_signed_rank(other.loc[idx, m].values, ref.loc[idx, m].values)
                lo, hi = bootstrap_ci(diff)
                tests.append({"condition": cond, "value": x, "metric": m, "n_pairs": len(idx),
                              "diff_vs_default": float(diff.mean()), "CI95_lo": lo, "CI95_hi": hi, "p": p})
        for m in ("SAL", "U_D", "DC", "NC", "xi_total"):
            r, p = _spearman(g["x"].values, g[m].values)
            tests.append({"condition": cond, "value": "trend", "metric": m, "n_pairs": len(g),
                          "diff_vs_default": r, "CI95_lo": np.nan, "CI95_hi": np.nan, "p": p})
    t = pd.DataFrame(tests)
    if not t.empty:
        t["p_holm"] = holm(t["p"].fillna(1.0).tolist())
    return pd.DataFrame(num_rows), pd.DataFrame(fmt_rows), t


def verdict(key: str, num: pd.DataFrame, tests: pd.DataFrame, default: float, alpha: float = 0.05) -> list[str]:
    lines = []
    name = key.split(".")[-1]
    for cond, g in num.groupby("condition"):
        g = g.sort_values("x")
        best_sal = g.loc[g["SAL_mean"].idxmin()]
        best_ud = g.loc[g["U_D_mean"].idxmax()]
        lines.append(f"- {cond}: lowest SAL at {name}={best_sal.x:g} ({best_sal.SAL_mean:.3f}); best U_D at "
                     f"{name}={best_ud.x:g} ({best_ud.U_D_mean:.3f}); DC range {g.DC_mean.min():.3f}–{g.DC_mean.max():.3f}.")
        sig = tests[(tests.condition == cond) & (tests.value != "trend") & (tests.p_holm < alpha)]
        better = sig[((sig.metric == "SAL") & (sig.diff_vs_default < 0)) | ((sig.metric == "U_D") & (sig.diff_vs_default > 0))]
        worse = sig[((sig.metric == "SAL") & (sig.diff_vs_default > 0)) | ((sig.metric == "U_D") & (sig.diff_vs_default < 0))]
        lines.append(f"  significant improvements vs default {name}={default:g} (Holm p<{alpha}): "
                     + (", ".join(f"{r.metric}@{r.value:g} ({r.diff_vs_default:+.3f})" for r in better.itertuples()) or "none")
                     + "; significant degradations: "
                     + (", ".join(f"{r.metric}@{r.value:g} ({r.diff_vs_default:+.3f})" for r in worse.itertuples()) or "none") + ".")
        if key == "controller.mutation_max":
            zero = tests[(tests.condition == cond) & (tests.metric.isin(["SAL", "U_D"])) & (tests.value != "trend")]
            helps = zero[((zero.metric == "SAL") & (zero.diff_vs_default < 0)) | ((zero.metric == "U_D") & (zero.diff_vs_default > 0))]
            g0 = g[g.x == 0.0]
            if not g0.empty:
                base = g0.iloc[0]
                gain = g[(g.x > 0)]
                best = gain.loc[gain["SAL_mean"].idxmin()] if not gain.empty else None
                if best is not None:
                    lines.append(f"  mutation vs none (mu=0): best SAL {best.SAL_mean:.3f} at mu={best.x:g} vs {base.SAL_mean:.3f}; "
                                 f"U_D {best.U_D_mean:.3f} vs {base.U_D_mean:.3f}.")
    return lines


def figure(num: pd.DataFrame, key: str, out: Path) -> list[str]:
    import matplotlib.pyplot as plt

    metrics = ["SAL", "U_D", "DC", "NC"]
    if key == "controller.mutation_max":
        metrics.append("mut_mass")
    elif key in ("controller.lambda", "controller.epsilon_q"):
        metrics.append("moved")
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.0 * len(metrics) + 0.6, 2.2))
    for k, (cond, g) in enumerate(sorted(num.groupby("condition"))):
        g = g.sort_values("x")
        for ax, m in zip(axes, metrics):
            ax.plot(g.x, g[f"{m}_mean"], marker="o", ms=3.5, color=F.SLOTS[k], label=cond)
            ax.fill_between(g.x, g[f"{m}_lo"], g[f"{m}_hi"], color=F.SLOTS[k], alpha=0.15, lw=0)
    for ax, m in zip(axes, metrics):
        ax.set_xlabel(PARAM.get(key, key))
        ax.set_ylabel(LABEL[m])
    if num["condition"].nunique() > 1:
        axes[0].legend(loc="best", fontsize=6.5)
    fig.tight_layout()
    return F.save(fig, out, f"fig16_sweep_{key.split('.')[-1]}", num)
