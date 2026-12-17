"""Paper tables as CSV + LaTeX (no jinja2 dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .stats import bootstrap_ci, cohen_dz, holm, wilcoxon_signed_rank

LOWER_BETTER = {"SAL": True, "SAP": False, "U_D": False, "U_A": True, "DC": True, "AC": False, "xi_total": True,
                "theta_xy": True, "beta_y": False, "success": True, "SAL_cum": True, "NC": True}
SYMBOL = {"SAL": "SAL", "SAP": "SAP", "U_D": "$U_D$", "U_A": "$U_A$", "DC": "DC", "AC": "AC", "xi_total": r"$\xi_z$",
          "theta_xy": r"$\theta_{xy}$", "beta_y": r"$\beta_y$", "success": "attack success", "SAL_cum": r"$SAL_{cum}$",
          "NC": "NC", "active_size": r"$|A_k|$", "n_eff": r"$N_{eff}$"}


_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "κ": "kappa", "λ": "lambda", "μ": "mu",
          "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "ψ": "psi", "ω": "omega",
          "θ": "theta", "η": "eta", "Δ": "Delta", "Σ": "Sigma"}
_MATH_SYMBOLS = {"±": r"\pm", "↓": r"\downarrow", "↑": r"\uparrow", "≈": r"\approx", "×": r"\times",
                 "≤": r"\leq", "≥": r"\geq", "−": "-"}
_TEXT_SPECIAL = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                 "^": r"\textasciicircum{}", "–": "--", "—": "---", "−": "-"}


def _math_segment(text: str) -> str:
    for ch, name in _GREEK.items():
        text = text.replace(ch, "\\" + name + " ")
    for ch, cmd in _MATH_SYMBOLS.items():
        text = text.replace(ch, cmd + " ")
    return text


def _text_segment(text: str) -> str:
    out, k = [], 0
    while k < len(text):
        ch = text[k]
        if ch in _GREEK:                                   # e.g. "omega_A" -> $\omega_{A}$
            sub = ""
            if k + 2 < len(text) + 1 and text[k + 1:k + 2] == "_":
                j = k + 2
                while j < len(text) and text[j].isalnum():
                    j += 1
                sub, k = text[k + 2:j], j
            else:
                k += 1
            out.append("$\\" + _GREEK[ch] + (f"_{{{sub}}}" if sub else "") + "$")
            continue
        if ch == "q" and text[k + 1:k + 2] == "̄":       # q with combining macron
            out.append(r"$\bar q$")
            k += 2
            continue
        if ch in _MATH_SYMBOLS and ch != "−":
            out.append("$" + _MATH_SYMBOLS[ch] + "$")
        elif ch in _TEXT_SPECIAL:
            out.append(_TEXT_SPECIAL[ch])
        else:
            out.append(ch)
        k += 1
    return "".join(out)


def to_tex(text: str) -> str:
    """Plain or mixed text/$math$ cell -> pdflatex-safe LaTeX (no raw Unicode symbols)."""
    parts = str(text).split("$")
    if len(parts) % 2 == 0:                                  # unbalanced '$': treat everything as text
        parts = [str(text).replace("$", r"\$")]
    return "".join("$" + _math_segment(p) + "$" if k % 2 else _text_segment(p) for k, p in enumerate(parts))


def write_table(df: pd.DataFrame, out: Path, name: str, caption: str, label: str | None = None) -> None:
    """CSV + a LaTeX table (needs \\usepackage{booktabs,graphicx}).

    Tables with more than six columns use the two-column ``table*`` environment; every table is shrunk to the
    available width only if its natural width is larger.
    """
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    cols = list(df.columns)
    env = "table*" if len(cols) > 6 else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\small", rf"\caption{{{to_tex(caption)}}}",
             rf"\label{{{label or 'tab:' + name}}}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             r"\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(to_tex(str(c)) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(to_tex(str(v)) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}", rf"\end{{{env}}}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def pm(values: pd.Series, digits: int = 3) -> str:
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return "-"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.{digits}f}"


# ---------------------------------------------------------------------- tables
def table_attacker_classes(cfg: dict[str, Any]) -> pd.DataFrame:
    rows = [{"Class": k, "π": v["pi"], "ω_A": v["omega_A"], "ρ_A": v["rho_A"], "τ_BR": v["tau_BR"],
             "C_switch": v["C_switch"]} for k, v in cfg["attacker_classes"].items()]
    return pd.DataFrame(rows)


def table_windows(df: pd.DataFrame, windows: list[tuple[int, int]]) -> pd.DataFrame:
    rows = []
    for lo, hi in windows:
        w = df[(df.episode >= lo) & (df.episode <= hi)]
        if w.empty:
            continue
        per_run = w.groupby(["scenario", "attacker_class", "trial"])[["AC", "SAL"]].mean()
        rows.append({"Episodes": f"{lo}–{hi}", "E[AC]": pm(per_run["AC"], 2), "E[SAL]": pm(per_run["SAL"], 3),
                     "P95(SAL)": f"{np.quantile(w['SAL'], 0.95):.3f}", "E[success]": f"{w['success'].mean():.3f}"})
    return pd.DataFrame(rows)


def table_models(df: pd.DataFrame, calls: pd.DataFrame | None, last: int = 20,
                 metrics: tuple[str, ...] = ("SAL", "SAP", "U_D", "U_A", "DC", "AC", "xi_total", "theta_xy", "beta_y", "success")) -> pd.DataFrame:
    episodes = df["episode"].max()
    tail = df[df.episode > episodes - last]
    models = sorted(tail["model"].unique())
    rows = []
    for metric in metrics:
        row: dict[str, Any] = {"Metric": SYMBOL.get(metric, metric) + (" (↓)" if LOWER_BETTER.get(metric) else " (↑)")}
        means = {}
        for m in models:
            v = tail.loc[tail.model == m, metric]
            row[m] = pm(v, 3)
            means[m] = v.mean()
            row[f"P95 {m}"] = f"{np.quantile(v, 0.95):.3f}"
        if len(models) >= 2:
            a, b = means[models[0]], means[models[-1]]
            row[f"Δ ({models[-1]}−{models[0]})"] = f"{b - a:+.3f}"
            row["Δ(%)"] = f"{100 * (b - a) / abs(a):+.2f}%" if abs(a) > 1e-12 else "-"
        rows.append(row)
    if calls is not None and not calls.empty:
        real = calls[(calls["cache_hit"] == False) & calls["latency_ms"].notna()]  # noqa: E712
        row = {"Metric": "latency s (↓)"}
        lat = {}
        for m in models:
            v = real.loc[real.model == m, "latency_ms"] / 1000.0
            row[m] = pm(v, 3)
            row[f"P95 {m}"] = f"{np.quantile(v, 0.95):.3f}" if len(v) else "-"
            lat[m] = v.mean() if len(v) else np.nan
        if len(models) >= 2 and lat[models[0]] == lat[models[0]]:
            row[f"Δ ({models[-1]}−{models[0]})"] = f"{lat[models[-1]] - lat[models[0]]:+.3f}"
            row["Δ(%)"] = f"{100 * (lat[models[-1]] - lat[models[0]]) / lat[models[0]]:+.1f}%"
        rows.append(row)
        for label, fn in (("LLM calls (real)", lambda g: int((g["cache_hit"] == False).sum())),  # noqa: E712
                          ("cache hit rate", lambda g: f"{100 * g['cache_hit'].mean():.1f}%"),
                          ("failure rate", lambda g: f"{100 * (1 - g['ok'].fillna(False).astype(float).mean()):.2f}%")):
            row = {"Metric": label}
            for m in models:
                g = calls[calls.model == m]
                row[m] = fn(g) if len(g) else "-"
            rows.append(row)
    return pd.DataFrame(rows).fillna("")


def table_overrides(df: pd.DataFrame, metrics: tuple[str, ...] = ("SAL", "SAP", "U_D", "U_A", "AC", "DC", "success")) -> tuple[pd.DataFrame, dict[str, float]]:
    ov, nov = df[df.override == 1], df[df.override == 0]
    rows = []
    for m in metrics:
        rows.append({"Metric": SYMBOL.get(m, m), f"N.Ov (n={len(nov)})": pm(nov[m]), f"Ov (n={len(ov)})": pm(ov[m]),
                     "Δ": f"{ov[m].mean() - nov[m].mean():+.3f}" if len(ov) and len(nov) else "-"})
    contributed = df[df["sigma_dist"] > 1e-9]
    info = {
        "episodes": int(len(df)),
        "share_qbar_eq_q": float(df["qbar_eq_q"].mean()),
        "share_override": float(df["override"].mean()),
        "share_top_changed": float(df["top_changed"].mean()),
        "lambda_hat_mean": float(contributed["lambda_hat"].mean()) if len(contributed) else float("nan"),
        "lambda_hat_std": float(contributed["lambda_hat"].std()) if len(contributed) > 1 else float("nan"),
        "trust_region_clipped_share": float(contributed["tr_clipped"].mean()) if len(contributed) else float("nan"),
        "mean_dED_llm": float(df["dED_llm"].mean()),
        "mean_dSAL_llm": float(df["dSAL_llm"].mean()),
    }
    return pd.DataFrame(rows), info


def table_action_mix(df: pd.DataFrame, last: int = 20) -> pd.DataFrame:
    episodes = df["episode"].max()
    tail = df[df.episode > episodes - last]
    models = sorted(tail["model"].unique())
    shares = {m: tail.loc[tail.model == m, "defense"].value_counts(normalize=True) * 100 for m in models}
    ids = sorted(set().union(*[set(s.index) for s in shares.values()]), key=lambda s: (int(s[2:].split("v")[0]), s))
    rows = []
    for sid in ids:
        row = {"Strategy": sid}
        for m in models:
            row[f"{m} (%)"] = f"{shares[m].get(sid, 0.0):.2f}"
        if len(models) >= 2:
            row["Δ (pp)"] = f"{shares[models[-1]].get(sid, 0.0) - shares[models[0]].get(sid, 0.0):+.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def per_run(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["condition", "model", "scenario", "attacker_class", "trial"]
    agg = df.groupby(keys, as_index=False).agg(
        SAL=("SAL", "mean"), SAL_cum=("SAL", "sum"), SAP=("SAP", "mean"), U_D=("U_D", "mean"), U_A=("U_A", "mean"),
        DC=("DC", "mean"), NC=("NC", "mean"), AC=("AC", "mean"), xi_total=("xi_total", "mean"),
        success=("success", "mean"), active_size=("active_size", "mean"), n_eff=("n_eff", "mean"))
    return agg


def table_ablation(runs: pd.DataFrame, reference: str, order: list[str], labels: dict[str, str],
                   metrics: tuple[str, ...] = ("SAL", "SAL_cum", "SAP", "U_D", "DC", "NC", "xi_total", "success", "active_size")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Means ± std over runs, and paired tests of every condition against ``reference``."""
    keys = ["scenario", "attacker_class", "trial"]
    rows = []
    for c in order:
        g = runs[runs.condition == c]
        if g.empty:
            continue
        row = {"Condition": labels.get(c, c), "runs": len(g)}
        for m in metrics:
            row[SYMBOL.get(m, m)] = pm(g[m], 3)
        rows.append(row)
    summary = pd.DataFrame(rows)
    ref = runs[runs.condition == reference].set_index(keys)
    tests = []
    for c in order:
        if c == reference:
            continue
        other = runs[runs.condition == c].set_index(keys)
        idx = ref.index.intersection(other.index)
        if len(idx) < 3:
            continue
        for m in ("SAL", "SAL_cum", "U_D", "DC", "xi_total", "success"):
            diff = (ref.loc[idx, m] - other.loc[idx, m]).values
            _, p = wilcoxon_signed_rank(ref.loc[idx, m].values, other.loc[idx, m].values)
            lo, hi = bootstrap_ci(diff)
            tests.append({"vs": labels.get(c, c), "metric": m, "n_pairs": len(idx),
                          "mean_diff (ref−other)": round(float(diff.mean()), 4), "CI95_lo": round(lo, 4),
                          "CI95_hi": round(hi, 4), "cohen_dz": round(cohen_dz(diff), 3), "p_wilcoxon": p})
    tests_df = pd.DataFrame(tests)
    if not tests_df.empty:
        tests_df["p_holm"] = holm(tests_df["p_wilcoxon"].tolist())
        tests_df["p_wilcoxon"] = tests_df["p_wilcoxon"].map(lambda v: f"{v:.2e}")
        tests_df["p_holm"] = tests_df["p_holm"].map(lambda v: f"{v:.2e}")
    return summary, tests_df
