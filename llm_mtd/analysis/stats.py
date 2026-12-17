"""Paired statistics without a hard SciPy dependency (SciPy is used when installed)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test; returns (statistic W, p-value)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[np.abs(d) > 1e-12]
    n = d.size
    if n == 0:
        return 0.0, 1.0
    try:
        from scipy.stats import wilcoxon  # type: ignore

        res = wilcoxon(d)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        pass
    ranks = _rankdata(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    w = min(w_plus, w_minus)
    mean = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - float(np.sum(counts ** 3 - counts)) / 48.0
    if var <= 0:
        return w, 1.0
    z = (w - mean + 0.5) / math.sqrt(var)        # continuity correction
    return w, min(1.0, 2.0 * _norm_sf(abs(z)))


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def bootstrap_ci(diff: Sequence[float], n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(diff, dtype=float)
    if d.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvalues: Sequence[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def cohen_dz(diff: Sequence[float]) -> float:
    d = np.asarray(diff, dtype=float)
    sd = d.std(ddof=1) if d.size > 1 else 0.0
    return float(d.mean() / sd) if sd > 0 else 0.0


def linregress(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1]) if n > 2 else float("nan")
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r)) if n > 2 else float("nan")
    try:
        from scipy.stats import t as tdist  # type: ignore

        p = float(2 * tdist.sf(abs(t), n - 2))
    except Exception:
        p = min(1.0, 2.0 * _norm_sf(abs(t))) if t == t else float("nan")
    return {"slope": float(slope), "intercept": float(intercept), "r": r, "p": p, "n": int(n)}
