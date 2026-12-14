"""Statistical tests used in the paper (paired designs: same cases, two methods)."""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np
from scipy import stats as st


def paired_bootstrap_ci(
    a: Sequence,
    b: Sequence,
    statistic: Callable[[np.ndarray], float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> Dict[str, float]:
    """Percentile CI for statistic(a) - statistic(b), resampling cases jointly.

    ``a`` and ``b`` are per-case arrays (rows may be tuples, e.g. (conf, correct)).
    """
    a, b = np.asarray(a), np.asarray(b)
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        diffs[i] = statistic(a[idx]) - statistic(b[idx])
    point = statistic(a) - statistic(b)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> Dict[str, float]:
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(st.binomtest(n01, n, 0.5).pvalue)
    return {"a_only": n01, "b_only": n10, "p_value": p}


def cohens_h(p1: float, p2: float) -> float:
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def holm(pvalues: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    """Holm-Bonferroni step-down; returns adjusted p and reject flag per hypothesis."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[name] = {"p": p, "p_holm": adj, "reject": adj <= alpha}
    return out
