"""Accuracy, calibration and selective-prediction metrics.

Definitions used in the paper (fixed before any model run):

* AC@k     - share of cases whose true root-cause *service* is among the first k
             distinct services of the ranking (RCAEval convention).
* Avg@k    - mean of AC@1..AC@k.
* ECE      - expected calibration error of top-1 confidence vs. top-1 correctness,
             15 bins; ``strategy="quantile"`` (equal-mass, primary) or "uniform".
* Brier    - mean squared error of top-1 confidence vs. correctness.
* Risk-coverage curve - cases sorted by confidence (descending, stable); at coverage
             i/n the selective risk is the error rate of the i most confident cases.
* AURC     - mean selective risk over the n coverage points; E-AURC subtracts the
             AURC of an oracle ordering with the same accuracy.
* False-diagnosis rate (FDR) at threshold tau - wrong answers among answered cases
             (= selective risk). ``wrong_over_all`` - wrong answered / all cases.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .tip import to_service


def service_ranking(ranks: Sequence[str]) -> List[str]:
    out: List[str] = []
    for r in ranks:
        s = to_service(r)
        if s not in out:
            out.append(s)
    return out


def hit_at_k(ranks: Sequence[str], truth_service: str, k: int) -> bool:
    return to_service(truth_service) in service_ranking(ranks)[:k]


def ac_at_k(all_ranks: Sequence[Sequence[str]], truths: Sequence[str], k: int) -> float:
    if not truths:
        return float("nan")
    return float(np.mean([hit_at_k(r, t, k) for r, t in zip(all_ranks, truths)]))


def avg_at_k(all_ranks, truths, k: int = 5) -> float:
    return float(np.mean([ac_at_k(all_ranks, truths, i) for i in range(1, k + 1)]))


def _check(conf, correct):
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if conf.shape != correct.shape or conf.ndim != 1:
        raise ValueError("conf and correct must be 1-D arrays of equal length")
    if np.any((conf < 0) | (conf > 1)):
        raise ValueError("confidences must lie in [0, 1]")
    return conf, correct


def ece(conf, correct, n_bins: int = 15, strategy: str = "quantile") -> float:
    conf, correct = _check(conf, correct)
    n = len(conf)
    if n == 0:
        return float("nan")
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
        idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
        bins = [np.where(idx == b)[0] for b in range(n_bins)]
    elif strategy == "quantile":
        # Equal-mass edges assigned by *value*, so tied confidences (common for
        # verbalised LLM confidence, e.g. many 0.9s) always share one bin.
        edges = np.unique(np.quantile(conf, np.linspace(0, 1, n_bins + 1)))
        idx = np.searchsorted(edges[1:-1], conf, side="right")
        bins = [np.where(idx == b)[0] for b in range(len(edges) - 1 if len(edges) > 1 else 1)]
    else:
        raise ValueError("strategy must be 'quantile' or 'uniform'")
    total = 0.0
    for b in bins:
        if len(b):
            total += len(b) / n * abs(correct[b].mean() - conf[b].mean())
    return float(total)


def brier(conf, correct) -> float:
    conf, correct = _check(conf, correct)
    return float(np.mean((conf - correct) ** 2)) if len(conf) else float("nan")


def risk_coverage(conf, correct):
    conf, correct = _check(conf, correct)
    order = np.argsort(-conf, kind="stable")
    errors = 1.0 - correct[order]
    i = np.arange(1, len(conf) + 1)
    return i / len(conf), np.cumsum(errors) / i


def aurc(conf, correct) -> float:
    _, risk = risk_coverage(conf, correct)
    return float(risk.mean()) if len(risk) else float("nan")


def e_aurc(conf, correct) -> float:
    conf, correct = _check(conf, correct)
    oracle = aurc(correct.astype(float), correct)  # correct cases first
    return aurc(conf, correct) - oracle


def risk_at_coverage(conf, correct, coverage: float) -> float:
    cov, risk = risk_coverage(conf, correct)
    if len(cov) == 0:
        return float("nan")
    i = int(np.ceil(coverage * len(cov))) - 1
    return float(risk[max(i, 0)])


def at_threshold(conf, correct, tau: float) -> Dict[str, float]:
    conf, correct = _check(conf, correct)
    answered = conf >= tau
    n_ans = int(answered.sum())
    wrong = int(((1 - correct) * answered).sum())
    return {
        "tau": float(tau),
        "coverage": n_ans / len(conf) if len(conf) else float("nan"),
        "selective_accuracy": 1 - wrong / n_ans if n_ans else float("nan"),
        "false_diagnosis_rate": wrong / n_ans if n_ans else float("nan"),
        "wrong_over_all": wrong / len(conf) if len(conf) else float("nan"),
    }


def threshold_for_risk(conf, correct, target_risk: float) -> float:
    """Lowest threshold whose selective risk on (calibration) data is <= target.

    Fit on the calibration split only; apply unchanged to the test split.
    Returns +inf (abstain on everything) if no threshold meets the target.
    """
    conf, correct = _check(conf, correct)
    best = np.inf
    for tau in np.unique(conf):
        r = at_threshold(conf, correct, tau)
        if r["coverage"] > 0 and r["false_diagnosis_rate"] <= target_risk:
            best = min(best, float(tau))
    return best
