"""Distribution-free abstention and set-valued output (upgrade U1).

Three procedures, all fitted on a calibration split only and applied unchanged to
the test split. Each gives a guarantee under exchangeability of calibration and
test cases; the paper measures how often each guarantee holds empirically, also
where exchangeability is broken on purpose (leave-one-system-out, unseen TIP
conditions).

1. ``crc_threshold`` - conformal risk control for the loss
   L_i(tau) = 1{conf_i >= tau and diagnosis_i wrong}, which is non-increasing in tau.
   Guarantee (marginal): E[L_test(tau_hat)] <= alpha, i.e. the probability that the
   system answers *and* is wrong on a new incident is at most alpha.
2. ``ltt_selective_threshold`` - Learn-then-Test style fixed-sequence testing.
   Guarantee (high probability over the calibration draw): with probability >= 1-delta,
   the *selective* risk (error rate among answered incidents) of tau_hat is <= alpha.
3. ``conformal_sets`` - split-conformal prediction sets over candidate services.
   Guarantee (marginal): P(true root-cause service in set) >= 1-alpha. Used when the
   system abstains from a single answer: it returns a short list instead of nothing.

Foundational references (bibliographic details to be verified at manuscript stage):
Angelopoulos, Bates et al., "Conformal Risk Control"; Angelopoulos et al., "Learn then
Test"; Geifman & El-Yaniv (2017), selective classification; Vovk et al., conformal
prediction.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats as st


def _arrays(conf, wrong):
    conf = np.asarray(conf, dtype=float)
    wrong = np.asarray(wrong, dtype=float)
    if conf.shape != wrong.shape or conf.ndim != 1 or len(conf) == 0:
        raise ValueError("conf and wrong must be non-empty 1-D arrays of equal length")
    return conf, wrong


def _candidate_thresholds(conf: np.ndarray) -> np.ndarray:
    """Distinct confidence values plus +inf (answer nothing), sorted descending."""
    return np.r_[np.inf, np.unique(conf)[::-1]]


def crc_threshold(conf: Sequence[float], wrong: Sequence[bool], alpha: float) -> float:
    """Smallest tau with (n/(n+1)) * Rhat(tau) + 1/(n+1) <= alpha  (loss bounded by B=1).

    Returns +inf (abstain on everything) when no threshold qualifies, e.g. alpha < 1/(n+1).
    """
    conf, wrong = _arrays(conf, wrong)
    n = len(conf)
    best = np.inf
    for tau in _candidate_thresholds(conf):  # descending tau => loss non-decreasing
        rhat = float(np.mean((conf >= tau) * wrong))
        if n / (n + 1) * rhat + 1 / (n + 1) <= alpha:
            best = tau
        else:
            break  # monotone loss: once violated, all smaller tau violate too
    return float(best)


def binomial_pvalue(errors: int, n: int, alpha: float) -> float:
    """Exact one-sided p-value for H0: error rate > alpha, given `errors` out of `n`."""
    if n == 0:
        return 1.0
    return float(st.binom.cdf(errors, n, alpha))


def ltt_selective_threshold(
    conf: Sequence[float], wrong: Sequence[bool], alpha: float, delta: float = 0.1, min_answered: int | None = None
) -> float:
    """Fixed-sequence test from the most to the least confident threshold.

    At each tau, test H0: selective risk(tau) > alpha with an exact binomial p-value;
    keep lowering tau while H0 is rejected at level delta, stop at the first failure.
    Fixed-sequence testing controls the family-wise error rate at delta, so with
    probability >= 1-delta the returned tau has selective risk <= alpha.
    Returns +inf if not even the most confident threshold passes.

    Thresholds answering fewer than ``min_answered`` cases are skipped, because with
    so few cases even zero errors cannot reject H0 and the sequence would stop at
    once. The default, ceil(log(delta) / log(1 - alpha)), is the smallest count at
    which zero errors can pass; it depends only on (alpha, delta), not on the data,
    so the fixed testing order - and the guarantee - are unchanged.
    """
    conf, wrong = _arrays(conf, wrong)
    if min_answered is None:
        min_answered = int(np.ceil(np.log(delta) / np.log(1 - alpha)))
    best = np.inf
    for tau in _candidate_thresholds(conf)[1:]:
        answered = conf >= tau
        n_ans = int(answered.sum())
        if n_ans < min_answered:
            continue
        p = binomial_pvalue(int(wrong[answered].sum()), n_ans, alpha)
        if p <= delta:
            best = tau
        else:
            break
    return float(best)


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """The ceil((n+1)(1-alpha))/n empirical quantile of calibration scores (+inf if > n)."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.inf) if k > n else float(s[k - 1])


def nonconformity(probs: Dict[str, float], truth: str) -> float:
    """LAC score 1 - p(true service); services missing from `probs` get p = 0."""
    return 1.0 - float(probs.get(truth, 0.0))


def fit_conformal_sets(cal_probs: List[Dict[str, float]], cal_truths: List[str], alpha: float) -> float:
    return conformal_quantile([nonconformity(p, t) for p, t in zip(cal_probs, cal_truths)], alpha)


def conformal_set(probs: Dict[str, float], candidates: Sequence[str], qhat: float) -> List[str]:
    """Services whose score 1 - p is <= qhat, most probable first."""
    out = [s for s in candidates if 1.0 - float(probs.get(s, 0.0)) <= qhat]
    return sorted(out, key=lambda s: -float(probs.get(s, 0.0)))


def vote_probabilities(top1_answers: Sequence[str], candidates: Sequence[str], smoothing: float = 0.0) -> Dict[str, float]:
    """Self-consistency distribution over services from K independent agent runs."""
    k = len(top1_answers)
    counts = {c: smoothing for c in candidates}
    for a in top1_answers:
        if a in counts:
            counts[a] += 1.0
    total = k + smoothing * len(candidates)
    return {c: v / total for c, v in counts.items()} if total > 0 else {c: 0.0 for c in candidates}
