"""Unit tests for the grouped (per-case) CRC threshold used by the registered H4 analysis (scripts/12_h3_h4.py).

Added 12 Dec 2026 (decision D-rev2) in response to an external review (M03). The function under test is imported,
not copied, so these tests check the code that produced the registered results.
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
H = import_module("12_h3_h4")
crc = H.crc_threshold_grouped


def brute_force(score, wrong, group, alpha):
    """Definition: smallest observed tau such that the CRC bound holds for tau and for every larger candidate."""
    groups, inv = np.unique(group, return_inverse=True)
    n = len(groups)
    cands = np.r_[np.inf, np.unique(score)[::-1]]
    ok = []
    for tau in cands:
        per = np.bincount(inv, weights=(score >= tau) * wrong) / np.bincount(inv)
        ok.append(n / (n + 1) * per.mean() + 1 / (n + 1) <= alpha)
    best = np.inf
    for tau, good in zip(cands, ok):
        if not good:
            break
        best = tau
    return best


def test_matches_definition_on_random_data_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n_cases = rng.integers(10, 60)
        g = np.repeat(np.arange(n_cases), 4)
        s = rng.choice(np.linspace(0, 1, 11), size=len(g))  # heavy ties, like verbalised confidence
        w = (rng.random(len(g)) > s).astype(float)  # higher score -> more often right
        for alpha in (0.05, 0.10, 0.20, 0.30):
            assert crc(s, w, g, alpha) == brute_force(s, w, g, alpha)


def test_loss_is_monotone_so_threshold_is_monotone_in_alpha():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(50), 4)
    s = rng.random(len(g))
    w = (rng.random(len(g)) > s).astype(float)
    taus = [crc(s, w, g, a) for a in (0.05, 0.10, 0.20, 0.40)]
    assert all(t1 >= t2 for t1, t2 in zip(taus, taus[1:]))


def test_all_correct_answers_everything_when_bound_allows():
    g = np.repeat(np.arange(20), 4)
    s = np.linspace(0, 1, len(g))
    assert crc(s, np.zeros(len(g)), g, 0.10) == s.min()  # 1/(n+1) = 0.048 <= 0.10


def test_all_wrong_answers_only_as_much_as_the_budget_allows():
    # with every run wrong, CRC may still answer the few top runs whose loss fits within alpha
    g = np.repeat(np.arange(20), 4)
    s = np.linspace(0, 1, len(g))
    w = np.ones(len(g))
    tau = crc(s, w, g, 0.10)
    n = 20
    def bound(t):
        per = np.bincount(g, weights=(s >= t) * w) / 4
        return n / (n + 1) * per.mean() + 1 / (n + 1)
    assert bound(tau) <= 0.10
    lower = s[s < tau].max()
    assert bound(lower) > 0.10
    assert crc(s, w, g, 1 / 21) == np.inf  # no budget left beyond the finite-sample term


def test_alpha_below_finite_sample_term_abstains():
    g = np.repeat(np.arange(5), 4)  # 1/(n+1) = 0.167
    s = np.linspace(0, 1, len(g))
    assert crc(s, np.zeros(len(g)), g, 0.10) == np.inf


def test_tied_scores_are_answered_together():
    g = np.repeat(np.arange(30), 2)
    s = np.r_[np.full(30, 0.9), np.full(30, 0.5)]
    w = np.r_[np.zeros(30), np.ones(30)]
    tau = crc(s, w, g, 0.20)
    assert tau == 0.9  # all 0.9 runs answered, no 0.5 run answered
    assert np.all((s >= tau) == (s == 0.9))


def test_case_level_loss_weights_cases_not_runs():
    # one case with 4 wrong runs must count as one case-level loss of 1, not as 4 run-level losses
    g = np.r_[np.repeat(0, 4), np.arange(1, 41)]
    s = np.ones(len(g))
    w = np.r_[np.ones(4), np.zeros(40)]
    # case-level mean loss = 1/41; bound = 41/42 * 1/41 + 1/42 = 2/42 = 0.0476
    assert crc(s, w, g, 0.05) == 1.0
    assert crc(s, w, g, 0.04) == np.inf


@pytest.mark.parametrize("alpha", [0.10, 0.20])
def test_empirical_risk_control_in_expectation(alpha):
    # exchangeable synthetic cases: mean realised test loss over many draws stays <= alpha (+ Monte-Carlo slack)
    rng = np.random.default_rng(2)
    losses = []
    for _ in range(400):
        n = 80
        g = np.repeat(np.arange(2 * n), 4)
        s = rng.random(len(g))
        w = (rng.random(len(g)) > 0.4 + 0.5 * s).astype(float)
        cal = g < n
        tau = crc(s[cal], w[cal], g[cal], alpha)
        losses.append(np.mean((s[~cal] >= tau) * w[~cal]))
    assert np.mean(losses) <= alpha + 0.01
