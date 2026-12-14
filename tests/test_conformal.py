"""Monte-Carlo checks that each procedure's guarantee holds on exchangeable data."""
import numpy as np
import pytest

from rcaabst import conformal as C

ALPHA = 0.1


def _draw(rng, n):
    """Confidence correlated with correctness, like a usable but imperfect signal."""
    conf = rng.uniform(0, 1, n)
    wrong = rng.uniform(0, 1, n) > 0.2 + 0.75 * conf  # error prob falls with conf
    return conf, wrong


def test_crc_controls_answered_and_wrong_rate():
    rng = np.random.default_rng(0)
    risks = []
    for _ in range(400):
        c_cal, w_cal = _draw(rng, 200)
        c_te, w_te = _draw(rng, 2000)
        tau = C.crc_threshold(c_cal, w_cal, ALPHA)
        risks.append(np.mean((c_te >= tau) * w_te))
    assert np.mean(risks) <= ALPHA + 0.005


def test_crc_abstains_when_alpha_too_small():
    assert C.crc_threshold([0.9, 0.8], [0, 0], alpha=0.2) == np.inf  # 1/(n+1) = 1/3 > alpha


def _ltt_trials(rng, draw, trials=400, n_cal=300, delta=0.1):
    violations, finite = 0, 0
    for _ in range(trials):
        c_cal, w_cal = draw(rng, n_cal)
        c_te, w_te = draw(rng, 4000)
        tau = C.ltt_selective_threshold(c_cal, w_cal, ALPHA, delta)
        if np.isfinite(tau) and (c_te >= tau).sum() > 0:
            finite += 1
            violations += w_te[c_te >= tau].mean() > ALPHA
    return violations / trials, finite / trials


def test_ltt_validity_on_weak_signal():
    # validity must hold whatever the signal quality (here power is low by design)
    viol, _ = _ltt_trials(np.random.default_rng(1), _draw)
    assert viol <= 0.1 + 0.03


def test_ltt_power_on_strong_signal():
    def strong(rng, n):
        conf = rng.uniform(0, 1, n)
        return conf, rng.uniform(0, 1, n) < 0.3 * (1 - conf)
    viol, answered_frac = _ltt_trials(np.random.default_rng(3), strong)
    assert viol <= 0.1 + 0.03
    assert answered_frac > 0.7  # power sanity check only; validity is the guarantee


def test_conformal_sets_coverage():
    rng = np.random.default_rng(2)
    services = [f"s{i}" for i in range(10)]

    def case():
        truth = services[rng.integers(10)]
        logits = rng.normal(0, 1, 10)
        logits[services.index(truth)] += rng.normal(1.5, 1.0)
        p = np.exp(logits) / np.exp(logits).sum()
        return dict(zip(services, p)), truth

    covs, sizes = [], []
    for _ in range(200):
        cal = [case() for _ in range(150)]
        q = C.fit_conformal_sets([p for p, _ in cal], [t for _, t in cal], ALPHA)
        test = [case() for _ in range(500)]
        sets = [C.conformal_set(p, services, q) for p, _ in test]
        covs.append(np.mean([t in s for s, (_, t) in zip(sets, test)]))
        sizes.append(np.mean([len(s) for s in sets]))
    assert np.mean(covs) >= 1 - ALPHA - 0.01
    assert np.mean(sizes) < len(services)  # informative, not trivial


def test_ltt_default_min_answered_allows_zero_error_pass():
    conf = np.linspace(1, 0.5, 60)
    tau = C.ltt_selective_threshold(conf, np.zeros(60), alpha=0.1, delta=0.1)
    assert np.isfinite(tau)


def test_vote_probabilities():
    p = C.vote_probabilities(["a", "a", "b", "a", "x"], ["a", "b", "c"])
    assert p == pytest.approx({"a": 0.6, "b": 0.2, "c": 0.0})
    assert C.conformal_quantile([0.1, 0.2, 0.3], 0.1) == np.inf  # n too small for 90%
