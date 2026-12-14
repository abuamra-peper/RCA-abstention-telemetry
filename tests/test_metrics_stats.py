import numpy as np
import pytest

from rcaabst import metrics as M
from rcaabst import stats as S


def test_service_level_hits():
    ranks = ["cartservice_cpu", "cartservice_mem", "frontend_latency", "carts-db_cpu"]
    assert M.service_ranking(ranks) == ["cartservice", "frontend", "carts"]
    assert M.hit_at_k(ranks, "frontend", 2) and not M.hit_at_k(ranks, "frontend", 1)
    assert M.ac_at_k([ranks, ["x"]], ["cartservice", "cartservice"], 1) == 0.5


def test_ece_zero_for_perfect_calibration_and_large_for_overconfidence():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 20000)
    correct = rng.uniform(0, 1, 20000) < conf
    assert M.ece(conf, correct) < 0.02
    assert M.ece(conf, correct, strategy="uniform") < 0.02
    assert M.ece(np.full(1000, 0.95), np.r_[np.ones(500), np.zeros(500)]) == pytest.approx(0.45)


def test_brier():
    assert M.brier([1.0, 0.0], [1, 0]) == 0.0
    assert M.brier([0.5, 0.5], [1, 0]) == 0.25


def test_risk_coverage_and_aurc():
    conf = [0.9, 0.8, 0.7, 0.6]
    correct = [1, 1, 0, 0]
    cov, risk = M.risk_coverage(conf, correct)
    assert list(cov) == [0.25, 0.5, 0.75, 1.0]
    assert list(risk) == [0, 0, pytest.approx(1 / 3), 0.5]
    assert M.e_aurc(conf, correct) == pytest.approx(0.0)  # already oracle order
    assert M.e_aurc([0.1, 0.2, 0.8, 0.9], correct) > 0
    assert M.risk_at_coverage(conf, correct, 0.5) == 0.0


def test_threshold_selection():
    conf = np.array([0.95, 0.9, 0.85, 0.5, 0.4])
    correct = np.array([1, 1, 1, 0, 1])
    tau = M.threshold_for_risk(conf, correct, 0.0)
    assert tau == 0.85
    r = M.at_threshold(conf, correct, tau)
    assert r["coverage"] == 0.6 and r["false_diagnosis_rate"] == 0.0
    assert M.threshold_for_risk(conf, np.zeros(5), 0.1) == np.inf


def test_confidence_range_checked():
    with pytest.raises(ValueError):
        M.ece([1.2], [1])


def test_stats():
    a = np.array([1] * 30 + [0] * 10, bool)
    b = np.array([1] * 20 + [0] * 20, bool)
    r = S.mcnemar_exact(a, b)
    assert r["a_only"] == 10 and r["b_only"] == 0 and r["p_value"] < 0.01
    ci = S.paired_bootstrap_ci(a.astype(float), b.astype(float), np.mean, n_resamples=2000)
    assert ci["ci_low"] > 0 and ci["diff"] == pytest.approx(0.25)
    assert S.cohens_h(0.5, 0.5) == 0
    assert S.cliffs_delta([3, 4], [1, 2]) == 1.0
    h = S.holm({"H1": 0.01, "H2": 0.04, "H3": 0.03})
    assert h["H1"]["reject"] and not h["H2"]["reject"]
