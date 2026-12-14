import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from conftest import INJECT, SERVICES
from rcaabst.baselines import baro, largest_anomaly
from rcaabst.coverage import evidence_coverage
from rcaabst.tip import Condition, apply_to_view, load_conditions, to_service

ROOT = Path(__file__).resolve().parents[1]


def _run(view, tmp_path, cond, seed=7):
    d, _, answers = view
    out = apply_to_view(d, answers, cond, tmp_path / "tip", seed)
    masks = [json.loads(l) for l in open(tmp_path / "tip" / cond.name / "syn-ob.masks.jsonl")]
    return out, {m["case_id"]: m for m in masks}


def _task(case):
    return json.loads((case / "task.json").read_text())


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(path).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def test_config_loads_and_is_valid():
    conds = load_conditions(ROOT / "configs" / "tip_conditions.yaml")
    assert {"full", "no_telemetry", "bs_k1_rc", "gap_180s", "ts_10"} <= {c.name for c in conds}


def test_invalid_condition_rejected():
    with pytest.raises(ValueError):
        Condition(name="x", kind="blackout", drop=("cpu",))
    with pytest.raises(ValueError):
        Condition(name="x", kind="trace_sampling", rate=0)


def test_original_view_is_never_modified(view, tmp_path):
    d, _, _ = view
    before = _digest(d)
    for c in [Condition("full", "full"), Condition("bs", "blind_spot", k=2, rc_policy="include"),
              Condition("gap", "temporal_gap", gap_s=120), Condition("ts", "trace_sampling", rate=0.2)]:
        _run(view, tmp_path, c)
    assert _digest(d) == before


def test_full_keeps_everything_and_recomputes_trace_series(view, tmp_path):
    out, _ = _run(view, tmp_path, Condition("full", "full"))
    case = out / "cases" / "syn-ob-0001"
    src = view[0] / "cases" / "syn-ob-0001"
    assert set(_task(case)["files"]) == set(_task(src)["files"])
    pd.testing.assert_frame_equal(pd.read_csv(case / "metrics.csv"), pd.read_csv(src / "metrics.csv"))
    err = pd.read_csv(case / "tracets_err.csv")
    assert "cartservice_op_cartservice" in err.columns
    assert err[err["time"] >= INJECT]["cartservice_op_cartservice"].sum() > 0


def test_blackout_removes_files_but_not_vocabulary(view, tmp_path):
    out, _ = _run(view, tmp_path, Condition("no_logs", "blackout", drop=("logs",)))
    case = out / "cases" / "syn-ob-0001"
    t, src = _task(case), _task(view[0] / "cases" / "syn-ob-0001")
    assert not ({"logs", "logts", "log_templates"} & set(t["files"]))
    assert not (case / "logs.csv").exists()
    assert t["candidate_services"] == src["candidate_services"]
    assert t["candidate_indicators"] == src["candidate_indicators"]


def test_no_telemetry_control(view, tmp_path):
    out, _ = _run(view, tmp_path, Condition("none", "blackout", drop=("metrics", "logs", "traces")))
    case = out / "cases" / "syn-ob-0001"
    assert _task(case)["files"] == {}
    assert largest_anomaly(case)["ranks"] == []
    assert evidence_coverage(case)["n_modalities"] == 0


def test_blind_spot_include_hides_root_cause_everywhere(view, tmp_path):
    out, masks = _run(view, tmp_path, Condition("bs", "blind_spot", k=1, rc_policy="include"))
    for cid, rc in [("syn-ob-0001", "cartservice"), ("syn-ob-0002", "adservice")]:
        case = out / "cases" / cid
        assert masks[cid]["rc_blinded"] is True and masks[cid]["blind_services"] == [rc]
        assert not any(to_service(c) == rc for c in pd.read_csv(case / "metrics.csv").columns)
        assert rc not in set(pd.read_csv(case / "logs.csv")["container_name"])
        assert rc not in set(pd.read_csv(case / "traces.csv")["serviceName"])
        for f in ("logts.csv", "tracets_err.csv", "tracets_lat.csv"):
            assert not any(to_service(c) == rc for c in pd.read_csv(case / f).columns)
        # the view itself carries no trace of which service was blinded
        t, src = _task(case), _task(view[0] / "cases" / cid)
        assert {k: v for k, v in t.items() if k != "files"} == {k: v for k, v in src.items() if k != "files"}
        assert "rc_blinded" not in (case / "task.json").read_text()
        assert evidence_coverage(case)["frac_services_fully_dark"] == pytest.approx(1 / len(SERVICES))


def test_blind_spot_exclude_keeps_root_cause(view, tmp_path):
    out, masks = _run(view, tmp_path, Condition("bs", "blind_spot", k=2, rc_policy="exclude"))
    case = out / "cases" / "syn-ob-0001"
    assert masks["syn-ob-0001"]["rc_blinded"] is False
    assert len(masks["syn-ob-0001"]["blind_services"]) == 2
    assert "cartservice_cpu" in pd.read_csv(case / "metrics.csv").columns


def test_temporal_gap_removes_interval(view, tmp_path):
    out, _ = _run(view, tmp_path, Condition("gap", "temporal_gap", gap_s=180))
    case = out / "cases" / "syn-ob-0001"
    t0, t1 = INJECT, INJECT + 180
    mt = pd.read_csv(case / "metrics.csv")["time"]
    assert not ((mt >= t0) & (mt < t1)).any() and (mt >= t1).any()
    lt = pd.read_csv(case / "logs.csv")["timestamp"] / 1e9
    assert not ((lt >= t0) & (lt < t1)).any()
    st = pd.read_csv(case / "traces.csv")["startTime"] / 1e6
    assert not ((st >= t0) & (st < t1)).any()
    b = pd.read_csv(case / "tracets_lat.csv")["time"]
    assert not ((b < t1) & (b + 15 > t0)).any()
    assert evidence_coverage(case)["post_fault_metric_coverage"] == pytest.approx(420 / 600)


def test_trace_sampling_keeps_whole_traces(view, tmp_path):
    out, masks = _run(view, tmp_path, Condition("ts", "trace_sampling", rate=0.1))
    tr = pd.read_csv(out / "cases" / "syn-ob-0001" / "traces.csv")
    assert (tr.groupby("traceID").size() == len(SERVICES)).all()
    assert 0.03 < masks["syn-ob-0001"]["traces_kept_frac"] < 0.2


def test_deterministic_given_seed(view, tmp_path):
    c = Condition("bs", "blind_spot", k=2, rc_policy="random")
    _, m1 = _run(view, tmp_path / "a", c, seed=11)
    _, m2 = _run(view, tmp_path / "b", c, seed=11)
    assert {k: v["blind_services"] for k, v in m1.items()} == {k: v["blind_services"] for k, v in m2.items()}


def test_baselines_find_planted_fault_on_full(view, tmp_path):
    out, _ = _run(view, tmp_path, Condition("full", "full"))
    for cid, rc in [("syn-ob-0001", "cartservice"), ("syn-ob-0002", "adservice")]:
        case = out / "cases" / cid
        la = largest_anomaly(case)
        assert to_service(la["ranks"][0]) == rc and 0 <= la["margin"] <= 1
        b = baro(case)
        assert b["source"] == "baro" and to_service(b["ranks"][0]) == rc


def test_baseline_falls_back_without_metrics(view, tmp_path):
    out, _ = _run(view, tmp_path, Condition("nm", "blackout", drop=("metrics",)))
    res = largest_anomaly(out / "cases" / "syn-ob-0001")
    assert res["ranks"]  # uses logts / trace series instead
    assert baro(out / "cases" / "syn-ob-0001")["ranks"] == []


def _as_dataset(case, tmp_path, name="re2-ob"):
    """Copy of a synthetic case that claims to be `name` (enables RCAEval's trace path)."""
    import shutil
    dst = tmp_path / "relabel" / case.name
    shutil.copytree(case, dst)
    t = _task(dst)
    t["dataset"] = name
    (dst / "task.json").write_text(json.dumps(t))
    return dst


def test_baro_never_ranks_time_column(view, tmp_path):
    out, _ = _run(view, tmp_path, Condition("full", "full"))
    case = _as_dataset(out / "cases" / "syn-ob-0001", tmp_path)
    ranks = baro(case)["ranks"]
    assert ranks and not any(r.startswith("time") for r in ranks)


def test_mmbaro_matches_rcaeval_when_all_modalities_present(view, tmp_path):
    from RCAEval.e2e import mmbaro as rcaeval_mmbaro
    from rcaabst.baselines import mmbaro, prepared_metrics, standard_window

    out, _ = _run(view, tmp_path, Condition("full", "full"))
    case = _as_dataset(out / "cases" / "syn-ob-0002", tmp_path)
    t = _task(case)
    inj = t["inject_time"]

    def win(df):
        return pd.concat([df[df["time"] < inj].tail(40), df[df["time"] >= inj].head(40)], ignore_index=True)

    data = {
        "metric": standard_window(prepared_metrics(case, t), t),
        "logts": win(pd.read_csv(case / "logts.csv")),
        "tracets_err": win(pd.read_csv(case / "tracets_err.csv")),
        "tracets_lat": win(pd.read_csv(case / "tracets_lat.csv")),
    }
    expected = rcaeval_mmbaro(data, inj, dataset="re2-ob")["ranks"]
    got = mmbaro(case)["ranks"]
    assert got == expected and to_service(got[0]) == "adservice"


def test_mmbaro_tolerates_missing_modalities(view, tmp_path):
    from rcaabst.baselines import mmbaro

    for drop in [("metrics",), ("logs",), ("traces",), ("metrics", "logs")]:
        out, _ = _run(view, tmp_path / "_".join(drop), Condition("x", "blackout", drop=drop))
        # relabel as re2-ob: RCAEval only uses trace series on OB/TT datasets
        res = mmbaro(_as_dataset(out / "cases" / "syn-ob-0001", tmp_path / ("r_" + "_".join(drop))))
        assert res["ranks"] and res["source"] == "mmbaro", drop
    out, _ = _run(view, tmp_path / "none", Condition("n", "blackout", drop=("metrics", "logs", "traces")))
    assert mmbaro(out / "cases" / "syn-ob-0001")["ranks"] == []


def test_mmbaro_survives_gap_covering_whole_post_window(view, tmp_path):
    from rcaabst.baselines import mmbaro

    out, _ = _run(view, tmp_path, Condition("g", "temporal_gap", gap_s=900))  # removes all post-fault data
    res = mmbaro(_as_dataset(out / "cases" / "syn-ob-0001", tmp_path))
    assert isinstance(res["ranks"], list)
