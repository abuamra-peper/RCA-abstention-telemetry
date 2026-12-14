"""Synthetic RCAEval-style blind task view used by all tests.

One dataset ("syn-ob") with 4 services and 3 cases. In every case a planted fault
starts at INJECT: the root-cause service's CPU jumps, its spans slow down and fail,
and its caller logs errors. Layout and column names follow `rcaeval-agent export`.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

START = 1_700_000_000
INJECT = START + 600
END = START + 1200
SERVICES = ["adservice", "cartservice", "checkoutservice", "frontend"]
CALLER = {"cartservice": "checkoutservice", "adservice": "frontend", "checkoutservice": "frontend"}


def _case(case_dir: Path, case_id: str, rc: str, seed: int):
    rng = np.random.default_rng(seed)
    case_dir.mkdir(parents=True)
    t = np.arange(START, END)
    m = {"time": t}
    for s in SERVICES:
        jump = (t >= INJECT) * (8.0 if s == rc else 0.0)
        m[f"{s}_cpu"] = 1 + 0.1 * rng.standard_normal(len(t)) + jump
        m[f"{s}_mem"] = 5 + 0.1 * rng.standard_normal(len(t))
        m[f"{s}_latency-50"] = 10 + rng.standard_normal(len(t))
        m[f"{s}_latency-90"] = 20 + rng.standard_normal(len(t)) + (t >= INJECT) * (5.0 if s == rc else 0.0)
    pd.DataFrame(m).to_csv(case_dir / "metrics.csv", index=False)

    logs = []
    for ts in range(START, END, 5):
        logs.append({"time": "00:00", "timestamp": ts * 10**9, "container_name": "frontend", "message": "INFO ok"})
        if ts >= INJECT:
            logs.append({"time": "00:00", "timestamp": ts * 10**9, "container_name": CALLER.get(rc, "frontend"),
                         "message": f"ERROR calling {rc} failed"})
        logs.append({"time": "00:00", "timestamp": ts * 10**9, "container_name": rc, "message": "INFO tick"})
    pd.DataFrame(logs).to_csv(case_dir / "logs.csv", index=False)

    bins = list(range(START, END, 15))
    logts = {"time": bins, "frontend_1": [3] * len(bins),
             f"{CALLER.get(rc, 'frontend')}_2": [10 if b >= INJECT else 0 for b in bins],
             f"{rc}_3": [2] * len(bins)}
    pd.DataFrame(logts).to_csv(case_dir / "logts.csv", index=False)
    (case_dir / "log_templates.json").write_text(json.dumps({"1": {"template": "INFO ok"}}))

    spans = []
    for i, ts in enumerate(range(START, END, 2)):
        after = ts >= INJECT
        tid = f"{case_id}-t{i}"
        for j, s in enumerate(SERVICES):
            slow = after and s == rc
            spans.append({"time": "00:00", "traceID": tid, "spanID": f"{tid}-{j}", "serviceName": s,
                          "methodName": "", "operationName": f"op_{s}", "startTimeMillis": ts * 1000,
                          "startTime": ts * 10**6, "duration": 90_000 if slow else 1000 + int(rng.integers(0, 50)),
                          "statusCode": 500 if slow else 0, "parentSpanID": ""})
    tr = pd.DataFrame(spans)
    tr.to_csv(case_dir / "traces.csv", index=False)
    # released-style trace series (content irrelevant: TIP always recomputes)
    pd.DataFrame({"time": bins, f"{rc}_op_{rc}": [1] * len(bins)}).to_csv(case_dir / "tracets_err.csv", index=False)
    pd.DataFrame({"time": bins, f"{rc}_op_{rc}": [1] * len(bins)}).to_csv(case_dir / "tracets_lat.csv", index=False)

    indicators = sorted(f"{s}_{k}" for s in SERVICES for k in ("cpu", "mem", "latency"))
    task = {
        "schema_version": 1, "case_id": case_id, "dataset": "syn-ob", "system": "Synthetic",
        "inject_time": INJECT, "standard_window": {"start": INJECT - 600, "end": INJECT + 600},
        "files": {"metrics": "metrics.csv", "logs": "logs.csv", "logts": "logts.csv",
                  "log_templates": "log_templates.json", "traces": "traces.csv",
                  "tracets_err": "tracets_err.csv", "tracets_lat": "tracets_lat.csv"},
        "candidate_services": SERVICES, "candidate_indicators": indicators, "answer_format": "...",
    }
    (case_dir / "task.json").write_text(json.dumps(task, indent=2))


@pytest.fixture
def view(tmp_path):
    """Returns (task_dir, answers_path, answers dict)."""
    tasks = tmp_path / "tasks"
    d = tasks / "syn-ob"
    rcs = ["cartservice", "adservice", "checkoutservice"]
    ids = [f"syn-ob-{i:04d}" for i in range(1, 4)]
    for i, (cid, rc) in enumerate(zip(ids, rcs)):
        _case(d / "cases" / cid, cid, rc, seed=i)
    (d / "manifest.json").write_text(json.dumps({"dataset": "syn-ob", "n_cases": 3, "case_ids": ids}))
    answers = {cid: {"case_id": cid, "dataset": "syn-ob", "service": rc, "fault": "cpu"} for cid, rc in zip(ids, rcs)}
    ap = tasks / "syn-ob.answers.jsonl"
    ap.write_text("".join(json.dumps(a) + "\n" for a in answers.values()))
    return d, ap, answers
