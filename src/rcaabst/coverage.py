"""Evidence-coverage features, computed from a (possibly degraded) case only.

These features feed the evidence-aware confidence estimator (contribution C2).
They are deliberately computed from what a deployed system could observe — the
task view itself — and never from the hidden mask manifest or the answers file.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .io import file_path, load_task
from .tip import TIME_COLUMNS, first_column, to_service


def _services_in_columns(columns) -> set:
    return {to_service(c) for c in columns if c not in TIME_COLUMNS}


def evidence_coverage(case_dir: str | Path) -> dict:
    case_dir = Path(case_dir)
    task = load_task(case_dir)
    candidates = set(task.get("candidate_services", []))
    n = max(len(candidates), 1)
    inject = int(task["inject_time"])
    w = task["standard_window"]
    half = inject - int(w["start"])
    feats = {"n_candidate_services": len(candidates)}
    seen: set = set()  # candidate services with data in at least one modality

    m = file_path(case_dir, task, "metrics")
    feats["has_metrics"] = int(m is not None)
    if m is not None:
        df = pd.read_csv(m, low_memory=False)
        svc_m = _services_in_columns(df.columns) & candidates
        seen |= svc_m
        feats["frac_services_with_metrics"] = len(svc_m) / n
        t = pd.to_numeric(df["time"], errors="coerce")
        post = ((t >= inject) & (t < inject + half)).sum()
        pre = ((t < inject) & (t >= inject - half)).sum()
        feats["post_fault_metric_coverage"] = min(float(post) / max(half, 1), 1.0)
        feats["pre_fault_metric_coverage"] = min(float(pre) / max(half, 1), 1.0)
    else:
        feats.update(frac_services_with_metrics=0.0, post_fault_metric_coverage=0.0, pre_fault_metric_coverage=0.0)

    lg = file_path(case_dir, task, "logs")
    feats["has_logs"] = int(lg is not None)
    if lg is not None:
        header = list(pd.read_csv(lg, nrows=0).columns)
        svc = first_column(header, ["container_name", "service", "container"])
        if svc:
            s = pd.read_csv(lg, usecols=[svc], dtype=str, keep_default_na=False)[svc].map(to_service)
            seen |= set(s) & candidates
            feats["frac_services_with_logs"] = len(set(s) & candidates) / n
            feats["n_log_lines"] = int(len(s))
        else:
            feats["frac_services_with_logs"], feats["n_log_lines"] = 0.0, 0
    else:
        feats["frac_services_with_logs"], feats["n_log_lines"] = 0.0, 0

    tr = file_path(case_dir, task, "traces")
    feats["has_traces"] = int(tr is not None)
    if tr is not None:
        header = list(pd.read_csv(tr, nrows=0).columns)
        cols = [c for c in ("serviceName", "traceID") if c in header]
        d = pd.read_csv(tr, usecols=cols, dtype=str, keep_default_na=False)
        svc_t = set(d["serviceName"].map(to_service)) & candidates if "serviceName" in d else set()
        seen |= svc_t
        feats["frac_services_with_traces"] = len(svc_t) / n
        feats["n_spans"] = int(len(d))
        feats["n_traces"] = int(d["traceID"].nunique()) if "traceID" in d else 0
    else:
        feats.update(frac_services_with_traces=0.0, n_spans=0, n_traces=0)

    feats["n_modalities"] = feats["has_metrics"] + feats["has_logs"] + feats["has_traces"]
    feats["frac_services_fully_dark"] = 1.0 - len(seen) / n
    return feats
