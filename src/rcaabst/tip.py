"""Telemetry Incompleteness Protocol (TIP).

Creates degraded copies of an RCAEval blind task view under controlled, seeded
conditions. Four degradation families are implemented, each motivated by a
documented production cause of missing observability data (agent/collector
crashes, scrape failures, ingestion limits, aggressive sampling):

* ``blackout``       - whole modalities (metrics / logs / traces) are absent.
* ``blind_spot``     - all telemetry of ``k`` services is absent.
* ``temporal_gap``   - all telemetry in a time interval after the fault is absent.
* ``trace_sampling`` - only a fraction of traces (whole traces) is kept.

Design rules (leakage control):

1. The degraded view keeps ``candidate_services`` / ``candidate_indicators``
   unchanged, so the answer vocabulary is identical across conditions and the
   view itself never reveals which service was blinded.
2. Everything that depends on the ground truth (e.g. whether the root-cause
   service was blinded) is written to a *separate* mask manifest that must be
   kept away from models, exactly like the answers file.
3. Trace-derived series (``tracets_err``/``tracets_lat``) are recomputed from the
   (possibly reduced) spans with RCAEval's own ``trace_series`` in **every**
   condition, including ``full``, so that recomputation is never confounded with
   degradation.
4. Randomness is derived from (global seed, condition name, case id) only, so
   results do not depend on processing order.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .io import MODALITY_KEYS, file_path, fresh_path, link_or_copy, load_task, save_task

TRACE_BIN_SECONDS = 15  # RCAEval logts/tracets bin width
TIME_COLUMNS = ("time", "time.1")


def to_service(name: str) -> str:
    """Same rule as RCAEval.benchmark.scoring.to_service (kept local to avoid import cost)."""
    return str(name).split("_")[0].replace("-db", "")


def to_seconds(values: pd.Series) -> pd.Series:
    """Unix timestamps in s, ms, us or ns, as float seconds (as RCAEval's toolkit)."""
    values = pd.to_numeric(values, errors="coerce")
    sample = values.dropna()
    if sample.empty:
        return values
    magnitude = sample.iloc[0]
    for threshold, scale in ((1e17, 1e9), (1e14, 1e6), (1e11, 1e3)):
        if magnitude > threshold:
            return values / scale
    return values


def first_column(columns: Sequence[str], names: Sequence[str]) -> Optional[str]:
    lowered = {c.lower(): c for c in columns}
    for n in names:
        if n.lower() in lowered:
            return lowered[n.lower()]
    return None


@dataclass(frozen=True)
class Condition:
    """One degradation condition. Unused fields keep their defaults."""

    name: str
    kind: str  # full | blackout | blind_spot | temporal_gap | trace_sampling
    drop: tuple = ()  # blackout: modalities to remove
    k: int = 0  # blind_spot: number of services
    rc_policy: str = "random"  # blind_spot: include | exclude | random
    gap_s: int = 0  # temporal_gap: length in seconds
    gap_offset_s: int = 0  # temporal_gap: start relative to inject_time
    rate: float = 1.0  # trace_sampling: fraction of traces kept

    def __post_init__(self):
        kinds = {"full", "blackout", "blind_spot", "temporal_gap", "trace_sampling"}
        if self.kind not in kinds:
            raise ValueError(f"{self.name}: unknown kind {self.kind!r}")
        bad = set(self.drop) - set(MODALITY_KEYS)
        if bad:
            raise ValueError(f"{self.name}: unknown modalities {sorted(bad)}")
        if self.kind == "blind_spot" and (self.k < 1 or self.rc_policy not in {"include", "exclude", "random"}):
            raise ValueError(f"{self.name}: blind_spot needs k>=1 and rc_policy include|exclude|random")
        if self.kind == "temporal_gap" and self.gap_s <= 0:
            raise ValueError(f"{self.name}: temporal_gap needs gap_s > 0")
        if self.kind == "trace_sampling" and not (0.0 < self.rate <= 1.0):
            raise ValueError(f"{self.name}: trace_sampling needs 0 < rate <= 1")


def load_conditions(path: str | Path) -> List[Condition]:
    import yaml

    with open(path) as f:
        spec = yaml.safe_load(f)
    out = []
    for c in spec["conditions"]:
        c = {k: v for k, v in c.items() if k != "llm"}  # 'llm' is run-planning metadata
        if "drop" in c:
            c["drop"] = tuple(c["drop"])
        out.append(Condition(**c))
    names = [c.name for c in out]
    if len(names) != len(set(names)):
        raise ValueError("condition names must be unique")
    return out


def case_rng(seed: int, condition: str, case_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}|{condition}|{case_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


# --------------------------------------------------------------------------- #
# Frame-level operations
# --------------------------------------------------------------------------- #
def _drop_service_columns(df: pd.DataFrame, blind: set) -> pd.DataFrame:
    keep = [c for c in df.columns if c in TIME_COLUMNS or to_service(c) not in blind]
    return df[keep]


def _drop_rows_in(df: pd.DataFrame, seconds: pd.Series, t0: float, t1: float) -> pd.DataFrame:
    return df[~((seconds >= t0) & (seconds < t1))]


def _drop_bins_overlapping(df: pd.DataFrame, t0: float, t1: float) -> pd.DataFrame:
    """Drop binned rows (bin start in ``time``) whose bin overlaps [t0, t1)."""
    b = pd.to_numeric(df["time"], errors="coerce")
    return df[~((b < t1) & (b + TRACE_BIN_SECONDS > t0))]


def recompute_trace_series(traces: pd.DataFrame, inject_time: int):
    from RCAEval.convert.derive import trace_series

    traces = traces.copy()
    if "methodName" not in traces.columns:
        traces["methodName"] = np.nan
    for col in ("startTime", "duration", "statusCode"):
        traces[col] = pd.to_numeric(traces[col], errors="coerce")
    traces = traces.dropna(subset=["startTime", "duration"])
    return trace_series(traces, inject_time)


# --------------------------------------------------------------------------- #
# Case-level application
# --------------------------------------------------------------------------- #
def apply_condition(
    src_case: str | Path,
    dst_case: str | Path,
    cond: Condition,
    rc_service: Optional[str],
    seed: int,
) -> dict:
    """Write a degraded copy of one case; return its (hidden) mask record."""
    src_case, dst_case = Path(src_case), Path(dst_case)
    task = load_task(src_case)
    case_id = task["case_id"]
    inject = int(task["inject_time"])
    rng = case_rng(seed, cond.name, case_id)

    present = {k: v for k, v in task.get("files", {}).items() if (src_case / v).exists()}
    dropped: set = set()
    frames: Dict[str, pd.DataFrame] = {}
    record: dict = {
        "case_id": case_id,
        "condition": cond.name,
        "kind": cond.kind,
        "params": {k: v for k, v in asdict(cond).items() if k not in ("name", "kind")},
        "seed": seed,
        "blind_services": [],
        "rc_blinded": None,
        "rows_before": {},
        "rows_after": {},
    }

    def read(key: str, **kw) -> pd.DataFrame:
        if key not in frames:
            frames[key] = pd.read_csv(src_case / present[key], low_memory=False, **kw)
            record["rows_before"][key] = int(len(frames[key]))
        return frames[key]

    # ---------------- blackout ----------------
    if cond.kind == "blackout":
        for m in cond.drop:
            dropped.update(k for k in MODALITY_KEYS[m] if k in present)

    # ---------------- blind spot ----------------
    if cond.kind == "blind_spot":
        services = list(task["candidate_services"])
        others = [s for s in services if s != rc_service]
        if cond.rc_policy == "include":
            if rc_service not in services:
                raise ValueError(f"{case_id}: root-cause service {rc_service!r} not in candidates")
            extra = list(rng.choice(others, size=min(cond.k - 1, len(others)), replace=False)) if cond.k > 1 else []
            blind = [rc_service] + extra
        elif cond.rc_policy == "exclude":
            blind = list(rng.choice(others, size=min(cond.k, len(others)), replace=False))
        else:
            blind = list(rng.choice(services, size=min(cond.k, len(services)), replace=False))
        blind_set = {str(s) for s in blind}
        record["blind_services"] = sorted(blind_set)
        record["rc_blinded"] = bool(rc_service in blind_set) if rc_service else None

        for key in ("metrics", "metrics_raw", "logts", "tracets_err", "tracets_lat"):
            if key in present:
                frames[key] = _drop_service_columns(read(key), blind_set)
        if "logs" in present:
            df = read("logs", dtype=str, keep_default_na=False)
            svc = first_column(df.columns, ["container_name", "service", "container"])
            if svc:
                frames["logs"] = df[~df[svc].map(to_service).isin(blind_set)]
        if "traces" in present:
            df = read("traces")
            if "serviceName" in df.columns:
                frames["traces"] = df[~df["serviceName"].astype(str).map(to_service).isin(blind_set)]

    # ---------------- temporal gap ----------------
    if cond.kind == "temporal_gap":
        t0 = inject + cond.gap_offset_s
        t1 = t0 + cond.gap_s
        record["gap"] = [t0, t1]
        for key in ("metrics", "metrics_raw"):
            if key in present:
                df = read(key)
                frames[key] = _drop_rows_in(df, pd.to_numeric(df["time"], errors="coerce"), t0, t1)
        if "logs" in present:
            df = read("logs", dtype=str, keep_default_na=False)
            ts = first_column(df.columns, ["timestamp", "time"])
            if ts:
                frames["logs"] = _drop_rows_in(df, to_seconds(df[ts]), t0, t1)
        if "logts" in present:
            frames["logts"] = _drop_bins_overlapping(read("logts"), t0, t1)
        if "traces" in present:
            df = read("traces")
            start = pd.to_numeric(df["startTime"], errors="coerce") / 1_000_000
            frames["traces"] = _drop_rows_in(df, start, t0, t1)

    # ---------------- trace sampling ----------------
    if cond.kind == "trace_sampling" and "traces" in present:
        df = read("traces")
        ids = pd.Series(df["traceID"].astype(str).unique())
        keep = set(ids[rng.random(len(ids)) < cond.rate])
        frames["traces"] = df[df["traceID"].astype(str).isin(keep)]
        record["traces_kept_frac"] = float(len(keep) / max(len(ids), 1))

    # ---------------- recompute trace series (all conditions) ----------------
    if "traces" in present and "traces" not in dropped:
        # read without caching: an unchanged traces.csv is hardlinked, not rewritten
        tr = frames["traces"] if "traces" in frames else pd.read_csv(src_case / present["traces"], low_memory=False)
        if len(tr) == 0:
            dropped.update(k for k in MODALITY_KEYS["traces"] if k in present)
        else:
            err, lat = recompute_trace_series(tr, inject)
            if cond.kind == "blind_spot":
                err = _drop_service_columns(err, set(record["blind_services"]))
                lat = _drop_service_columns(lat, set(record["blind_services"]))
            if cond.kind == "temporal_gap":
                err = _drop_bins_overlapping(err, *record["gap"])
                lat = _drop_bins_overlapping(lat, *record["gap"])
            frames["tracets_err"], frames["tracets_lat"] = err, lat
            present.setdefault("tracets_err", "tracets_err.csv")
            present.setdefault("tracets_lat", "tracets_lat.csv")

    # ---------------- write ----------------
    dst_case.mkdir(parents=True, exist_ok=True)
    new_files = {}
    for key, name in present.items():
        if key in dropped:
            continue
        dst = dst_case / name
        if key in frames:
            frames[key].to_csv(fresh_path(dst), index=False)
            record["rows_after"][key] = int(len(frames[key]))
        else:
            link_or_copy(src_case / name, dst)
        new_files[key] = name
    task = dict(task)
    task["files"] = new_files
    save_task(dst_case, task)
    record["files_kept"] = sorted(new_files)
    record["files_dropped"] = sorted(dropped)
    return record


def apply_to_view(
    task_dir: str | Path,
    answers: Dict[str, dict],
    cond: Condition,
    out_root: str | Path,
    seed: int,
) -> Path:
    """Degrade a whole task view. Writes ``<out_root>/<cond>/<dataset>/`` and
    ``<out_root>/<cond>/<dataset>.masks.jsonl`` (hidden, like the answers file)."""
    from .io import iter_cases

    task_dir, out_root = Path(task_dir), Path(out_root)
    dataset = task_dir.name
    dst_dir = out_root / cond.name / dataset
    (dst_dir / "cases").mkdir(parents=True, exist_ok=True)
    link_or_copy(task_dir / "manifest.json", dst_dir / "manifest.json")
    records = []
    for case in iter_cases(task_dir):
        rc = answers.get(case.name, {}).get("service")
        records.append(apply_condition(case, dst_dir / "cases" / case.name, cond, rc, seed))
    with open(fresh_path(out_root / cond.name / f"{dataset}.masks.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return dst_dir
