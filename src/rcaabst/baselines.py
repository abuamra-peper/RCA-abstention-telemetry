"""Non-LLM baselines that run directly on a (possibly degraded) task view.

* ``largest_anomaly`` - the trivial baseline: rank every series by how far it moves
  after the inject time (robust z-score of post-fault maximum against the pre-fault
  median/IQR). Reproduced independently here; no number is taken from other work.
* ``baro``            - RCAEval's BARO implementation (metric-based), called on the
  same metric frame and with the same arguments as RCAEval's ``main.py``.
* ``mmbaro``          - Multi-source BARO (metrics + logs + traces), missing-tolerant.

Both return a ranking and a *score margin* in [0, 1], used later as confidence
comparator (d) in RQ3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .io import file_path, load_task
from .tip import TIME_COLUMNS


def prepared_metrics(case_dir: str | Path, task: Optional[dict] = None) -> Optional[pd.DataFrame]:
    """metrics.csv prepared as RCAEval's main.py / CaseToolkit prepares it."""
    case_dir = Path(case_dir)
    task = task or load_task(case_dir)
    p = file_path(case_dir, task, "metrics")
    if p is None:
        return None
    data = pd.read_csv(p, low_memory=False)
    data = data.drop(columns=["time.1"], errors="ignore")
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    data = data.rename(columns=lambda c: c.replace("_latency-90", "_latency"))
    return data


def standard_window(data: pd.DataFrame, task: dict) -> pd.DataFrame:
    inject = int(task["inject_time"])
    half = inject - int(task["standard_window"]["start"])
    return pd.concat(
        [data[data["time"] < inject].tail(half), data[data["time"] >= inject].head(half)], ignore_index=True
    )


def _series_frame(case_dir: Path, task: dict) -> Optional[pd.DataFrame]:
    """Metrics if available, otherwise the best surviving derived series."""
    m = prepared_metrics(case_dir, task)
    if m is not None and m.shape[1] > 1:
        return standard_window(m, task)
    for key in ("logts", "tracets_lat", "tracets_err"):
        p = file_path(case_dir, task, key)
        if p is not None:
            df = pd.read_csv(p).ffill().fillna(0)
            if df.shape[1] > 1:
                return df
    return None


def robust_scores(df: pd.DataFrame, inject_time: int) -> pd.Series:
    cols = [c for c in df.columns if c not in TIME_COLUMNS]
    pre = df[df["time"] < inject_time][cols]
    post = df[df["time"] >= inject_time][cols]
    if len(pre) < 2 or len(post) < 1:
        return pd.Series(dtype=float)
    med = pre.median()
    iqr = (pre.quantile(0.75) - pre.quantile(0.25)).replace(0, np.nan)
    iqr = iqr.fillna(pre.std().replace(0, np.nan)).fillna(1.0)
    z = (post.max() - med).abs() / iqr
    return z.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)


def margin(scores: List[float]) -> float:
    """(s1 - s2) / s1, clipped to [0, 1]; 0 when fewer than two scores."""
    if len(scores) < 2 or scores[0] <= 0:
        return 0.0
    return float(np.clip((scores[0] - scores[1]) / scores[0], 0.0, 1.0))


def largest_anomaly(case_dir: str | Path) -> Dict:
    case_dir = Path(case_dir)
    task = load_task(case_dir)
    df = _series_frame(case_dir, task)
    if df is None:
        return {"ranks": [], "margin": 0.0, "source": "none"}
    z = robust_scores(df, int(task["inject_time"]))
    return {"ranks": list(z.index), "margin": margin(list(z.values)), "source": "largest_anomaly"}


def baro(case_dir: str | Path) -> Dict:
    """RCAEval's BARO, called exactly as RCAEval's reference ``baro_agent.py`` and
    ``main.py`` call it, including ``dataset=``: without it RCAEval's preprocess keeps
    the ``time`` column, which then ranks as an anomaly and depresses accuracy."""
    from RCAEval.e2e import baro as rcaeval_baro

    case_dir = Path(case_dir)
    task = load_task(case_dir)
    m = prepared_metrics(case_dir, task)
    if m is None or m.shape[1] <= 1:
        return {"ranks": [], "margin": 0.0, "source": "none"}
    data = standard_window(m, task)
    try:
        out = rcaeval_baro(data, int(task["inject_time"]), dataset=task["dataset"])
    except Exception as e:  # degraded data may break the method; record, do not crash the run
        return {"ranks": [], "margin": 0.0, "source": f"error:{type(e).__name__}"}
    ranks = list(out.get("ranks", []))
    scores = out.get("scores", {})
    return {"ranks": ranks, "margin": margin([scores[r] for r in ranks if r in scores]), "source": "baro"}


TRACE_DATASETS = ("mm-ob", "mm-tt", "re2-ob", "re2-tt", "re3-ob", "re3-tt")  # as RCAEval _mm_has_traces
MM_BINS = 40  # main.py: logts_length = length*4//2 with the default length of 20 min (15 s bins)


def _window_bins(df: pd.DataFrame, inject: int) -> pd.DataFrame:
    return pd.concat([df[df["time"] < inject].tail(MM_BINS), df[df["time"] >= inject].head(MM_BINS)],
                     ignore_index=True)


def _robust_max(normal: pd.DataFrame, anomal: pd.DataFrame, trim_last: int = 0):
    from sklearn.preprocessing import RobustScaler

    out = []
    for col in normal.columns:
        if col == "time":
            continue
        a = normal[col].to_numpy()
        if trim_last:
            a = a[:-trim_last]
        b = anomal[col].to_numpy()
        if len(a) == 0 or len(b) == 0:
            continue
        z = RobustScaler().fit(a.reshape(-1, 1)).transform(b.reshape(-1, 1))[:, 0]
        out.append((col, float(max(z))))
    return out


def mmbaro(case_dir: str | Path) -> Dict:
    """Multi-source BARO (RCAEval ``mmbaro``), re-implemented to tolerate missing modalities.

    Step for step identical to RCAEval's ``mmnsigma(..., scaler_function=RobustScaler)``
    as called by ``main.py`` when all modalities are present (checked by a unit test);
    RCAEval's own version raises when metrics or logs are absent, which is exactly the
    situation TIP creates. Absent modalities are skipped instead.
    """
    from RCAEval.io.time_series import drop_constant, preprocess

    case_dir = Path(case_dir)
    task = load_task(case_dir)
    inject = int(task["inject_time"])
    dataset = task["dataset"]
    scored = []

    m = prepared_metrics(case_dir, task)
    if m is not None and m.shape[1] > 1:
        metric = standard_window(m, task).iloc[::15, :]
        pre, post = metric[metric["time"] < inject], metric[metric["time"] >= inject]
        if len(pre) and len(post):  # a temporal gap can leave one side empty
            nm = preprocess(data=pre, dataset=dataset)
            am = preprocess(data=post, dataset=dataset)
            common = [c for c in nm.columns if c in am.columns]
            scored += _robust_max(nm[common], am[common])

    p = file_path(case_dir, task, "logts")
    if p is not None:
        lg = _window_bins(pd.read_csv(p), inject)
        lg = drop_constant(lg) if len(lg) else lg
        if "time" in lg.columns and len(lg):
            scored += _robust_max(lg[lg["time"] < inject].drop(columns=["time"]),
                                  lg[lg["time"] >= inject].drop(columns=["time"]))

    pe, pl = file_path(case_dir, task, "tracets_err"), file_path(case_dir, task, "tracets_lat")
    if dataset.lower() in TRACE_DATASETS and pe is not None and pl is not None:
        te, tl = pd.read_csv(pe), pd.read_csv(pl)
        if len(te) and len(tl):
            for df, trim in ((te, 2), (tl, 0)):
                df = _window_bins(df, inject).ffill().fillna(0)
                df = drop_constant(df) if len(df) else df
                if "time" in df.columns and len(df):
                    scored += _robust_max(df[df["time"] < inject].drop(columns=["time"]),
                                          df[df["time"] >= inject].drop(columns=["time"]), trim_last=trim)

    if not scored:
        return {"ranks": [], "margin": 0.0, "source": "none"}
    scored.sort(key=lambda x: x[1], reverse=True)
    return {"ranks": [c for c, _ in scored], "margin": margin([v for _, v in scored]), "source": "mmbaro"}


BASELINES = {"largest_anomaly": largest_anomaly, "baro": baro, "mmbaro": mmbaro}
