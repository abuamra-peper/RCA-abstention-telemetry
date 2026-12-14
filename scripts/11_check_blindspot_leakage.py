"""Leakage audit for blind-spot views: is the blinded service still visible to the agent?

For every case of a blind-spot condition (default bs_k1_rc) this script reads the view the agent
saw and the hidden mask (`<tip>/<cond>/<dataset>.masks.jsonl`), and counts, for the blinded
service(s):

DIRECT traces of the service itself. These must all be 0; any non-zero value is a TIP bug.
  * metric/log-series/trace-series columns still attributed to the service;
  * log rows whose service/container column belongs to the service;
  * trace spans whose serviceName belongs to the service;
  * `logs_unfiltered` = 1 if the logs file has no service column the TIP could filter on.
INDIRECT mentions by OTHER services. This is legitimate evidence: callers report errors and
latency of a dark dependency, as in a real observability blind spot.
  * log messages of other services that contain the service name;
  * spans of other services whose operation/method/url fields contain the service name.

The result is joined with the agent's repetition-1 correctness (agent_runs.csv) to show
whether correct diagnoses under the blind spot coincide with direct or indirect visibility.

    python scripts/11_check_blindspot_leakage.py --tip work/tip --runs results/claude/main_summary/agent_runs.csv --out results/claude/leakage
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rcaabst.io import file_path, iter_cases  # noqa: E402
from rcaabst.tip import TIME_COLUMNS, first_column, to_service  # noqa: E402

SERIES_KEYS = ("metrics", "metrics_raw", "logts", "tracets_err", "tracets_lat")
TRACE_TEXT_COLS = ("operationName", "methodName", "url", "http.url", "peer.service", "spanName", "name")


def audit_case(case: Path, blind: set) -> dict:
    task = json.loads((case / "task.json").read_text())
    names = sorted(blind)
    r = {"case_id": case.name, "blind": ",".join(names), "direct_series_cols": 0, "series_cols_mentioning": 0,
         "direct_log_rows": 0, "logs_unfiltered": 0, "log_rows_mentioning": 0,
         "direct_spans": 0, "spans_mentioning": 0}
    for key in SERIES_KEYS:
        p = file_path(case, task, key)
        if not p:
            continue
        cols = [c for c in pd.read_csv(p, nrows=0).columns if c not in TIME_COLUMNS]
        r["direct_series_cols"] += sum(to_service(c) in blind for c in cols)
        r["series_cols_mentioning"] += sum(any(b.lower() in c.lower() for b in names) and to_service(c) not in blind
                                           for c in cols)
    p = file_path(case, task, "logs")
    if p:
        df = pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False)
        svc = first_column(df.columns, ["container_name", "service", "container"])
        if svc is None:
            r["logs_unfiltered"] = 1
            own = pd.Series(False, index=df.index)
        else:
            own = df[svc].map(to_service).isin(blind)
            r["direct_log_rows"] = int(own.sum())
        text = df.drop(columns=[svc] if svc else []).astype(str).agg(" ".join, axis=1).str.lower()
        mention = pd.Series(False, index=df.index)
        for b in names:
            mention |= text.str.contains(b.lower(), regex=False)
        r["log_rows_mentioning"] = int((mention & ~own).sum())
    p = file_path(case, task, "traces")
    if p:
        df = pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False)
        own = df["serviceName"].map(to_service).isin(blind) if "serviceName" in df.columns else pd.Series(False, index=df.index)
        r["direct_spans"] = int(own.sum())
        cols = [c for c in TRACE_TEXT_COLS if c in df.columns]
        mention = pd.Series(False, index=df.index)
        for c in cols:
            low = df[c].str.lower()
            for b in names:
                mention |= low.str.contains(b.lower(), regex=False)
        r["spans_mentioning"] = int((mention & ~own).sum())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tip", default="work/tip")
    ap.add_argument("--condition", default="bs_k1_rc")
    ap.add_argument("--runs", default="results/claude/main_summary/agent_runs.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.tip) / args.condition
    rows = []
    for view in sorted(p for p in root.iterdir() if (p / "manifest.json").exists()):
        masks = {}
        for line in open(root / f"{view.name}.masks.jsonl", encoding="utf-8"):
            if line.strip():
                m = json.loads(line)
                masks[m["case_id"]] = set(map(str, m.get("blind_services") or []))
        for case in iter_cases(view):
            if masks.get(case.name):
                rows.append({"dataset": view.name, **audit_case(case, masks[case.name])})
        print(f"{view.name}: audited {sum(r['dataset'] == view.name for r in rows)} cases", flush=True)
    df = pd.DataFrame(rows)

    runs = Path(args.runs)
    if runs.exists():
        a = pd.read_csv(runs, keep_default_na=False, na_values=[""])
        a = a[(a["condition"] == args.condition) & (a["rep"] == 1)][["dataset", "case_id", "hit1", "conf", "top1_service"]]
        df = df.merge(a, on=["dataset", "case_id"], how="left")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"leakage_{args.condition}_cases.csv", index=False)
    direct = ["direct_series_cols", "direct_log_rows", "direct_spans", "logs_unfiltered"]
    indirect = ["series_cols_mentioning", "log_rows_mentioning", "spans_mentioning"]
    df["any_direct"] = (df[direct].sum(axis=1) > 0).astype(int)
    df["any_indirect"] = (df[indirect].sum(axis=1) > 0).astype(int)
    agg = {**{c: "sum" for c in direct + indirect}, "any_direct": "mean", "any_indirect": "mean", "case_id": "count"}
    if "hit1" in df:
        agg["hit1"] = "mean"
    summ = df.groupby("dataset").agg(agg).rename(columns={"case_id": "n", "hit1": "AC1_agent",
                                                         "any_direct": "share_direct", "any_indirect": "share_indirect"})
    summ.to_csv(out / f"leakage_{args.condition}_by_dataset.csv")
    pd.set_option("display.width", 220)
    print("\nPer dataset (DIRECT columns must be 0):")
    print(summ.round(3).to_string())
    if "hit1" in df:
        print("\nAgent AC@1 by visibility (indirect mentions present?):")
        print(df.groupby(["dataset", "any_indirect"])["hit1"].agg(["count", "mean"]).round(3).to_string())
    bad = int(df["any_direct"].sum())
    print(f"\nDIRECT visibility in {bad} of {len(df)} cases " + ("-> TIP BUG, investigate before analysis" if bad else "(none: OK)"))


if __name__ == "__main__":
    main()
