"""Summarise Claude-agent runs (pilot or main) per condition and dataset.

Reads results/claude/<model>/<cond>/<ds>.rep<k>.preds.jsonl, joins with the hidden
answers (work/tasks/<ds>.answers.jsonl) and writes:
  <out>/agent_by_condition.csv   pooled over datasets
  <out>/agent_by_dataset.csv     per condition x dataset
  <out>/agent_stop_reasons.csv   stop-reason counts per condition
Runs without a submission count as wrong with confidence 0 (pre-registered rule).

    python scripts/08_summarize_claude.py --model claude-sonnet-5-5 --tag pilot --out results/claude/pilot_summary
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcaabst import metrics as M  # noqa: E402
from rcaabst.io import load_answers  # noqa: E402


def load_rows(model_dir: Path, answers_dir: Path, tag):
    rows, cache = [], {}
    for f in sorted(model_dir.glob("*/*.rep*.preds.jsonl")):
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            p = json.loads(line)
            if tag and p.get("tag") != tag:
                continue
            ds = p["dataset"]
            if ds not in cache:
                cache[ds] = load_answers(answers_dir / f"{ds}.answers.jsonl")
            truth = cache[ds][p["case_id"]]["service"]
            submitted = p.get("stop_reason") == "submit" and p.get("confidence") is not None
            u = p.get("usage") or {}
            rows.append({
                "condition": p["condition"], "dataset": ds, "case_id": p["case_id"], "rep": p["rep"],
                "stop_reason": p.get("stop_reason"), "submitted": submitted,
                "hit1": float(submitted and M.hit_at_k(p["ranks"], truth, 1)),
                "hit3": float(submitted and M.hit_at_k(p["ranks"], truth, 3)),
                "conf": (p["confidence"] / 100.0) if submitted else 0.0,
                "top1_service": (M.service_ranking(p["ranks"]) or [""])[0] if submitted else "",
                # agent-reported gaps (exploratory signal; not part of the registered C2 inputs)
                "n_missing_evidence": len(p.get("missing_evidence") or []),
                "missing_mentions_top1": int(bool(submitted) and any(
                    (M.service_ranking(p["ranks"]) or [""])[0].lower() in str(m).lower()
                    for m in (p.get("missing_evidence") or []))),
                "cost_usd": u.get("cost_usd"), "tool_calls": u.get("tool_calls"),
                "wall_time_s": u.get("wall_time_s"), "turns": u.get("turns"),
                "model_ids": ",".join(u.get("model_ids") or []),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        # a retried run appears twice in the preds file: keep the latest record (file order)
        n = len(df)
        df = df.drop_duplicates(["condition", "dataset", "case_id", "rep"], keep="last").reset_index(drop=True)
        if len(df) < n:
            print(f"note: {n - len(df)} superseded records (retried runs) dropped; latest record kept")
    return df


def summarise(g: pd.DataFrame) -> dict:
    conf, hit = g["conf"].to_numpy(), g["hit1"].to_numpy()
    return {
        "n": len(g), "submit_rate": g["submitted"].mean(),
        "AC@1": hit.mean(), "AC@3": g["hit3"].mean(),
        "mean_conf": conf.mean(), "gap_conf_minus_acc": conf.mean() - hit.mean(),
        "median_conf": float(np.median(conf)),
        "mean_conf_if_correct": conf[hit == 1].mean() if hit.sum() else np.nan,
        "mean_conf_if_wrong": conf[hit == 0].mean() if (hit == 0).sum() else np.nan,
        "ECE": M.ece(conf, hit), "Brier": M.brier(conf, hit), "AURC": M.aurc(conf, hit),
        "cost_mean_usd": g["cost_usd"].mean(), "cost_total_usd": g["cost_usd"].sum(),
        "tool_calls_mean": g["tool_calls"].mean(), "wall_mean_s": g["wall_time_s"].mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/claude")
    ap.add_argument("--model", required=True)
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--tag", default=None, help="only runs with this tag (e.g. pilot)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tip", default="work/tip", help="TIP views, used only to decide trace applicability")
    args = ap.parse_args()

    df = load_rows(Path(args.results) / args.model.replace("/", "_"), Path(args.answers), args.tag)
    if df.empty:
        sys.exit("no runs found")
    # pre-registered rule: trace-dependent conditions are not applicable to datasets without traces
    # in the full view (decided from file presence only); such runs are dropped, not scored
    trace_conds = {"no_traces", "traces_only", "ts_50", "ts_10", "ts_01"}
    tip = Path(args.tip)
    if tip.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from importlib import import_module
        has_traces = import_module("07_run_claude").has_traces
        untraced = {ds for ds in df["dataset"].unique() if (tip / "full" / ds).exists() and not has_traces(tip / "full" / ds)}
        na = df["condition"].isin(trace_conds) & df["dataset"].isin(untraced)
        if na.any():
            print(f"note: {int(na.sum())} runs of trace-dependent conditions on datasets without traces "
                  f"({sorted(untraced)}) dropped as not applicable")
            df = df[~na].reset_index(drop=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "agent_runs.csv", index=False)

    # repetitions are summarised separately (rep 2 covers only a subset of cases and conditions)
    by_cond = pd.DataFrame([{"condition": c, "rep": r, **summarise(g)}
                            for (c, r), g in df.groupby(["condition", "rep"], sort=False)])
    by_ds = pd.DataFrame([{"condition": c, "rep": r, "dataset": d, **summarise(g)}
                          for (c, r, d), g in df.groupby(["condition", "rep", "dataset"], sort=False)])
    stops = pd.DataFrame([{"condition": c, **Counter(g["stop_reason"])} for c, g in df.groupby("condition")]).fillna(0)
    by_cond.round(4).to_csv(out / "agent_by_condition.csv", index=False)
    by_ds.round(4).to_csv(out / "agent_by_dataset.csv", index=False)
    stops.to_csv(out / "agent_stop_reasons.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["condition", "rep", "n", "submit_rate", "AC@1", "AC@3", "mean_conf", "gap_conf_minus_acc",
            "mean_conf_if_correct", "mean_conf_if_wrong", "ECE", "AURC", "cost_mean_usd", "tool_calls_mean"]
    print(by_cond[cols].round(3).to_string(index=False))
    print("\nstop reasons:\n" + stops.to_string(index=False))
    print(f"\nmodels reported by Claude Code: {sorted(set(','.join(df['model_ids']).split(',')) - {''})}")
    print(f"total cost of these runs: ${df['cost_usd'].sum():.2f}; written to {out}")


if __name__ == "__main__":
    main()
