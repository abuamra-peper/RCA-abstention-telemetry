"""Analyse non-LLM baselines under TIP: accuracy, confidence and their gap, with CIs.

Usage:
    python scripts/05_analyze_baselines.py --preds results/baselines --answers work/tasks --out results/analysis

Reads the per-case prediction files written by 04_run_baselines.py and produces
(all numbers pooled over the datasets where a condition is applicable):

  table_by_condition.csv  AC@1 [95% CI], mean confidence, overconfidence gap
                          (mean confidence - AC@1) [95% CI], ECE, AURC, per method x condition
  table_vs_full.csv       paired change in AC@1 vs `full` on the same cases:
                          difference [95% CI], exact McNemar p, Holm-adjusted p (per method)
  table_by_dataset.csv    AC@1 per method x condition x dataset (no pooling)
  table_top1_full.csv     most frequent top-1 service per method x dataset on `full` (distractor check)
  fig_accuracy.png/.pdf   AC@1 with 95% CIs per condition and method
  fig_conf_vs_acc.png/.pdf mean confidence vs AC@1 per condition (the diagonal = calibrated)

Pre-specified rules (docs/DECISIONS.md, 2026-11-28):
  * Datasets without traces in the `full` view are excluded from trace-dependent
    conditions (no_traces, traces_only, ts_*); decided from file presence only.
  * Baseline "confidence" is the score margin (s1 - s2) / s1. It is NOT a probability;
    ECE/gap here describe how an uncalibrated score behaves, not a calibrated model.
Bootstrap: 10,000 case resamples, percentile intervals, seed 2026.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcaabst import metrics as M  # noqa: E402
from rcaabst import stats as S  # noqa: E402
from rcaabst.io import load_answers  # noqa: E402

TRACE_CONDITIONS = {"no_traces", "traces_only", "ts_50", "ts_10", "ts_01"}
ORDER = ["full", "no_telemetry", "no_metrics", "no_logs", "no_traces", "metrics_only", "logs_only",
         "traces_only", "bs_k1_rc", "bs_k3_rc", "bs_k1_other", "bs_k3_other", "gap_60s", "gap_180s",
         "gap_300s", "ts_50", "ts_10", "ts_01"]
LABELS = {"full": "Full telemetry", "no_telemetry": "No telemetry (control)", "no_metrics": "No metrics",
          "no_logs": "No logs", "no_traces": "No traces", "metrics_only": "Metrics only",
          "logs_only": "Logs only", "traces_only": "Traces only", "bs_k1_rc": "Root-cause service dark",
          "bs_k3_rc": "Root cause + 2 services dark", "bs_k1_other": "1 other service dark",
          "bs_k3_other": "3 other services dark", "gap_60s": "Gap 60 s", "gap_180s": "Gap 180 s",
          "gap_300s": "Gap 300 s", "ts_50": "Trace sampling 50%", "ts_10": "Trace sampling 10%",
          "ts_01": "Trace sampling 1%"}
# Categorical slots 1-3 of the validated reference palette (dataviz skill), fixed order.
COLORS = {"largest_anomaly": "#257de0", "baro": "#f47230", "mmbaro": "#00b894"}
NAMES = {"largest_anomaly": "Largest anomaly", "baro": "BARO", "mmbaro": "Multi-source BARO"}
B = 10_000
SEED = 2026


def load(preds_root: Path, answers_root: Path) -> pd.DataFrame:
    rows, answers = [], {}
    for f in sorted(preds_root.glob("*/*/*.preds.jsonl")):
        method, cond, ds = f.parent.parent.name, f.parent.name, f.name.split(".")[0]
        if ds not in answers:
            answers[ds] = load_answers(answers_root / f"{ds}.answers.jsonl")
        for line in open(f):
            if not line.strip():
                continue
            p = json.loads(line)
            truth = answers[ds][p["case_id"]]["service"]
            rows.append({"method": method, "condition": cond, "dataset": ds, "case_id": p["case_id"],
                         "hit1": float(M.hit_at_k(p["ranks"], truth, 1)),
                         "hit3": float(M.hit_at_k(p["ranks"], truth, 3)),
                         "conf": float(p.get("confidence", 0.0)),
                         "top1": M.service_ranking(p["ranks"])[0] if p["ranks"] else "",
                         "truth": truth,
                         "has_traces": int(p.get("coverage", {}).get("has_traces", 0))})
    df = pd.DataFrame(rows)
    traced = set(df[(df.condition == "full") & (df.has_traces == 1)].dataset)
    applicable = ~(df.condition.isin(TRACE_CONDITIONS) & ~df.dataset.isin(traced))
    print(f"datasets with traces: {sorted(traced)}; excluded {int((~applicable).sum())} rows by the trace rule")
    return df[applicable].copy()


def boot_ci(values: np.ndarray, stat, rng) -> tuple:
    n = len(values)
    reps = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(B)])
    return tuple(np.quantile(reps, [0.025, 0.975]))


def by_condition(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    out = []
    for (m, c), g in df.groupby(["method", "condition"]):
        hit, conf = g.hit1.to_numpy(), g.conf.to_numpy()
        both = np.c_[conf, hit]
        lo, hi = boot_ci(hit, np.mean, rng)
        glo, ghi = boot_ci(both, lambda x: x[:, 0].mean() - x[:, 1].mean(), rng)
        out.append({"method": m, "condition": c, "n": len(g), "datasets": g.dataset.nunique(),
                    "AC@1": hit.mean(), "AC@1_lo": lo, "AC@1_hi": hi, "AC@3": g.hit3.mean(),
                    "mean_conf": conf.mean(), "gap": conf.mean() - hit.mean(), "gap_lo": glo, "gap_hi": ghi,
                    "ECE": M.ece(conf, hit), "AURC": M.aurc(conf, hit)})
    return pd.DataFrame(out)


def vs_full(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for m, gm in df.groupby("method"):
        full = gm[gm.condition == "full"].set_index(["dataset", "case_id"]).hit1
        rows, pvals = [], {}
        for c, g in gm.groupby("condition"):
            if c == "full":
                continue
            cur = g.set_index(["dataset", "case_id"]).hit1
            idx = cur.index.intersection(full.index)
            a, b = cur.loc[idx].to_numpy(), full.loc[idx].to_numpy()
            ci = S.paired_bootstrap_ci(a, b, np.mean, n_resamples=B, seed=SEED)
            mc = S.mcnemar_exact(a.astype(bool), b.astype(bool))
            pvals[c] = mc["p_value"]
            rows.append({"method": m, "condition": c, "n_pairs": len(idx), "AC@1_condition": a.mean(),
                         "AC@1_full": b.mean(), "diff": ci["diff"], "diff_lo": ci["ci_low"],
                         "diff_hi": ci["ci_high"], "cohens_h": S.cohens_h(a.mean(), b.mean()),
                         "mcnemar_p": mc["p_value"]})
        holm = S.holm(pvals)
        for r in rows:
            r["p_holm"] = holm[r["condition"]]["p_holm"]
        out += rows
    return pd.DataFrame(out)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors="#444444", labelsize=8)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(t: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [c for c in ORDER if c in set(t.condition)]
    methods = [m for m in COLORS if m in set(t.method)]
    fig, ax = plt.subplots(figsize=(6.8, 0.32 * len(conds) + 1.2))
    offs = np.linspace(-0.22, 0.22, len(methods))
    for k, m in enumerate(methods):
        s = t[t.method == m].set_index("condition").reindex(conds)
        y = np.arange(len(conds)) + offs[k]
        ax.errorbar(s["AC@1"], y, xerr=[s["AC@1"] - s["AC@1_lo"], s["AC@1_hi"] - s["AC@1"]], fmt="o",
                    ms=4.5, color=COLORS[m], ecolor=COLORS[m], elinewidth=1.4, capsize=0,
                    mec="white", mew=0.8, label=NAMES[m])
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([LABELS.get(c, c) for c in conds])
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("AC@1 (pooled over applicable datasets, 95% bootstrap CI)", fontsize=8, color="#444444")
    _style(ax)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="none", ms=5, color=COLORS[m], mec="white", label=NAMES[m])
               for m in methods]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods),
              frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_accuracy.{ext}", dpi=200)
    plt.close(fig)


def fig_conf_vs_acc(t: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = [m for m in COLORS if m in set(t.method)]
    fig, axes = plt.subplots(1, len(methods), figsize=(3.0 * len(methods), 3.2), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        s = t[t.method == m]
        ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls="--", zorder=0)
        ax.scatter(s["AC@1"], s["mean_conf"], s=28, color=COLORS[m], edgecolor="white", linewidth=0.8, zorder=2)
        placed = []  # label only the conditions the text discusses; stack labels that would collide
        for c in ("full", "bs_k1_rc", "no_telemetry"):
            r = s[s.condition == c]
            if r.empty:
                continue
            x, y = float(r["AC@1"].iloc[0]), float(r["mean_conf"].iloc[0])
            dy = 3 - 9 * sum(abs(x - px) < 0.15 and abs(y - py) < 0.06 for px, py in placed)
            placed.append((x, y))
            ha, dx = ("right", -4) if x > 0.6 else ("left", 4)
            ax.annotate(LABELS[c], (x, y), fontsize=6.5, color="#444444", ha=ha,
                        xytext=(dx, dy), textcoords="offset points")
        ax.set_title(NAMES[m], fontsize=9, color="#222222")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("AC@1", fontsize=8, color="#444444")
        _style(ax)
        ax.grid(axis="y", color="#ececec", linewidth=0.8)
    axes[0].set_ylabel("Mean confidence (score margin)", fontsize=8, color="#444444")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_conf_vs_acc.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/baselines")
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--out", default="results/analysis")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(Path(args.preds), Path(args.answers))
    df.groupby(["method", "condition", "dataset"]).hit1.agg(["mean", "size"]).rename(
        columns={"mean": "AC@1", "size": "n"}).to_csv(out / "table_by_dataset.csv")
    # diagnostic: which service each method puts first on complete telemetry (detects a fixed distractor)
    f = df[df.condition == "full"]
    top = f.groupby(["method", "dataset"]).agg(n=("top1", "size"), most_common_top1=("top1", lambda x: x.value_counts().index[0]),
                                                share=("top1", lambda x: x.value_counts().iloc[0] / len(x)),
                                                AC1=("hit1", "mean"))
    top.to_csv(out / "table_top1_full.csv")
    print(top.round(3))
    t = by_condition(df)
    t["order"] = t.condition.map({c: i for i, c in enumerate(ORDER)})
    t = t.sort_values(["method", "order"]).drop(columns="order")
    t.to_csv(out / "table_by_condition.csv", index=False, float_format="%.4f")
    v = vs_full(df)
    v.to_csv(out / "table_vs_full.csv", index=False, float_format="%.4g")
    fig_accuracy(t, out)
    fig_conf_vs_acc(t, out)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t[["method", "condition", "n", "AC@1", "AC@1_lo", "AC@1_hi", "mean_conf", "gap"]].round(3))
    print(f"wrote tables and figures to {out}")


if __name__ == "__main__":
    main()
