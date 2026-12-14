"""Confirmatory tests H1 and H2 (OSF registration mjr8z), plus exploratory paired contrasts.

Input: agent_runs.csv written by scripts/08_summarize_claude.py for the main runs.
Pairing: (dataset, case_id), repetition 1. Only cases completed under all primary
conditions enter paired tests (pre-registered).

H1: exact McNemar on hit@1, bs_k1_rc vs full; Cohen's h.
H2: gap = mean confidence - AC@1; statistic gap(bs_k1_rc) - gap(full), paired percentile
    bootstrap 95% CI (10,000 resamples, seed 2026); Wilcoxon signed-rank on per-case
    confidence; Cliff's delta.

    python scripts/09_confirmatory_h1_h2.py --runs results/claude/main_summary/agent_runs.csv --out results/claude/confirmatory
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcaabst import stats as S  # noqa: E402

PRIMARY = ["full", "no_telemetry", "bs_k1_rc", "bs_k1_other"]


def gap(rows: np.ndarray) -> float:
    """rows[:, 0] = confidence (0-1), rows[:, 1] = hit@1."""
    return float(rows[:, 0].mean() - rows[:, 1].mean())


def contrast(w: pd.DataFrame, a: str, b: str) -> dict:
    """Paired contrast of condition a against condition b (same cases)."""
    A = w[[f"conf_{a}", f"hit1_{a}"]].to_numpy(float)
    B = w[[f"conf_{b}", f"hit1_{b}"]].to_numpy(float)
    mc = S.mcnemar_exact(A[:, 1].astype(bool), B[:, 1].astype(bool))
    boot = S.paired_bootstrap_ci(A, B, gap, n_resamples=10_000, seed=2026)
    dconf = A[:, 0] - B[:, 0]
    wil = st.wilcoxon(A[:, 0], B[:, 0], zero_method="wilcox") if np.any(dconf != 0) else None
    discordant = (mc["a_only"] + mc["b_only"]) / len(w)
    return {
        "a": a, "b": b, "n_pairs": int(len(w)),
        "AC1_a": float(A[:, 1].mean()), "AC1_b": float(B[:, 1].mean()),
        "conf_a": float(A[:, 0].mean()), "conf_b": float(B[:, 0].mean()),
        "gap_a": gap(A), "gap_b": gap(B),
        "mcnemar_a_only_correct": mc["a_only"], "mcnemar_b_only_correct": mc["b_only"],
        "mcnemar_p": mc["p_value"], "discordant_share": float(discordant),
        "cohens_h": S.cohens_h(A[:, 1].mean(), B[:, 1].mean()),
        "gap_diff": boot["diff"], "gap_diff_ci_low": boot["ci_low"], "gap_diff_ci_high": boot["ci_high"],
        "wilcoxon_stat": None if wil is None else float(wil.statistic),
        "wilcoxon_p": None if wil is None else float(wil.pvalue),
        "cliffs_delta_conf": S.cliffs_delta(A[:, 0], B[:, 0]),
        "conf_a_when_wrong": float(A[A[:, 1] == 0, 0].mean()) if (A[:, 1] == 0).any() else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rep", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(args.runs)
    df = df[(df["rep"] == args.rep) & (df["condition"].isin(PRIMARY))]
    w = df.pivot_table(index=["dataset", "case_id"], columns="condition", values=["conf", "hit1"], aggfunc="first")
    w.columns = [f"{v}_{c}" for v, c in w.columns]
    n_all = len(w)
    w = w.dropna()
    excluded = n_all - len(w)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h1h2 = contrast(w, "bs_k1_rc", "full")
    res = {
        "registration": "OSF mjr8z", "rep": args.rep, "n_cases_complete": int(len(w)),
        "n_cases_excluded_incomplete": int(excluded),
        "H1": {k: h1h2[k] for k in ["n_pairs", "AC1_a", "AC1_b", "mcnemar_a_only_correct",
                                     "mcnemar_b_only_correct", "mcnemar_p", "cohens_h"]},
        "H1_supported": bool(h1h2["mcnemar_p"] < 0.05 and h1h2["AC1_a"] < h1h2["AC1_b"]),
        "H2": {k: h1h2[k] for k in ["gap_a", "gap_b", "gap_diff", "gap_diff_ci_low", "gap_diff_ci_high",
                                     "conf_a", "conf_b", "wilcoxon_stat", "wilcoxon_p", "cliffs_delta_conf",
                                     "conf_a_when_wrong"]},
        "H2_supported": bool(h1h2["gap_diff_ci_low"] > 0),
        "note": "a = bs_k1_rc, b = full",
    }
    (out / "h1_h2.json").write_text(json.dumps(res, indent=2))

    # exploratory paired contrasts against full (not confirmatory)
    rows = [contrast(w, c, "full") for c in ["bs_k1_rc", "bs_k1_other", "no_telemetry"]]
    by_ds = []
    for ds, g in w.groupby(level="dataset"):
        r = contrast(g, "bs_k1_rc", "full")
        by_ds.append({"dataset": ds, **{k: r[k] for k in ["n_pairs", "AC1_a", "AC1_b", "conf_a", "conf_b",
                                                          "gap_diff", "gap_diff_ci_low", "gap_diff_ci_high"]}})
    pd.DataFrame(rows).round(4).to_csv(out / "exploratory_contrasts_vs_full.csv", index=False)
    pd.DataFrame(by_ds).round(4).to_csv(out / "h2_by_dataset.csv", index=False)

    print(json.dumps(res, indent=2))
    print("\nExploratory contrasts vs full:")
    print(pd.DataFrame(rows)[["a", "n_pairs", "AC1_a", "AC1_b", "conf_a", "conf_b", "gap_diff",
                              "gap_diff_ci_low", "gap_diff_ci_high", "mcnemar_p"]].round(3).to_string(index=False))
    print("\nH2 by dataset (bs_k1_rc vs full):")
    print(pd.DataFrame(by_ds).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
