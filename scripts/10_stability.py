"""Run-to-run stability of the agent (repetition 1 vs repetition 2) and H1/H2 replication.

Repetition 2 was run for `full` and `bs_k1_rc` on a frozen 50% stratified subset of the
confirmatory cases (configs/rep2_cases.json; decision log D-main2, option B-half). This script
is descriptive/secondary: it does not replace the registered H1/H2 tests on repetition 1.

Per condition, on cases with both repetitions:
  * top-1 service agreement (Wilson 95% CI); hit@1 agreement and Cohen's kappa;
  * exact McNemar rep 1 vs rep 2 on hit@1 (systematic shift?);
  * confidence: Spearman rho, mean absolute difference, mean difference with paired bootstrap CI.
Replication: the H1/H2 contrast (bs_k1_rc vs full) recomputed within repetition 2, and within
repetition 1 restricted to the same subset (like-for-like comparison).

    python scripts/10_stability.py --runs results/claude/main_summary/agent_runs.csv --out results/claude/stability
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rcaabst import stats as S  # noqa: E402

contrast = import_module("09_confirmatory_h1_h2").contrast


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--subset", default="configs/rep2_cases.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.runs, keep_default_na=False, na_values=[""])
    subset = json.loads(Path(args.subset).read_text())["cases"]
    keys = {(ds, c) for ds, ids in subset.items() for c in ids}
    df = df[[(d, c) in keys for d, c in zip(df["dataset"], df["case_id"])]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for cond in ["full", "bs_k1_rc"]:
        g = df[df["condition"] == cond]
        w = g.pivot_table(index=["dataset", "case_id"], columns="rep",
                          values=["hit1", "conf", "top1_service"], aggfunc="first")
        w = w.dropna()
        if w.empty or 2 not in w["hit1"].columns:
            continue
        h1, h2 = w["hit1"][1].to_numpy(float), w["hit1"][2].to_numpy(float)
        c1, c2 = w["conf"][1].to_numpy(float), w["conf"][2].to_numpy(float)
        t1, t2 = w["top1_service"][1].astype(str).to_numpy(), w["top1_service"][2].astype(str).to_numpy()
        n = len(w)
        agree = int((t1 == t2).sum())
        mc = S.mcnemar_exact(h1.astype(bool), h2.astype(bool))
        boot = S.paired_bootstrap_ci(c2, c1, np.mean, n_resamples=10_000, seed=2026)
        rho = st.spearmanr(c1, c2)
        rows.append({
            "condition": cond, "n_cases": n,
            "AC1_rep1": h1.mean(), "AC1_rep2": h2.mean(),
            "conf_rep1": c1.mean(), "conf_rep2": c2.mean(),
            "top1_agreement": agree / n, "top1_agreement_ci_low": wilson(agree, n)[0],
            "top1_agreement_ci_high": wilson(agree, n)[1],
            "hit1_agreement": float((h1 == h2).mean()), "hit1_kappa": kappa(h1, h2),
            "mcnemar_rep1_only": mc["a_only"], "mcnemar_rep2_only": mc["b_only"], "mcnemar_p": mc["p_value"],
            "conf_spearman_rho": float(rho.statistic), "conf_spearman_p": float(rho.pvalue),
            "conf_mean_abs_diff": float(np.abs(c1 - c2).mean()),
            "conf_mean_diff_rep2_minus_rep1": boot["diff"],
            "conf_diff_ci_low": boot["ci_low"], "conf_diff_ci_high": boot["ci_high"],
        })
    stab = pd.DataFrame(rows)
    stab.round(4).to_csv(out / "stability_rep1_vs_rep2.csv", index=False)

    # H1/H2 replication on the subset
    rep_rows = []
    for rep in [1, 2]:
        g = df[(df["rep"] == rep) & df["condition"].isin(["full", "bs_k1_rc"])]
        w = g.pivot_table(index=["dataset", "case_id"], columns="condition", values=["conf", "hit1"], aggfunc="first")
        w.columns = [f"{v}_{c}" for v, c in w.columns]
        w = w.dropna()
        if len(w):
            r = contrast(w, "bs_k1_rc", "full")
            rep_rows.append({"rep": rep, **{k: r[k] for k in ["n_pairs", "AC1_a", "AC1_b", "conf_a", "conf_b",
                                                              "gap_diff", "gap_diff_ci_low", "gap_diff_ci_high",
                                                              "mcnemar_p", "wilcoxon_p", "cohens_h",
                                                              "cliffs_delta_conf"]}})
    repl = pd.DataFrame(rep_rows)
    repl.round(6).to_csv(out / "h1_h2_replication_subset.csv", index=False)

    pd.set_option("display.width", 220)
    print("Stability, repetition 1 vs 2 (same cases):")
    print(stab.round(3).T.to_string(header=False))
    print("\nH1/H2 contrast on the repetition-2 subset (a = bs_k1_rc, b = full):")
    print(repl.round(4).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
