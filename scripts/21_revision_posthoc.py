"""Post-hoc descriptive analyses added for the pre-submission revision (decision D-rev-posthoc, 11 Dec 2026).

NOT REGISTERED. Exploratory/descriptive only. They read existing outputs and change no registered
result: scripts/12_h3_h4.py is imported, not modified, and its registered output files are not touched.

(A) Condition-mix reweighting of CRC (simulated reviewer R1-M1).
    Re-creates the registered H4 splits exactly (same seeds, same C2 fit on calibration half A,
    same CRC on half B) and records each method's outcome per condition on the test half.
    1. "fixed": the registered threshold (calibrated on the equal four-condition mix) evaluated on
       a deployment mix in which `bs_k1_rc` has share p and the other three conditions share 1-p
       equally. p = 0.25 reproduces the registered (equal) mix.
    2. "mix_aware": CRC recalibrated with the per-case loss weighted to the same mix
       (L_c = sum_k w_k * loss_k / sum_k w_k over the case's runs). Shows what an operator who knew
       the mix could obtain.
(B) Case-level LTT (simulated reviewer R1-M2).
    The registered LTT treats the runs of a case as independent. Here LTT is applied to ONE randomly
    chosen run per calibration case (half B), so the calibration units are independent cases; the
    threshold is evaluated on all test runs. Repeated over the same 100 splits.
(C) Two-run agreement (simulated reviewer R2-M2).
    On the repetition-2 subset (`full`, `bs_k1_rc`), does agreement between the two runs' top-1
    services separate right from wrong repetition-1 answers? Scores compared within each condition:
    raw confidence (rep 1), agreement alone (binary), and agreement-then-confidence
    (agree + conf/2, i.e. agreeing runs ranked first, ties broken by confidence).
    AURC is tie-aware; 95% CIs by case bootstrap (2,000 resamples, seed 2026).

    python scripts/21_revision_posthoc.py --out results/claude/revision_posthoc
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rcaabst.conformal import ltt_selective_threshold  # noqa: E402

H = import_module("12_h3_h4")
MIXES = (0.05, 0.10, 0.25, 0.50)
RC = "bs_k1_rc"


def mix_weights(conds, p):
    others = [c for c in conds if c != RC]
    return {c: (p if c == RC else (1 - p) / len(others)) for c in conds}


def crc_weighted(score, wrong, case, cond, w, alpha):
    """CRC with per-case loss sum_k w_k 1{score>=tau}wrong_k / sum_k w_k (bounded, monotone)."""
    ww = np.array([w[c] for c in cond])
    groups, inv = np.unique(case, return_inverse=True)
    den = np.bincount(inv, weights=ww)
    n = len(groups)
    best = np.inf
    for tau in np.r_[np.inf, np.unique(score)[::-1]]:
        per = np.bincount(inv, weights=ww * (score >= tau) * wrong) / den
        if n / (n + 1) * per.mean() + 1 / (n + 1) <= alpha:
            best = tau
        else:
            break
    return float(best)


def part_a_b(df, cases, conds, n_splits):
    hit = df["hit1"].to_numpy(float)
    cond_all = df["condition"].to_numpy()
    a_rows, b_rows = [], []
    for s in range(n_splits):
        rng = np.random.default_rng(2026 + s)  # identical to scripts/12
        calib = H.stratified_halves(cases, rng)
        is_cal = df["case_key"].isin(calib).to_numpy()
        tr, te = df[is_cal], df[~is_cal]
        te_idx = np.flatnonzero(~is_cal)
        y, cte = hit[te_idx], cond_all[te_idx]
        cal_cases = cases[cases["case_key"].isin(calib)]
        A = H.stratified_halves(cal_cases, np.random.default_rng(10_000 + s))  # identical to scripts/12
        in_A = tr["case_key"].isin(A).to_numpy()
        c2A = H.fit_c2(tr[in_A])
        B = tr[~in_A]
        sB, sT = c2A(B), c2A(te)
        wB = 1.0 - B["hit1"].to_numpy(float)
        for alpha in H.ALPHAS:
            # ---- (A) fixed registered thresholds, outcome per condition
            for name, tau, s_test in [
                ("CRC_C2", H.crc_threshold_grouped(sB, wB, B["case_key"].to_numpy(), alpha), sT),
                ("CRC_raw_conf", H.crc_threshold_grouped(tr["conf"].to_numpy(float), 1.0 - tr["hit1"].to_numpy(float),
                                                         tr["case_key"].to_numpy(), alpha), te["conf"].to_numpy(float)),
            ]:
                ans = s_test >= tau
                per = {c: (float(np.mean(ans[cte == c] * (1 - y[cte == c]))), float(ans[cte == c].mean()))
                       for c in conds}
                for p in MIXES:
                    w = mix_weights(conds, p)
                    aw = sum(w[c] * per[c][0] for c in conds)
                    cov = sum(w[c] * per[c][1] for c in conds)
                    a_rows.append({"split": s, "alpha": alpha, "method": name, "calibration": "fixed_equal_mix",
                                   "p_bs_k1_rc": p, "answered_and_wrong": aw, "coverage": cov,
                                   "selective_risk": aw / cov if cov > 0 else np.nan,
                                   "aw_bs_k1_rc": per[RC][0], "cov_bs_k1_rc": per[RC][1]})
            # ---- (A) mix-aware CRC on C2
            for p in MIXES:
                w = mix_weights(conds, p)
                tau = crc_weighted(sB, wB, B["case_key"].to_numpy(), B["condition"].to_numpy(), w, alpha)
                ans = sT >= tau
                aw = sum(w[c] * float(np.mean(ans[cte == c] * (1 - y[cte == c]))) for c in conds)
                cov = sum(w[c] * float(ans[cte == c].mean()) for c in conds)
                m = cte == RC
                a_rows.append({"split": s, "alpha": alpha, "method": "CRC_C2", "calibration": "mix_aware",
                               "p_bs_k1_rc": p, "answered_and_wrong": aw, "coverage": cov,
                               "selective_risk": aw / cov if cov > 0 else np.nan,
                               "aw_bs_k1_rc": float(np.mean(ans[m] * (1 - y[m]))), "cov_bs_k1_rc": float(ans[m].mean())})
            # ---- (B) case-level LTT: one random run per calibration case of half B
            pick_rng = np.random.default_rng(40_000 + s)
            keys = B["case_key"].to_numpy()
            idx = np.array([pick_rng.choice(np.flatnonzero(keys == k)) for k in np.unique(keys)])
            tau = ltt_selective_threshold(sB[idx], wB[idx], alpha, delta=0.05)
            ans = sT >= tau
            b_rows.append({"split": s, "alpha": alpha, "method": "LTT_C2_case_level", "tau": tau,
                           "n_calibration_units": len(idx), "coverage": float(ans.mean()),
                           "answered_and_wrong": float(np.mean(ans * (1 - y))),
                           "selective_risk": float((1 - y)[ans].mean()) if ans.any() else np.nan})
    return pd.DataFrame(a_rows), pd.DataFrame(b_rows)


def boot_ci(fn, n_cases, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.integers(0, n_cases, n_cases)) for _ in range(n_boot)])
    vals = vals[~np.isnan(vals)]
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def part_c(runs_csv, subset_json):
    df = pd.read_csv(runs_csv, keep_default_na=False, na_values=[""])
    subset = json.loads(Path(subset_json).read_text())["cases"]
    keys = {(ds, c) for ds, ids in subset.items() for c in ids}
    df = df[[(d, c) in keys for d, c in zip(df["dataset"], df["case_id"])]]
    rows = []
    for cond in ["full", RC]:
        g = df[df["condition"] == cond]
        w = g.pivot_table(index=["dataset", "case_id"], columns="rep",
                          values=["hit1", "conf", "top1_service"], aggfunc="first").dropna()
        h = w["hit1"][1].to_numpy(float)
        conf = w["conf"][1].to_numpy(float)
        agree = (w["top1_service"][1].astype(str).to_numpy() == w["top1_service"][2].astype(str).to_numpy()).astype(float)
        combo = agree + conf / 2.0
        n = len(h)
        r = {"condition": cond, "n_cases": n, "agreement_rate": agree.mean(), "AC1_rep1": h.mean(),
             "AC1_if_agree": h[agree == 1].mean() if (agree == 1).any() else np.nan,
             "AC1_if_disagree": h[agree == 0].mean() if (agree == 0).any() else np.nan,
             "share_wrong_that_agree": agree[h == 0].mean() if (h == 0).any() else np.nan,
             "conf_if_agree": conf[agree == 1].mean() if (agree == 1).any() else np.nan,
             "conf_if_disagree": conf[agree == 0].mean() if (agree == 0).any() else np.nan,
             "answer_if_agree_answered_and_wrong": float(np.mean(agree * (1 - h))),
             "answer_if_agree_coverage": agree.mean(),
             "AURC_raw_conf": H.aurc_ties(conf, h), "AURC_agree": H.aurc_ties(agree, h),
             "AURC_agree_then_conf": H.aurc_ties(combo, h), "AURC_optimal": H.aurc_ties(h, h)}
        r["diff_agree_then_conf_minus_raw"] = r["AURC_agree_then_conf"] - r["AURC_raw_conf"]
        r["diff_ci_low"], r["diff_ci_high"] = boot_ci(
            lambda i: H.aurc_ties(combo[i], h[i]) - H.aurc_ties(conf[i], h[i]), n)
        rows.append(r)
    return pd.DataFrame(rows)


def summarise_a(a):
    out = []
    for (alpha, m, cal, p), g in a.groupby(["alpha", "method", "calibration", "p_bs_k1_rc"], sort=True):
        out.append({"alpha": alpha, "method": m, "calibration": cal, "p_bs_k1_rc": p,
                    "mean_answered_and_wrong": g["answered_and_wrong"].mean(),
                    "share_splits_above_alpha": float((g["answered_and_wrong"] > alpha).mean()),
                    "mean_coverage": g["coverage"].mean(), "mean_selective_risk": g["selective_risk"].mean(),
                    "mean_aw_bs_k1_rc": g["aw_bs_k1_rc"].mean(), "mean_cov_bs_k1_rc": g["cov_bs_k1_rc"].mean()})
    return pd.DataFrame(out)


def summarise_b(b):
    out = []
    for (alpha, m), g in b.groupby(["alpha", "method"]):
        sr = g["selective_risk"]
        out.append({"alpha": alpha, "method": m, "mean_coverage": g["coverage"].mean(),
                    "mean_answered_and_wrong": g["answered_and_wrong"].mean(),
                    "mean_selective_risk_when_answering": sr.mean(),
                    "share_splits_selective_risk_above_alpha": float((sr > alpha).sum() / len(g)),
                    "share_splits_answering_nothing": float((g["coverage"] == 0).mean()),
                    "median_calibration_units": float(g["n_calibration_units"].median())})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/claude/main_summary/agent_runs.csv")
    ap.add_argument("--baselines", default="results/baselines")
    ap.add_argument("--baseline-methods", nargs="+", default=["largest_anomaly", "baro", "mmbaro"])
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--conditions", nargs="+", default=H.PRIMARY)
    ap.add_argument("--subset", default="configs/rep2_cases.json")
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, best = H.build(args)
    cases = df.drop_duplicates("case_key")[["case_key", "dataset", "fault"]]
    a, b = part_a_b(df, cases, list(args.conditions), args.splits)
    a.to_csv(out / "a_condition_mix_per_split.csv", index=False)
    b.to_csv(out / "b_ltt_case_level_per_split.csv", index=False)
    sa, sb = summarise_a(a), summarise_b(b)
    sa.to_csv(out / "a_condition_mix.csv", index=False)
    sb.to_csv(out / "b_ltt_case_level.csv", index=False)
    sc = part_c(args.runs, args.subset)
    sc.to_csv(out / "c_two_run_agreement.csv", index=False)
    json.dump({"script": "21_revision_posthoc.py", "status": "post-hoc, not registered", "best_baseline": best,
               "splits": args.splits, "mixes": MIXES, "ltt_pick_seed_base": 40_000, "boot_seed": 2026},
              open(out / "meta.json", "w"), indent=2)

    pd.set_option("display.width", 240)
    print("(A) Condition mix: registered thresholds (fixed) and mix-aware CRC")
    print(sa.round(4).to_string(index=False))
    print("\n(B) Case-level LTT (one run per calibration case)")
    print(sb.round(4).to_string(index=False))
    print("\n(C) Two-run agreement (repetition-2 subset)")
    print(sc.round(4).T.to_string(header=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
