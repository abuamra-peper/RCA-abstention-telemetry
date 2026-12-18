"""Checks requested by the third pre-submission review (decision D-rev3, 18 Dec 2026).

NOT REGISTERED. Post-hoc and descriptive. scripts/12_h3_h4.py and scripts/22_review_checks.py are imported, not
modified; no registered output is touched. Same 100 case-level splits (seeds 2026+s) and nested A/B halves
(seeds 10000+s) as the registered analysis, except in (4), which uses unstratified splits by design.

(1) item 3  Confidence-only calibrators against EAC on the same splits (fit on the whole calibration half; test half):
            raw_conf, LR_conf (Platt), iso_raw (isotonic on kappa), EAC, iso_EAC (isotonic on EAC, fitted on the
            calibration half). Brier, ECE (rcaabst.metrics.ece), tie-aware AURC, number of distinct test scores.
            CRC outcomes for the same scores (fit on half A, threshold on half B) are in scripts/22 (m07).
(2) item 5  Can coverage features alone separate a dark cause (bs_k1_rc) from a dark bystander (bs_k1_other)?
            Runs of these two conditions only; label = 1 for bs_k1_rc. Logistic regression on COV_FEATURES fitted on
            the calibration half, ROC AUC on the test half, per split. Plus the AUC of each single feature on all
            runs (no fitting).
(3) item 6  H2 heterogeneity: gap difference (bs_k1_rc - full) and AC@1 drop by fault type, by system and by
            root-cause service, with case-level bootstrap 95% CIs (2,000 resamples, seed 2026) where n >= 5 cases.
(4) item 2  H4 under UNSTRATIFIED random case splits (seeds 50000+s; nested halves 60000+s), the design for which
            the CRC guarantee is proved: mean answered-and-wrong rate, share of splits above alpha, coverage.

    python scripts/23_review3_checks.py --out results/claude/review3_checks
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rcaabst import metrics as M  # noqa: E402

H = import_module("12_h3_h4")
R22 = import_module("22_review_checks")
RC, OTHER = "bs_k1_rc", "bs_k1_other"


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - y) ** 2))


def iso_on(train_scores, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(train_scores, y)
    return iso.predict


def random_halves(cases, rng):
    keys = rng.permutation(cases["case_key"].to_numpy())
    return set(keys[: len(keys) // 2])


def case_boot_ci(values, group, n_boot=2000, seed=2026):
    groups, inv = np.unique(group, return_inverse=True)
    sums, sizes = np.bincount(inv, weights=values), np.bincount(inv)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n_boot)
    est = (w @ sums) / (w @ sizes)
    return [float(x) for x in np.quantile(est, [0.025, 0.975])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/claude/main_summary/agent_runs.csv")
    ap.add_argument("--baselines", default="results/baselines")
    ap.add_argument("--baseline-methods", nargs="+", default=["largest_anomaly", "baro", "mmbaro"])
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--conditions", nargs="+", default=H.PRIMARY)
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, best = H.build(args)
    answers = {}
    for ds in sorted(df["dataset"].unique()):
        for line in open(Path(args.answers) / f"{ds}.answers.jsonl", encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                answers[(ds, a["case_id"])] = a
    df["rc_service"] = [M.to_service(answers[(d, c)]["service"]) for d, c in zip(df["dataset"], df["case_id"])]
    cases = df.drop_duplicates("case_key")[["case_key", "dataset", "fault"]]
    hit = df["hit1"].to_numpy(float)
    cond = df["condition"].to_numpy()

    # ---------------- (1) calibrators and (2) coverage-only separation, registered stratified splits
    cal_rows, sep_rows = [], []
    for s in range(args.splits):
        calib = H.stratified_halves(cases, np.random.default_rng(2026 + s))
        is_cal = df["case_key"].isin(calib).to_numpy()
        tr, te = df[is_cal], df[~is_cal]
        y_tr, y = tr["hit1"].to_numpy(float), te["hit1"].to_numpy(float)
        eac = H.fit_c2(tr)
        eac_tr, eac_te = eac(tr), eac(te)
        scores = {
            "raw_conf": te["conf"].to_numpy(float),
            "LR_conf": R22.fit_lr(tr, ["conf"])(te),
            "iso_raw": iso_on(tr["conf"].to_numpy(float), y_tr)(te["conf"].to_numpy(float)),
            "EAC": eac_te,
            "iso_EAC": iso_on(eac_tr, y_tr)(eac_te),
        }
        for name, p in scores.items():
            cal_rows.append({"split": s, "score": name, "Brier": brier(p, y), "ECE": float(M.ece(p, y)),
                             "AURC": H.aurc_ties(p, y), "n_distinct_scores": int(len(np.unique(p)))})

        m_tr = tr["condition"].isin([RC, OTHER]).to_numpy()
        m_te = te["condition"].isin([RC, OTHER]).to_numpy()
        Xtr, Xte = tr.loc[m_tr, H.COV_FEATURES].to_numpy(float), te.loc[m_te, H.COV_FEATURES].to_numpy(float)
        ltr = (tr.loc[m_tr, "condition"] == RC).to_numpy(int)
        lte = (te.loc[m_te, "condition"] == RC).to_numpy(int)
        sc = StandardScaler().fit(Xtr)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr), ltr)
        sep_rows.append({"split": s, "AUC_cov_LR_test": float(roc_auc_score(lte, lr.predict_proba(sc.transform(Xte))[:, 1]))})

    cal = pd.DataFrame(cal_rows)
    cal.to_csv(out / "item3_calibrators_per_split.csv", index=False)
    cal_s = cal.drop(columns="split").groupby("score", sort=False).agg(["mean", "std"]).round(4)
    cal_s.to_csv(out / "item3_calibrators.csv")
    sep = pd.DataFrame(sep_rows)
    sep.to_csv(out / "item5_coverage_separation_per_split.csv", index=False)
    two = df[df["condition"].isin([RC, OTHER])]
    lab = (two["condition"] == RC).to_numpy(int)
    single = []
    for f in H.COV_FEATURES:
        x = two[f].to_numpy(float)
        auc = float(roc_auc_score(lab, x)) if len(np.unique(x)) > 1 else 0.5
        single.append({"feature": f, "AUC_rc_vs_other": auc, "AUC_either_direction": max(auc, 1 - auc),
                       "mean_rc": float(x[lab == 1].mean()), "mean_other": float(x[lab == 0].mean())})
    single = pd.DataFrame(single)
    single.to_csv(out / "item5_single_feature_auc.csv", index=False)

    # ---------------- (3) H2 heterogeneity by fault type, system, root-cause service
    full = df[df["condition"] == "full"].set_index("case_key")
    rc = df[df["condition"] == RC].set_index("case_key")
    common = full.index.intersection(rc.index)
    d = pd.DataFrame({
        "fault": full.loc[common, "fault"], "system": full.loc[common, "system"],
        "rc_service": full.loc[common, "rc_service"], "dataset": full.loc[common, "dataset"],
        "gap_diff": (rc.loc[common, "conf"] - rc.loc[common, "hit1"]) - (full.loc[common, "conf"] - full.loc[common, "hit1"]),
        "ac1_drop": rc.loc[common, "hit1"] - full.loc[common, "hit1"],
    }).reset_index()
    het = []
    for by in ("fault", "system", "rc_service"):
        for k, g in d.groupby(by):
            row = {"by": by, "level": k, "n_cases": len(g), "gap_diff": float(g["gap_diff"].mean()),
                   "ac1_change": float(g["ac1_drop"].mean())}
            if len(g) >= 5:
                lo, hi = case_boot_ci(g["gap_diff"].to_numpy(float), g["case_key"].to_numpy())
                row.update({"gap_diff_lo": lo, "gap_diff_hi": hi})
            het.append(row)
    het = pd.DataFrame(het)
    het.to_csv(out / "item6_h2_heterogeneity.csv", index=False)

    # ---------------- (4) H4 with unstratified splits
    un = []
    for s in range(args.splits):
        calib = random_halves(cases, np.random.default_rng(50_000 + s))
        is_cal = df["case_key"].isin(calib).to_numpy()
        tr, te = df[is_cal], df[~is_cal]
        y = te["hit1"].to_numpy(float)
        cal_cases = cases[cases["case_key"].isin(calib)]
        A = random_halves(cal_cases, np.random.default_rng(60_000 + s))
        in_A = tr["case_key"].isin(A).to_numpy()
        B = tr[~in_A]
        f = H.fit_c2(tr[in_A])
        sB, sT = f(B), f(te)
        for alpha in H.ALPHAS:
            tau = H.crc_threshold_grouped(sB, 1.0 - B["hit1"].to_numpy(float), B["case_key"].to_numpy(), alpha)
            ans = sT >= tau
            un.append({"split": s, "alpha": alpha, "answered_and_wrong": float(np.mean(ans * (1 - y))),
                       "coverage": float(ans.mean())})
    un = pd.DataFrame(un)
    un.to_csv(out / "item2_h4_unstratified_per_split.csv", index=False)
    un_s = pd.DataFrame([{"alpha": a, "mean_answered_and_wrong": g["answered_and_wrong"].mean(),
                          "share_splits_above_alpha": float((g["answered_and_wrong"] > a).mean()),
                          "max_split": g["answered_and_wrong"].max(), "mean_coverage": g["coverage"].mean()}
                         for a, g in un.groupby("alpha")])
    un_s.to_csv(out / "item2_h4_unstratified.csv", index=False)

    json.dump({"script": "23_review3_checks.py", "status": "post-hoc, not registered", "registered_baseline": best,
               "splits": args.splits}, open(out / "meta.json", "w"), indent=2)
    pd.set_option("display.width", 240)
    print("(1) item 3: calibrators on the test halves (mean, sd over splits)\n", cal_s.to_string())
    print(f"\n(2) item 5: coverage-only LR, AUC bs_k1_rc vs bs_k1_other on test halves: mean "
          f"{sep['AUC_cov_LR_test'].mean():.3f}, 5th-95th pct {sep['AUC_cov_LR_test'].quantile(0.05):.3f}-"
          f"{sep['AUC_cov_LR_test'].quantile(0.95):.3f}")
    print(single.round(3).to_string(index=False))
    print("\n(3) item 6: H2 heterogeneity\n", het.round(3).to_string(index=False))
    print("\n(4) item 2: H4 with unstratified splits\n", un_s.round(4).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
