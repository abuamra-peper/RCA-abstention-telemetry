"""Checks and ablations requested by an external pre-submission review (decision D-rev2, 12 Dec 2026).

NOT REGISTERED. Post-hoc and descriptive. scripts/12_h3_h4.py is imported, not modified; its registered output
files are not touched. Same 100 case-level splits (seeds 2026+s), same nested A/B halves (seeds 10000+s).

(1) M01  Baseline selection inside the calibration half. The registered rule picks the non-LLM baseline with the
         highest AC@1 under `full` on all confirmatory cases. Here the same rule is applied to the calibration
         half of each split only; the script reports which baseline would be picked and the margin.
(2) M07  Ablations of the C2 estimator, all fitted on calibration data only (H3: whole calibration half;
         CRC: fit on half A, threshold on half B, as registered):
           raw_conf            verbalised confidence (registered comparator a)
           iso_raw             isotonic recalibration of raw confidence
           LR_conf             logistic regression on confidence only
           LR_cov              coverage features only
           LR_conf_agree       confidence + agreement with the baseline
           LR_conf_cov         confidence + coverage features
           C2                  registered model (confidence + coverage + agreement)
         plus a deterministic rule that needs no calibration:
           rule_any_dark       answer only if no candidate service is fully dark (frac_services_fully_dark == 0)
         Reported: pooled AURC, AURC within `bs_k1_rc`, and CRC outcomes at alpha 0.10/0.20 (pooled and within
         `bs_k1_rc`).
(3) M02  Case-level bootstrap of the registered H4 result. The registered thresholds of each split are kept; test
         cases are resampled with replacement using ONE weight vector shared by all 100 splits (as in the registered
         H3 bootstrap), so within-case correlation and the overlap of splits are both reflected. 2,000 resamples,
         seed 2026. Output: 95% interval for the split-averaged answered-and-wrong rate.
(4) M04  Learn-then-Test on a FIXED threshold grid (1.00, 0.99, ..., 0.00, fixed sequence, delta = 0.05), at run
         level (registered unit) and at case level (one random run per calibration case, seed 40000+s), so that
         neither the grid nor the testing order depends on the data. A split in which no threshold is certified
         answers nothing (coverage 0); its selective risk is undefined and it is counted as a non-violation.

    python scripts/22_review_checks.py --out results/claude/review_checks
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rcaabst import metrics as M  # noqa: E402

H = import_module("12_h3_h4")
RC = "bs_k1_rc"
FEATS = {
    "LR_conf": ["conf"],
    "LR_cov": H.COV_FEATURES,
    "LR_conf_agree": ["conf", "agree"],
    "LR_conf_cov": ["conf"] + H.COV_FEATURES,
}
GRID = np.round(np.arange(1.0, -0.001, -0.01), 2)


def fit_lr(train, cols):
    X, y = train[cols].to_numpy(float), train["hit1"].to_numpy(int)
    if len(np.unique(y)) < 2:
        p = float(y.mean())
        return lambda d: np.full(len(d), p)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    return lambda d: lr.predict_proba(sc.transform(d[cols].to_numpy(float)))[:, 1]


def fit_iso(train):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(train["conf"].to_numpy(float), train["hit1"])
    return lambda d: iso.predict(d["conf"].to_numpy(float))


def fitters():
    f = {"raw_conf": lambda tr: (lambda d: d["conf"].to_numpy(float)), "iso_raw": fit_iso}
    for k, cols in FEATS.items():
        f[k] = (lambda c: (lambda tr: fit_lr(tr, c)))(cols)
    f["C2"] = lambda tr: H.fit_c2(tr)
    return f


def ltt_fixed_grid(score, wrong, alpha, delta=0.05):
    min_ans = int(np.ceil(np.log(delta) / np.log(1 - alpha)))
    best = np.inf
    for tau in GRID:
        a = score >= tau
        n = int(a.sum())
        if n < min_ans:
            continue
        if st.binom.cdf(int(wrong[a].sum()), n, alpha) <= delta:
            best = float(tau)
        else:
            break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/claude/main_summary/agent_runs.csv")
    ap.add_argument("--baselines", default="results/baselines")
    ap.add_argument("--baseline-methods", nargs="+", default=["largest_anomaly", "baro", "mmbaro"])
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--conditions", nargs="+", default=H.PRIMARY)
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, best = H.build(args)
    cases = df.drop_duplicates("case_key")[["case_key", "dataset", "fault"]]
    hit = df["hit1"].to_numpy(float)
    cond = df["condition"].to_numpy()
    datasets = sorted(df["dataset"].unique())

    # ---- (1) M01: per-method hit@1 under `full` for every confirmatory case
    answers = {}
    for ds in datasets:
        for line in open(Path(args.answers) / f"{ds}.answers.jsonl", encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                answers[(ds, a["case_id"])] = a
    bhit = {}
    for m in args.baseline_methods:
        b = H.load_baseline(Path(args.baselines), m, ["full"], datasets)
        b["key"] = b["dataset"] + "/" + b["case_id"]
        b["hit"] = [M.to_service(t) == M.to_service(answers[(d, c)]["service"]) if t else False
                    for d, c, t in zip(b["dataset"], b["case_id"], b["b_top1"])]
        bhit[m] = b.set_index("key")["hit"].astype(float)

    F = fitters()
    m01, abl, h4keep, ltt_rows = [], [], [], []
    for s in range(args.splits):
        calib = H.stratified_halves(cases, np.random.default_rng(2026 + s))
        acc = {m: float(h.reindex(sorted(calib)).mean()) for m, h in bhit.items()}
        top = sorted(acc, key=acc.get, reverse=True)
        m01.append({"split": s, "selected_on_calibration_half": top[0], "registered_selection": best,
                    "same": top[0] == best, "margin": acc[top[0]] - acc[top[1]], **{f"AC1_{m}": v for m, v in acc.items()}})

        is_cal = df["case_key"].isin(calib).to_numpy()
        tr, te = df[is_cal], df[~is_cal]
        te_idx = np.flatnonzero(~is_cal)
        y, cte = hit[te_idx], cond[te_idx]
        rc = cte == RC
        cal_cases = cases[cases["case_key"].isin(calib)]
        A = H.stratified_halves(cal_cases, np.random.default_rng(10_000 + s))
        in_A = tr["case_key"].isin(A).to_numpy()
        B = tr[~in_A]
        wB = 1.0 - B["hit1"].to_numpy(float)
        gB = B["case_key"].to_numpy()

        for name, fit in F.items():
            sc_h3 = fit(tr)(te)
            fA = fit(tr[in_A])
            sB, sT = fA(B), fA(te)
            row = {"split": s, "score": name, "AURC": H.aurc_ties(sc_h3, y), "AURC_bs_k1_rc": H.aurc_ties(sc_h3[rc], y[rc])}
            for alpha in H.ALPHAS:
                tau = H.crc_threshold_grouped(sB, wB, gB, alpha)
                ans = sT >= tau
                row[f"aw_{alpha}"] = float(np.mean(ans * (1 - y)))
                row[f"cov_{alpha}"] = float(ans.mean())
                row[f"aw_rc_{alpha}"] = float(np.mean(ans[rc] * (1 - y[rc])))
                row[f"cov_rc_{alpha}"] = float(ans[rc].mean())
                if name == "C2":
                    h4keep.append((alpha, te_idx, ans))
            abl.append(row)
            if name == "C2":  # ---- (4) M04 fixed-grid LTT, run level and case level
                pick = np.random.default_rng(40_000 + s)
                idx = np.array([pick.choice(np.flatnonzero(gB == k)) for k in np.unique(gB)])
                for alpha in H.ALPHAS:
                    for unit, tau in [("run_level", ltt_fixed_grid(sB, wB, alpha)),
                                      ("case_level", ltt_fixed_grid(sB[idx], wB[idx], alpha))]:
                        ans = sT >= tau
                        ltt_rows.append({"split": s, "alpha": alpha, "unit": unit, "tau": tau,
                                         "coverage": float(ans.mean()),
                                         "answered_and_wrong": float(np.mean(ans * (1 - y))),
                                         "selective_risk": float((1 - y)[ans].mean()) if ans.any() else np.nan})
        # rule_any_dark: deterministic
        ans = te["frac_services_fully_dark"].to_numpy(float) == 0
        r = {"split": s, "score": "rule_any_dark", "AURC": np.nan, "AURC_bs_k1_rc": np.nan}
        for alpha in H.ALPHAS:
            r[f"aw_{alpha}"] = float(np.mean(ans * (1 - y)))
            r[f"cov_{alpha}"] = float(ans.mean())
            r[f"aw_rc_{alpha}"] = float(np.mean(ans[rc] * (1 - y[rc])))
            r[f"cov_rc_{alpha}"] = float(ans[rc].mean())
        abl.append(r)

    m01 = pd.DataFrame(m01)
    m01.to_csv(out / "m01_baseline_selection_per_split.csv", index=False)
    abl = pd.DataFrame(abl)
    abl.to_csv(out / "m07_ablations_per_split.csv", index=False)
    abls = abl.drop(columns="split").groupby("score", sort=False).mean().reset_index()
    for alpha in H.ALPHAS:
        abls[f"share_splits_aw_above_{alpha}"] = abl.groupby("score", sort=False)[f"aw_{alpha}"].apply(
            lambda v: float((v > alpha).mean())).to_numpy()
    abls.to_csv(out / "m07_ablations.csv", index=False)

    # ---- (3) M02: case-level bootstrap with one weight vector shared across splits
    keys, kidx = np.unique(df["case_key"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(2026)
    m02 = []
    for alpha in H.ALPHAS:
        kept = [(ti, a) for al, ti, a in h4keep if al == alpha]
        point = float(np.mean([np.mean(a * (1 - hit[ti])) for ti, a in kept]))
        bs = np.empty(args.boot)
        for b in range(args.boot):
            w = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys))).astype(float)
            vals = []
            for ti, a in kept:
                ww = w[kidx[ti]]
                vals.append(float((ww * a * (1 - hit[ti])).sum() / ww.sum()))
            bs[b] = np.mean(vals)
        lo, hi = np.quantile(bs, [0.025, 0.975])
        m02.append({"alpha": alpha, "method": "CRC_C2", "mean_answered_and_wrong": point,
                    "case_boot_low": float(lo), "case_boot_high": float(hi), "upper_below_alpha": bool(hi <= alpha),
                    "share_boot_mean_above_alpha": float((bs > alpha).mean())})
    m02 = pd.DataFrame(m02)
    m02.to_csv(out / "m02_case_bootstrap_h4.csv", index=False)

    lt = pd.DataFrame(ltt_rows)
    lt.to_csv(out / "m04_ltt_fixed_grid_per_split.csv", index=False)
    lts = pd.DataFrame([{"alpha": a, "unit": u, "mean_coverage": g["coverage"].mean(),
                         "mean_answered_and_wrong": g["answered_and_wrong"].mean(),
                         "share_splits_selective_risk_above_alpha": float((g["selective_risk"] > a).sum() / len(g)),
                         "share_splits_answering_nothing": float((g["coverage"] == 0).mean())}
                        for (a, u), g in lt.groupby(["alpha", "unit"])])
    lts.to_csv(out / "m04_ltt_fixed_grid.csv", index=False)
    json.dump({"script": "22_review_checks.py", "status": "post-hoc, not registered", "registered_baseline": best,
               "splits": args.splits, "boot": args.boot, "ltt_grid": "1.00..0.00 step 0.01", "ltt_delta": 0.05},
              open(out / "meta.json", "w"), indent=2)

    pd.set_option("display.width", 240)
    print(f"(1) M01 baseline chosen on calibration half: {m01['selected_on_calibration_half'].value_counts().to_dict()}; "
          f"same as registered in {int(m01['same'].sum())}/{len(m01)} splits; min margin {m01['margin'].min():.3f}")
    print("\n(2) M07 ablations (mean over splits)")
    print(abls.round(4).to_string(index=False))
    print("\n(3) M02 case-level bootstrap of the registered CRC_C2 result")
    print(m02.round(4).to_string(index=False))
    print("\n(4) M04 LTT on a fixed grid")
    print(lts.round(4).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
