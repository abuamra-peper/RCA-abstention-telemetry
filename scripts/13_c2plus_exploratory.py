"""EXPLORATORY (NOT registered) check of C2+, the evidence-aware score extended with the agent's own
investigation trace. Decision entry: D-c2plus (docs/DECISIONS.md). Nothing here changes a registered result.

C2+ = C2 (registered, scripts/12_h3_h4.py) plus three features taken from the agent's own output:
  log1p(n_missing_evidence), missing_mentions_top1 (the agent's reported missing evidence names its own
  top-1 service), log1p(tool_calls). The features were chosen AFTER seeing repetition-1 data, so every
  number below is hypothesis-generating. No p-value here is multiplicity-adjusted.

All model code, splits and seeds are imported from scripts/12_h3_h4.py (v1.1), so the 100 case-level
splits (seeds 2026+s), the nested A/B split (seeds 10_000+s) and the C2 fit are identical to the
registered analysis. The case-level bootstrap uses seed 2026, i.e. the SAME resample weights as the
registered H3 bootstrap, so the C2 - raw per-condition CI must reproduce h3_per_condition.csv exactly.

Parts
  A  Repetition 1, per condition: AURC / E-AURC of raw confidence, C2, C2+; case-level bootstrap CI of
     C2+ - raw, C2+ - C2 and C2 - raw (within a condition the E-AURC difference equals the AURC difference).
  M  Mechanism: P(hit@1 | missing_mentions_top1) by condition and repetition (all runs, descriptive).
  B  Ablation: C2 plus ONE trace feature at a time (means only, no CI).
  C  In-distribution CRC with C2+ (same nested A/B design as registered H4), outcome by condition,
     with case-level bootstrap CIs; C2 alongside.
  D  Leave-one-condition-out (unseen TIP condition) for C2+ and C2, as in 12_h3_h4.py v1.1, with
     case-level bootstrap CIs of the split-averaged answered-and-wrong rate and of the difference.
  E  Repetition 2 (quasi-independent): the models and CRC thresholds fitted on repetition-1 calibration
     cases are applied to the repetition-2 runs (full, bs_k1_rc) of the TEST cases of the same split.
     New agent runs, disjoint cases from the fit; NOT an independent sample of incidents (same case pool).
     Also reported: repetition-1 numbers restricted to the same cases and conditions, for comparison.

    python scripts/13_c2plus_exploratory.py --out results/claude/c2plus_exploratory
"""
import argparse
import importlib.util
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("h3h4", ROOT / "scripts" / "12_h3_h4.py")
m12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m12)

VERSION = "1.0"
ALPHAS = m12.ALPHAS
EXTRA = {
    "log1p_n_missing_evidence": lambda d: np.log1p(d["n_missing_evidence"].fillna(0).to_numpy(float)),
    "missing_mentions_top1": lambda d: d["missing_mentions_top1"].fillna(0).to_numpy(float),
    "log1p_tool_calls": lambda d: np.log1p(d["tool_calls"].fillna(0).to_numpy(float)),
}
PLUS = list(EXTRA)
ABLATIONS = {"C2_plus_missing_count": ["log1p_n_missing_evidence"],
             "C2_plus_mentions_top1": ["missing_mentions_top1"],
             "C2_plus_tool_calls": ["log1p_tool_calls"]}


# ---------------------------------------------------------------- model (same mechanics as m12.fit_c2)
def features(df, extras):
    X = m12.c2_features(df, plus=False)
    return np.c_[X, *[EXTRA[e](df) for e in extras]] if extras else X


def fit(train, extras):
    X, y = features(train, extras), train["hit1"].to_numpy(int)
    sc = StandardScaler().fit(X)
    if len(np.unique(y)) < 2:
        p = float(y.mean())
        f = lambda d: np.full(len(d), p)  # noqa: E731
        f.coef = None
        return f
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    f = lambda d: lr.predict_proba(sc.transform(features(d, extras)))[:, 1]  # noqa: E731
    f.coef = dict(zip(m12.c2_feature_names() + list(extras), lr.coef_[0].tolist()), intercept=float(lr.intercept_[0]))
    return f


# ---------------------------------------------------------------- bootstrap helpers
def boot_weights(n_keys, n_boot, seed):
    """Same draw sequence as the registered H3 bootstrap (one multinomial per resample)."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.multinomial(n_keys, np.full(n_keys, 1 / n_keys)) for _ in range(n_boot)])


def boot_aurc_contrasts(W, store, hit, key_index, cond, groups, contrasts, label):
    """Split-averaged AURC differences under each resample; per group, average over splits where present."""
    out = {(g, a, b): np.full(len(W), np.nan) for g in groups for a, b in contrasts}
    for bi, w in enumerate(W):
        acc = defaultdict(list)
        for idx, sc in store:
            sel = np.repeat(np.arange(len(idx)), w[key_index[idx]])
            y, cs = hit[idx][sel], cond[idx][sel]
            for g in groups:
                m = np.ones(len(sel), bool) if g == "pooled" else cs == g
                if not m.any():
                    continue
                cache = {}
                for a, b in contrasts:
                    for k in (a, b):
                        if k not in cache:
                            cache[k] = m12.aurc_ties(sc[k][sel][m], y[m])
                    acc[(g, a, b)].append(cache[a] - cache[b])
        for k, v in acc.items():
            out[k][bi] = np.mean(v)
        if (bi + 1) % 200 == 0:
            print(f"  {label} bootstrap {bi + 1}/{len(W)}", flush=True)
    return out


def boot_rate(W, S, Z):
    """S, Z: (n_splits, n_keys) per-case sums of the indicator and run counts. Returns (n_boot,) split-averaged rate."""
    num, den = W @ S.T, W @ Z.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(den > 0, num / den, np.nan), axis=1)


def ci_p(b):
    b = b[~np.isnan(b)]
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(lo), float(hi), float(min(1.0, 2 * min((b >= 0).mean(), (b <= 0).mean())))


def per_case(values, keys_idx, n_keys):
    return np.bincount(keys_idx, weights=values, minlength=n_keys), np.bincount(keys_idx, minlength=n_keys).astype(float)


# ---------------------------------------------------------------- data
def build_rep2(args, best):
    raw = pd.read_csv(args.runs, keep_default_na=False, na_values=[""])
    r2 = raw[raw["rep"] == 2].copy()
    if r2.empty:
        return None
    r2["rep"] = 1  # m12.build keeps rep == 1 only; relabel so the identical feature construction is used
    a2 = argparse.Namespace(**vars(args))
    a2.runs = io.StringIO(r2.to_csv(index=False))
    a2.baseline_methods = [best]  # keep the repetition-1 choice (do not reselect on the 165-case subset)
    df2, _ = m12.build(a2)
    return df2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/claude/main_summary/agent_runs.csv")
    ap.add_argument("--baselines", default="results/baselines")
    ap.add_argument("--baseline-methods", nargs="+", default=["largest_anomaly", "baro", "mmbaro"])
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--conditions", nargs="+", default=m12.PRIMARY)
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--h3h4-dir", default="results/claude/h3_h4", help="v1.1 outputs used for the reproduction check")
    ap.add_argument("--skip-rep2", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, best = m12.build(args)
    if df["n_missing_evidence"].isna().any():
        raise SystemExit("trace features missing in agent_runs.csv (re-run scripts/08)")
    cases = df.drop_duplicates("case_key")[["case_key", "dataset", "fault"]]
    conds = list(args.conditions)
    hit, cond = df["hit1"].to_numpy(float), df["condition"].to_numpy()
    key_codes, key_index = np.unique(df["case_key"].to_numpy(), return_inverse=True)
    nK = len(key_codes)
    print(f"rep 1: {len(df)} runs, {nK} cases, conditions {conds}")

    df2 = None if args.skip_rep2 else build_rep2(args, best)
    if df2 is not None:
        df2 = df2[df2["case_key"].isin(set(df["case_key"]))].reset_index(drop=True)
        hit2, cond2 = df2["hit1"].to_numpy(float), df2["condition"].to_numpy()
        k2_codes, k2_index = np.unique(df2["case_key"].to_numpy(), return_inverse=True)
        conds2 = sorted(df2["condition"].unique())
        print(f"rep 2: {len(df2)} runs, {len(k2_codes)} cases, conditions {conds2}")
        rep2_keys = set(df2["case_key"])

    MAIN = ["raw_conf", "C2", "C2plus"]
    pc_rows, coef_rows, store, h4c, loco, store2, crc2, sub1_rows = [], [], [], [], [], [], [], []
    S_in = defaultdict(list)    # (method, alpha, cond, 'aw'|'ans') -> per-split per-case sums
    S_loco = defaultdict(list)
    S_r2 = defaultdict(list)
    check = {}
    for s in range(args.splits):
        calib = m12.stratified_halves(cases, np.random.default_rng(2026 + s))
        is_cal = df["case_key"].isin(calib).to_numpy()
        tr, te = df[is_cal], df[~is_cal]
        te_idx = np.flatnonzero(~is_cal)
        y, cte = hit[te_idx], cond[te_idx]

        c2, c2p = fit(tr, []), fit(tr, PLUS)
        if s == 0:  # identical to the registered implementation
            check["C2_matches_12"] = bool(np.allclose(c2(te), m12.fit_c2(tr)(te), atol=1e-12))
            check["C2plus_matches_12"] = bool(np.allclose(c2p(te), m12.fit_c2(tr, plus=True)(te), atol=1e-12))
        sc = {"raw_conf": df["conf"].to_numpy(float)[te_idx], "C2": c2(te), "C2plus": c2p(te)}
        for name, ex in ABLATIONS.items():
            sc[name] = fit(tr, ex)(te)
        store.append((te_idx, {k: sc[k] for k in MAIN}))
        if c2p.coef is not None:
            coef_rows.append({"split": s, **c2p.coef})
        for g in ["pooled"] + conds:
            m = np.ones(len(y), bool) if g == "pooled" else cte == g
            if not m.any():
                continue
            opt = m12.aurc_ties(y[m], y[m])
            for k, v in sc.items():
                a = m12.aurc_ties(v[m], y[m])
                pc_rows.append({"split": s, "group": g, "score": k, "n_runs": int(m.sum()), "acc": float(y[m].mean()),
                                "AURC": a, "EAURC": a - opt})

        # ---- C: nested A/B (identical to registered H4), C2 and C2+
        cal_cases = cases[cases["case_key"].isin(calib)]
        A = m12.stratified_halves(cal_cases, np.random.default_rng(10_000 + s))
        in_A = tr["case_key"].isin(A).to_numpy()
        B = tr[~in_A]
        wB, gB = 1.0 - B["hit1"].to_numpy(float), B["case_key"].to_numpy()
        models = {"CRC_C2": fit(tr[in_A], []), "CRC_C2plus": fit(tr[in_A], PLUS)}
        taus = {}
        for meth, f in models.items():
            sB, sT = f(B), f(te)
            for alpha in ALPHAS:
                tau = m12.crc_threshold_grouped(sB, wB, gB, alpha)
                taus[(meth, alpha)] = tau
                ans = sT >= tau
                for g in ["marginal"] + conds:
                    m = np.ones(len(y), bool) if g == "marginal" else cte == g
                    aw = ans[m] * (1 - y[m])
                    h4c.append({"split": s, "alpha": alpha, "method": meth, "condition": g, "tau": tau,
                                "answered_and_wrong": float(aw.mean()), "coverage": float(ans[m].mean()),
                                "selective_risk": float((1 - y[m])[ans[m]].mean()) if ans[m].any() else np.nan})
                    ki = key_index[te_idx][m]
                    sa, za = per_case(aw, ki, nK)
                    sc_, _ = per_case(ans[m].astype(float), ki, nK)
                    S_in[(meth, alpha, g, "aw")].append(sa)
                    S_in[(meth, alpha, g, "ans")].append(sc_)
                    S_in[(meth, alpha, g, "n")].append(za)

        # ---- D: leave-one-condition-out (as 12_h3_h4.py v1.1), C2 and C2+
        condA, condB = tr["condition"].to_numpy()[in_A], B["condition"].to_numpy()
        for c in conds:
            tm = cte == c
            if not tm.any() or (condA != c).sum() == 0 or (condB != c).sum() == 0:
                continue
            Bc = B[condB != c]
            for meth, ex in (("C2", []), ("C2plus", PLUS)):
                f = fit(tr[in_A][condA != c], ex)
                sBc, sTc, yc = f(Bc), f(te[tm]), y[tm]
                for alpha in ALPHAS:
                    tau = m12.crc_threshold_grouped(sBc, 1.0 - Bc["hit1"].to_numpy(float), Bc["case_key"].to_numpy(), alpha)
                    ans = sTc >= tau
                    aw = ans * (1 - yc)
                    loco.append({"split": s, "held_out_condition": c, "method": meth, "alpha": alpha, "tau": tau,
                                 "answered_and_wrong": float(aw.mean()), "coverage": float(ans.mean()),
                                 "selective_risk": float((1 - yc)[ans].mean()) if ans.any() else np.nan,
                                 "n_test_runs": int(tm.sum())})
                    ki = key_index[te_idx][tm]
                    sa, za = per_case(aw, ki, nK)
                    sc_, _ = per_case(ans.astype(float), ki, nK)
                    S_loco[(meth, alpha, c, "aw")].append(sa)
                    S_loco[(meth, alpha, c, "ans")].append(sc_)
                    S_loco[(meth, alpha, c, "n")].append(za)

        # ---- E: repetition 2, test cases of this split only
        if df2 is not None:
            t2 = ~df2["case_key"].isin(calib).to_numpy()
            idx2 = np.flatnonzero(t2)
            te2, y2, c2te = df2[t2], hit2[idx2], cond2[idx2]
            sc2 = {"raw_conf": df2["conf"].to_numpy(float)[idx2], "C2": c2(te2), "C2plus": c2p(te2)}
            store2.append((idx2, sc2))
            # repetition-1 runs of the same test cases and conditions (comparison)
            m1 = np.isin(cte, conds2) & te["case_key"].isin(rep2_keys).to_numpy()
            for g in ["pooled"] + conds2:
                for lab, yy, cc, scores in (("rep2", y2, c2te, sc2),
                                            ("rep1_same_cases", y[m1], cte[m1], {k: sc[k][m1] for k in MAIN})):
                    m = np.ones(len(yy), bool) if g == "pooled" else cc == g
                    if not m.any():
                        continue
                    opt = m12.aurc_ties(yy[m], yy[m])
                    for k in MAIN:
                        a = m12.aurc_ties(scores[k][m], yy[m])
                        sub1_rows.append({"split": s, "data": lab, "group": g, "score": k, "n_runs": int(m.sum()),
                                          "acc": float(yy[m].mean()), "AURC": a, "EAURC": a - opt})
            for meth, f in models.items():
                sT2 = f(te2)
                for alpha in ALPHAS:
                    ans = sT2 >= taus[(meth, alpha)]
                    for g in conds2:
                        m = c2te == g
                        aw = ans[m] * (1 - y2[m])
                        crc2.append({"split": s, "alpha": alpha, "method": meth, "condition": g,
                                     "answered_and_wrong": float(aw.mean()), "coverage": float(ans[m].mean()),
                                     "selective_risk": float((1 - y2[m])[ans[m]].mean()) if ans[m].any() else np.nan})
                        ki = k2_index[idx2][m]
                        sa, za = per_case(aw, ki, len(k2_codes))
                        sc_, _ = per_case(ans[m].astype(float), ki, len(k2_codes))
                        S_r2[(meth, alpha, g, "aw")].append(sa)
                        S_r2[(meth, alpha, g, "ans")].append(sc_)
                        S_r2[(meth, alpha, g, "n")].append(za)
        if (s + 1) % 20 == 0:
            print(f"split {s + 1}/{args.splits}", flush=True)

    # ================================================================ A: per-condition table + bootstrap
    pc = pd.DataFrame(pc_rows)
    pc.to_csv(out / "rep1_per_condition_per_split.csv", index=False)
    pcs = (pc.groupby(["group", "score"], sort=False)
             .agg(n_runs=("n_runs", "median"), acc=("acc", "mean"), mean_AURC=("AURC", "mean"),
                  mean_EAURC=("EAURC", "mean"), sd_EAURC=("EAURC", "std")).reset_index())
    pcs.to_csv(out / "rep1_per_condition.csv", index=False)

    W1 = boot_weights(nK, args.boot, 2026)
    contrasts = [("C2plus", "raw_conf"), ("C2plus", "C2"), ("C2", "raw_conf")]
    groups = ["pooled"] + conds
    bt = boot_aurc_contrasts(W1, store, hit, key_index, cond, groups, contrasts, "rep 1")
    wide = pc.pivot_table(index=["split", "group"], columns="score", values="AURC").reset_index()
    crows = []
    for g in groups:
        wg = wide[wide["group"] == g]
        for a, b in contrasts:
            d = wg[a] - wg[b]
            lo, hi, p = ci_p(bt[(g, a, b)])
            crows.append({"group": g, "contrast": f"{a} - {b}", "diff_AURC": float(d.mean()), "ci_low": lo, "ci_high": hi,
                          "p_boot_unadjusted": p, "share_splits_first_better": float((d < 0).mean())})
    con = pd.DataFrame(crows)
    con.to_csv(out / "rep1_contrasts.csv", index=False)

    # ================================================================ M: mechanism
    raw = pd.read_csv(args.runs, keep_default_na=False, na_values=[""])
    mech = (raw.groupby(["rep", "condition", "missing_mentions_top1"])["hit1"].agg(n_runs="size", acc="mean")
               .reset_index())
    mech.to_csv(out / "mechanism_mentions_top1.csv", index=False)

    # ================================================================ coefficients
    co = pd.DataFrame(coef_rows)
    cos = pd.DataFrame([{"feature": f, "mean_std_coef": float(co[f].mean()), "sd": float(co[f].std()),
                         "share_positive": float((co[f] > 0).mean())} for f in co.columns if f != "split"])
    cos.to_csv(out / "c2plus_coefficients.csv", index=False)

    # ================================================================ C: in-distribution CRC by condition
    h4 = pd.DataFrame(h4c)
    h4.to_csv(out / "rep1_crc_by_condition_per_split.csv", index=False)

    def rate_table(rows_df, S, W, keycols, groupcol, diff_pairs):
        res = []
        for keys, g in rows_df.groupby(keycols, sort=False):
            kd = dict(zip(keycols, keys))
            meth, alpha, grp = kd["method"], kd["alpha"], kd[groupcol]
            Sn = np.array(S[(meth, alpha, grp, "n")])
            b_aw = boot_rate(W, np.array(S[(meth, alpha, grp, "aw")]), Sn)
            b_cov = boot_rate(W, np.array(S[(meth, alpha, grp, "ans")]), Sn)
            r = {**kd, "mean_answered_and_wrong": float(g["answered_and_wrong"].mean()),
                 "aw_ci_low": float(np.quantile(b_aw, 0.025)), "aw_ci_high": float(np.quantile(b_aw, 0.975)),
                 "share_splits_above_alpha": float((g["answered_and_wrong"] > alpha).mean()),
                 "mean_coverage": float(g["coverage"].mean()),
                 "cov_ci_low": float(np.quantile(b_cov, 0.025)), "cov_ci_high": float(np.quantile(b_cov, 0.975)),
                 "mean_selective_risk": float(g["selective_risk"].mean())}
            res.append(r)
        res = pd.DataFrame(res)
        drows = []
        for m_new, m_old in diff_pairs:
            for alpha in ALPHAS:
                for grp in res[groupcol].unique():
                    if (m_new, alpha, grp, "n") not in S or (m_old, alpha, grp, "n") not in S:
                        continue
                    Sn = np.array(S[(m_new, alpha, grp, "n")])
                    b_new = boot_rate(W, np.array(S[(m_new, alpha, grp, "aw")]), Sn)
                    b_old = boot_rate(W, np.array(S[(m_old, alpha, grp, "aw")]), Sn)
                    d = b_new - b_old
                    sel = (res["method"] == m_new) & (res["alpha"] == alpha) & (res[groupcol] == grp)
                    sel0 = (res["method"] == m_old) & (res["alpha"] == alpha) & (res[groupcol] == grp)
                    lo, hi, p = ci_p(d)
                    drows.append({groupcol: grp, "alpha": alpha, "contrast": f"{m_new} - {m_old}",
                                  "diff_answered_and_wrong": float(res.loc[sel, "mean_answered_and_wrong"].iloc[0]
                                                                   - res.loc[sel0, "mean_answered_and_wrong"].iloc[0]),
                                  "ci_low": lo, "ci_high": hi, "p_boot_unadjusted": p})
        return res, pd.DataFrame(drows)

    h4s, h4d = rate_table(h4, S_in, W1, ["alpha", "method", "condition"], "condition", [("CRC_C2plus", "CRC_C2")])
    h4s.to_csv(out / "rep1_crc_by_condition.csv", index=False)
    h4d.to_csv(out / "rep1_crc_by_condition_diff.csv", index=False)

    # ================================================================ D: LOCO
    lc = pd.DataFrame(loco)
    lc.to_csv(out / "loco_per_split.csv", index=False)
    lcs, lcd = rate_table(lc, S_loco, W1, ["held_out_condition", "method", "alpha"], "held_out_condition",
                          [("C2plus", "C2")])
    lcs.to_csv(out / "loco.csv", index=False)
    lcd.to_csv(out / "loco_diff.csv", index=False)

    # ================================================================ E: repetition 2
    r2s = r2con = crc2s = crc2d = None
    if df2 is not None:
        sub = pd.DataFrame(sub1_rows)
        sub.to_csv(out / "rep2_per_condition_per_split.csv", index=False)
        r2s = (sub.groupby(["data", "group", "score"], sort=False)
                  .agg(n_runs=("n_runs", "median"), acc=("acc", "mean"), mean_AURC=("AURC", "mean"),
                       mean_EAURC=("EAURC", "mean")).reset_index())
        r2s.to_csv(out / "rep2_per_condition.csv", index=False)
        W2 = boot_weights(len(k2_codes), args.boot, 2026)
        g2 = ["pooled"] + conds2
        bt2 = boot_aurc_contrasts(W2, store2, hit2, k2_index, cond2, g2, contrasts, "rep 2")
        s2 = sub[sub["data"] == "rep2"].pivot_table(index=["split", "group"], columns="score", values="AURC").reset_index()
        rows = []
        for g in g2:
            wg = s2[s2["group"] == g]
            for a, b in contrasts:
                d = wg[a] - wg[b]
                lo, hi, p = ci_p(bt2[(g, a, b)])
                rows.append({"group": g, "contrast": f"{a} - {b}", "diff_AURC": float(d.mean()), "ci_low": lo,
                             "ci_high": hi, "p_boot_unadjusted": p, "share_splits_first_better": float((d < 0).mean())})
        r2con = pd.DataFrame(rows)
        r2con.to_csv(out / "rep2_contrasts.csv", index=False)
        c2df = pd.DataFrame(crc2)
        c2df.to_csv(out / "rep2_crc_by_condition_per_split.csv", index=False)
        crc2s, crc2d = rate_table(c2df, S_r2, W2, ["alpha", "method", "condition"], "condition",
                                  [("CRC_C2plus", "CRC_C2")])
        crc2s.to_csv(out / "rep2_crc_by_condition.csv", index=False)
        crc2d.to_csv(out / "rep2_crc_by_condition_diff.csv", index=False)

    # ================================================================ reproduction check against 12_h3_h4.py v1.1
    ref_dir = Path(args.h3h4_dir)
    if (ref_dir / "h3_per_condition.csv").exists() and conds == list(m12.PRIMARY):
        ref = pd.read_csv(ref_dir / "h3_per_condition.csv")
        name = {"C2": "C2", "raw_conf": "raw_conf", "C2plus": "C2plus_exploratory"}
        ok = []
        for c in conds:
            for k, rk in name.items():
                a = pcs.loc[(pcs["group"] == c) & (pcs["score"] == k), "mean_AURC"].iloc[0]
                r = ref.loc[(ref["condition"] == c) & (ref["score"] == rk), "mean_AURC"]
                if len(r):
                    ok.append(abs(a - r.iloc[0]) < 1e-9)
        check["per_condition_AURC_matches_v1.1"] = bool(all(ok)) if ok else None
        if "ci_low" in ref:
            rr = ref.drop_duplicates("condition").set_index("condition")
            cc = con[con["contrast"] == "C2 - raw_conf"].set_index("group")
            check["C2_minus_raw_CI_matches_v1.1"] = bool(all(
                abs(cc.loc[c, "ci_low"] - rr.loc[c, "ci_low"]) < 1e-9 and abs(cc.loc[c, "ci_high"] - rr.loc[c, "ci_high"]) < 1e-9
                for c in conds if c in rr.index and not np.isnan(rr.loc[c, "ci_low"])))
    if (ref_dir / "h4b_loco.csv").exists() and conds == list(m12.PRIMARY):
        ref = pd.read_csv(ref_dir / "h4b_loco.csv")
        mine = lcs[lcs["method"] == "C2"].set_index(["held_out_condition", "alpha"])
        check["LOCO_C2_matches_v1.1"] = bool(all(
            abs(mine.loc[(r.held_out_condition, r.alpha), "mean_answered_and_wrong"] - r.mean_answered_and_wrong) < 1e-9
            for r in ref.itertuples()))

    json.dump({"script_version": VERSION, "status": "EXPLORATORY, not registered; p-values unadjusted",
               "imports": "scripts/12_h3_h4.py v1.1 (splits, A/B split, C2, CRC)", "best_baseline": best,
               "conditions": conds, "splits": args.splits, "boot": args.boot, "boot_seed": 2026,
               "plus_features": PLUS, "rep2_included": df2 is not None, "reproduction_checks": check},
              open(out / "meta.json", "w"), indent=2)

    # ================================================================ console
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print("\n=========== EXPLORATORY C2+ CHECK (not registered; p-values unadjusted) ===========")
    print("reproduction checks:", check)
    print("\nA. Repetition 1, AURC / E-AURC by condition (mean over splits)")
    print(pcs[pcs["score"].isin(MAIN)].round(4).to_string(index=False))
    print("\nA. Repetition 1, contrasts (negative = first score better), case-level bootstrap 95% CI")
    print(con.round(4).to_string(index=False))
    print("\nM. P(hit@1 | agent's missing-evidence list names its own top-1)")
    print(mech.round(3).to_string(index=False))
    print("\nB. Ablation: C2 + one trace feature (mean AURC by condition)")
    print(pcs.pivot_table(index="score", columns="group", values="mean_AURC").round(4).to_string())
    print("\nC2+ standardised coefficients (mean over calibration halves)")
    print(cos.round(3).to_string(index=False))
    print("\nC. In-distribution CRC (registered A/B design), by condition")
    print(h4s.round(4).to_string(index=False))
    print(h4d.round(4).to_string(index=False))
    print("\nD. Leave-one-condition-out, C2 vs C2+")
    print(lcs.round(4).to_string(index=False))
    print(lcd.round(4).to_string(index=False))
    if df2 is not None:
        print("\nE. Repetition 2 (quasi-independent), models fitted on rep-1 calibration cases, tested on rep-2 runs of test cases")
        print(r2s.round(4).to_string(index=False))
        print(r2con.round(4).to_string(index=False))
        print(crc2s.round(4).to_string(index=False))
        print(crc2d.round(4).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
