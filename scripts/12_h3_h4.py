"""Registered tests H3 (evidence-aware calibrated confidence, C2) and H4 (conformal risk control).

OSF registration mjr8z. Operational details that the registration left open were fixed in
docs/DECISIONS.md (entry D-h3h4) BEFORE this script was run on real data.

Data: repetition-1 agent runs (agent_runs.csv from scripts/08) for the chosen conditions
(default: the four primary conditions), joined with per-case evidence-coverage features and
the largest-anomaly baseline output (results/baselines/<method>/<cond>/<ds>.preds.jsonl,
written by scripts/04), and fault types from the hidden answers files.

Unit of exchangeability: the CASE. All runs of a case (one per condition) go to the same split.

H3 — per split (100 case-level splits, 50/50, stratified by dataset x fault type, seeds 2026+s):
  C2 = L2 logistic regression (C = 1.0, standardised inputs fitted on the calibration half) of
       hit@1 on: verbalised confidence; view-only coverage features; agreement of the agent's
       top-1 service with the largest-anomaly top-1 service.
  Comparators on the same test half: (a) raw verbalised confidence; (b) self-consistency —
       NOT APPLICABLE (fewer than 3 repetitions); (c) rule-based evidence label = number of
       available modalities, ties broken by post-fault metric coverage; (d) score margin of the
       best non-LLM baseline (highest AC@1 under `full` on the confirmatory cases).
  Statistic: AURC(C2) - AURC(comparator) on the test half, averaged over the 100 splits.
  AURC is tie-aware (expected value under random ordering of tied scores).
  95% CI and p-value: case-level bootstrap (2,000 resamples, seed 2026) of the split-averaged
  difference; Holm correction over the applicable comparators.
  Sensitivity: isotonic recalibration of C2 (affects ECE, not AURC); C2 ECE vs raw ECE.
  Exploratory (NOT registered, reported separately): C2+ adds the agent's reported
  missing-evidence count, whether it mentions the top-1 service, and log tool calls.

H4 — per split, alpha in {0.10, 0.20}:
  Primary: C2 fitted on half A of the calibration cases; conformal risk control (CRC) on half B
  with the per-CASE loss L_c(tau) = mean over the case's runs of 1{score >= tau and wrong}
  (bounded in [0,1], non-increasing in tau); threshold applied to the test half.
  Secondary: CRC on raw verbalised confidence with the whole calibration half.
  Also reported: Learn-then-Test fixed-sequence selective threshold (delta = 0.05, run level).
  Realised answered-and-wrong rate on the test half; over 100 splits: mean rate and Clopper-Pearson
  95% CI on the counts pooled over the 100 splits (registered reading; splits overlap, so this CI
  is optimistic). Also reported: the CI with one split's sample size (conservative) and the
  share of splits whose rate exceeds alpha. H4 is falsified if the pooled upper bound exceeds
  alpha (exchangeable setting). CRC bounds the EXPECTED rate, so single splits may exceed alpha.
  H4b (exploratory): leave-one-system-out (calibrate on two systems, test on the third).

Additions in v1.1 (2 Dec 2026, after the v1.0 run; descriptive/exploratory, no change to any registered
computation). The registered output files (h3_summary.csv, h3_per_split.csv, h4_summary.csv,
h4_per_split.csv, h4b_loso.csv, h3_h4_decision.json) are written exactly as in v1.0 and no random
stream used by v1.0 is consumed differently, so they must be byte-identical to the v1.0 outputs.
New files:
  h3_eaurc.csv / h3_eaurc_per_split.csv  E-AURC = AURC - AURC of a perfect ranking (registered metric).
  h3_per_condition.csv (+ _per_split)    AURC/E-AURC of each score within each condition, and
                                         AURC(C2) - AURC(raw_conf) per condition with the same
                                         case-level bootstrap (shows whether C2 helps within a
                                         condition or only separates conditions).
  c2_coefficients.csv (+ _per_split)     Standardised C2 coefficients (fit on each calibration half).
  h4_by_condition.csv                    Registered CRC thresholds, outcome broken down by condition
                                         (CRC controls the marginal rate only).
  h4b_loco.csv (+ _per_split)            H4b, unseen TIP condition: C2 fitted and CRC set on the other
                                         conditions of the calibration cases, applied to the held-out
                                         condition of the test cases.
  h4b_loso_ci.csv                        H4b LOSO with case-level (cluster) bootstrap CIs.
  extras.json                            Version and options of the additions.

    python scripts/12_h3_h4.py --runs results/claude/main_summary/agent_runs.csv --out results/claude/h3_h4
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rcaabst import metrics as M  # noqa: E402
from rcaabst import stats as S  # noqa: E402
from rcaabst.conformal import ltt_selective_threshold  # noqa: E402

PRIMARY = ["full", "no_telemetry", "bs_k1_rc", "bs_k1_other"]
COV_FEATURES = ["has_metrics", "has_logs", "has_traces", "frac_services_with_metrics", "frac_services_with_logs",
                "frac_services_with_traces", "pre_fault_metric_coverage", "post_fault_metric_coverage",
                "n_modalities", "frac_services_fully_dark"]
ALPHAS = (0.10, 0.20)


# ---------------------------------------------------------------- metrics
def aurc_ties(score: np.ndarray, correct: np.ndarray) -> float:
    """AURC with ties handled exactly in expectation (random order within tied scores)."""
    n = len(score)
    if n == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    s, err = score[order], 1.0 - correct[order]
    _, start, counts = np.unique(-s, return_index=True, return_counts=True)
    gid = np.repeat(np.arange(len(counts)), counts)
    gerr = np.add.reduceat(err, start)
    before = np.r_[0.0, np.cumsum(gerr)[:-1]]
    k = np.arange(n) - start[gid] + 1  # 1-based position within its tie group
    cum_err = before[gid] + k / counts[gid] * gerr[gid]
    return float(np.mean(cum_err / np.arange(1, n + 1)))


def clopper_pearson(rate: float, n: int, level: float = 0.95):
    k = int(round(rate * n))
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else st.beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else st.beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def crc_threshold_grouped(score: np.ndarray, wrong: np.ndarray, group: np.ndarray, alpha: float) -> float:
    """CRC with per-group (per-case) loss L_g(tau) = mean_{runs in g} 1{score >= tau} * wrong."""
    groups, inv = np.unique(group, return_inverse=True)
    sizes = np.bincount(inv)
    n = len(groups)
    best = np.inf
    for tau in np.r_[np.inf, np.unique(score)[::-1]]:
        per_group = np.bincount(inv, weights=(score >= tau) * wrong) / sizes
        if n / (n + 1) * per_group.mean() + 1 / (n + 1) <= alpha:
            best = tau
        else:
            break
    return float(best)


def cluster_boot_rate(values: np.ndarray, group: np.ndarray, n_boot: int, seed: int):
    """v1.1: case-level (cluster) bootstrap 95% CI of a run-level mean. Own RNG, so v1.0 streams are untouched."""
    groups, inv = np.unique(group, return_inverse=True)
    sums, sizes = np.bincount(inv, weights=values), np.bincount(inv)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n_boot)
    est = (w @ sums) / (w @ sizes)
    lo, hi = np.quantile(est, [0.025, 0.975])
    return float(lo), float(hi)


# ---------------------------------------------------------------- data
def load_baseline(base: Path, method: str, conds, datasets):
    rows = []
    for c in conds:
        for ds in datasets:
            f = base / method / c / f"{ds}.preds.jsonl"
            if not f.exists():
                continue
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    p = json.loads(line)
                    cov = p.get("coverage") or {}
                    rows.append({"condition": c, "dataset": ds, "case_id": p["case_id"],
                                 "b_top1": (M.service_ranking(p.get("ranks") or []) or [""])[0],
                                 "b_margin": float(p.get("confidence") or 0.0),
                                 **{f: float(cov.get(f, 0) or 0) for f in COV_FEATURES}})
    return pd.DataFrame(rows)


def build(args):
    runs = pd.read_csv(args.runs, keep_default_na=False, na_values=[""])
    runs = runs[(runs["rep"] == 1) & runs["condition"].isin(args.conditions)].copy()
    datasets = sorted(runs["dataset"].unique())
    base = Path(args.baselines)

    # best baseline = highest AC@1 under `full` on the confirmatory cases
    answers = {}
    for ds in datasets:
        for line in open(Path(args.answers) / f"{ds}.answers.jsonl", encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                answers[(ds, a["case_id"])] = a
    conf_cases = set(zip(runs["dataset"], runs["case_id"]))
    best, best_acc = None, -1.0
    for m in args.baseline_methods:
        b = load_baseline(base, m, ["full"], datasets)
        if b.empty:
            continue
        b = b[[(d, c) in conf_cases for d, c in zip(b["dataset"], b["case_id"])]]
        acc = np.mean([M.to_service(t) == M.to_service(answers[(d, c)]["service"]) if t else False
                       for d, c, t in zip(b["dataset"], b["case_id"], b["b_top1"])])
        print(f"baseline {m}: AC@1 under full on confirmatory cases = {acc:.3f}")
        if acc > best_acc:
            best, best_acc = m, acc
    print(f"best non-LLM baseline for comparator (d) and agreement feature: {best}")

    cov = load_baseline(base, best, args.conditions, datasets)
    df = runs.merge(cov, on=["condition", "dataset", "case_id"], how="left", validate="one_to_one")
    missing = int(df["b_top1"].isna().sum())
    if missing:
        print(f"WARNING: {missing} runs have no baseline/coverage record; their features are set to 0")
    df[COV_FEATURES + ["b_margin"]] = df[COV_FEATURES + ["b_margin"]].fillna(0.0)
    df["b_top1"] = df["b_top1"].fillna("")
    df["agree"] = (df["top1_service"].astype(str).map(M.to_service) == df["b_top1"].map(M.to_service)).astype(float)
    df["rule"] = df["n_modalities"] + 0.5 * df["post_fault_metric_coverage"]
    df["fault"] = [answers[(d, c)].get("fault", "unknown") for d, c in zip(df["dataset"], df["case_id"])]
    df["system"] = df["dataset"].str.split("-").str[1]
    df["case_key"] = df["dataset"] + "/" + df["case_id"]
    for c in ("n_missing_evidence", "missing_mentions_top1", "tool_calls"):
        if c not in df:
            df[c] = np.nan
    return df.reset_index(drop=True), best


def stratified_halves(cases: pd.DataFrame, rng) -> set:
    """Half of the cases (by dataset x fault), alternating the odd remainder across strata."""
    calib, extra = set(), 0
    for _, g in cases.groupby(["dataset", "fault"], sort=True):
        keys = list(rng.permutation(g["case_key"].to_numpy()))
        k = len(keys) // 2 + (len(keys) % 2) * (extra % 2)
        extra += len(keys) % 2
        calib.update(keys[:k])
    return calib


# ---------------------------------------------------------------- models
def c2_features(df: pd.DataFrame, plus: bool = False) -> np.ndarray:
    cols = ["conf"] + COV_FEATURES + ["agree"]
    X = df[cols].to_numpy(float)
    if plus:
        extra = np.c_[np.log1p(df["n_missing_evidence"].fillna(0).to_numpy(float)),
                      df["missing_mentions_top1"].fillna(0).to_numpy(float),
                      np.log1p(df["tool_calls"].fillna(0).to_numpy(float))]
        X = np.c_[X, extra]
    return X


def c2_feature_names(plus: bool = False) -> list:
    names = ["conf"] + COV_FEATURES + ["agree"]
    if plus:
        names += ["log1p_n_missing_evidence", "missing_mentions_top1", "log1p_tool_calls"]
    return names


def fit_c2(train: pd.DataFrame, plus: bool = False):
    """Returns a predict function; v1.1 attaches the standardised coefficients as `.coef` (None if degenerate).
    Predictions are unchanged from v1.0."""
    X, y = c2_features(train, plus), train["hit1"].to_numpy(int)
    sc = StandardScaler().fit(X)
    if len(np.unique(y)) < 2:  # degenerate calibration half: constant predictor
        p = float(y.mean())
        f = lambda d: np.full(len(d), p)  # noqa: E731
        f.coef = None
        return f
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    f = lambda d: lr.predict_proba(sc.transform(c2_features(d, plus)))[:, 1]  # noqa: E731
    f.coef = dict(zip(c2_feature_names(plus), lr.coef_[0].tolist()), intercept=float(lr.intercept_[0]))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/claude/main_summary/agent_runs.csv")
    ap.add_argument("--baselines", default="results/baselines")
    ap.add_argument("--baseline-methods", nargs="+", default=["largest_anomaly", "baro", "mmbaro"])
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--conditions", nargs="+", default=PRIMARY)
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-condition-boot", action="store_true",
                    help="v1.1: skip the per-condition bootstrap (faster; per-condition means are still written)")
    args = ap.parse_args()

    df, best = build(args)
    has_plus = df["n_missing_evidence"].notna().all()
    cases = df.drop_duplicates("case_key")[["case_key", "dataset", "fault"]]
    print(f"{len(df)} runs, {len(cases)} cases, conditions {args.conditions}")
    hit = df["hit1"].to_numpy(float)
    wrong = 1.0 - hit
    comps = {"raw_conf": df["conf"].to_numpy(float), "rule_label": df["rule"].to_numpy(float),
             "baseline_margin": df["b_margin"].to_numpy(float)}

    conds = list(args.conditions)
    cond_all = df["condition"].to_numpy()
    split_rows, h4_rows, store = [], [], []
    eaurc_rows, pc_rows, coef_rows, h4c_rows, loco_rows = [], [], [], [], []  # v1.1
    for s in range(args.splits):
        rng = np.random.default_rng(2026 + s)
        calib = stratified_halves(cases, rng)
        is_cal = df["case_key"].isin(calib).to_numpy()
        tr, te = df[is_cal], df[~is_cal]
        te_idx = np.flatnonzero(~is_cal)
        c2 = fit_c2(tr)
        scores = {"C2": c2(te)}
        if has_plus:
            scores["C2plus_exploratory"] = fit_c2(tr, plus=True)(te)
        for k, v in comps.items():
            scores[k] = v[te_idx]
        y = hit[te_idx]
        row = {"split": s, "n_test_runs": len(te_idx)}
        for k, v in scores.items():
            row[f"AURC_{k}"] = aurc_ties(v, y)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(fit_c2(tr)(tr), tr["hit1"])
        row["ECE_C2"] = M.ece(scores["C2"], y)
        row["ECE_C2_isotonic"] = M.ece(iso.predict(scores["C2"]), y)
        row["ECE_raw_conf"] = M.ece(comps["raw_conf"][te_idx], y)
        split_rows.append(row)
        store.append((te_idx, scores))

        # ---- v1.1 (descriptive): E-AURC, per-condition AURC, C2 coefficients
        opt = aurc_ties(y, y)  # perfect ranking: all correct runs before all wrong runs
        erow = {"split": s, "AURC_optimal": opt}
        for k in scores:
            erow[f"EAURC_{k}"] = row[f"AURC_{k}"] - opt
        eaurc_rows.append(erow)
        cond_te = cond_all[te_idx]
        for c in conds:
            m = cond_te == c
            if not m.any():
                continue
            opt_c = aurc_ties(y[m], y[m])
            for k, v in scores.items():
                a = aurc_ties(v[m], y[m])
                pc_rows.append({"split": s, "condition": c, "score": k, "n_runs": int(m.sum()),
                                "acc": float(y[m].mean()), "AURC": a, "EAURC": a - opt_c})
        if c2.coef is not None:
            coef_rows.append({"split": s, **c2.coef})

        # ---- H4: nested split of the calibration cases (A: fit C2, B: CRC)
        cal_cases = cases[cases["case_key"].isin(calib)]
        A = stratified_halves(cal_cases, np.random.default_rng(10_000 + s))
        in_A = tr["case_key"].isin(A).to_numpy()
        c2A = fit_c2(tr[in_A])
        B = tr[~in_A]
        sB, sT = c2A(B), c2A(te)
        for alpha in ALPHAS:
            for name, s_cal, w_cal, g_cal, s_test in [
                ("CRC_C2", sB, 1.0 - B["hit1"].to_numpy(float), B["case_key"].to_numpy(), sT),
                ("CRC_raw_conf", tr["conf"].to_numpy(float), 1.0 - tr["hit1"].to_numpy(float),
                 tr["case_key"].to_numpy(), te["conf"].to_numpy(float)),
            ]:
                tau = crc_threshold_grouped(s_cal, w_cal, g_cal, alpha)
                ans = s_test >= tau
                h4_rows.append({"split": s, "alpha": alpha, "method": name, "tau": tau,
                                "answered_and_wrong": float(np.mean(ans * (1 - y))), "coverage": float(ans.mean()),
                                "selective_risk": float((1 - y)[ans].mean()) if ans.any() else np.nan,
                                "n_test_runs": len(y)})
                for c in conds:  # v1.1: same threshold, outcome by condition
                    m = cond_te == c
                    if m.any():
                        h4c_rows.append({"split": s, "alpha": alpha, "method": name, "condition": c,
                                         "answered_and_wrong": float(np.mean(ans[m] * (1 - y[m]))),
                                         "coverage": float(ans[m].mean()), "n_test_runs": int(m.sum())})
            tau = ltt_selective_threshold(sB, 1.0 - B["hit1"].to_numpy(float), alpha, delta=0.05)
            ans = sT >= tau
            h4_rows.append({"split": s, "alpha": alpha, "method": "LTT_C2_selective", "tau": tau,
                            "answered_and_wrong": float(np.mean(ans * (1 - y))), "coverage": float(ans.mean()),
                            "selective_risk": float((1 - y)[ans].mean()) if ans.any() else np.nan,
                            "n_test_runs": len(y)})

        # ---- v1.1 H4b, unseen TIP condition (exploratory): same A/B/test cases as the registered H4,
        # but the held-out condition is removed from A and B and only that condition is tested.
        if len(conds) > 1:
            condA, condB = tr["condition"].to_numpy()[in_A], B["condition"].to_numpy()
            for c in conds:
                tm = cond_te == c
                if not tm.any() or (condA != c).sum() == 0 or (condB != c).sum() == 0:
                    continue
                c2Ac = fit_c2(tr[in_A][condA != c])
                Bc = B[condB != c]
                sBc, sTc, yc = c2Ac(Bc), c2Ac(te[tm]), y[tm]
                for alpha in ALPHAS:
                    tau = crc_threshold_grouped(sBc, 1.0 - Bc["hit1"].to_numpy(float), Bc["case_key"].to_numpy(), alpha)
                    ans = sTc >= tau
                    loco_rows.append({"split": s, "held_out_condition": c, "alpha": alpha, "tau": tau,
                                      "answered_and_wrong": float(np.mean(ans * (1 - yc))),
                                      "coverage": float(ans.mean()),
                                      "selective_risk": float((1 - yc)[ans].mean()) if ans.any() else np.nan,
                                      "n_test_runs": int(tm.sum())})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = pd.DataFrame(split_rows)
    sp.to_csv(out / "h3_per_split.csv", index=False)

    # ---- H3 bootstrap of the split-averaged AURC difference (case-level resampling)
    key_codes, key_index = np.unique(df["case_key"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(2026)
    targets = ["raw_conf", "rule_label", "baseline_margin"]
    boot = {t: np.empty(args.boot) for t in targets}
    boot_plus = np.empty(args.boot) if has_plus else None
    do_pc = not args.no_condition_boot  # v1.1
    boot_pc = {c: np.empty(args.boot) for c in conds} if do_pc else None
    for b in range(args.boot):
        w = rng.multinomial(len(key_codes), np.full(len(key_codes), 1 / len(key_codes)))
        acc = {t: 0.0 for t in targets}
        acc_plus = 0.0
        acc_pc = {c: [] for c in conds}
        for te_idx, scores in store:
            rep = w[key_index[te_idx]]
            sel = np.repeat(np.arange(len(te_idx)), rep)
            y = hit[te_idx][sel]
            a2 = aurc_ties(scores["C2"][sel], y)
            for t in targets:
                acc[t] += a2 - aurc_ties(scores[t][sel], y)
            if has_plus:
                acc_plus += aurc_ties(scores["C2plus_exploratory"][sel], y) - a2
            if do_pc:  # v1.1: uses the same resample weights; draws nothing from rng
                cs = cond_all[te_idx][sel]
                for c in conds:
                    m = cs == c
                    if m.any():
                        acc_pc[c].append(aurc_ties(scores["C2"][sel][m], y[m])
                                         - aurc_ties(scores["raw_conf"][sel][m], y[m]))
        for t in targets:
            boot[t][b] = acc[t] / len(store)
        if has_plus:
            boot_plus[b] = acc_plus / len(store)
        if do_pc:
            for c in conds:
                boot_pc[c][b] = np.mean(acc_pc[c]) if acc_pc[c] else np.nan
        if (b + 1) % 200 == 0:
            print(f"bootstrap {b + 1}/{args.boot}", flush=True)

    h3 = []
    for t in targets:
        d = float((sp["AURC_C2"] - sp[f"AURC_{t}"]).mean())
        lo, hi = np.quantile(boot[t], [0.025, 0.975])
        p = float(min(1.0, 2 * min((boot[t] >= 0).mean(), (boot[t] <= 0).mean())))
        h3.append({"comparator": t, "mean_AURC_C2": float(sp["AURC_C2"].mean()),
                   "mean_AURC_comparator": float(sp[f"AURC_{t}"].mean()), "diff_C2_minus_comp": d,
                   "ci_low": float(lo), "ci_high": float(hi), "p_boot": p})
    h3 = pd.DataFrame(h3)
    adj = S.holm(dict(zip(h3["comparator"], h3["p_boot"])))
    h3["p_holm"] = [adj[c]["p_holm"] for c in h3["comparator"]]
    best_comp = h3.loc[h3["mean_AURC_comparator"].idxmin(), "comparator"]
    h3["is_best_comparator"] = h3["comparator"] == best_comp
    h3["self_consistency"] = "not applicable (< 3 repetitions)"
    h3.to_csv(out / "h3_summary.csv", index=False)
    bc = h3[h3["is_best_comparator"]].iloc[0]
    h3_supported = bool(bc["p_holm"] < 0.05 and bc["diff_C2_minus_comp"] < 0)

    h4 = pd.DataFrame(h4_rows)
    h4.to_csv(out / "h4_per_split.csv", index=False)
    h4s = []
    for (alpha, m), g in h4.groupby(["alpha", "method"]):
        mean_rate = float(g["answered_and_wrong"].mean())
        n_pool = int(g["n_test_runs"].sum())
        k_pool = float((g["answered_and_wrong"] * g["n_test_runs"]).sum())
        lo, hi = clopper_pearson(k_pool / n_pool, n_pool)  # registered reading: pooled over the 100 splits
        lo1, hi1 = clopper_pearson(mean_rate, int(g["n_test_runs"].median()))  # conservative: one split's n
        h4s.append({"alpha": alpha, "method": m, "mean_answered_and_wrong": mean_rate,
                    "cp_low_pooled": lo, "cp_high_pooled": hi, "cp_low_one_split": lo1, "cp_high_one_split": hi1,
                    "share_splits_above_alpha": float((g["answered_and_wrong"] > alpha).mean()),
                    "mean_coverage": float(g["coverage"].mean()),
                    "mean_selective_risk": float(g["selective_risk"].mean()),
                    "guarantee_holds": bool(hi <= alpha) if m.startswith("CRC") else None})
    h4s = pd.DataFrame(h4s)
    h4s.to_csv(out / "h4_summary.csv", index=False)

    # ---- H4b (exploratory): leave-one-system-out, CRC on C2 (fit on A, CRC on B of the other systems)
    losos, loso_ci = [], []
    for sysname in sorted(df["system"].unique()):
        tr, te = df[df["system"] != sysname], df[df["system"] == sysname]
        trc = cases[cases["case_key"].isin(set(tr["case_key"]))]
        A = stratified_halves(trc, np.random.default_rng(20_000))
        in_A = tr["case_key"].isin(A).to_numpy()
        c2A = fit_c2(tr[in_A])
        B = tr[~in_A]
        y = te["hit1"].to_numpy(float)
        for alpha in ALPHAS:
            tau = crc_threshold_grouped(c2A(B), 1.0 - B["hit1"].to_numpy(float), B["case_key"].to_numpy(), alpha)
            ans = c2A(te) >= tau
            rate = float(np.mean(ans * (1 - y)))
            lo, hi = clopper_pearson(rate, len(y))
            losos.append({"held_out_system": sysname, "alpha": alpha, "answered_and_wrong": rate,
                          "cp_low": lo, "cp_high": hi, "coverage": float(ans.mean()), "n_test_runs": len(y)})
            # v1.1: case-level bootstrap CI (the runs of one case are correlated)
            g = te["case_key"].to_numpy()
            blo, bhi = cluster_boot_rate(ans * (1 - y), g, args.boot, 30_000)
            clo, chi = cluster_boot_rate(ans.astype(float), g, args.boot, 30_001)
            loso_ci.append({"held_out_system": sysname, "alpha": alpha, "answered_and_wrong": rate,
                            "case_boot_low": blo, "case_boot_high": bhi, "coverage": float(ans.mean()),
                            "coverage_case_boot_low": clo, "coverage_case_boot_high": chi,
                            "selective_risk": float((1 - y)[ans].mean()) if ans.any() else np.nan,
                            "tau": tau, "n_test_runs": len(y), "n_test_cases": int(len(np.unique(g)))})
    pd.DataFrame(losos).to_csv(out / "h4b_loso.csv", index=False)

    # ---------------------------------------------------------------- v1.1 outputs (descriptive)
    ea = pd.DataFrame(eaurc_rows)
    ea.to_csv(out / "h3_eaurc_per_split.csv", index=False)
    ea_sum = pd.DataFrame([{"score": c.replace("EAURC_", ""), "mean_EAURC": float(ea[c].mean()),
                            "sd_EAURC": float(ea[c].std()),
                            "mean_AURC": float(sp[c.replace("EAURC_", "AURC_")].mean())}
                           for c in ea.columns if c.startswith("EAURC_")])
    ea_sum["mean_AURC_optimal"] = float(ea["AURC_optimal"].mean())
    ea_sum.to_csv(out / "h3_eaurc.csv", index=False)

    pc = pd.DataFrame(pc_rows)
    pc.to_csv(out / "h3_per_condition_per_split.csv", index=False)
    pcs = (pc.groupby(["condition", "score"], sort=False)
             .agg(n_runs=("n_runs", "median"), acc=("acc", "mean"), mean_AURC=("AURC", "mean"),
                  mean_EAURC=("EAURC", "mean")).reset_index())
    wide = pc.pivot_table(index=["split", "condition"], columns="score", values="AURC").reset_index()
    diffs = []
    for c in conds:
        wc = wide[wide["condition"] == c]
        if wc.empty:
            continue
        d = wc["C2"] - wc["raw_conf"]
        r = {"condition": c, "diff_C2_minus_raw_conf": float(d.mean()),
             "share_splits_C2_better": float((d < 0).mean())}
        if do_pc:
            bb = boot_pc[c][~np.isnan(boot_pc[c])]
            r["ci_low"], r["ci_high"] = (float(x) for x in np.quantile(bb, [0.025, 0.975]))
            r["p_boot"] = float(min(1.0, 2 * min((bb >= 0).mean(), (bb <= 0).mean())))
        diffs.append(r)
    diffs = pd.DataFrame(diffs)
    pcs = pcs.merge(diffs, on="condition", how="left")
    pcs.to_csv(out / "h3_per_condition.csv", index=False)

    co = pd.DataFrame(coef_rows)
    co.to_csv(out / "c2_coefficients_per_split.csv", index=False)
    cos = pd.DataFrame([{"feature": f, "mean_std_coef": float(co[f].mean()), "sd": float(co[f].std()),
                         "share_positive": float((co[f] > 0).mean()), "n_splits": int(co[f].notna().sum())}
                        for f in co.columns if f != "split"])
    cos.to_csv(out / "c2_coefficients.csv", index=False)

    h4c = pd.DataFrame(h4c_rows)
    h4cs = pd.DataFrame([{"alpha": a, "method": m, "condition": c,
                          "mean_answered_and_wrong": float(g["answered_and_wrong"].mean()),
                          "share_splits_above_alpha": float((g["answered_and_wrong"] > a).mean()),
                          "mean_coverage": float(g["coverage"].mean()),
                          "n_test_runs": int(g["n_test_runs"].median())}
                         for (a, m, c), g in h4c.groupby(["alpha", "method", "condition"], sort=False)])
    h4cs.to_csv(out / "h4_by_condition.csv", index=False)

    loco_sum = pd.DataFrame()
    if loco_rows:
        lc = pd.DataFrame(loco_rows)
        lc.to_csv(out / "h4b_loco_per_split.csv", index=False)
        rows = []
        for (c, a), g in lc.groupby(["held_out_condition", "alpha"], sort=False):
            mr = float(g["answered_and_wrong"].mean())
            lo1, hi1 = clopper_pearson(mr, int(g["n_test_runs"].median()))
            rows.append({"held_out_condition": c, "alpha": a, "mean_answered_and_wrong": mr,
                         "cp_low_one_split": lo1, "cp_high_one_split": hi1,
                         "share_splits_above_alpha": float((g["answered_and_wrong"] > a).mean()),
                         "mean_coverage": float(g["coverage"].mean()),
                         "mean_selective_risk": float(g["selective_risk"].mean()),
                         "share_splits_answering_nothing": float((g["coverage"] == 0).mean()),
                         "n_test_runs": int(g["n_test_runs"].median())})
        loco_sum = pd.DataFrame(rows)
        loco_sum.to_csv(out / "h4b_loco.csv", index=False)
    pd.DataFrame(loso_ci).to_csv(out / "h4b_loso_ci.csv", index=False)
    json.dump({"script_version": "1.1", "additions": "descriptive/exploratory only; registered files unchanged",
               "condition_boot": do_pc, "loso_case_boot_seeds": [30_000, 30_001], "conditions": conds},
              open(out / "extras.json", "w"), indent=2)

    pd.set_option("display.width", 220)
    print("\nH3 (registered): AURC difference C2 - comparator (negative = C2 better)")
    print(h3.round(4).to_string(index=False))
    print(f"best comparator: {best_comp}; H3 supported: {h3_supported}")
    if has_plus:
        lo, hi = np.quantile(boot_plus, [0.025, 0.975])
        print(f"\nEXPLORATORY (not registered): AURC C2plus - C2 = "
              f"{float((sp['AURC_C2plus_exploratory'] - sp['AURC_C2']).mean()):.4f} [{lo:.4f}, {hi:.4f}]")
    print("\nECE (mean over splits): " + ", ".join(f"{c} {sp[c].mean():.3f}" for c in
                                                ["ECE_raw_conf", "ECE_C2", "ECE_C2_isotonic"]))
    print("\nH4 (registered): realised answered-and-wrong rate on test halves")
    print(h4s.round(4).to_string(index=False))
    print("\nH4b (exploratory): leave-one-system-out")
    print(pd.DataFrame(losos).round(4).to_string(index=False))
    print("\n================ v1.1 additions (descriptive / exploratory) ================")
    print("\nE-AURC (registered metric; AURC minus perfect-ranking AURC), mean over splits")
    print(ea_sum.round(4).to_string(index=False))
    print("\nPer-condition AURC (C2 vs raw confidence within each condition)")
    print(diffs.round(4).to_string(index=False))
    print(pcs[pcs["score"].isin(["C2", "raw_conf"])][["condition", "score", "acc", "mean_AURC", "mean_EAURC"]]
          .round(4).to_string(index=False))
    print("\nC2 standardised coefficients (mean over splits)")
    print(cos.round(3).to_string(index=False))
    print("\nH4 registered CRC thresholds, outcome by condition")
    print(h4cs.round(4).to_string(index=False))
    if not loco_sum.empty:
        print("\nH4b (exploratory): leave-one-condition-out (unseen TIP condition)")
        print(loco_sum.round(4).to_string(index=False))
    print("\nH4b LOSO with case-level bootstrap CIs")
    print(pd.DataFrame(loso_ci).round(4).to_string(index=False))
    json.dump({"best_baseline": best, "H3_supported": h3_supported, "best_comparator": best_comp,
               "conditions": args.conditions, "splits": args.splits, "boot": args.boot},
              open(out / "h3_h4_decision.json", "w"), indent=2)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
