"""v1.2 descriptive additions (2 Dec 2026, decision D-v12). NO registered computation is changed.

Closes the open items found while drafting manuscript v0.2:
  A. Brier score (registered metric, pre-registration section 4) for raw verbalised confidence, C2 and
     C2 + isotonic on the H3 test halves: the same 100 splits as scripts/12 (seeds 2026+s, same
     stratified_halves), 4 primary conditions (registered set) and all 8 conditions (sensitivity).
     Self-check: mean AURC and ECE recomputed here must equal h3_summary.csv / scripts/12 output.
  B. E1 (registered exploratory): each secondary condition vs `full` on the SAME cases (repetition 1):
     AC@1 and mean confidence with case-bootstrap 95% CIs; paired differences (AC@1, confidence, gap)
     with paired case bootstrap (10,000 resamples, seed 2026); exact McNemar; Wilcoxon on confidence.
     `no_traces` is compared on its 216 cases (datasets with traces).
  C. Run accounting: runs, submissions, no-answer runs, cost, tool calls per condition x repetition.
  D. Figure data: mean risk-coverage curves of each score (pooled and per condition, 4 conditions)
     over the 100 test halves; bs_k1_rc accuracy by tool-call count (rep 1 and rep 2).
  E. Leave-one-condition-out, 8 conditions: the `full` row, copied from h3_h4_all8/h4b_loco.csv.

Usage (venv active, repository root):
    python scripts/14_v12_descriptive.py --out results/claude/v12_descriptive
Runtime: about 1-2 minutes. Cost: USD 0 (local analysis only).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("h3h4", ROOT / "scripts" / "12_h3_h4.py")
m12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m12)
M, S = m12.M, m12.S

VERSION = "1.2"
ALL8 = ["full", "no_telemetry", "bs_k1_rc", "bs_k1_other", "no_metrics", "no_logs", "no_traces", "gap_180s"]
SECONDARY = ["no_metrics", "no_logs", "no_traces", "gap_180s"]
GRID = np.linspace(0.01, 1.0, 100)


def build_args(runs, conditions):
    return argparse.Namespace(runs=runs, baselines=str(ROOT / "results/baselines"),
                              baseline_methods=["largest_anomaly", "baro", "mmbaro"],
                              answers=str(ROOT / "work/tasks"), conditions=conditions)


def curve_on_grid(score, correct):
    """Selective risk at coverage GRID (descending score, ties in stable order of a random permutation)."""
    order = np.argsort(-np.asarray(score, float), kind="stable")  # scores need not lie in [0, 1] (rule label)
    err = 1.0 - np.asarray(correct, float)[order]
    i = np.arange(1, len(order) + 1)
    return np.interp(GRID, i / len(order), np.cumsum(err) / i)


# ---------------------------------------------------------------- A + D(curves)
def part_a(runs_path, conditions, label, n_splits, curves=False):
    df, best = m12.build(build_args(runs_path, conditions))
    cases = df.drop_duplicates("case_key")[["case_key", "dataset", "fault"]]
    hit = df["hit1"].to_numpy(float)
    rows, curve_rows = [], []
    for s in range(n_splits):
        rng = np.random.default_rng(2026 + s)
        calib = m12.stratified_halves(cases, rng)
        is_cal = df["case_key"].isin(calib).to_numpy()
        tr, te = df[is_cal], df[~is_cal]
        y = hit[~is_cal]
        c2 = m12.fit_c2(tr)
        p_c2 = c2(te)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(c2(tr), tr["hit1"])
        p_iso = iso.predict(p_c2)
        raw = te["conf"].to_numpy(float)
        rows.append({"split": s, "n_test_runs": len(te),
                     "AURC_C2": m12.aurc_ties(p_c2, y), "AURC_raw_conf": m12.aurc_ties(raw, y),
                     "ECE_C2": M.ece(p_c2, y), "ECE_C2_isotonic": M.ece(p_iso, y), "ECE_raw_conf": M.ece(raw, y),
                     "Brier_C2": M.brier(p_c2, y), "Brier_C2_isotonic": M.brier(p_iso, y),
                     "Brier_raw_conf": M.brier(raw, y)})
        if curves:
            scores = {"C2": p_c2, "raw_conf": raw, "rule_label": te["rule"].to_numpy(float),
                      "baseline_margin": te["b_margin"].to_numpy(float)}
            cond = te["condition"].to_numpy()
            perm = np.random.default_rng(90_000 + s).permutation(len(te))  # random tie order
            for name, sc in scores.items():
                for c in ["pooled"] + list(conditions):
                    m = np.ones(len(te), bool) if c == "pooled" else cond == c
                    idx = perm[m[perm]]
                    curve_rows.append({"split": s, "score": name, "condition": c,
                                       **{f"r{k:03d}": v for k, v in
                                          enumerate(curve_on_grid(sc[idx], y[idx]))}})
    per = pd.DataFrame(rows)
    summ = per.drop(columns=["split"]).agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    summ.insert(0, "conditions", label)
    curves_df = None
    if curves:
        cr = pd.DataFrame(curve_rows)
        curves_df = cr.groupby(["score", "condition"]).mean(numeric_only=True).drop(columns="split").reset_index()
    return per, summ, curves_df, best


# ---------------------------------------------------------------- B
def part_b(runs):
    r1 = runs[runs["rep"] == 1]
    full = r1[r1["condition"] == "full"].set_index(["dataset", "case_id"])
    out = []

    def boot_mean_ci(v, seed=2026, n=10_000):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(v), (n, len(v)))
        return np.quantile(v[idx].mean(axis=1), [0.025, 0.975])

    for c in ["full"] + SECONDARY:
        d = r1[r1["condition"] == c].set_index(["dataset", "case_id"])
        common = d.index.intersection(full.index)
        a, b = d.loc[common], full.loc[common]
        ha, hb = a["hit1"].to_numpy(float), b["hit1"].to_numpy(float)
        ca, cb = a["conf"].fillna(0).to_numpy(float), b["conf"].fillna(0).to_numpy(float)
        acc_lo, acc_hi = boot_mean_ci(ha)
        row = {"condition": c, "n_cases": len(common), "AC1": ha.mean(), "AC1_ci_low": acc_lo, "AC1_ci_high": acc_hi,
               "mean_conf": ca.mean(), "gap": ca.mean() - ha.mean(),
               "full_AC1_same_cases": hb.mean(), "full_conf_same_cases": cb.mean(),
               "full_gap_same_cases": cb.mean() - hb.mean()}
        if c != "full":
            pa, pb = np.c_[ca, ha], np.c_[cb, hb]
            d_acc = S.paired_bootstrap_ci(ha, hb, np.mean)
            d_conf = S.paired_bootstrap_ci(ca, cb, np.mean)
            d_gap = S.paired_bootstrap_ci(pa, pb, lambda x: x[:, 0].mean() - x[:, 1].mean())
            mc = S.mcnemar_exact(ha.astype(bool), hb.astype(bool))
            nz = ca != cb
            w = st.wilcoxon(ca[nz], cb[nz]) if nz.sum() > 0 else None
            row.update({"dAC1": d_acc["diff"], "dAC1_ci_low": d_acc["ci_low"], "dAC1_ci_high": d_acc["ci_high"],
                        "dconf": d_conf["diff"], "dconf_ci_low": d_conf["ci_low"], "dconf_ci_high": d_conf["ci_high"],
                        "dgap": d_gap["diff"], "dgap_ci_low": d_gap["ci_low"], "dgap_ci_high": d_gap["ci_high"],
                        "mcnemar_cond_only": mc["a_only"], "mcnemar_full_only": mc["b_only"],
                        "mcnemar_p": mc["p_value"], "wilcoxon_p": float(w.pvalue) if w else np.nan,
                        "cohens_h": S.cohens_h(ha.mean(), hb.mean()), "cliffs_delta_conf": S.cliffs_delta(ca, cb)})
        out.append(row)
    # per-dataset AC@1 (E1 asks for pooled and per-dataset)
    per_ds = (r1[r1["condition"].isin(["full"] + SECONDARY)]
              .groupby(["condition", "dataset"]).agg(n=("hit1", "size"), AC1=("hit1", "mean"),
                                                      mean_conf=("conf", "mean")).reset_index())
    return pd.DataFrame(out), per_ds


# ---------------------------------------------------------------- C, D(tool calls)
def part_c(runs):
    g = runs.groupby(["condition", "rep"])
    return g.agg(runs=("hit1", "size"), submitted=("submitted", "sum"),
                 no_answer=("submitted", lambda s: int((~s.astype(bool)).sum())),
                 cost_total_usd=("cost_usd", "sum"), cost_mean_usd=("cost_usd", "mean"),
                 tool_calls_mean=("tool_calls", "mean"), wall_mean_s=("wall_time_s", "mean")).reset_index()


def part_d_tools(runs):
    d = runs[runs["condition"] == "bs_k1_rc"].copy()
    d["tool_bin"] = pd.cut(d["tool_calls"], [-1, 4, 6, 8, 10, 12, 1000],
                           labels=["<=4", "5-6", "7-8", "9-10", "11-12", ">=13"])
    t = d.groupby(["rep", "tool_bin"], observed=False).agg(n=("hit1", "size"), AC1=("hit1", "mean"),
                                                           mean_conf=("conf", "mean")).reset_index()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results/claude/main_summary/agent_runs.csv"))
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(args.runs, keep_default_na=False, na_values=[""])
    meta = {"script": "14_v12_descriptive.py", "version": VERSION, "splits": args.splits, "checks": {}}

    # A (+ curves on the 4 registered conditions)
    per4, s4, curves, best = part_a(args.runs, m12.PRIMARY, "4_primary", args.splits, curves=True)
    per8, s8, _, _ = part_a(args.runs, ALL8, "8_all", args.splits)
    per4.to_csv(out / "calib_per_split_4cond.csv", index=False)
    per8.to_csv(out / "calib_per_split_8cond.csv", index=False)
    pd.concat([s4, s8]).to_csv(out / "calibration_brier_summary.csv", index=False)
    curves.to_csv(out / "risk_coverage_curves_4cond.csv", index=False)
    meta["best_baseline"] = best

    # self-checks against the registered outputs (mean AURC of C2 and raw conf)
    for label, per, folder in (("4cond", per4, "h3_h4"), ("8cond", per8, "h3_h4_all8")):
        f = ROOT / "results/claude" / folder / "h3_per_split.csv"
        if f.exists():
            reg = pd.read_csv(f)
            for k in ("AURC_C2", "AURC_raw_conf", "ECE_C2", "ECE_C2_isotonic", "ECE_raw_conf"):
                if k in reg:
                    meta["checks"][f"{label}_{k}_max_abs_diff"] = float(np.max(np.abs(reg[k].to_numpy() - per[k].to_numpy())))
        else:
            meta["checks"][f"{label}"] = f"{f} not found; compare means with h3_summary.csv by hand"

    # B, C, D, E
    e1, e1_ds = part_b(runs)
    e1.to_csv(out / "e1_secondary_vs_full.csv", index=False)
    e1_ds.to_csv(out / "e1_by_dataset.csv", index=False)
    part_c(runs).to_csv(out / "run_accounting.csv", index=False)
    part_d_tools(runs).to_csv(out / "bs_k1_rc_by_tool_calls.csv", index=False)
    loco8 = ROOT / "results/claude/h3_h4_all8/h4b_loco.csv"
    if loco8.exists():
        lc = pd.read_csv(loco8)
        lc[lc.iloc[:, 0].astype(str).str.contains("full") | lc.apply(lambda r: "full" in r.astype(str).values, axis=1)] \
            .to_csv(out / "loco8_full_row.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(pd.concat([s4, s8]).to_string(index=False))
    print(e1.round(4).T.to_string())


if __name__ == "__main__":
    main()
