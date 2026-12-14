"""Exploratory dark-service-check pilot (decision D-dc-pilot, 2 Dec 2026): abst-v2-dc vs abst-v1 on the same cases.

Compares, case by case, the new runs (prompt abst-v2-dc, directory <model>__abst-v2-dc) with the existing
pilot runs of the registered prompt (abst-v1, tag `pilot`) under the same condition. Pilot cases are excluded
from every confirmatory analysis, so this touches no registered result. n is tiny: descriptive only, no test.

v1.1 (2 Dec 2026): several conditions; --v1-tag main to compare with the registered runs; run-to-run noise
of abst-v1 (rep1 vs rep2) on the same cases where repetition 2 exists; paired bootstrap / McNemar when n >= 20.
v1.0 outputs are reproduced unchanged by the v1.0 command.

Usage:
    python scripts/16_dc_pilot_compare.py --condition bs_k1_rc --out results/claude/dc_pilot            # pilot (v1.0)
    python scripts/16_dc_pilot_compare.py --conditions bs_k1_rc bs_k1_other full --cases configs/dc_expand_cases.json \
        --v1-tag main --out results/claude/dc_expand                                                    # proposed
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rcaabst import metrics as M  # noqa: E402
from rcaabst import stats as S  # noqa: E402


def load(pred_dir: Path, cond: str, cases: dict, tag=None, rep=1):
    rows = []
    for ds, ids in cases.items():
        f = pred_dir / cond / f"{ds}.rep{rep}.preds.jsonl"
        if not f.exists():
            continue
        latest = {}
        for line in open(f, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                if p["case_id"] in ids and (tag is None or p.get("tag") == tag):
                    latest[p["case_id"]] = p  # keep the latest record
        for cid, p in latest.items():
            top = (M.service_ranking(p.get("ranks") or []) or [""])[0]
            miss = p.get("missing_evidence") or []
            u = p.get("usage") or {}
            rows.append({"dataset": ds, "case_id": cid, "top1": top, "submitted": p.get("stop_reason") == "submit",
                         "conf": (p.get("confidence") or 0) / 100, "n_missing": len(miss),
                         "missing_mentions_top1": int(any(M.to_service(top) in m for m in miss)) if top else 0,
                         "tool_calls": u.get("tool_calls"), "cost_usd": u.get("cost_usd"),
                         "prompt_version": p.get("prompt_version"), "reasoning": (p.get("reasoning") or "")[:300]})
    cols = ["dataset", "case_id", "top1", "submitted", "conf", "n_missing", "missing_mentions_top1", "tool_calls",
            "cost_usd", "prompt_version", "reasoning", "truth", "hit1"]
    return pd.DataFrame(rows, columns=cols[:-2]).reindex(columns=cols) if not rows else pd.DataFrame(rows)


def compare(v1, dc, v1b=None):
    m = v1.merge(dc, on=["dataset", "case_id", "truth"], suffixes=("_v1", "_dc"), how="outer")
    both = m.dropna(subset=["hit1_v1", "hit1_dc"])
    a, b = both["hit1_dc"].to_numpy(float), both["hit1_v1"].to_numpy(float)
    summ = {"n_cases_paired": int(len(both)),
            "AC1_v1": float(b.mean()), "AC1_dc": float(a.mean()),
            "conf_v1": float(both["conf_v1"].mean()), "conf_dc": float(both["conf_dc"].mean()),
            "conf_if_wrong_v1": float(both.loc[both["hit1_v1"] == 0, "conf_v1"].mean()),
            "conf_if_wrong_dc": float(both.loc[both["hit1_dc"] == 0, "conf_dc"].mean()),
            "tool_calls_v1": float(both["tool_calls_v1"].mean()), "tool_calls_dc": float(both["tool_calls_dc"].mean()),
            "mentions_top1_v1": float(both["missing_mentions_top1_v1"].mean()),
            "mentions_top1_dc": float(both["missing_mentions_top1_dc"].mean()),
            "only_v1_correct": int(((b == 1) & (a == 0)).sum()), "only_dc_correct": int(((b == 0) & (a == 1)).sum()),
            "top1_changed_v1_vs_dc": float((both["top1_v1"].map(M.to_service) != both["top1_dc"].map(M.to_service)).mean()),
            "cost_dc_total_usd": float(both["cost_usd_dc"].sum())}
    if len(both) >= 20:  # v1.1: inference only for the larger design (exploratory unless registered)
        mc = S.mcnemar_exact(a.astype(bool), b.astype(bool))
        d = S.paired_bootstrap_ci(a, b, np.mean)
        dc_w = S.paired_bootstrap_ci(np.c_[both["conf_dc"], a], np.c_[both["conf_v1"], b],
                                     lambda x: x[:, 0].mean() - x[:, 1].mean())
        summ.update({"dAC1": d["diff"], "dAC1_ci": [d["ci_low"], d["ci_high"]], "mcnemar_p": mc["p_value"],
                     "dgap": dc_w["diff"], "dgap_ci": [dc_w["ci_low"], dc_w["ci_high"]]})
    if v1b is not None and not v1b.empty:  # run-to-run noise of abst-v1 on the same cases (rep1 vs rep2)
        n = v1.merge(v1b, on=["dataset", "case_id", "truth"], suffixes=("_r1", "_r2"))
        n = n[n["case_id"].isin(both["case_id"])]
        summ["noise_v1_rep1_vs_rep2"] = {
            "n": int(len(n)),
            "top1_changed": float((n["top1_r1"].map(M.to_service) != n["top1_r2"].map(M.to_service)).mean()),
            "only_rep1_correct": int(((n["hit1_r1"] == 1) & (n["hit1_r2"] == 0)).sum()),
            "only_rep2_correct": int(((n["hit1_r1"] == 0) & (n["hit1_r2"] == 1)).sum())}
    return m, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--conditions", nargs="+", default=["bs_k1_rc"])
    ap.add_argument("--condition", default=None, help="v1.0 spelling of a single condition (kept for compatibility)")
    ap.add_argument("--cases", default=str(ROOT / "configs/dc_pilot_cases.json"))
    ap.add_argument("--v1-tag", default="pilot", help="tag of the abst-v1 comparison runs: pilot (v1.0) or main")
    ap.add_argument("--answers", default=str(ROOT / "work/tasks"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    conds = [args.condition] if args.condition else args.conditions
    cases = json.loads(Path(args.cases).read_text())["cases"]
    base = ROOT / "results" / "claude"
    truth = {}
    for ds in cases:
        for line in open(Path(args.answers) / f"{ds}.answers.jsonl", encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                truth[(ds, a["case_id"])] = M.to_service(a["service"])

    def label(d):
        if not d.empty:
            d["truth"] = [truth[(a, b)] for a, b in zip(d["dataset"], d["case_id"])]
            d["hit1"] = (d["top1"].map(M.to_service) == d["truth"]).astype(int)
        return d

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allsum = {}
    for cond in conds:
        v1 = label(load(base / args.model, cond, cases, tag=args.v1_tag))
        v1b = label(load(base / args.model, cond, cases, tag=args.v1_tag, rep=2))
        dc = label(load(base / f"{args.model}__abst-v2-dc", cond, cases))
        m, summ = compare(v1, dc, v1b)
        summ["condition"] = cond
        m.to_csv(out / f"{cond}_paired.csv", index=False)
        (out / f"{cond}_summary.json").write_text(json.dumps(summ, indent=2))
        allsum[cond] = summ
        print(json.dumps(summ, indent=2))
        print(m[["dataset", "case_id", "truth", "top1_v1", "conf_v1", "tool_calls_v1", "top1_dc", "conf_dc",
                 "tool_calls_dc"]].to_string(index=False))
    (out / "summary_all.json").write_text(json.dumps(allsum, indent=2))


if __name__ == "__main__":
    main()
