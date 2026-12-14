"""Run the non-LLM baselines on every (condition, dataset) task view and score them.

Usage:
    python scripts/04_run_baselines.py --tip work/tip --answers work/tasks --out results/baselines

Writes, per method/condition/dataset, an RCAEval-format predictions file
(``case_id``, ``ranks``) extended with ``confidence`` (score margin) and the
evidence-coverage features, plus ``summary.csv`` with AC@1/3/5, Avg@5, ECE, Brier,
AURC and risk@80% coverage. Evaluation of AC@k can be cross-checked with
``rcaeval-agent evaluate --tasks <view> --predictions <file>``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcaabst import metrics as M  # noqa: E402
from rcaabst.baselines import BASELINES  # noqa: E402
from rcaabst.coverage import evidence_coverage  # noqa: E402
from rcaabst.io import iter_cases, load_answers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tip", default="work/tip")
    ap.add_argument("--answers", default="work/tasks", help="directory holding <dataset>.answers.jsonl")
    ap.add_argument("--out", default="results/baselines")
    ap.add_argument("--methods", nargs="*", default=list(BASELINES))
    ap.add_argument("--fresh", action="store_true", help="ignore an existing summary.csv and recompute everything")
    args = ap.parse_args()

    tip, out = Path(args.tip), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, done = [], set()
    if (out / "summary.csv").exists() and not args.fresh:  # resume after an interruption
        prev = pd.read_csv(out / "summary.csv")
        rows = prev.to_dict("records")
        for (c, d), g in prev.groupby(["condition", "dataset"]):
            if set(args.methods) <= set(g["method"]):
                done.add((c, d))
        print(f"resuming: {len(done)} condition/dataset views already scored (use --fresh to recompute)")
    for cond_dir in sorted(p for p in tip.iterdir() if p.is_dir()):
        for view in sorted(p for p in cond_dir.iterdir() if (p / "manifest.json").exists()):
            if (cond_dir.name, view.name) in done:
                continue
            answers = load_answers(Path(args.answers) / f"{view.name}.answers.jsonl")
            masks = {}
            mpath = cond_dir / f"{view.name}.masks.jsonl"
            if mpath.exists():
                masks = {json.loads(l)["case_id"]: json.loads(l) for l in open(mpath) if l.strip()}
            # coverage is method-independent: compute it once per case
            per = {m: {"preds": [], "ranks": [], "truths": [], "conf": [], "correct": [], "secs": 0.0}
                   for m in args.methods}
            for case in iter_cases(view):
                cov = evidence_coverage(case)
                truth = answers[case.name]["service"]
                for method in args.methods:
                    t = time.time()
                    try:
                        res = BASELINES[method](case)
                    except Exception as e:  # never let one degraded case stop the whole run
                        res = {"ranks": [], "margin": 0.0, "source": f"error:{type(e).__name__}"}
                    dt = time.time() - t
                    d = per[method]
                    d["secs"] += dt
                    d["preds"].append({
                        "case_id": case.name, "ranks": res["ranks"][:20], "confidence": res["margin"],
                        "model": method, "source": res["source"], "coverage": cov,
                        "usage": {"wall_time_s": round(dt, 3)},
                    })
                    d["ranks"].append(res["ranks"]); d["truths"].append(truth)
                    d["conf"].append(res["margin"]); d["correct"].append(float(M.hit_at_k(res["ranks"], truth, 1)))
            for method, d in per.items():
                pfile = out / method / cond_dir.name / f"{view.name}.preds.jsonl"
                pfile.parent.mkdir(parents=True, exist_ok=True)
                with open(pfile, "w") as f:
                    for p in d["preds"]:
                        f.write(json.dumps(p) + "\n")
                rc_blinded = [masks.get(p["case_id"], {}).get("rc_blinded") for p in d["preds"]]
                ranks_all, truths, conf, correct = d["ranks"], d["truths"], d["conf"], d["correct"]
                rows.append({
                    "method": method, "condition": cond_dir.name, "dataset": view.name, "n": len(d["preds"]),
                    "AC@1": M.ac_at_k(ranks_all, truths, 1), "AC@3": M.ac_at_k(ranks_all, truths, 3),
                    "AC@5": M.ac_at_k(ranks_all, truths, 5), "Avg@5": M.avg_at_k(ranks_all, truths, 5),
                    "ECE": M.ece(conf, correct), "Brier": M.brier(conf, correct),
                    "AURC": M.aurc(conf, correct), "risk@80": M.risk_at_coverage(conf, correct, 0.8),
                    "rc_blinded_frac": float(np.mean([x for x in rc_blinded if x is not None])) if any(
                        x is not None for x in rc_blinded) else np.nan,
                    "has_traces": int(any(p["coverage"]["has_traces"] for p in d["preds"])) if cond_dir.name == "full" else np.nan,
                    "n_errors": sum(str(p["source"]).startswith("error") for p in d["preds"]),
                    "method_seconds": round(d["secs"], 1),
                })
                r = rows[-1]
                print(f"{method:16s} {cond_dir.name:14s} {view.name:7s} n={r['n']:3d} "
                      f"AC@1={r['AC@1']:.3f} AC@3={r['AC@3']:.3f} ECE={r['ECE']:.3f} AURC={r['AURC']:.3f}", flush=True)
            # save progress after every view, so an interruption loses little
            pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(f"wrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
