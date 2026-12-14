"""Create degraded task views for every TIP condition.

Usage:
    python scripts/03_apply_tip.py --tasks work/tasks --out work/tip \
        [--datasets re2-ob re2-tt] [--conditions full no_logs ...]

Output per condition and dataset:
    work/tip/<condition>/<dataset>/            degraded blind task view (give to models)
    work/tip/<condition>/<dataset>.masks.jsonl hidden mask manifest (never give to models)
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rcaabst.io import load_answers  # noqa: E402
from rcaabst.tip import apply_to_view, load_conditions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="work/tasks")
    ap.add_argument("--out", default="work/tip")
    ap.add_argument("--config", default="configs/tip_conditions.yaml")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    args = ap.parse_args()

    seed = yaml.safe_load(open(args.config))["seed"]
    conds = load_conditions(args.config)
    if args.conditions:
        conds = [c for c in conds if c.name in set(args.conditions)]
    tasks = Path(args.tasks)
    datasets = args.datasets or sorted(p.name for p in tasks.iterdir() if (p / "manifest.json").exists())
    for ds in datasets:
        answers = load_answers(tasks / f"{ds}.answers.jsonl")
        for c in conds:
            t = time.time()
            out = apply_to_view(tasks / ds, answers, c, args.out, seed)
            print(f"{ds:8s} {c.name:14s} -> {out}  ({time.time() - t:.1f}s)")


if __name__ == "__main__":
    main()
