"""Draw the pilot subset (10% of cases, stratified by dataset and fault type) and freeze it.

Usage:
    python scripts/06_select_pilot.py --answers work/tasks --out configs/pilot_cases.json

Pilot cases are used only to freeze prompts and measure cost/latency. They are
EXCLUDED from every reported LLM-agent result (scripts/07_run_claude.py --exclude-pilot).
The draw uses seed 2026 and depends only on the answers files, so it is reproducible.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="work/tasks")
    ap.add_argument("--out", default="configs/pilot_cases.json")
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--exclude", default=None,
                    help="JSON case file (same format) whose cases are removed first, e.g. the pilot file "
                         "when drawing the repetition-2 subset")
    args = ap.parse_args()
    excluded = {}
    if args.exclude:
        excluded = {ds: set(v) for ds, v in json.loads(Path(args.exclude).read_text())["cases"].items()}

    rng = np.random.default_rng(args.seed)
    pilot = {}
    for f in sorted(Path(args.answers).glob("*.answers.jsonl")):
        ds = f.name.split(".")[0]
        strata = defaultdict(list)
        for line in open(f):
            if line.strip():
                a = json.loads(line)
                if a["case_id"] in excluded.get(ds, set()):
                    continue
                strata[a.get("fault", "unknown")].append(a["case_id"])
        n_target = max(1, math.ceil(args.fraction * sum(len(v) for v in strata.values())))
        chosen = []
        # one per fault type first (in a seeded order), then fill at random
        faults = sorted(strata)
        rng.shuffle(faults)
        pools = {k: list(rng.permutation(sorted(v))) for k, v in strata.items()}
        while len(chosen) < n_target and any(pools.values()):
            for k in faults:
                if pools[k] and len(chosen) < n_target:
                    chosen.append(str(pools[k].pop(0)))
        pilot[ds] = sorted(chosen)
        print(f"{ds}: {len(chosen)} cases selected")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"seed": args.seed, "fraction": args.fraction, "excluded_from": args.exclude,
                   "cases": pilot}, fh, indent=2)
    print(f"wrote {args.out} ({sum(len(v) for v in pilot.values())} cases)")


if __name__ == "__main__":
    main()
