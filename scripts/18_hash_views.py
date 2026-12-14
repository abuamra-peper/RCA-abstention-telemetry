"""Content hashes of TIP views for selected cases, to prove that views built elsewhere (Kaggle) equal the PC's.

Every file of every selected case directory (and each dataset's manifest.json and answers file) is hashed with
SHA-256 after normalising line endings (CRLF -> LF), because Windows and Linux write text files differently while
the data are the same. The mask record of each case (hidden manifest) is hashed as canonical JSON.

Usage:
    # on the PC (authoritative views)
    python scripts/18_hash_views.py --tip work/tip --answers work/tasks --conditions full no_telemetry bs_k1_rc bs_k1_other \
        --only-cases configs/u4_cases.json configs/dc_pilot_cases.json --out results/u4/view_hashes_pc.csv
    # compare two manifests
    python scripts/18_hash_views.py --compare results/u4/view_hashes_pc.csv view_hashes_kaggle.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

CHUNK = 1 << 22


def norm_hash(path: Path) -> str:
    h = hashlib.sha256()
    tail = b""
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            b = tail + b
            tail = b"\r" if b.endswith(b"\r") else b""  # a CRLF may straddle two chunks
            if tail:
                b = b[:-1]
            h.update(b.replace(b"\r\n", b"\n"))
    h.update(tail)
    return h.hexdigest()


def json_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def build(args) -> pd.DataFrame:
    sel: dict[str, set] = {}
    for f in args.only_cases:
        for ds, ids in json.loads(Path(f).read_text())["cases"].items():
            sel.setdefault(ds, set()).update(ids)
    rows = []
    tip = Path(args.tip)
    for ds in sorted(sel):
        if args.answers:
            a = Path(args.answers) / f"{ds}.answers.jsonl"
            # only the selected cases' answers (the file may hold all cases)
            recs = [json.loads(l) for l in open(a, encoding="utf-8") if l.strip()]
            rows.append({"condition": "-", "dataset": ds, "case_id": "-", "file": "answers(selected)",
                         "sha256": json_hash(sorted([r for r in recs if r["case_id"] in sel[ds]],
                                                    key=lambda r: r["case_id"]))})
        for cond in args.conditions:
            view = tip / cond / ds
            if not view.exists():
                rows.append({"condition": cond, "dataset": ds, "case_id": "-", "file": "(view missing)", "sha256": ""})
                continue
            rows.append({"condition": cond, "dataset": ds, "case_id": "-", "file": "manifest.json",
                         "sha256": norm_hash(view / "manifest.json")})
            masks = tip / cond / f"{ds}.masks.jsonl"
            mrec = {}
            if masks.exists():
                for l in open(masks, encoding="utf-8"):
                    if l.strip():
                        r = json.loads(l)
                        mrec[r.get("case_id")] = r
            for cid in sorted(sel[ds]):
                cdir = view / "cases" / cid
                if not cdir.exists():
                    rows.append({"condition": cond, "dataset": ds, "case_id": cid, "file": "(case missing)",
                                 "sha256": ""})
                    continue
                for p in sorted(cdir.iterdir()):
                    if p.is_file():
                        rows.append({"condition": cond, "dataset": ds, "case_id": cid, "file": p.name,
                                     "sha256": norm_hash(p)})
                if cid in mrec:
                    rows.append({"condition": cond, "dataset": ds, "case_id": cid, "file": "(mask record)",
                                 "sha256": json_hash(mrec[cid])})
            print(f"hashed {cond}/{ds}", flush=True)
    return pd.DataFrame(rows)


def compare(a: str, b: str) -> int:
    A, B = pd.read_csv(a, keep_default_na=False), pd.read_csv(b, keep_default_na=False)
    key = ["condition", "dataset", "case_id", "file"]
    m = A.merge(B, on=key, how="outer", suffixes=("_a", "_b"), indicator=True)
    only_a, only_b = (m["_merge"] == "left_only").sum(), (m["_merge"] == "right_only").sum()
    both = m[m["_merge"] == "both"]
    diff = both[both["sha256_a"] != both["sha256_b"]]
    print(f"rows: {len(A)} vs {len(B)}; only in first: {only_a}; only in second: {only_b}; "
          f"common: {len(both)}; different hashes: {len(diff)}")
    if len(diff):
        print(diff[key].to_string(index=False)[:4000])
    if only_a or only_b:
        print(m[m["_merge"] != "both"][key + ["_merge"]].to_string(index=False)[:4000])
    ok = len(diff) == 0 and only_a == 0 and only_b == 0
    print("IDENTICAL" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tip")
    ap.add_argument("--answers", default=None)
    ap.add_argument("--conditions", nargs="+", default=["full", "no_telemetry", "bs_k1_rc", "bs_k1_other"])
    ap.add_argument("--only-cases", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare))
    df = build(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} hashes -> {args.out}")


if __name__ == "__main__":
    main()
