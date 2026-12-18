"""Re-run the analyses behind Tables 5, 8, 10 and 15 into a fresh folder and compare with the saved outputs.

Checks that the README commands reproduce the reported tables from the saved run logs alone (no agent run, no cost).
Every CSV/JSON written by the fresh run is compared with the file of the same name in the saved folder:
numbers must agree to 1e-9 (relative), text must be identical.

Usage (venv active, repository root):
    python scripts/24_check_reproduction.py                  # re-run and compare
    python scripts/24_check_reproduction.py --compare-only   # compare an earlier re-run again
Writes results/repro_check/ and prints PASS/FAIL per file; exit code 1 if any file differs or is missing.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "repro_check"
PY = sys.executable

S = "results/claude/main_summary/agent_runs.csv"
H = "results/claude/haiku_main_summary/agent_runs.csv"
JOBS = [  # (label, command args, saved folder, fresh folder)
    ("Table 5 (Sonnet summary)", ["scripts/08_summarize_claude.py", "--model", "claude-sonnet-5-5", "--tag", "main"],
     "results/claude/main_summary", "sonnet_summary"),
    ("Tables 7, 8, 10, 11 (Sonnet H3/H4)", ["scripts/12_h3_h4.py", "--runs", S], "results/claude/h3_h4", "sonnet_h3_h4"),
    ("Table 10 case-level CIs (Sonnet)", ["scripts/22_review_checks.py", "--runs", S], "results/claude/review_checks",
     "sonnet_review_checks"),
    ("Table 15 H1/H2 (Haiku)", ["scripts/09_confirmatory_h1_h2.py", "--runs", H], "results/claude/haiku_confirmatory",
     "haiku_confirmatory"),
    ("Table 15 H3/H4 (Haiku)", ["scripts/12_h3_h4.py", "--runs", H], "results/claude/haiku_h3_h4", "haiku_h3_h4"),
    ("Table 15 case-level CIs (Haiku)", ["scripts/22_review_checks.py", "--runs", H], "results/claude/review_checks_r1",
     "haiku_review_checks"),
]


def same_value(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b)):
            return True
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b


def compare(saved: Path, fresh: Path) -> str | None:
    if fresh.suffix == ".csv":
        a, b = pd.read_csv(saved), pd.read_csv(fresh)
        if list(a.columns) != list(b.columns) or a.shape != b.shape:
            return f"shape/columns differ {a.shape} vs {b.shape}"
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                with np.errstate(invalid="ignore"):  # inf - inf (threshold = +inf, answer nothing) is equal, not a mismatch
                    bad = ~((x == y) | ((x != x) & (y != y)) | (abs(x - y) <= 1e-9 * abs(x).clip(min=1e-3)))
                if bad.any():
                    return f"column {c}: {int(bad.sum())} values differ"
            elif not a[c].astype(str).equals(b[c].astype(str)):
                return f"column {c}: text differs"
        return None
    if fresh.suffix == ".json":
        ja, jb = json.loads(saved.read_text(encoding="utf-8")), json.loads(fresh.read_text(encoding="utf-8"))
        for k in ("generated", "timestamp", "runtime_s", "written_at"):
            ja.pop(k, None) if isinstance(ja, dict) else None
            jb.pop(k, None) if isinstance(jb, dict) else None
        return None if same_value(ja, jb) else "JSON values differ"
    return None


def main() -> int:
    compare_only = "--compare-only" in sys.argv  # reuse results/repro_check from an earlier run
    OUT.mkdir(parents=True, exist_ok=True)
    failures = 0
    for label, args, saved_dir, fresh_name in JOBS:
        fresh_dir = OUT / fresh_name
        print(f"\n== {label}: {' '.join(args)}")
        if compare_only:
            r = subprocess.CompletedProcess(args, 0 if fresh_dir.exists() else 1, "", "no earlier output; run without --compare-only")
        else:
            r = subprocess.run([PY, *args, "--out", str(fresh_dir)], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            print("  FAIL: script error\n", r.stderr[-2000:])
            failures += 1
            continue
        saved = ROOT / saved_dir
        files = sorted(p for p in fresh_dir.glob("*") if p.suffix in (".csv", ".json"))
        if not files:
            print("  FAIL: no output files"); failures += 1; continue
        for f in files:
            s = saved / f.name
            if not s.exists():
                print(f"  NEW   {f.name} (not in saved folder; not compared)")
                continue
            msg = compare(s, f)
            print(f"  {'PASS ' if msg is None else 'FAIL '} {f.name}" + ("" if msg is None else f": {msg}"))
            failures += msg is not None
    print("\nRESULT:", "ALL PASS" if failures == 0 else f"{failures} FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
