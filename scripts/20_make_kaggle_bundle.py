"""Zip the code and small inputs Kaggle needs (no data, no labels beyond the answers of the selected cases are
needed there: Kaggle rebuilds the views from Zenodo). Upload the zip as a PRIVATE Kaggle dataset named
`paper1-code`.

Usage (repository root, after scripts/18 has written results/u4/view_hashes_pc.csv):
    python scripts/20_make_kaggle_bundle.py --out kaggle_bundle.zip
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["scripts/01_download_data.py", "scripts/07_run_claude.py", "scripts/08_summarize_claude.py",
         "scripts/17_openweight_agent.py", "scripts/18_hash_views.py", "scripts/19_build_views_subset.py",
         "configs/tip_conditions.yaml", "configs/u4_cases.json", "configs/dc_pilot_cases.json",
         "data/DATASET_PIN.json", "kaggle/requirements_kaggle.txt", "results/u4/view_hashes_pc.csv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kaggle_bundle.zip")
    args = ap.parse_args()
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"missing: {missing} (run scripts/18 on the PC first for the hashes file)")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(ROOT / f, f"paper1/{f}")
        for p in sorted((ROOT / "src" / "rcaabst").glob("*.py")):
            z.write(p, f"paper1/src/rcaabst/{p.name}")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
