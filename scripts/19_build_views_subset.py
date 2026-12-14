"""Rebuild the TIP views for a case subset from the public Zenodo data (for machines without the PC's work/ folder,
e.g. a Kaggle notebook), one dataset at a time to bound disk use, and package them as one zip per condition/dataset.

Steps per dataset: download the Zenodo zip (MD5-checked, resumable: scripts/01) -> check the extracted folder's
fingerprint against data/DATASET_PIN.json (the PC's download) -> RCAEval export (same anonymised case ids) ->
TIP for the selected conditions and cases only (same seed and code; randomness depends only on seed, condition and
case) -> zip -> delete the raw data. Then scripts/18 hashes the views; compare with the PC's hashes before any run.

Usage (from a scratch directory with plenty of disk; the repository is given by its path):
    python <repo>/scripts/19_build_views_subset.py --datasets re3-ss re3-ob ... \
        --conditions full no_telemetry bs_k1_rc bs_k1_other \
        --only-cases <repo>/configs/u4_cases.json <repo>/configs/dc_pilot_cases.json \
        --work . --zips /kaggle/working/views
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

import rcaabst.io as rio  # noqa: E402
from rcaabst.tip import apply_to_view, load_conditions  # noqa: E402

_spec = importlib.util.spec_from_file_location("dl01", ROOT / "scripts" / "01_download_data.py")
dl01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl01)

SUBSET = {"re2-ob": "RE2-OB", "re2-ss": "RE2-SS", "re2-tt": "RE2-TT",
          "re3-ob": "RE3-OB", "re3-ss": "RE3-SS", "re3-tt": "RE3-TT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--only-cases", nargs="+", required=True)
    ap.add_argument("--work", default=".", help="scratch folder: data/, tasks/, tip/ are created here")
    ap.add_argument("--zips", required=True, help="output folder for <condition>__<dataset>.zip and answers")
    ap.add_argument("--keep", action="store_true", help="keep unzipped views and raw data (debugging)")
    args = ap.parse_args()

    work = Path(args.work).resolve()
    zips = Path(args.zips).resolve()
    zips.mkdir(parents=True, exist_ok=True)
    sel: dict[str, set] = {}
    for f in args.only_cases:
        for ds, ids in json.loads(Path(f).read_text())["cases"].items():
            sel.setdefault(ds, set()).update(ids)
    pin = json.loads((ROOT / "data" / "DATASET_PIN.json").read_text())
    cfg = ROOT / "configs" / "tip_conditions.yaml"
    seed = yaml.safe_load(open(cfg))["seed"]
    conds = [c for c in load_conditions(str(cfg)) if c.name in set(args.conditions)]
    log = {"seed": seed, "conditions": [c.name for c in conds], "datasets": {}}

    import os
    os.chdir(work)  # scripts/01 writes to ./data
    from RCAEval.agent.export import export
    checksums = dl01.zenodo_checksums()

    # restrict TIP to the selected cases (manifest order kept; other cases are simply not visited)
    orig_iter = rio.iter_cases

    for ds in args.datasets:
        t0 = time.time()
        subset = SUBSET[ds]
        parent = subset.split("-")[0]
        dl01.fetch_subset(subset, parent, checksums)
        raw = work / "data" / parent / subset
        fp = dl01.fingerprint(raw)
        want = pin["subsets"][subset]
        fp_ok = fp["sha256_path_size"] == want["sha256_path_size"] and fp["files"] == want["files"]
        print(f"{ds}: raw fingerprint {'MATCHES' if fp_ok else 'DIFFERS FROM'} the PC's DATASET_PIN", flush=True)
        if not fp_ok:
            raise SystemExit(f"raw data for {subset} differ from the pinned download: {fp} vs {want}")

        task_dir, answers_path = export(ds, out_dir=str(work / "tasks"), force=True, download=False,
                                        data_root=str(raw))
        answers = rio.load_answers(answers_path)
        keep = sel.get(ds, set())
        missing = keep - set(answers)
        if missing:
            raise SystemExit(f"{ds}: selected cases not in the export: {sorted(missing)[:5]}")

        def only_selected(task_dir_, _keep=keep):
            for p in orig_iter(task_dir_):
                if p.name in _keep:
                    yield p

        rio.iter_cases = only_selected
        try:
            for c in conds:
                t = time.time()
                out = apply_to_view(task_dir, answers, c, work / "tip", seed)
                print(f"   {c.name:12s} -> {out} ({time.time() - t:.0f}s)", flush=True)
        finally:
            rio.iter_cases = orig_iter

        # answers of the selected cases only, kept OUTSIDE the views (never given to the agent)
        with open(zips / f"{ds}.answers.jsonl", "w", encoding="utf-8") as f:
            for cid in sorted(keep):
                f.write(json.dumps(answers[cid]) + "\n")
        for c in conds:
            z = zips / f"{c.name}__{ds}.zip"
            with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                base = work / "tip" / c.name
                zf.write(base / ds / "manifest.json", f"{c.name}/{ds}/manifest.json")
                masks = base / f"{ds}.masks.jsonl"
                if masks.exists():
                    zf.write(masks, f"{c.name}/{ds}.masks.jsonl")
                for cid in sorted(keep):
                    for p in sorted((base / ds / "cases" / cid).iterdir()):
                        zf.write(p, f"{c.name}/{ds}/cases/{cid}/{p.name}")
            print(f"   zipped {z.name} ({z.stat().st_size / 2**20:.0f} MiB)", flush=True)
        log["datasets"][ds] = {"raw_fingerprint": fp, "fingerprint_matches_pin": fp_ok, "cases": sorted(keep),
                               "minutes": round((time.time() - t0) / 60, 1)}
        if not args.keep:
            # the export hardlinks every raw case, so both must go for the disk space to be freed;
            # the TIP views of the selected cases keep their own links/copies
            shutil.rmtree(raw, ignore_errors=True)
            shutil.rmtree(work / "tasks" / ds, ignore_errors=True)
        (zips / "build_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
