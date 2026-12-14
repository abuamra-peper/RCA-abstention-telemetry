"""Download RCAEval RE2 and RE3 from Zenodo (record 14590730), resumably, and fingerprint them.

Why not RCAEval's own downloaders: they have no network timeout (a stalled connection
hangs forever), cannot resume (a restart re-downloads multi-GB files from zero), and
extract straight into the final folder (an interrupted extraction is later mistaken
for a finished one and skipped). This script fixes all three:

* HTTP Range resume from ``<name>.zip.part``; 60 s read timeout; up to 50 retries.
* Each zip is checked against the MD5 checksum published by the Zenodo API (when the
  API is reachable) and against its expected size.
* Extraction goes to a temporary folder that is renamed only when complete.

The resulting layout is identical to RCAEval's (``data/RE2/RE2-OB/...``), so
``rcaeval-agent export`` works unchanged.

Run from the repository root:
    python scripts/01_download_data.py
Re-run the same command after any interruption: finished subsets are skipped and a
partial download continues where it stopped.

Disk: ~4.7 GB of zips (deleted after extraction) expanding to tens of GB; keep >= 50 GB free.
Output: data/DATASET_PIN.json (source, checksums, per-subset case counts and fingerprints).
"""
import hashlib
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm

RECORD = "14590730"
BASE = f"https://zenodo.org/records/{RECORD}/files"
SUBSETS = {  # subset -> parent folder under data/
    "RE2-OB": "RE2", "RE2-SS": "RE2", "RE2-TT": "RE2",
    "RE3-OB": "RE3", "RE3-SS": "RE3", "RE3-TT": "RE3",
}
EXPECTED_CASES = {"RE2-OB": 90, "RE2-SS": 90, "RE2-TT": 90, "RE3-OB": 30, "RE3-SS": 30, "RE3-TT": 30}
DATA = Path("data")
DOWNLOADS = DATA / "_downloads"
TIMEOUT = (30, 60)  # connect, read (seconds)
MAX_RETRIES = 50
CHUNK = 1 << 20


def zenodo_checksums() -> dict:
    """{'RE2-OB.zip': ('md5', '<hex>'), ...} from the Zenodo API, or {} if unreachable."""
    try:
        r = requests.get(f"https://zenodo.org/api/records/{RECORD}", timeout=TIMEOUT)
        r.raise_for_status()
        out = {}
        for f in r.json().get("files", []):
            algo, _, value = str(f.get("checksum", "")).partition(":")
            if value:
                out[f["key"]] = (algo, value, int(f.get("size", 0)))
        return out
    except Exception as e:  # checksums are a safeguard, not a requirement
        print(f"   (Zenodo API not reachable: {type(e).__name__}; size check only)")
        return {}


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def remote_size(url: str) -> int:
    r = requests.head(url, allow_redirects=True, timeout=TIMEOUT)
    r.raise_for_status()
    return int(r.headers.get("content-length", 0))


def download(url: str, dest: Path, expected_size: int) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, MAX_RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if expected_size and have == expected_size:
            break
        if expected_size and have > expected_size:
            part.unlink()
            have = 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=TIMEOUT) as r:
                if have and r.status_code != 206:  # server ignored Range: start over
                    have = 0
                    part.unlink(missing_ok=True)
                r.raise_for_status()
                with open(part, "ab") as f, tqdm(
                    desc=f"   {dest.name}", total=expected_size or None, initial=have,
                    unit="B", unit_scale=True, unit_divisor=1024,
                ) as bar:
                    for block in r.iter_content(CHUNK):
                        f.write(block)
                        bar.update(len(block))
        except (requests.RequestException, OSError) as e:
            wait = min(10 * attempt, 120)
            print(f"   connection problem ({type(e).__name__}); retry {attempt}/{MAX_RETRIES} in {wait}s")
            time.sleep(wait)
            continue
        if not expected_size or part.stat().st_size == expected_size:
            break
    else:
        sys.exit(f"Download of {dest.name} did not complete after {MAX_RETRIES} attempts. "
                 "Re-run the script later; it will resume.")
    part.replace(dest)


def fingerprint(root: Path) -> dict:
    h = hashlib.sha256()
    n_files, n_bytes = 0, 0
    for p in sorted(root.rglob("*")):
        if p.is_file():
            size = p.stat().st_size
            h.update(f"{p.relative_to(root).as_posix()}\t{size}\n".encode())
            n_files += 1
            n_bytes += size
    return {"sha256_path_size": h.hexdigest(), "files": n_files, "bytes": n_bytes}


def count_cases(root: Path) -> int:
    return len(list(root.rglob("simple_metrics.csv"))) or len(list(root.rglob("data.csv")))


def fetch_subset(subset: str, parent: str, checksums: dict) -> None:
    final = DATA / parent / subset
    if final.exists():
        print(f"== {subset}: already extracted, skipped")
        return
    name = f"{subset}.zip"
    url = f"{BASE}/{name}?download=1"
    zpath = DOWNLOADS / name
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    print(f"== {subset}")
    legacy = Path(name)  # partial zip left in the repo root by RCAEval's own downloader
    part = zpath.with_suffix(".zip.part")
    if legacy.exists() and not zpath.exists() and not part.exists():
        print(f"   reusing partial {legacy} ({legacy.stat().st_size / 2**30:.2f} GiB) and resuming")
        shutil.move(str(legacy), str(part))
    if not zpath.exists():
        size = checksums.get(name, (None, None, 0))[2] or remote_size(url)
        download(url, zpath, size)
    if name in checksums:
        algo, value, _ = checksums[name]
        print(f"   verifying {algo} ...")
        if file_hash(zpath, algo) != value:
            zpath.unlink()
            sys.exit(f"Checksum mismatch for {name}; the corrupt file was deleted. Re-run the script.")
    print("   extracting ...")
    tmp = DATA / parent / f".{subset}.extracting"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(tmp)
    inner = tmp / subset  # zips contain a top-level <subset>/ folder
    (inner if inner.is_dir() else tmp).replace(final)
    shutil.rmtree(tmp, ignore_errors=True)
    zpath.unlink()


def main():
    import RCAEval

    DATA.mkdir(exist_ok=True)
    checksums = zenodo_checksums()
    for subset, parent in SUBSETS.items():
        fetch_subset(subset, parent, checksums)
    shutil.rmtree(DOWNLOADS, ignore_errors=True)

    pin = {
        "source": f"https://zenodo.org/records/{RECORD}",
        "doi": "10.5281/zenodo.14590730",
        "rcaeval_version": getattr(RCAEval, "__version__", "1.12.3"),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "zip_checksums": {k: f"{v[0]}:{v[1]}" for k, v in checksums.items() if k[:-4] in SUBSETS},
        "subsets": {},
    }
    for subset, parent in SUBSETS.items():
        root = DATA / parent / subset
        pin["subsets"][subset] = {"cases": count_cases(root), **fingerprint(root)}
    with open(DATA / "DATASET_PIN.json", "w") as f:
        json.dump(pin, f, indent=2)
    print(json.dumps(pin, indent=2))
    for k, v in EXPECTED_CASES.items():
        got = pin["subsets"][k]["cases"]
        print(f"{k}: {got} cases (expected {v}) {'OK' if got == v else 'CHECK'}")


if __name__ == "__main__":
    main()
