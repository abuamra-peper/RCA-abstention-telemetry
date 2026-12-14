"""Reading and writing RCAEval blind task views.

A task view is the directory written by ``rcaeval-agent export`` (RCAEval >= 1.12):
``<dataset>/cases/<case_id>/{task.json, metrics.csv, logs.csv, ...}`` plus a separate
``<dataset>.answers.jsonl`` that must never be visible to a model.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, Iterator, List

# Which task.json "files" keys belong to which telemetry modality.
MODALITY_KEYS: Dict[str, List[str]] = {
    "metrics": ["metrics", "metrics_raw"],
    "logs": ["logs", "logts", "log_templates"],
    "traces": ["traces", "tracets_err", "tracets_lat"],
}
MODALITIES = tuple(MODALITY_KEYS)


def load_task(case_dir: str | Path) -> dict:
    with open(Path(case_dir) / "task.json") as f:
        return json.load(f)


def save_task(case_dir: str | Path, task: dict) -> None:
    path = Path(case_dir) / "task.json"
    if path.exists():
        path.unlink()  # never write through a hardlink
    with open(path, "w") as f:
        json.dump(task, f, indent=2)


def file_path(case_dir: str | Path, task: dict, key: str) -> Path | None:
    name = task.get("files", {}).get(key)
    if not name:
        return None
    p = Path(case_dir) / name
    return p if p.exists() else None


def iter_cases(task_dir: str | Path) -> Iterator[Path]:
    """Case directories of a task view, in manifest order."""
    task_dir = Path(task_dir)
    with open(task_dir / "manifest.json") as f:
        manifest = json.load(f)
    for cid in manifest["case_ids"]:
        yield task_dir / "cases" / cid


def load_answers(path: str | Path) -> Dict[str, dict]:
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["case_id"]] = rec
    return out


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink an unchanged file (cheap); copy if hardlinking is impossible.

    Files that will be modified must NOT go through this function: writing to a
    hardlinked path would silently change the original task view.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def fresh_path(path: Path) -> Path:
    """Remove ``path`` if present so the next write creates a new inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    return path
