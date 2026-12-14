"""Export blind task views for every RE2/RE3 subset (cross-platform: Windows, macOS, Linux).

Run from the repository root after scripts/01_download_data.py:
    python scripts/02_export_tasks.py [--out work/tasks]

Uses RCAEval's own exporter (anonymised case ids; labels in a separate answers file).
Keep work/tasks/*.answers.jsonl away from any model.
"""
import argparse

from RCAEval.agent.export import export

DATASETS = ["re2-ob", "re2-ss", "re2-tt", "re3-ob", "re3-ss", "re3-tt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/tasks")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--copy", action="store_true", help="copy files instead of hardlinking")
    args = ap.parse_args()
    for ds in args.datasets:
        print(f"== exporting {ds}")
        task_dir, answers = export(ds, out_dir=args.out, copy=args.copy, force=True)
        print(f"   {task_dir}  (answers: {answers})")


if __name__ == "__main__":
    main()
