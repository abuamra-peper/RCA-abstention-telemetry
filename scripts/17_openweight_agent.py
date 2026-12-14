"""Open-weight backbone (U4, decision D-scope-2): the same task, tools and confidence prompt as the Claude runs,
driven by RCAEval's reference ReAct loop (RCAEval.agent.react) through LiteLLM against a local model server.

What is identical to the Claude Code runs (scripts/07):
  * the degraded TIP views and cases; RCAEval's read-only case tools (same CaseToolkit);
  * the confidence-requiring submit (AbstToolkit + patched submit schema from src/rcaabst/agent_mcp.py);
  * the prompt text: RCAEval canonical prompt v2 + the frozen abst-v1 addendum (imported from scripts/07);
  * the output record (results/<model>/<condition>/<dataset>.rep<k>.preds.jsonl), so scripts/08-14 work unchanged.
What differs (reported as harness differences in the paper):
  * loop: RCAEval's reference ReAct loop (system + case prompt as two messages) instead of Claude Code;
  * limits: at most --max-steps model turns (RCAEval default 30), then one forced submit turn; no wall-clock timeout;
  * decoding: temperature 0 (RCAEval default); optional Qwen3 '/no_think' soft switch (--no-think).

Failures: a model-server *connection* error aborts the run (infrastructure; resume later, nothing is recorded).
Any other exception inside a case (e.g. the context window exceeded) is recorded as stop_reason 'error:<type>' and
counts as no answer (registered rule for agent-level failures).

Usage (Kaggle GPU notebook, Ollama serving the model on :11434):
    python scripts/17_openweight_agent.py --tip /kaggle/tmp/tip --answers /kaggle/tmp/tasks \
        --model ollama_chat/qwen3:8b --api-base http://localhost:11434 --no-think \
        --conditions full bs_k1_rc --datasets re3-ss --only-cases configs/u4_cases.json \
        --tag u4-pilot --out /kaggle/working/results
Re-running the same command skips runs already recorded (resume).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import RCAEval.agent.react as R  # noqa: E402
from RCAEval.agent.prompt import SYSTEM_PROMPTS  # noqa: E402

from rcaabst.agent_mcp import AbstToolkit, patch_submit_schema  # noqa: E402

_spec = importlib.util.spec_from_file_location("run07", ROOT / "scripts" / "07_run_claude.py")
run07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run07)  # only constants are used (ADDENDUM, PROMPTS); nothing is executed
VERSION = "1.0"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _Last(threading.local):
    toolkit = None
    max_prompt_tokens = 0


LAST = _Last()


class RecordingToolkit(AbstToolkit):
    """AbstToolkit that remembers the instance, so confidence and missing_evidence can be read after the case."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        LAST.toolkit = self


def install(prompt_version: str, no_think: bool):
    patch_submit_schema()  # mutates RCAEval's TOOLS in place -> R.TOOL_SPECS sees the confidence schema
    R.CaseToolkit = RecordingToolkit
    addendum = run07.PROMPTS[prompt_version]
    suffix = "\n\n/no_think" if no_think else ""

    def system_prompt(version="2"):
        return SYSTEM_PROMPTS[version] + "\n\n" + addendum + suffix

    R.system_prompt = system_prompt
    return system_prompt("2")


def is_infra_error(e: Exception) -> bool:
    """Model-server problems (unreachable, unavailable, crashed: HTTP 5xx). These are infrastructure, not agent
    behaviour, so the run is aborted and resumed later instead of being recorded as a no-answer (D-main2 rule)."""
    name = type(e).__name__.lower()
    msg = str(e).lower()
    return any(k in name for k in ("connection", "serviceunavailable", "internalservererror")) or \
        "connection error" in msg or "connection refused" in msg


def done_keys(path: Path) -> set:
    keys = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                if not str(p.get("stop_reason", "")).startswith("infra"):
                    keys.add(p["case_id"])
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tip", required=True, help="root of the TIP views (<tip>/<condition>/<dataset>/cases/<case>)")
    ap.add_argument("--answers", default=None, help="not read by the agent; only checked to exist outside --tip")
    ap.add_argument("--model", required=True, help="LiteLLM model name, e.g. ollama_chat/qwen3:8b")
    ap.add_argument("--api-base", default="http://localhost:11434")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--only-cases", required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--request-timeout", type=int, default=900)
    ap.add_argument("--no-think", action="store_true", help="append Qwen3's '/no_think' soft switch to the prompt")
    ap.add_argument("--prompt-version", default="abst-v1", choices=sorted(run07.PROMPTS))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop before starting a new case after this many minutes (Kaggle session limit); resume later")
    ap.add_argument("--meta", default="{}", help="JSON with backbone details (e.g. Ollama digest) stored per run")
    args = ap.parse_args()

    import litellm
    litellm.drop_params = True
    sysmsg = install(args.prompt_version, args.no_think)
    meta = json.loads(args.meta)

    def completion(**kw):
        r = litellm.completion(api_base=args.api_base, timeout=args.request_timeout, **kw)
        pt = int(getattr(getattr(r, "usage", None), "prompt_tokens", 0) or 0)
        LAST.max_prompt_tokens = max(LAST.max_prompt_tokens, pt)  # to flag context saturation (Ollama truncates)
        return r

    only = json.loads(Path(args.only_cases).read_text())["cases"]
    started = time.time()
    model_dir = Path(args.out) / args.model.replace("/", "_").replace(":", "-")
    (model_dir).mkdir(parents=True, exist_ok=True)
    (model_dir / "run_config.json").write_text(json.dumps({
        "script": "17_openweight_agent.py", "version": VERSION, "utc": utc(), "model": args.model,
        "api_base": args.api_base, "max_steps": args.max_steps, "temperature": 0.0, "no_think": args.no_think,
        "prompt_version": args.prompt_version, "system_prompt": sysmsg, "meta": meta}, indent=2))

    for rep in range(1, args.reps + 1):
        for ds in args.datasets:
            for cond in args.conditions:
                view = Path(args.tip) / cond / ds / "cases"
                if not view.exists():
                    print(f"skip {cond}/{ds}: no view at {view}")
                    continue
                out = model_dir / cond / f"{ds}.rep{rep}.preds.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                done = done_keys(out)
                todo = [c for c in sorted(only.get(ds, [])) if c not in done]
                print(f"== rep {rep} {cond}/{ds}: {len(todo)} to run ({len(done)} done)", flush=True)
                for cid in todo:
                    if args.max_minutes is not None and (time.time() - started) / 60 > args.max_minutes:
                        print(f"time limit of {args.max_minutes} min reached: stopping; re-run to resume")
                        return
                    case_dir = view / cid
                    if not case_dir.exists():
                        print(f"   missing case dir {case_dir}")
                        continue
                    LAST.toolkit = None
                    LAST.max_prompt_tokens = 0
                    t0 = time.time()
                    try:
                        pred, _ = R.run_case(str(case_dir), args.model, max_steps=args.max_steps,
                                             temperature=0.0, completion=completion, cost=lambda r: 0.0,
                                             prompt_version="2")
                    except Exception as e:  # noqa: BLE001
                        if is_infra_error(e):
                            raise SystemExit(f"model server unreachable ({type(e).__name__}): resume later") from e
                        pred = {"case_id": cid, "ranks": [], "reasoning": None, "model": args.model,
                                "stop_reason": f"error:{type(e).__name__}",
                                "usage": {"wall_time_s": round(time.time() - t0, 2),
                                          "tool_calls": len(LAST.toolkit.calls) if LAST.toolkit else 0},
                                "error": str(e)[:500], "traceback": traceback.format_exc()[-1500:]}
                    tk = LAST.toolkit
                    sub = (tk.submission if tk is not None else None) or {}
                    rec = {"case_id": cid, "ranks": pred.get("ranks") or [], "confidence": sub.get("confidence"),
                           "missing_evidence": sub.get("missing_evidence"), "reasoning": pred.get("reasoning"),
                           "stop_reason": pred.get("stop_reason"), "usage": {**(pred.get("usage") or {}),
                                                                             "cost_usd": 0.0,
                                                                             "max_prompt_tokens": LAST.max_prompt_tokens,
                                                                             "turns": (pred.get("usage") or {}).get("steps"),
                                                                             "model_ids": [args.model]},
                           "condition": cond, "dataset": ds, "rep": rep, "model": args.model,
                           "prompt_version": args.prompt_version, "harness": "rcaeval-react+litellm",
                           "script_version": VERSION, "tag": args.tag, "backbone_meta": meta, "utc": utc()}
                    for k in ("error", "traceback"):
                        if k in pred:
                            rec[k] = pred[k]
                    with open(out, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    u = rec["usage"]
                    print(f"   {cid}: {rec['stop_reason']} conf={rec['confidence']} top={rec['ranks'][:1]} "
                          f"tools={u.get('tool_calls')} steps={u.get('steps')} {u.get('wall_time_s')}s", flush=True)


if __name__ == "__main__":
    main()
