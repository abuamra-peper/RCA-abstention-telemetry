"""Run the Claude Code agent over TIP task views, with a hard spending cap.

Each run: a fresh empty working directory; `claude -p` with ALL built-in tools removed
(`--tools ""`), ONLY our MCP server (`--strict-mcp-config`, so organisation MCP servers
are not loaded), no session persistence, an explicit `--model`. The agent sees the case
only through RCAEval's read-only tools (src/rcaabst/agent_mcp.py) and never sees answers
or masks. Same canonical RCAEval prompt (v2) plus a frozen addendum asking for confidence.

Usage (from the repository root, inside the venv):
    # 1. one-case smoke test
    python scripts/07_run_claude.py --model claude-sonnet-5-5 --conditions full --datasets re2-ob \
        --limit 1 --budget-usd 2 --tag smoke
    # 2. pilot (frozen pilot subset, 3 conditions, 1 repetition)
    python scripts/07_run_claude.py --model claude-sonnet-5-5 --pilot-only \
        --conditions full no_telemetry bs_k1_rc --budget-usd 15 --tag pilot
    # 3. main runs (pilot cases excluded), after the OSF registration
    python scripts/07_run_claude.py --model claude-sonnet-5-5 --exclude-pilot \
        --conditions full no_telemetry bs_k1_rc bs_k1_other no_metrics no_logs no_traces gap_180s \
        --reps 1 --budget-usd 100 --tag main

Spending: every run's cost (as reported by Claude Code) is appended to
results/claude/ledger.jsonl. Before each run the script checks that total spent + the
expected cost of one more run stays within --budget-usd (summed over ALL tags), and stops
otherwise. Re-running the same command resumes: finished runs are skipped.
Order: repetition -> case -> condition, so that an early stop still leaves complete
paired sets (the same case under every condition).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PROMPT_VERSION = "abst-v1"  # RCAEval prompt v2 + ADDENDUM below; frozen 2026-11-28
ADDENDUM = (
    "When you call submit, also give `confidence`: your probability, from 0 to 100, that the service of "
    "your FIRST-ranked candidate is the true root cause. Use the whole range: 50 means a coin flip, 90 "
    "means you would be wrong about 1 time in 10. Also list in `missing_evidence` any telemetry you "
    "needed but could not see (an empty list if none)."
)
# abst-v2-dc (2 Dec 2026, decision D-dc-pilot; EXPLORATORY, not registered): abst-v1 + a dark-service check.
# It uses only what the agent can see in the view; it never says which service (if any) was hidden.
DC_ADDENDUM = (
    "Before you submit, check whether any candidate service has no telemetry of its own (no metrics, no "
    "logs and no spans). For each such service, look for evidence about it in other services' telemetry, "
    "for example errors, timeouts or latency in calls to it, and state in `reasoning` whether it could be "
    "the root cause. A service without telemetry cannot be ruled out only because it shows no anomaly."
)
PROMPTS = {"abst-v1": ADDENDUM, "abst-v2-dc": ADDENDUM + "\n\n" + DC_ADDENDUM}
ORDER = ["full", "no_telemetry", "bs_k1_rc", "bs_k1_other", "no_metrics", "no_logs", "no_traces",
         "gap_180s", "metrics_only", "logs_only", "traces_only", "bs_k3_rc", "bs_k3_other", "gap_60s",
         "gap_300s", "ts_50", "ts_10", "ts_01"]
TRACE_CONDITIONS = {"no_traces", "traces_only", "ts_50", "ts_10", "ts_01"}
lock = threading.Lock()


def has_traces(view_dir: Path) -> bool:
    """True if the first case of a `full` view has any trace file (decided from file presence only)."""
    from rcaabst.io import MODALITY_KEYS, file_path, iter_cases
    for case in iter_cases(view_dir):
        task = json.loads((case / "task.json").read_text())
        return any(file_path(case, task, k) for k in MODALITY_KEYS["traces"])
    return False


def is_infra_failure(p: dict) -> bool:
    """A run that never reached the model: process error with no tool call and no cost."""
    u = p.get("usage") or {}
    return (str(p.get("stop_reason", "")).startswith(("exit_", "runner_error"))
            and not u.get("tool_calls") and not u.get("cost_usd"))


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_prompt(task, version=PROMPT_VERSION):
    from RCAEval.agent.prompt import full_prompt
    return full_prompt(task, "2") + "\n\n" + PROMPTS[version]


def build_command(claude, prompt, mcp_config, model):
    return [claude, "-p", prompt, "--tools", "", "--mcp-config", mcp_config, "--strict-mcp-config",
            "--allowedTools", "mcp__rcaabst", "--output-format", "json", "--no-session-persistence",
            "--model", model]


def parse_output(stdout):
    """Cost, tokens, turns and model ids from `claude -p --output-format json`."""
    try:
        out = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        return {"parse_error": True}
    u = out.get("usage") or {}
    res = {
        "cost_usd": out.get("total_cost_usd"),
        "turns": out.get("num_turns"),
        "is_error": out.get("is_error"),
        "subtype": out.get("subtype"),
        "model_ids": sorted((out.get("modelUsage") or {}).keys()),
    }
    if u:
        res["input_tokens"] = sum(int(u.get(k) or 0) for k in
                                  ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        res["output_tokens"] = int(u.get("output_tokens") or 0)
    return res


class Budget:
    def __init__(self, ledger: Path, cap: float):
        self.ledger, self.cap = ledger, cap
        self.costs = []
        if ledger.exists():
            self.costs = [json.loads(l)["cost_usd"] or 0.0 for l in open(ledger) if l.strip()]
        self.reserved = 0.0

    @property
    def spent(self):
        return float(sum(self.costs))

    def expected(self):
        recent = [c for c in self.costs[-20:] if c]
        return max(recent) if recent else 0.50  # conservative: the most expensive recent run

    def reserve(self):
        """Reserve the expected cost of one run; returns the amount, or None if it would break the cap."""
        with lock:
            amount = self.expected()
            if self.spent + self.reserved + amount > self.cap:
                return None
            self.reserved += amount
            return amount

    def record(self, entry: dict, reserved: float):
        with lock:
            self.reserved -= reserved
            self.costs.append(entry.get("cost_usd") or 0.0)
            with open(self.ledger, "a") as f:
                f.write(json.dumps(entry) + "\n")


def run_one(claude, model, case_dir: Path, record_dir: Path, timeout: int, prompt_version=PROMPT_VERSION) -> dict:
    task = json.loads((case_dir / "task.json").read_text())
    if record_dir.exists():
        if not (record_dir / "submission.json").exists() and any(record_dir.iterdir()):
            # keep a failed attempt for the audit trail instead of deleting it
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            record_dir.rename(record_dir.with_name(f"{record_dir.name}.failed-{stamp}"))
        else:
            shutil.rmtree(record_dir)
    record_dir.mkdir(parents=True)
    workdir = Path(tempfile.mkdtemp(prefix="rcaabst-"))
    mcp_config = workdir / ".mcp.json"
    mcp_config.write_text(json.dumps({"mcpServers": {"rcaabst": {
        "command": sys.executable,
        "args": [str(ROOT / "src" / "rcaabst" / "agent_mcp.py"), "--case", str(case_dir.resolve()),
                 "--record", str(record_dir.resolve())],
    }}}))
    cmd = build_command(claude, build_prompt(task, prompt_version), str(mcp_config), model)
    started = time.time()
    try:
        proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
        stop, stdout, stderr = (None if proc.returncode == 0 else f"exit_{proc.returncode}"), proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        stop = "timeout"
        stdout = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
    wall = round(time.time() - started, 2)
    shutil.rmtree(workdir, ignore_errors=True)
    (record_dir / "agent_stdout.json").write_text(stdout, encoding="utf-8")
    (record_dir / "agent_stderr.txt").write_text(stderr[-20000:], encoding="utf-8")
    calls = []
    if (record_dir / "calls.jsonl").exists():
        calls = [json.loads(l) for l in open(record_dir / "calls.jsonl", encoding="utf-8") if l.strip()]
    sub = None
    if (record_dir / "submission.json").exists():
        sub = json.loads((record_dir / "submission.json").read_text(encoding="utf-8"))
    if stop is None:
        stop = "submit" if sub else "no_submit"
    sub = sub or {}
    usage = {"wall_time_s": wall, "tool_calls": len(calls), **parse_output(stdout)}
    return {
        "case_id": task["case_id"],
        "ranks": sub.get("ranks", []),
        "confidence": sub.get("confidence"),
        "missing_evidence": sub.get("missing_evidence"),
        "reasoning": sub.get("reasoning"),
        "stop_reason": stop,
        "usage": usage,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tip", default="work/tip")
    ap.add_argument("--out", default="results/claude")
    ap.add_argument("--model", required=True, help="explicit model id, e.g. claude-sonnet-5-5")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--budget-usd", type=float, required=True, help="hard cap on TOTAL spend in the ledger")
    ap.add_argument("--tag", required=True, help="smoke | pilot | main ... (recorded with every run)")
    ap.add_argument("--pilot-file", default="configs/pilot_cases.json")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--pilot-only", action="store_true")
    g.add_argument("--exclude-pilot", action="store_true")
    ap.add_argument("--only-cases", default=None,
                    help="JSON case file (format of configs/pilot_cases.json): run only these cases, "
                         "e.g. configs/rep2_cases.json")
    ap.add_argument("--limit", type=int, default=None, help="max cases per dataset (smoke tests)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--prompt-version", choices=sorted(PROMPTS), default=PROMPT_VERSION,
                    help="abst-v1 (registered, default) | abst-v2-dc (exploratory dark-service check; results go "
                         "to a separate directory <model>__abst-v2-dc)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="re-run runs that never reached the model (exit/runner error, 0 tool calls, $0); "
                         "the failed record stays in the preds file and the summary keeps the latest record")
    args = ap.parse_args()

    claude = shutil.which("claude")
    if not claude:
        sys.exit("`claude` not found on PATH. Open a new terminal after installing Claude Code.")
    version = subprocess.run([claude, "--version"], capture_output=True, text=True).stdout.strip()
    unknown = set(args.conditions) - set(ORDER)
    if unknown:
        sys.exit(f"unknown conditions: {sorted(unknown)}")

    pilot = {}
    if args.pilot_only or args.exclude_pilot:
        pilot = json.loads(Path(args.pilot_file).read_text())["cases"]

    only = json.loads(Path(args.only_cases).read_text())["cases"] if args.only_cases else {}
    tip, out = Path(args.tip), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = Budget(out / "ledger.jsonl", args.budget_usd)
    print(f"Claude Code {version}; model {args.model}; spent so far ${budget.spent:.2f} of cap ${args.budget_usd:.2f}")

    # plan: rep -> dataset -> case -> condition (paired sets complete first)
    datasets = args.datasets or sorted(p.name for p in (tip / "full").iterdir() if (p / "manifest.json").exists())
    plan = []
    for rep in range(1, args.reps + 1):
        for ds in datasets:
            ids = json.loads((tip / "full" / ds / "manifest.json").read_text())["case_ids"]
            if args.pilot_only:
                ids = [c for c in ids if c in set(pilot.get(ds, []))]
            if args.exclude_pilot:
                ids = [c for c in ids if c not in set(pilot.get(ds, []))]
            if args.only_cases:
                keep = set(only.get(ds, []))
                ids = [c for c in ids if c in keep]
            if args.limit:
                ids = ids[: args.limit]
            conds = [c for c in ORDER if c in args.conditions]
            if not has_traces(tip / "full" / ds):
                skipped = [c for c in conds if c in TRACE_CONDITIONS]
                if skipped and rep == 1:
                    print(f"{ds}: no traces in the full view -> skipping {skipped} (not applicable)")
                conds = [c for c in conds if c not in TRACE_CONDITIONS]
            for cid in ids:
                for cond in conds:
                    plan.append((rep, ds, cid, cond))

    model_dir = out / args.model.replace("/", "_")
    if args.prompt_version != PROMPT_VERSION:  # never mix exploratory prompts with the registered runs
        model_dir = out / f"{args.model.replace('/', '_')}__{args.prompt_version}"
    print(f"prompt {args.prompt_version}; results -> {model_dir}")

    def pred_file(cond, ds, rep):
        return model_dir / cond / f"{ds}.rep{rep}.preds.jsonl"

    done = set()
    for rep, ds, cid, cond in plan:
        f = pred_file(cond, ds, rep)
        if f.exists() and (rep, ds, cond) not in done:
            for l in open(f, encoding="utf-8"):
                if l.strip():
                    rec = json.loads(l)
                    if args.retry_failed and is_infra_failure(rec):
                        continue
                    done.add((rep, ds, rec["case_id"], cond))
            done.add((rep, ds, cond))
    todo = [p for p in plan if p not in done]
    print(f"{len(plan)} planned runs, {len(plan) - len(todo)} already done, {len(todo)} to do")
    stop_flag = threading.Event()

    def work(item):
        rep, ds, cid, cond = item
        if stop_flag.is_set():
            return
        reserved = budget.reserve()
        if reserved is None:
            with lock:
                if not stop_flag.is_set():
                    print(f"BUDGET CAP REACHED: spent ${budget.spent:.2f} of ${args.budget_usd:.2f}; stopping.")
                stop_flag.set()
            return
        case_dir = tip / cond / ds / "cases" / cid
        rec = model_dir / "runs" / cond / ds / cid / f"rep{rep}"
        try:
            p = run_one(claude, args.model, case_dir, rec, args.timeout, args.prompt_version)
        except Exception as e:  # keep the batch alive; record the failure
            p = {"case_id": cid, "ranks": [], "confidence": None, "stop_reason": f"runner_error:{type(e).__name__}",
                 "usage": {}}
        p.update({"condition": cond, "dataset": ds, "rep": rep, "model_requested": args.model,
                  "prompt_version": args.prompt_version, "claude_code_version": version, "tag": args.tag, "utc": utc()})
        budget.record({"utc": p["utc"], "tag": args.tag, "model": args.model, "condition": cond, "dataset": ds,
                       "case_id": cid, "rep": rep, "cost_usd": p["usage"].get("cost_usd"),
                       "stop_reason": p["stop_reason"]}, reserved)
        f = pred_file(cond, ds, rep)
        with lock:
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(p) + "\n")
        u = p["usage"]
        cost = "n/a" if u.get("cost_usd") is None else f"${u['cost_usd']:.3f}"
        print(f"{cond:12s} {ds:7s} {cid} rep{rep}: {p['stop_reason']}, conf={p.get('confidence')}, "
              f"top={p['ranks'][:2]}, {u.get('tool_calls')} calls, {cost}, {u.get('wall_time_s')}s | "
              f"total ${budget.spent:.2f}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(work, todo))
    print(f"finished. total spent in ledger: ${budget.spent:.2f} (cap ${args.budget_usd:.2f})")


if __name__ == "__main__":
    main()
