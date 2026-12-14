"""MCP server for the agent: RCAEval's read-only case tools + a submit that asks for confidence.

Identical to RCAEval's ``rcaeval-agent mcp`` (same tools, same outputs, same call log)
except that ``submit`` additionally requires

* ``confidence``        integer 0-100: the agent's probability that its FIRST-ranked
                        candidate is the true root cause (verbalised confidence, RQ2);
* ``missing_evidence``  optional list of strings: telemetry the agent wanted but could
                        not see (used descriptively; never scored).

Run (normally started by scripts/07_run_claude.py, not by hand):
    python src/rcaabst/agent_mcp.py --case <case_dir> --record <record_dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RCAEval.agent import mcp_server  # noqa: E402
from RCAEval.agent import toolkit as tk  # noqa: E402

SUBMIT_SCHEMA = {
    "type": "object",
    "properties": {
        "ranks": {"type": "array", "items": {"type": "string"}},
        "confidence": {
            "type": "integer", "minimum": 0, "maximum": 100,
            "description": "Your probability (0-100) that your FIRST-ranked candidate's service is the true "
                           "root cause.",
        },
        "missing_evidence": {
            "type": "array", "items": {"type": "string"},
            "description": "Telemetry you needed but could not see (empty if none).",
        },
        "reasoning": {"type": "string", "description": "One or two sentences on the evidence."},
    },
    "required": ["ranks", "confidence"],
}


def patch_submit_schema() -> None:
    """Replace the submit schema in place, so every module holding TOOLS sees it."""
    for t in tk.TOOLS:
        if t["name"] == "submit":
            t["parameters"] = SUBMIT_SCHEMA
            t["description"] += " Also give your confidence (0-100) in the first-ranked candidate."


class AbstToolkit(tk.CaseToolkit):
    def submit(self, ranks, confidence=None, missing_evidence=None, reasoning=None):
        if confidence is None:
            raise tk.ToolError("confidence (0-100) is required")
        try:
            c = int(round(float(confidence)))
        except (TypeError, ValueError):
            raise tk.ToolError("confidence must be a number from 0 to 100")
        if not 0 <= c <= 100:
            raise tk.ToolError("confidence must be between 0 and 100")
        if missing_evidence is not None and not (
                isinstance(missing_evidence, list) and all(isinstance(m, str) for m in missing_evidence)):
            raise tk.ToolError("missing_evidence must be a list of strings")
        result = super().submit(ranks, reasoning=reasoning)
        self.submission.update({"confidence": c, "missing_evidence": list(missing_evidence or [])})
        return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--record", required=True)
    args = ap.parse_args()
    patch_submit_schema()
    mcp_server.CaseToolkit = AbstToolkit
    mcp_server.serve(args.case, args.record)


if __name__ == "__main__":
    main()
