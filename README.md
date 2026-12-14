# Knowing When Not to Diagnose — code, protocol and run records

Research code and records for the paper *Knowing When Not to Diagnose: Risk-Controlled Abstention for LLM-Agent
Root Cause Analysis under Incomplete Telemetry* (O. M. AbuAmra, A. M. Abuamra, M. Abuamra; submitted to
*Empirical Software Engineering*). Pre-registration: OSF https://osf.io/mjr8z (29 Nov 2026; Amendment 1, 8 Dec 2026).

**Status:** complete. The registered study (claude-sonnet-5-5), replication arm R1 (claude-haiku-5-5) and replication
arm R2 (Qwen3-8B on Kaggle) have been run and analysed. Every number in the paper comes from the scripts below.

## Contents

| Path | Purpose |
|---|---|
| `src/rcaabst/tip.py` | Telemetry Incompleteness Protocol (TIP): seeded degradation of RCAEval blind task views |
| `src/rcaabst/coverage.py` | Evidence-coverage features computed from the degraded view only |
| `src/rcaabst/baselines.py` | Largest-anomaly baseline, RCAEval's BARO, missing-tolerant multi-source BARO |
| `src/rcaabst/metrics.py` | AC@k, ECE, Brier, risk–coverage, AURC/E-AURC, answered-and-wrong rate |
| `src/rcaabst/conformal.py` | Conformal risk control, Learn-then-Test threshold, conformal service sets |
| `src/rcaabst/stats.py` | Paired bootstrap, exact McNemar, Cohen's h, Cliff's δ, Holm |
| `src/rcaabst/agent_mcp.py` | Read-only tool server used by the Claude Code agent |
| `configs/` | TIP condition registry (seed 2026), pilot/confirmatory/replication case lists |
| `scripts/01–06` | Data download (Zenodo 14590730), blind views, TIP, baselines, pilot selection |
| `scripts/07` | Claude Code agent runner (registered study, R1) |
| `scripts/08–16` | Summaries, confirmatory H1/H2, stability, leakage audit, H3/H4, C2+, descriptive, figures, prompt pilot |
| `scripts/17` | Open-weight agent runner (RCAEval ReAct loop + LiteLLM; R2) |
| `scripts/18–20` | View hashing, view subset builder, Kaggle bundle |
| `kaggle/` | Notebooks for R2: `u4_A_build_views_v2` (rebuild and hash-check views), `u4_B_agent_runs_v2` (Qwen3-8B runs) |
| `tests/` | Unit tests (synthetic RCAEval-style views; Monte-Carlo checks of the conformal guarantees) |
| `docs/DECISIONS_public.md` | Decision trail, including all deviations from the registration [see release note] |

Run records (agent submissions, tool-call logs, summaries, analysis outputs, figures) are archived separately on
Zenodo: [DOI — added at release].

## Requirements

* Python 3.13 (tested; 3.14 lacks a Windows wheel for `scikit-network`), about 16 GB RAM, ≥ 50 GB free disk.
* Registered study and R1: Claude Code CLI and a Claude account (agent runs cost USD 0.006–0.05 per diagnosis).
* R2: a Kaggle account (free GPU tier, 2 × Tesla T4); Ollama `qwen3:8b` (digest `500a1f06…2b8b41`).
* All statistical analyses run locally on a CPU at no cost.

## Reproduce

```bash
py -3.13 -m venv .venv && .venv\Scripts\activate         # Linux/macOS: python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q

# data and views
python scripts/01_download_data.py
python scripts/02_export_tasks.py
python scripts/03_apply_tip.py --tasks work/tasks --out work/tip

# registered study (Sonnet) — see the paper, §5.2, for all run commands
python scripts/08_summarize_claude.py --model claude-sonnet-5-5 --tag main --out results/claude/main_summary
python scripts/09_confirmatory_h1_h2.py --runs results/claude/main_summary/agent_runs.csv --out results/claude/confirmatory
python scripts/12_h3_h4.py --runs results/claude/main_summary/agent_runs.csv --out results/claude/h3_h4

# R1 (Haiku)
python scripts/08_summarize_claude.py --model claude-haiku-5-5 --tag main --out results/claude/haiku_main_summary
python scripts/09_confirmatory_h1_h2.py --runs results/claude/haiku_main_summary/agent_runs.csv --out results/claude/haiku_confirmatory
python scripts/12_h3_h4.py --runs results/claude/haiku_main_summary/agent_runs.csv --out results/claude/haiku_h3_h4

# R2 (Qwen3-8B): run kaggle/u4_A_build_views_v2 then kaggle/u4_B_agent_runs_v2, download results/openai_qwen3-8b, then
python scripts/08_summarize_claude.py --results results --model openai/qwen3-8b --tag u4-main --out results/u4/qwen_main_summary
python scripts/09_confirmatory_h1_h2.py --runs results/u4/qwen_main_summary/agent_runs.csv --out results/u4/qwen_confirmatory
```

To re-analyse without re-running any agent, download the Zenodo archive into `results/` and run only the
`08`/`09`/`12`–`15` commands.

## Leakage controls

1. Agents only see `work/tip/<condition>/<dataset>/`. Labels (`work/tasks/*.answers.jsonl`) and blinding masks
   (`work/tip/<condition>/*.masks.jsonl`) are outside every task view.
2. Degraded views keep the full candidate vocabulary, so a view never reveals which service was hidden.
3. Original views are never modified; randomness depends only on (seed, condition, case id).
4. R2 views were rebuilt on Kaggle and verified byte-identical to the PC views (SHA-256 per file, `scripts/18`).

## Data, licences and AI use

* Benchmark: RCAEval RE2/RE3, Zenodo 14590730 (https://doi.org/10.5281/zenodo.14590730); RCAEval code MIT,
  pinned commit 3c3e25f. Only public benchmark data is used; no proprietary or customer data.
* This code: MIT License (see `LICENSE`).
* The authors used Claude (Anthropic) as an assistant for writing and testing this code; all code was reviewed and
  run by the authors. Claude and Qwen models are also the objects of study.

## Citation

[Added after acceptance. Until then cite the OSF registration https://osf.io/mjr8z and the Zenodo archive.]
