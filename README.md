# Confident When the Cause Is Dark — code, protocol and run records

Research code and records for the paper *Confident When the Cause Is Dark: LLM-Agent Root Cause Analysis under Incomplete Telemetry and the Limits of Risk-Controlled Abstention* (O. M. AbuAmra, A. M. Abuamra, M. Abuamra; submitted to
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
| `scripts/21–23` | Post-hoc checks reported in the paper: condition mix, case-level LTT, ablations, case-level bootstrap of H4, calibrators, coverage separation, H2 heterogeneity, unstratified splits |
| `scripts/15c_figures_v2.py` | Figures of the paper |
| `kaggle/` | Notebooks for R2: `u4_A_build_views_v2` (rebuild and hash-check views), `u4_B_agent_runs_v2` (Qwen3-8B runs) |
| `tests/` | Unit tests (synthetic RCAEval-style views; Monte-Carlo checks of the conformal guarantees) |
| `docs/DECISIONS_public.md` | Decision trail, including all deviations from the registration [see release note] |

Run records (agent submissions, tool-call logs, summaries, analysis outputs, figures) are archived separately on
Zenodo: https://doi.org/10.5281/zenodo.25216189.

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

## Reproduce the paper's tables from the saved logs (no agent runs, no cost)

Reviewers can check every number without calling any model. All commands run on a CPU in minutes, from the
repository root with the virtual environment active.

1. Download the run-records archive from Zenodo (https://doi.org/10.5281/zenodo.25216189) and unzip it so that
   `results/claude/`, `results/baselines/` and `results/u4/` sit in the repository's `results/` folder.
   `SHA256SUMS.txt` in the archive lists a hash for every file.
2. Rebuild the answer keys from the public benchmark (needed by the analysis scripts; labels never enter an agent view):
   `python scripts/01_download_data.py` then `python scripts/02_export_tasks.py`.
3. Run the analyses below. Each script prints the reported values and writes CSV/JSON files to `--out`.

| Paper item | Command | Output to compare |
|---|---|---|
| Table 5 (agent outcomes, primary conditions) | `python scripts/08_summarize_claude.py --model claude-sonnet-5-5 --tag main --out results/claude/main_summary` | `agent_by_condition.csv` |
| H1/H2 tests (§6.2) | `python scripts/09_confirmatory_h1_h2.py --runs results/claude/main_summary/agent_runs.csv --out results/claude/confirmatory` | `h1_h2.json` |
| Tables 7, 8 (H3, AURC by condition) and Tables 10, 11 (H4, CRC by condition), H4b | `python scripts/12_h3_h4.py --runs results/claude/main_summary/agent_runs.csv --out results/claude/h3_h4` | `h3_summary.csv`, `h3_per_condition.csv`, `h4_summary.csv`, `h4_by_condition.csv`, `h4b_loso.csv` |
| Table 10, case-level 95% intervals; Table 9 (ablation) | `python scripts/22_review_checks.py --out results/claude/review_checks` | `m02_case_bootstrap_h4.csv`, `m07_ablations.csv` |
| Table 12 (condition mix), case-level LTT | `python scripts/21_revision_posthoc.py --out results/claude/revision_posthoc` | `a_condition_mix.csv`, `b_ltt_case_level.csv` |
| Table 9b, unstratified H4, Supplementary Table S6 | `python scripts/23_review3_checks.py --out results/claude/review3_checks` | files in `review3_checks/` |
| Table 15 (R1, Haiku) | the R1 `08`, `09`, `12` commands above, then `python scripts/22_review_checks.py --runs results/claude/haiku_main_summary/agent_runs.csv --out results/claude/review_checks_r1` | `haiku_confirmatory/`, `haiku_h3_h4/`, `review_checks_r1/` |
| Table 16 (R2, Qwen3-8B) | the R2 `08` and `09` commands above | `results/u4/qwen_confirmatory/` |
| Figures | `python scripts/15c_figures_v2.py` | `results/figures_v2/` |

Seeds are fixed (2026 + split index). `python scripts/24_check_reproduction.py` re-runs the analyses behind Tables 5, 7, 8, 10, 11 and 15 into `results/repro_check/` and compares every output file with the archived one (PASS/FAIL per file).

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
