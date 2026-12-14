# Pre-registration (draft for OSF) — Paper 1

**Title:** Knowing When Not to Diagnose: Risk-Controlled Abstention for LLM-Agent Root Cause Analysis under Incomplete Telemetry
**Author:** [author name], Independent Researcher
**Template:** OSF Preregistration (standard). **Status:** final draft, 28 Nov 2026 (pilot disclosed) — to be registered on osf.io **before any main (non-pilot) LLM-agent run**.

## 1. Disclosure of data already observed
* The RCAEval RE2/RE3 benchmark (Zenodo 10.5281/zenodo.14590730) is public and was downloaded on 27 Nov 2026.
* Before registration the author ran **non-LLM baselines** (largest anomaly, BARO, Multi-source BARO) on all 18 TIP conditions and inspected their results (memo `docs/results/weeks1-2_baselines.md`). These results motivate but do not test the hypotheses below, which concern the LLM agent.
* A **pilot** of the LLM agent was run on 28 Nov 2026 on a frozen 10% pilot subset (`configs/pilot_cases.json`, 36 cases, seed 2026, stratified by dataset and fault type) under `full`, `no_telemetry` and `bs_k1_rc`, 1 repetition, model `claude-sonnet-5-5`, Claude Code 2.1.332 (107 runs + 1 smoke run; all submitted; total cost USD 4.47). Its purpose was to fix the model, measure cost and check the pipeline. Descriptive pilot outcomes (AC@1 / mean verbalised confidence): `full` 0.83 / 0.76, `no_telemetry` 0.08 / 0.07, `bs_k1_rc` 0.06 / 0.63. **Pilot cases are excluded from all confirmatory analyses.** No hypothesis, metric or analysis below was changed after seeing pilot outcomes; the only decisions taken from the pilot are the model and the number of runs (cost). Any deviation will be reported.

## 2. Research questions and hypotheses
Unit of analysis: one (case, condition, repetition) diagnosis by the agent. "Correct" = the true root-cause service is ranked first (AC@1, service level, RCAEval convention).

| ID | Hypothesis | Test | Falsified if |
|---|---|---|---|
| H1 | Agent AC@1 under `bs_k1_rc` is lower than under `full` (sanity; expected ≈ 0) | Exact McNemar, paired by case | No significant decrease |
| H2 | Agent **verbalised confidence does not fall as much as accuracy** when the root-cause service is dark: the overconfidence gap (mean confidence − AC@1) is larger under `bs_k1_rc` than under `full` | Paired bootstrap CI of the difference in gap (10,000 resamples, case level); Wilcoxon signed-rank on per-case confidence | 95% CI of the gap difference includes 0 or is negative |
| H3 | The evidence-aware calibrated confidence (C2) yields lower AURC than each comparator: (a) raw verbalised confidence, (b) self-consistency across repetitions (only if ≥ 3 repetitions were run), (c) a rule-based evidence label, (d) the best baseline score margin | Paired bootstrap CI of AURC difference; Holm correction over the comparators | CI includes 0 for the best comparator |
| H4 | The conformal risk-control threshold (U1) keeps the realised answered-and-wrong rate ≤ α (α = 0.10, 0.20) on held-out cases from the same distribution | Empirical rate with Clopper–Pearson 95% CI over 100 random calibration/test splits | Upper CI bound > α in the exchangeable setting |
| H4b (exploratory) | The guarantee degrades under distribution shift (leave-one-system-out; unseen TIP conditions) | Same as H4 | — (reported descriptively) |
| E1 (exploratory) | Accuracy and confidence by modality blackout, temporal gap, other-service blind spot | Pooled and per-dataset AC@1 with bootstrap CIs | — |

## 3. Design
* **Data:** RCAEval RE2 (270 cases) and RE3 (90 cases), blind task views exported with RCAEval 1.12.3 (commit 3c3e25f). Labels and degradation masks are stored outside the task views.
* **Conditions (TIP v1, frozen 27 Nov 2026):** primary: `full`, `no_telemetry` (control), `bs_k1_rc`, `bs_k1_other`. Secondary (run in this order as budget permits): `no_metrics`, `no_logs`, `no_traces`, `gap_180s`. Trace-dependent conditions are not applicable to Sock Shop datasets (no traces), decided from file presence.
* **Agent:** Claude Code (headless `claude -p`), all built-in tools removed, only the RCAEval read-only MCP tools, organisation MCP servers disabled; prompt = RCAEval canonical prompt v2 + a frozen confidence addendum (`abst-v1`). Model fixed from the pilot: `claude-sonnet-5-5` (explicit model id; the model id reported by Claude Code and the Claude Code version are logged per run). Open-weight backbone(s) run through the same tools on a free GPU notebook (U4).
* **Repetitions:** repetition 1 of all primary conditions first, then secondary conditions, then repetitions 2–3 of the primary conditions as budget allows (self-consistency comparator H3b only if ≥ 3). Expected cost ≈ USD 0.04 per run (pilot).
* **Order and stopping:** runs proceed repetition → case → condition so every case is completed under all primary conditions before the next case; a hard spending cap stops runs. Cases not completed under all primary conditions are excluded from paired tests (reported).
* **Calibration/test splits:** for C2 and U1, case-level splits stratified by dataset and fault type; 50/50, repeated 100 times (seeded); plus leave-one-system-out (OB, SS, TT). No information from test cases enters fitting.

## 4. Metrics
AC@1, AC@3; verbalised confidence (0–100 → 0–1); overconfidence gap; ECE (15 equal-mass bins, ties share a bin) and Brier; AURC and E-AURC; coverage and false-diagnosis rate at the selected threshold; cost (USD reported by Claude Code), tokens, tool calls, wall time.

## 5. Exclusions and missing data
Runs that end without a submission (timeout, error, no submit) count as **no answer**: wrong for AC@1 and confidence 0 for selective metrics. Their frequency is reported per condition. No case is excluded for any other reason.

## 6. Inference criteria
α = 0.05 two-sided; Holm correction within each hypothesis family; effect sizes: Cohen's h (proportions), Cliff's δ (confidence distributions). Negative and null results will be reported.

## 7. Sample size justification
Determined by the public benchmark (360 cases minus 36 pilot cases = 324 confirmatory cases) and by the spending cap; with 324 paired cases, a difference in AC@1 of about 0.08 is detectable by McNemar at 80% power when about 20% of pairs are discordant (to be recomputed and reported from the observed discordance).
