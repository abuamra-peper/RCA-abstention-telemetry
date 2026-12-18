> Public copy of the project decision log, generated from the internal log. Entries about the third-party Claude licence and account administration are replaced by the disclosure used in the paper, and one step of the reasoning-text audit is summarised. All scientific decisions and all deviations from the OSF registration are kept unchanged.

# Decision and configuration audit trail — Paper 1

| Date | Decision | By | Rationale / effect |
|---|---|---|---|
| 2026-11-27 | Title: *Knowing When Not to Diagnose: Confidence-Aware Agentic Root Cause Analysis for Cloud-Native Microservices under Incomplete Telemetry* | Author | Scope matches the microservice benchmarks; infrastructure-layer claims excluded |
| 2026-11-27 | Scope: cloud-native microservices (application layer) | Author | Implied by title |
| 2026-11-27 | Primary data: RCAEval RE2 (270 cases) + RE3 (90), Zenodo record 14590730 | Researcher | Only public multi-source (metrics+logs+traces) RCA benchmark with reproducible baselines |
| 2026-11-27 | Pin RCAEval to commit 3c3e25f (v1.12.3) | Researcher | Its blind-task exporter, toolkit and trace-series derivation are part of our pipeline |
| 2026-11-27 | Build TIP on top of RCAEval's blind task views (`rcaeval-agent export`) | Researcher | Anonymised case ids, labels kept outside the view, same predictions format as RCAEval's scorer; our results stay comparable with other RCAEval agent work |
| 2026-11-27 | TIP v1 frozen: 18 conditions (`configs/tip_conditions.yaml`), seed 2026 | Researcher | Defined before any data was downloaded or any model run |
| 2026-11-27 | Candidate vocabulary unchanged across conditions | Researcher | Prevents the degraded view from revealing the blinded service |
| 2026-11-27 | Trace series recomputed in all conditions (incl. `full`) | Researcher | Avoids confounding recomputation with degradation |
| 2026-11-27 | ECE: 15 equal-mass bins assigned by value (ties share a bin); uniform-bin ECE reported as secondary | Researcher | A unit test showed that index-based equal-mass binning inflates ECE when confidences are tied, which is typical of verbalised LLM confidence |
| 2026-11-27 | LLM access route: **both** — a closed model (Claude, via the author's existing access) and a local/free open-weight model | Author | Two backbones strengthen reproducibility (RQ-level results must hold on the open-weight model); exact model ids and inference settings are logged per run |
| 2026-11-27 | Closed-model access (disclosure as in the paper): the Claude agent runs (pilots, main study, repetition 2, dark-service pilot, R1) ran on the authors' personal computers using a Claude Code licence made available to one of the authors by a third party, with written permission for this use. No employer or customer data, funding or other support was used. Any later Claude run uses the author's personal subscription. | Author | — |
| 2026-11-27 | Affiliation: **Independent Researcher** (no institutional affiliation, no funding) | Author | Requires a personal e-mail and ORCID on the manuscript |
| 2026-11-27 | Research is personal and unrelated to the author's employment; motivation: self-development | Author | Recorded for the ethics/competing-interests declaration (no conflict of interest) |
| 2026-11-27 | Compute: author's **personal computer** (Intel Core i7, CPU; GPU, RAM and disk to be confirmed) | Author | Weeks 1–2 (data, TIP, statistical baselines) run on CPU. A CPU cannot run thousands of agent trajectories with an open-weight model in reasonable time; proposed: open-weight runs on a free GPU notebook tier (e.g. Kaggle), quota verified at execution time |
| 2026-11-27 | Publication target: **Q1 journal** (no acceptance can be guaranteed) | Author | See Paper1/04_Q1_Publication_Strategy.md |
| 2026-11-27 | **Upgrades U1–U6 approved**: conformal risk control (U1), external benchmark with real incompleteness (U2), LM-PACE-style replication (U3), 3 backbones x 3 repetitions (U4), OSF pre-registration before any LLM run (U5), Zenodo replication package (U6) | Author | Timeline ~11 weeks; closed-model spending still requires a separate costed approval |
| 2026-11-27 | Title rev. 2: *Knowing When Not to Diagnose: Risk-Controlled Abstention for LLM-Agent Root Cause Analysis under Incomplete Telemetry* | Author | Names the U1 contribution; scope unchanged |
| 2026-11-27 | U1 implemented: CRC threshold (marginal bound on answered-and-wrong rate), Learn-then-Test selective threshold (P(selective risk <= alpha) >= 1-delta), split-conformal service sets | Researcher | Monte-Carlo tests confirm the guarantees on exchangeable synthetic data. LTT skips thresholds answering fewer than ceil(log delta / log(1-alpha)) cases (data-independent), otherwise the fixed sequence stops at once |
| 2026-11-27 | Closed-model access: author's **personal Claude subscription** (plan tier to be confirmed) | Author | Verified 27 Nov 2026 (support.claude.com): a subscription does not include API access, except that Max/Ultra/Team include monthly API credits; Claude Code is included with Pro/Max under 5-hour and weekly limits shared with claude.ai. RCAEval's `claude-code` preset uses `--bare` + `ANTHROPIC_API_KEY`, so a subscription-only route needs our own `claude -p` runner (isolated working directory, no CLAUDE.md/memory/hooks, exact model id logged). Usage limits cap the number of closed-model trajectories; the closed-model condition subset is sized after the pilot |
| 2026-11-27 | Replaced RCAEval's downloaders with a resumable one (HTTP Range, timeouts, retries, Zenodo MD5 check, atomic extraction) | Researcher | Author's RE2-TT download stalled at 85%: RCAEval's downloader has no timeout or resume, and extracts in place (a partial extraction would later be skipped as complete). Layout unchanged; tested against a local server with a dropped connection |
| 2026-11-28 | **Sanity gate caught a pipeline bug**: first RE2-OB run gave BARO AC@1 = 0.356 vs 0.744 for the trivial baseline. Cause: `baro()` was called without `dataset=`, so RCAEval's `preprocess` kept the `time` column, which then ranked as an anomaly. Fixed to call BARO exactly as RCAEval's `baro_agent.py`/`main.py` do; regression test added | Researcher | All BARO numbers from the 2026-11-28 01:37 run are invalid and are discarded; largest-anomaly numbers from that run are unaffected but are recomputed anyway |
| 2026-11-28 | Added Multi-source BARO (`mmbaro`) as third baseline, re-implemented to skip absent modalities; equality with RCAEval's `mmbaro` on complete data is unit-tested | Researcher | Metric-only baselines cannot react to log/trace blackouts, so a multi-source baseline is required for RQ1 |
| 2026-11-28 | Preliminary observation (RE2-OB only, trivial baseline, not a finding): with the root-cause service blinded (`bs_k1_rc`) AC@1 = 0 while mean score-margin confidence stays high (ECE 0.61) | Researcher | Consistent with problem P2 (confidence does not track lost evidence); to be tested formally on all datasets and with the LLM agent |
| 2026-11-28 | **Pre-specified analysis rule (set before any valid result was seen):** RE2-SS has no traces (`traces.csv`/`tracets_*` absent in the exported view; RCAEval likewise ignores traces for Sock Shop). For any dataset without traces, trace-dependent conditions are *not applicable* and excluded from RQ1–RQ3 comparisons: `no_traces` and `ts_*` (identical to `full`) and `traces_only` (identical to `no_telemetry`). Applicability is decided from file presence in the task view, never from results. RE3 subsets to be checked the same way | Researcher | Prevents degenerate conditions from diluting or inflating modality effects |
| 2026-11-28 | `mmbaro` crashed on a temporal-gap case whose post-fault metric window was empty (IndexError in RCAEval `drop_constant`). Fixed: empty windows are skipped; the runner now records per-case method errors (`n_errors`) instead of stopping, and resumes from an existing summary.csv | Researcher | No result changes for cases that did not crash; regression test added |
| 2026-11-28 | Weeks 1–2 baseline run complete on all 108 views (324 method x view rows; 2 caught BARO errors in re2-ob/gap_300s). Sanity gate: BARO Avg@5 on RE2-TT `full` = 0.800, matching the 0.8 average RCAEval reports for BARO on Train Ticket; low BARO AC@1 on OB/SS is consistent with RCAEval's own note that BARO scores 0.00 on sampled RE2-OB cases | Researcher | Gate passed for TT; OB/SS checked further via the top-1 distractor table (05_analyze_baselines.py) |
| 2026-11-28 | **Weeks 1–2 gate passed.** Results memo: docs/results/weeks1-2_baselines.md. Week-3 go/no-go reference = largest-anomaly pooled AC@1 0.614 on `full`. Baseline results were observed before pre-registration and will be disclosed in it | Researcher | Next: agent, pilot subset (excluded from reported results), cost measurement, OSF registration |
| 2026-11-28 | Local machine: Intel Core i7, 16 GB RAM, no GPU | Author | Open-weight models will NOT run locally (CPU inference of a 7–8B model is far too slow for thousands of agent trajectories); open-weight runs go to a free GPU notebook (Kaggle), quota verified at execution time. Local machine keeps data preparation, baselines, analysis and the closed-model client |
| 2026-11-28 | **Agent harness (week 3) built and tested.** `src/rcaabst/agent_mcp.py`: RCAEval's read-only MCP tools with a `submit` that requires `confidence` (0–100, probability the first-ranked service is correct) and optional `missing_evidence`. `scripts/07_run_claude.py`: headless `claude -p` without `--bare` (subscription login), `--tools ""`, `--strict-mcp-config` (org MCP servers excluded), explicit `--model`, empty temp working dir, hard spending cap over a persistent ledger, resume, order repetition→case→condition. Prompt `abst-v1` = RCAEval prompt v2 + frozen confidence addendum. End-to-end test with a mock MCP client: submit without confidence rejected, cost/model id captured, cap stops runs, pilot cases excluded, resume works | Researcher | — |
| 2026-11-28 | `scripts/06_select_pilot.py`: pilot = 10% per dataset, stratified by fault type, seed 2026 (36 cases); excluded from confirmatory analyses | Researcher | — |
| 2026-11-28 | Author's timeline: use the November credit balance (resets 1 Dec) in the next 3 days. Plan: day 1 smoke + pilot; OSF registration of `docs/preregistration_draft.md` before any main run; days 2–3 main runs within a cap set by the author | Author | Pre-registration must precede main runs (U5) |
| 2026-11-28 | **Research spending cap for 28–30 Nov 2026: USD 120** of the November Claude Code credits. Enforced by `--budget-usd 120` on every `07_run_claude.py` command (cap is over the whole ledger). December cap to be decided separately | Author | Ledger total must never exceed 120 before 1 Dec |

## D-pilot (28 Nov 2026) — LLM-agent pilot and model choice
* Pilot: 36 pilot cases × {full, no_telemetry, bs_k1_rc} × 1 rep, `claude-sonnet-5-5`, Claude Code 2.1.332, prompt abst-v1, `--workers 3`. 107 pilot runs (+1 smoke run on re2-ob-0008/full, tag `smoke`), 100% submitted, no timeouts/errors. Ledger total USD 4.47.
* Descriptive (pilot, not confirmatory): full AC@1 0.829 / conf 0.763 / ECE 0.125 / cost 0.042; no_telemetry 0.083 / 0.066 / 0.024 / 0.032; bs_k1_rc 0.056 / 0.626 / 0.570 / 0.050.
* Observation: the agent recognises *visible* absence (no telemetry → confidence ≈ 0.07) but not *invisible* absence (root-cause service dark → confidence 0.63 while AC@1 ≈ 0.06). Consistent with H2 direction; confirmation only from main runs.
* Decision: model fixed to `claude-sonnet-5-5`; no change to prompt, tools, hypotheses or metrics. Pre-registration updated with pilot disclosure. Main-run order: rep 1 primary → secondary → reps 2–3 (December credits).
* New script `scripts/08_summarize_claude.py` (per-condition/dataset summary; no-submission = wrong, confidence 0).

## D-osf (29 Nov 2026) — OSF registration details added at registration time (before any main run)
* The OSF form (new OSF Preregistration template) required more detail than the draft. Added, before any confirmatory run:
  - C2 specification: L2-regularised logistic regression (Platt-type, standardised inputs, C = 1.0) on verbalised confidence, view-only evidence-coverage features (src/rcaabst/coverage.py), agreement of agent top-1 with largest-anomaly top-1, and self-consistency only with >= 3 repetitions; isotonic as sensitivity; fitted on the calibration half only.
  - Rule-based evidence label comparator: number of available modalities (0-3), ties broken by post-fault metric coverage.
  - H4: LTT fixed-sequence threshold (delta = 0.05) reported alongside CRC; Holm over the two alpha levels.
  - Foreknowledge level chosen: "Authors have observed the data, but have not performed the proposed analyses" (conservative, given baselines and pilot).
  - Study type: Simulation study; causal intention: direct (within-case manipulation); embargo 6 months.
* The OSF form text (docs/osf_form_fields.md + chat) is authoritative where it is more specific than docs/preregistration_draft.md.
* Registered on OSF 29 Nov 2026, 01:19 (Asia/Riyadh): registration id `mjr8z` (https://osf.io/mjr8z), template OSF Preregistration, embargo until ~29 May 2027, no attached files (OSF rejected an unregistered attachment; all content is in the form text). Status at submission: pending embargo approval by the author (email). Main runs start after submission.

## D-main1 (29 Nov 2026) — main runs rep 1 completed; H1 and H2 tested as registered
* 1,296 runs (324 cases × full, no_telemetry, bs_k1_rc, bs_k1_other), 100% submitted, USD 53.71. Ledger USD 58.19.
* H1 supported (McNemar p = 3.5e-74, Cohen's h −1.72). H2 supported (gap difference 0.599, 95% CI [0.552, 0.646]; Wilcoxon p = 3.3e-23; Cliff's δ −0.47). Memo: docs/results/main_rep1_h1_h2.md.
* New script scripts/09_confirmatory_h1_h2.py implements exactly the registered H1/H2 tests (no change from the registration).
* Follow-ups flagged before interpretation: leakage check of bs_k1_rc views for re3-ob (AC@1 0.593); label-prior check for no_telemetry AC@1 0.148.

## D-main2 (29 Nov–1 Dec 2026) — secondary conditions; infrastructure failures; deviation
* Secondary run (no_metrics, no_logs, no_traces, gap_180s; rep 1; 324 cases): 1,228 runs submitted; 68 runs (17 re3-tt cases × 4 conditions, the last runs of the batch) ended `exit_1` after ~10 s with **0 tool calls and USD 0** — the model was never reached (most likely the seat's usage limit at the end of the billing month; to be confirmed from agent_stderr.txt). Ledger USD 111.22.
* **Deviation from the registration (reported in the paper):** the registration counts runs without a submission as "no answer". That rule targets agent behaviour (timeouts, no submit). Runs that never reached the model are infrastructure failures, not agent outcomes, so they are **re-run** (`--retry-failed`) with the same model, prompt and tools; the failed records stay in the preds files and the failed run directories are kept (`rep1.failed-<UTC>`); summaries keep the latest record. Both counts (with failures as no answer, and with re-runs) will be reported.
* Runner fix: trace-dependent conditions are now skipped at planning time for datasets with no traces in the full view (Sock Shop). The 108 Sock Shop `no_traces` runs already made (≈USD 4) are dropped as not applicable in scripts/08 (pre-registered rule); they are kept on disk.
* **December budget (author decision, 1 Dec 2026):** USD 100 of the December Claude Code credits for Paper 1. Ledger is cumulative (USD 111.22 at 1 Dec), so every December command uses `--budget-usd 211`. Planned use: retry of the 68 infrastructure failures (≈USD 3), then repetitions 2 and 3 of the four primary conditions (`--reps 3`; ≈USD 54 per repetition). Repetition 3 will stop at the cap (≈80% of cases); per the registration, self-consistency (H3b) uses only cases with 3 completed repetitions, and the number is reported.
* **Repetition plan revised (author decision, 1 Dec 2026, option B):** repetition 2 only for `full` and `bs_k1_rc` (324 cases each, ≈USD 29), command cap `--budget-usd 145`. Purpose: run-to-run stability of the H1/H2 effect (LLM nondeterminism). Repetition 3 is not run for now, so the self-consistency comparator H3b (registered as "only if ≥ 3 repetitions") is **not applicable** and will be reported as such. This stays within the registered wording ("repetitions 2–3 of the primary conditions as budget allows") and is listed as a budget-driven choice in the paper. The remaining December research budget (≈USD 68) is kept for a second model (e.g. Haiku 5.5, cost to be measured on a small test) and/or the external benchmark (U2).
* **Repetition plan revised again (author decision, 1 Dec 2026, option B½ — supersedes option B before any repetition-2 result was inspected):** repetition 2 for `full` and `bs_k1_rc` on a **50% stratified random subset** of the 324 confirmatory cases, drawn with `scripts/06_select_pilot.py --fraction 0.5 --exclude configs/pilot_cases.json` (seed 2026, stratified by dataset and fault type; expected 165 cases: 41 per RE2 dataset, 14 per RE3 dataset), frozen in `configs/rep2_cases.json`. ≈330 runs, ≈USD 15; command cap `--budget-usd 132`. Purpose unchanged: run-to-run stability (agreement of top-1 service between repetitions, test–retest of confidence, H1/H2 statistics recomputed on repetition 2). With ~165 cases, an agreement rate is estimated within about ±4–5 percentage points (95% CI). Any repetition-2 runs made under option B for cases outside the subset are kept and reported in the supplement only. Remaining December research budget ≈USD 82.

## D-ms1 (1 Dec 2026) — Manuscript draft v0.1, Sections 1–2
* `docs/manuscript/01_introduction_related_work.md`: Introduction and Related Work, written only from verified Phase One references (tags kept) and the rep-1 confirmatory results; H3/H4 and secondary-condition statements marked [PENDING]. No result not yet computed is stated.
* Repetition 2 (option B½) completed 1 Dec 2026: 330 runs (165 cases × full, bs_k1_rc), ledger USD 129.47 (rep 2 ≈ USD 15.3). December research spend so far ≈ USD 18.3 of 100.
* scripts/08 now summarises per (condition, repetition) and records the top-1 service; new scripts/10_stability.py (secondary, descriptive): rep 1 vs rep 2 agreement, kappa, McNemar, confidence test–retest, and H1/H2 contrast recomputed on the subset for both repetitions.
* Stability results (1 Dec): H2 effect replicates in repetition 2 (gap difference 0.606 [0.542, 0.670] vs 0.591 [0.524, 0.658] for repetition 1 on the same 165 cases); no systematic rep-to-rep shift. Memo docs/results/rep2_stability.md.
* Two secondary runs with `exit_1` after tool calls/cost (model reached) are agent-level failures → counted as no answer per registration; not retried (`--retry-failed` correctly skipped them).
* Follow-up (1 Dec): no_telemetry above-chance accuracy explained by a constant per-system default guess (no contamination evidence). New script scripts/11_check_blindspot_leakage.py audits bs_k1_rc views for direct (bug) vs indirect (legitimate) visibility of the blinded service, before any interpretation of re3-ob.
* re3-ob explained (1 Dec): TIP masking verified correct (0/360 direct visibility); correct blind-spot diagnoses use legitimate caller-side evidence; wrong ones show premature closure on redis_diskio with empty missing_evidence and fewer tool calls. Added run-level exploratory features to scripts/08 (`n_missing_evidence`, `missing_mentions_top1`). They are NOT added to the registered C2; an exploratory "C2+" may be reported separately and labelled as such.

## D-h3h4 (2 Dec 2026) — operational details for H3/H4, fixed BEFORE running on real data
Script: scripts/12_h3_h4.py (tested on synthetic data only). Where the registration (OSF mjr8z) left details open:
* **Data:** repetition 1, the four primary conditions pooled (secondary conditions = sensitivity run with `--conditions` incl. all 8). Unit of exchangeability = case; all runs of a case in the same split.
* **C2 inputs** exactly as registered: verbalised confidence, view-only coverage features (10 features from coverage.py), agreement with the best non-LLM baseline's top-1. "Best baseline" = highest AC@1 under `full` on the 324 confirmatory cases (computed by the script; expected largest_anomaly). Self-consistency (H3b) not applicable (< 3 repetitions).
* **Rule label (c):** n_modalities + 0.5 × post_fault_metric_coverage.
* **AURC:** tie-aware (exact expectation under random ordering of tied scores), because raw confidence and the rule label have many ties.
* **H3 CI/p:** case-level bootstrap (2,000 resamples, seed 2026) of the split-averaged AURC difference; two-sided bootstrap p; Holm over the 3 applicable comparators; decision on the comparator with the lowest mean AURC.
* **Isotonic sensitivity:** isotonic recalibration of C2 fitted on the calibration half (affects ECE only).
* **H4 primary score:** C2 fitted on half A of the calibration cases; CRC on half B with per-case loss (mean over the case's runs of answered-and-wrong), so the score is independent of the CRC calibration data. Secondary: CRC on raw verbalised confidence with the whole calibration half. LTT (δ = 0.05) reported at run level.
* **H4 CI:** Clopper–Pearson on counts pooled over the 100 splits (literal reading of the registration); because splits overlap this CI is optimistic, so the CI with one split's n and the share of splits above α are reported too. CRC bounds the expected rate; single splits may exceed α.
* **H4b:** leave-one-system-out (OB, SS, TT), same C2-A / CRC-B construction.
* **Exploratory C2+ (not registered):** C2 inputs + log(1+n_missing_evidence), missing_mentions_top1, log(1+tool_calls); reported only as AURC(C2+) − AURC(C2) with bootstrap CI, labelled exploratory.

## D-h3h4-run (2 Dec 2026) — H3/H4 run on real data (v1.0)
* scripts/12_h3_h4.py v1.0, 4 primary conditions, 100 splits, 2,000 bootstrap resamples; output `results/claude/h3_h4` (6 files). Best baseline = largest_anomaly. H3 supported; H4 supported under the D-h3h4 reading, with the one-split caveat. Memo `Paper1/10_Main_Results_H3_H4.md` (v0.2, verified against the CSVs).

## D-h3h4-v1.1 (2 Dec 2026) — descriptive additions to scripts/12, after the v1.0 run
* Added, after the v1.0 results were seen, **descriptive/exploratory outputs only**: E-AURC per score (registered metric that v1.0 did not write); AURC/E-AURC within each condition and AURC(C2) − AURC(raw) per condition with the same case-level bootstrap weights; standardised C2 coefficients per split; registered CRC thresholds broken down by condition; H4b leave-one-condition-out (unseen TIP condition, named in the registered H4b but not implemented in v1.0: same A/B/test cases, held-out condition removed from A and B, only that condition tested); case-level bootstrap CIs for H4b LOSO (seeds 30000/30001); option `--no-condition-boot`.
* No registered computation changed. The six v1.0 output files are written unchanged and no v1.0 random stream is consumed differently; on synthetic data they were byte-identical between v1.0 and v1.1 (checked 2 Dec 2026).
* **Hash check on real data (2 Dec 2026):** h3_summary.csv, h3_per_split.csv, h4_summary.csv, h4_per_split.csv, h4b_loso.csv, h3_h4_decision.json — SHA-256 of `results/claude/h3_h4` equals `results/claude/h3_h4_v1.0` for all six files (True ×6).
* Leave-one-condition-out is reported as a deviation in implementation scope (descriptive analysis that the registration named), not as a new test.

## D-c2plus (2 Dec 2026) — exploratory C2+ check (not registered)
* scripts/13_c2plus_exploratory.py v1.0, written after the v1.1 results were seen. Imports splits, A/B split, C2 and CRC from scripts/12_h3_h4.py v1.1; registered outputs untouched. 100 splits, 2,000 case-level bootstrap resamples, seed 2026 (same weights as the registered H3 bootstrap). p-values unadjusted; all results hypothesis-generating (C2+ features were chosen after seeing repetition-1 data).
* Parts: per-condition AURC contrasts (C2+ vs raw, C2+ vs C2, C2 vs raw) with CIs; mechanism table (hit@1 by missing_mentions_top1); single-feature ablation; in-distribution CRC by condition (C2+ vs C2); leave-one-condition-out for C2+; repetition-2 check (rep-1 models and thresholds applied to rep-2 runs of the test cases of each split; best baseline fixed to the rep-1 choice, largest_anomaly).
* Reproduction checks against v1.1 all True (meta.json). Output: `results/claude/c2plus_exploratory` (PC run, 2 Dec 2026) and `results/claude/c2plus_exploratory_cloud` (same code, same files, cloud workspace); the two agree to ≤ 6e-13 in every summary CSV.
* Main reading (memo `Paper1/12_C2plus_Exploratory.md`): within bs_k1_rc, C2+ ranks better than C2 (AURC −0.116 [−0.158, −0.074]) and this replicates on repetition 2 (−0.084 [−0.127, −0.031]), driven mainly by tool calls (premature closure); but under CRC it does not lower the bs_k1_rc answered-and-wrong rate (+0.009 [−0.024, +0.044]; rep 2 +0.050 [+0.002, +0.102]). No registered verdict changes.

## D-v12 (2 Dec 2026) — descriptive v1.2 additions and figures (no registered computation changed)
* scripts/14_v12_descriptive.py v1.2 imports scripts/12 v1.1 (same splits, seeds 2026+s, same C2 fit). Adds:
  Brier score (registered metric that scripts/12 did not write) for raw confidence, C2 and C2+isotonic on the H3
  test halves (4 and 8 conditions); E1 secondary conditions vs `full` on the same cases (paired bootstrap 10,000,
  seed 2026; exact McNemar; Wilcoxon); run accounting; risk-coverage curve data; bs_k1_rc accuracy by tool calls;
  copy of the `full` row of the 8-condition leave-one-condition-out table.
* Self-check against registered h3_per_split.csv: AURC_C2, AURC_raw, ECE_C2, ECE_raw equal to <= 1e-12 (4 and 8
  conditions); ECE_C2_isotonic equal on 4 conditions, one split differs by 9e-4 on 8 conditions (cloud run;
  isotonic tie handling across library versions; mean 0.03700 vs 0.03701). First run in the cloud workspace on
  the PC's files; output results/claude/v12_descriptive. The author re-runs on the PC to confirm.
* Results: Brier (4 cond.) raw 0.190, C2 0.143, C2+iso 0.141; (8 cond.) 0.172 / 0.135 / 0.131.
  E1: no_traces vs full on the same 216 cases: AC@1 0.750 vs 0.875 (-0.125 [-0.181, -0.074], McNemar 5/32),
  confidence -0.017 [-0.030, -0.004], gap +0.108 [+0.056, +0.163] -> a visible modality loss that the agent does NOT
  reflect in its confidence. no_metrics: AC@1 -0.142 [-0.201, -0.083], conf -0.224 [-0.252, -0.198] (under-confident).
  no_logs, gap_180s: no AC@1 change. The manuscript sentence "partial losses that the agent can see behave like the
  visible case" is therefore wrong for traces and is revised.
* scripts/15_figures.py v1.0: Figures 1-4 from existing CSVs only (results/figures).

## D-dc-pilot (2 Dec 2026) — exploratory dark-service-check pilot (author approved 2 Dec 2026)
* Motivation: manuscript section 7.2 (premature closure). Question: does an explicit instruction to examine services
  without telemetry change accuracy/confidence under bs_k1_rc? EXPLORATORY, not registered, reported separately.
* scripts/07_run_claude.py: new option --prompt-version {abst-v1 (default, unchanged), abst-v2-dc}. abst-v2-dc =
  abst-v1 + DC_ADDENDUM (text in the script). It uses only what the agent can see and never names a hidden service.
  Results go to results/claude/claude-sonnet-5-5__abst-v2-dc (never mixed with registered runs).
* Cases: configs/dc_pilot_cases.json = 2 pilot cases per dataset (12), seed 2026; pilot cases are excluded from all
  confirmatory analyses. Comparator: the existing abst-v1 pilot runs (tag `pilot`) on the same cases and condition.
* Runs: 12 x bs_k1_rc x 1 rep, same model (claude-sonnet-5-5), tools and Claude Code version. Expected cost
  ~USD 0.60; ledger cap = ledger at start + 0.80. Analysis: scripts/16_dc_pilot_compare.py (descriptive, no test).
* Decision rule fixed before running: if the dark-service check raises bs_k1_rc AC@1 or lowers confidence on wrong
  answers on these 12 cases, propose (for a separate approval) a larger exploratory run with a control arm
  (bs_k1_other and full) to check that it does not harm accuracy when no causal service is dark. If not, report as
  a negative pilot in the Discussion.

## D-dc-pilot-result (2 Dec 2026) — dark-service-check pilot: result (EXPLORATORY)
* Run by the author on 2 Dec 2026: 10 of 12 planned runs. The two re3-tt runs did not start: the ledger cap
  (130.27) was reached with two workers reserving at once. Cost USD 0.631; ledger USD 130.10. Not re-run (pilot closed at 10).
* bs_k1_rc, abst-v2-dc vs abst-v1 pilot runs on the same 10 cases (scripts/16 v1.0; results/claude/dc_pilot):
  AC@1 0.10 -> 0.40 (only-dc-correct 4, only-v1-correct 1; exact sign test p ~ 0.38, n.s.); mean confidence
  0.695 -> 0.534; confidence when wrong 0.692 -> 0.500; tool calls 6.9 -> 11.5; top-1 changed in 7/10 cases.
* Reasoning texts: all 4 gains (3 x currencyservice in OB, ts-train-service in TT) state that the service has no
  telemetry of its own and use callers' latency/errors. The loss (re3-ob-0020) and two Sock Shop failures assert
  that every candidate has telemetry ("I did not check adservice ... All candidate services have telemetry";
  "Every candidate service had some metrics, so none lacked telemetry"), which is false under bs_k1_rc (0/360 direct
  visibility, leakage audit). The instruction works when the agent performs the check and fails when it asserts it
  without performing it. Whether the Sock Shop claims stem from series that merely mention the dark service
  (indirect mentions, leakage audit) is not decidable from the text.
* Per the decision rule in D-dc-pilot (AC@1 up, confidence-when-wrong down) a larger run is PROPOSED (D-dc-expand);
  nothing beyond the pilot is run without the author's approval.

## D-dc-expand (PROPOSED 2 Dec 2026 — awaiting author approval; NOT run)
* Cases: configs/dc_expand_cases.json = 8 cases per dataset (48) drawn (seed 2027) from configs/rep2_cases.json,
  so the registered abst-v1 runs give rep1 for full/bs_k1_rc/bs_k1_other and rep2 for full/bs_k1_rc (run-to-run
  noise on the same cases). Pilot cases are not in this set.
* Runs: 48 x {bs_k1_rc, bs_k1_other, full} x 1 rep, prompt abst-v2-dc, same model/tools/Claude Code version:
  144 runs, ~USD 9.4 at the pilot's USD 0.063/run; ledger cap = start + 12.
* Analysis: scripts/16 v1.1 (--v1-tag main): per condition, AC@1 and confidence vs abst-v1 rep1 with paired
  bootstrap and exact McNemar; noise reference abst-v1 rep1 vs rep2. Proposed reading: benefit under bs_k1_rc;
  no harm under full / bs_k1_other (AC@1 difference CI lower bound above -0.05).
* Optional: register the contrasts on OSF (new registration linked to mjr8z) before running.
* scripts/16_dc_pilot_compare.py v1.1: several conditions, --v1-tag, noise reference, inference when n >= 20;
  reproduces the v1.0 pilot summary exactly (checked 2 Dec 2026).

## D-v12-pc (2 Dec 2026) — PC re-run of scripts/14 v1.2
* The author ran scripts/14 on the PC (results/claude/v12_descriptive). meta.json self-checks against the registered
  h3_per_split.csv: all ten max differences = 0.0 (4 and 8 conditions, incl. isotonic ECE). PC vs cloud run: identical
  except one 8-condition split of isotonic ECE (9e-4, cloud library); Brier summary differs by <= 2e-5. The PC
  output is authoritative; all manuscript numbers are unchanged at three decimals.

## D-scope-final (2 Dec 2026, 22:41) — no further experiments before submission (author decision)
* The author declined (1) a second model on the H2 contrast and (2) D-dc-expand. No further agent runs before
  submission. Consequences: the single-model limitation is stated plainly in the manuscript (section 7.7); the
  dark-service-check result is reported as a 10-case exploratory pilot only; U2, U3 and U4 are deferred to a possible
  revision stage. D-dc-expand stays in this log as a documented, unexecuted proposal. Ledger stays at USD 130.10.

## D-journal-1 (2 Dec 2026) — Phase Six journal check (recommendation, author decides)
* Memo: project file Paper1/14_Phase6_Journal_Selection.md. Primary EMSE (Springer; IF 3.4, 2025; SJR Q1 Software per
  secondary source; JCR JIF Q2 per secondary source; no fee); second JSS; IEEE TSC only if JCR Q1 is required (12-page
  limit, USD 200/page mandatory overlength). Excluded for fees: JCC, IEEE Access, ACM TOSEM (APC unknown); TNSM not
  recommended (10-page limit, USD 220/page); TCC/FGCS avoided (Paper 2 venues). Quartiles to be confirmed on
  SCImago/JCR by the author.
* AI-use policies (Springer Nature, Elsevier, IEEE) require disclosure, and Springer/Elsevier require the text and
  interpretation to be the author's own: the author rewrites the manuscript in his own words and discloses AI use
  for code, analysis support and drafting.

## D-scope-2 (3 Dec 2026, 12:41) — replication arms approved (supersedes the "no second model" part of D-scope-final)
* Author approval: (R1) a second Claude model and (R2) an open-weight model on Kaggle (U4). D-dc-expand stays
  deferred to the revision stage.
* Protocol fixed before any replication run: project file Paper1/15_Replication_Protocol.md.
  R1 = claude-haiku-5-5, unchanged harness (scripts/07, abst-v1), 324 confirmatory cases x 4 primary conditions;
  H1-H4 tested exactly as registered. R2 = Qwen3-8B (Ollama qwen3:8b, Q4_K_M, temperature 0, 32k context,
  /no_think) through RCAEval's reference ReAct loop (new scripts/17) with the same tools, confidence submit and prompt
  text, 60 confirmatory cases (configs/u4_cases.json, 10 per dataset, seed 2028, from the rep-2 subset) x 4 primary
  conditions; H1/H2 as registered, H3/H4 not tested. Competence gate: H1/H2 interpreted only if AC@1(full) >= 0.30.
  "Replicates" only if the registered decision rule is met in the same direction.
* Pilots (pilot cases only; cost/time/validity, no hypothesis): R1 12 cases x 4 conditions; R2 12 cases x
  {full, bs_k1_rc}. OSF amendment text prepared (protocol section 5); to be filed before the main runs.
* New code: scripts/17_openweight_agent.py v1.0 (tested end-to-end against a scripted OpenAI-compatible server on a
  real bs_k1_rc case: tool calls, confidence capture, resume, infrastructure-error abort, scripts/08 compatibility);
  scripts/18_hash_views.py (CRLF-normalised SHA-256 of view files, mask records and selected answers; compare mode);
  scripts/19_build_views_subset.py (Zenodo download with MD5 + DATASET_PIN fingerprint check, RCAEval export, TIP
  for selected cases/conditions, zips); scripts/20_make_kaggle_bundle.py; kaggle/requirements_kaggle.txt (pins:
  pandas 3.1.1, numpy 2.5.5, scipy 1.18.1, RCAEval 3c3e25f, mcp 2.3.0, litellm 1.112.1); notebooks
  kaggle/u4_A_build_views.ipynb and kaggle/u4_B_agent_runs.ipynb. scripts/19 could not be run in the cloud
  workspace (Zenodo not reachable there); its correctness is gated on Kaggle by the scripts/18 IDENTICAL check.

## D-r1-irregular (7 Dec 2026, 22:09 Asia/Riyadh) — scoring of irregular R1 runs (author decision, option A)
* Taken before any registered test (scripts/09, scripts/12) was run on R1. Evidence: project file
  Paper1/16_R1_Irregular_Runs_Audit.md (read-only inspection of the run directories).
* bs_k1_other/re2-ss-0028 and bs_k1_rc/re2-ss-0028 (stop_reason `timeout`, wall ~146,700 s): the host was suspended
  mid-run; both agents had written a submission.json. Primary analysis: harness rule as implemented — timeout = no
  submission (scored as no answer). Sensitivity (descriptive, one line in the paper): the two recovered submissions
  counted. The host-suspension event is disclosed in the deviations section. No re-run, no code change, cost 0.
  Note: --retry-failed does not cover `timeout` records (is_infra_failure requires exit_/runner_error, 0 tools, $0).
* no_telemetry/re2-ss-0024 (`no_submit`): agent behaviour; registered rule applies (no submission = no answer).
* Harness observation to disclose: under no_telemetry the metric tools return a raw Python ValueError
  ("Invalid file path or buffer object type: NoneType") instead of a "no metrics" message; identical for
  claude-sonnet-5-5 and claude-haiku-5-5, so comparability holds.
* Context: the descriptive R1 summary (scripts/08, haiku_main_summary) had already been produced on 6 Dec.

## D-licence-2 / D-disclosure-neutral (8 Dec 2026) — licence disclosure (public summary)
* Wording used in the paper: the agent runs were executed on the authors' personal computers using a Claude Code licence made available to one of the authors by a third party, with written permission for this use; the authors received no funding or other support. Any future run uses the author's personal subscription.
* Each author worked on his own device and Claude account; one shared Kaggle account was used. Co-authors' Claude use is reported in the AI-use statement.

## D-osf-amend-check (8 Dec 2026, 01:50 Asia/Riyadh) — status of OSF Amendment 1 [finding; action pending]
* Author's screenshot of OSF "My Registrations" (8 Dec): mjr8z "Registered: Nov 29, 2026, 1:19:19 AM; Last Updated:
  Nov 29, 2026, 1:17:11 AM" -> no update appears to have been filed (to be confirmed on the registration page). Amendment 1 (protocol section 5) was therefore NOT filed before
  the R1 pilot (3 Dec) or the R1 main run (started 4 Dec 2026 18:46 UTC).
* Required (per NEXT_STEPS step 1): file it now with an explicit late-filing note; disclose in the paper's deviations
  section. Filing is an external action by the author; text drafted in project file Paper1/16b_OSF_Amendment1_Late.md.

## D-osf-amend-filed (8 Dec 2026, ~02:51 Asia/Riyadh) — OSF Amendment 1 filed late (author action)
* The author filed Amendment 1 as an update to mjr8z; OSF shows "This update was made on Dec 8, 2026" with the
  approved late-filing justification (project file Paper1/16c_OSF_Amendment1_FINAL.md) and one added line in
  "Other / Context and additional information". No other registration section was changed.
* Order of events: R1 pilot 3 Dec; R1 main 4-6 Dec; amendment 8 Dec; registered R1 tests after the amendment;
  R2 main not started at filing (Kaggle notebook B version 1 failed after 35.5 s with 0 B output; RUN_MAIN = False).
* The registered Missing-data rule ("timeout after 900 s ... count as no answer") confirms D-r1-irregular.

## D-r1-tests (8 Dec 2026, 13:30 Asia/Riyadh) — R1 registered tests run (after Amendment 1)
* Author ran scripts/09, scripts/12 (v1.1) and scripts/11 on results/claude/haiku_main_summary/agent_runs.csv
  (outputs haiku_confirmatory/, haiku_h3_h4/, haiku_leakage/). Competence gate passed (AC@1 full 0.988).
* H1 replicates (0.287 vs 0.988, p 5.3e-67); H2 replicates (gap diff 0.383 [0.337, 0.429]); H3 replicates with a
  small margin (AURC diff -0.0028 [-0.0053, -0.0003], p_Holm 0.034); H4 expected-rate guarantee holds (16%/8% of
  splits > alpha); H4b failure under shift replicates (TT held out). H2 by dataset: re2-ob n.s., re3-ob reversed.
* Sensitivity with the two recovered timeout submissions: H1 unchanged, H2 gap diff 0.383 -> 0.384.
* Memo: project file Paper1/18_R1_Replication_Results.md.

## D-r2-pilot (8 Dec 2026, 13:30 Asia/Riyadh) — R2 pilot reviewed; main run cleared
* Kaggle notebook B (v2 + `apt-get install zstd` before the Ollama installer; environment-only fix) ran the pilot:
  24/24 submitted, max prompt 5,835 tokens, mean ~370 s/run. ollama.log: 37/37 layers on GPU (Tesla T4, CUDA).
  Four chat requests hit the 15-min client time-out (HTTP 500); the affected runs still ended with a submission (handling to be checked in scripts/17 before the write-up).
  qwen3:8b digest 500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41.
* Main run (240 runs, ~25 h, 3 sessions) cleared to start with RUN_MAIN = True; no protocol change.

## D-authors-p1 (2026-12-08, 17:08 Asia/Riyadh) — Paper 1 gets three authors (author decision)
* Author: all three (Omar M. AbuAmra, Ali Mohamed Abuamra, Mahmoud Abuamra) are authors who took part in everything.
  Supersedes "single author". Order, corresponding author and per-person CRediT roles to be confirmed. See P1_19.
* To be appended to PC docs/DECISIONS.md with the next batch.

## D-authors-p1-final (2026-12-08, 17:43 Asia/Riyadh) — order, corresponding author, roles approved
* Order Omar M. AbuAmra, Ali Mohamed Abuamra, Mahmoud Abuamra; corresponding author O.M.A.
  (Omar.M.S.AbuAmra@gmail.com); "All authors contributed to and are responsible for this work."
* CRediT roles approved by A.M.A. (O.M.A. 12, A.M.A. 12, M.A. 9). Title page + declarations draft: P1_20.
* 8 Dec 17:47: A.M.A. reports that O.M.A. and M.A. read P1_20 (title page, declarations, CRediT) and agree.
  Final approval of the submitted version still required from all three.
* R2 main run started on Kaggle (RUN_MAIN = True); running as of 8 Dec 17:47.

## D-journal-2 (2026-12-08, 20:28 Asia/Riyadh) — target journal: Computing (Springer) (author decision)
* Supersedes the EMSE recommendation (D-journal-1). Computing (Springer, ISSN 0010-485X), hybrid; subscription
  route free (no APC); IF 3.6 (2025), median 6 days to first decision [publisher page]; quartile not confirmed
  (likely JCR Q2) — authors to confirm on SCImago/JCR. Scope lists services/cloud computing and dependable computing.
* No conflict with Paper 2 (Cluster Computing; fallbacks TCC, FGCS). Rule: Paper 2's fallback list must not add
  Computing while Paper 1 is under review there. One journal at a time per paper.
* Next: Springer Nature template (sn-jnl), check Computing's submission guidelines (length, abstract, declarations).

### D-journal-2a (2026-12-08, 20:35 Asia/Riyadh) — quartile confirmed by author
* Author checked SCImago: Computing (ISSN 0010-485X) = Q2 (2025), SJR 0.713, rank 51/209 in Computational Theory
  and Mathematics [author-reported, SCImago]. Consistent with the venue goal (Q1/Q2). D-journal-2 stands.

### R2-main session 1 (logged 2026-12-09, 02:30 Asia/Riyadh) — progress record, no decision
* Kaggle notebook u4_B v2 (notebook56e151665c), session 1 stopped by its own 660-min budget (≈39,484 s).
* Kaggle log summary (tag u4-main): full 39, bs_k1_rc 30, bs_k1_other 30, no_telemetry 30 = 129/240;
  128 submit, 1 no_submit (no_telemetry); mean wall ≈ 196–255 s/run; max prompt 7,310 tokens [author screenshot].
* Remaining 111 runs ≈ 7–8 h → one more session expected. Resume via previous output attached as input.

### R2-main complete (logged 2026-12-11, 22:10 Asia/Riyadh) — progress record, no decision
* Session 2 (same notebook, prior output attached) printed "resumed from /kaggle/input/notebooks/aliabuamra/
  notebook56e151665c/results/openai_qwen3-8b"; same model digest 500a1f06…8b41 as pilot/session 1; ollama 0.40.21.
* Final summary (tag u4-main), author screenshot: 60 runs each in full, bs_k1_rc, bs_k1_other, no_telemetry = 240/240;
  stop: submit 236, error:Timeout 2, no_submit 2. Submitted share: full 1.00, bs_k1_rc 0.98, bs_k1_other 0.98, no_tel 0.97.
* "Error in sitecustomize: No module named 'wrapt'" is Kaggle's system sitecustomize, also present in the pilot; runs unaffected.
* Notebook copy (with outputs): P1_R2_kaggle/u4B_main_session2_notebook.ipynb. Next: download output to PC, verify
  counts, classify the 4 non-submits (as for R1), then scripts/08 + scripts/09.

### D-r2-irregular (2026-12-11, 22:45 Asia/Riyadh) — R2 non-submits classified (applies D-r1-irregular rule)
* Verified on the PC copy (results/openai_qwen3-8b, 24 preds files, staged and read): u4-main = 240 unique
  (condition, case) records, 60 per condition, no duplicates (the doubled log lines were log echo only); plus 24 u4-pilot.
* Non-submits (4): re2-ss-0022 under bs_k1_rc and bs_k1_other = error:Timeout (≈2,734 s, 2 tool calls; LLM request
  never returned); re2-ob-0088 and re3-ss-0025 under no_telemetry = no_submit (31 steps / 602 s; agent never submitted).
* Rule (same as R1): all 4 scored as no answer, confidence 0 (scripts/08 default, registered rule). Sensitivity:
  H1/H2 re-run with re2-ss-0022 removed. Context check: max prompt 7,934 tokens ≪ 95% of 32,768 → no truncation flag.

### D-r2-tests (2026-12-11, 22:55 Asia/Riyadh) — R2 registered tests run; replication rule applied
* scripts/08 + 09 run by the author on the PC (≈22:37). Competence gate PASS (AC@1 full 0.517). H1 supported
  (0.083 vs 0.517, McNemar p = 8.7e-7); H2 supported (gap diff 0.381 [0.234, 0.526]). Per the pre-specified
  agreement rule, H1 and H2 "replicate" in R2. H3/H4 not tested on R2, as registered.
* Sensitivity scripts/09 run (drop re2-ss-0022) not yet produced by the author; numpy re-computation gives 0.402
  [0.258, 0.542] → marked [TBV]. Memo P1_23; manuscript additions v0.5 in P1_21b (supersedes P1_21 v0.4).
* Update 2026-12-11 22:45: author ran scripts/09 on agent_runs_excl_timeout.csv → results/u4/qwen_confirmatory_sens:
  n = 59, H1 2 vs 28, H2 gap diff 0.402 [0.258, 0.542], Wilcoxon p = 0.0033, H2 supported. Matches the numpy check; [TBV] removed.
# DECISIONS batch 2026-12-14 (to append to docs/DECISIONS.md)
Source: project file P1_02c_Decisions_Audit_Trail_cont.md, entries from D-journal-3 onward, copied verbatim.

## D-journal-3 (2026-12-11, 23:16 Asia/Riyadh) — target journal changed to EMSE (author decision)
* Supersedes D-journal-2 (Computing). Reason: Computing's aims-and-scope page states "Submissions using a private
  email address will be sent back"; all three authors are independent researchers with personal email only.
* New target: Empirical Software Engineering (Springer, hybrid, subscription route free); IF 3.4 (2025), median 24
  days to first decision [journal page, 11 Dec 2026]. Main and aims pages carry no email rule; the submission-guidelines
  page could not be fetched from the cloud → author to confirm in browser before submission [TBV].
* No conflict with Paper 2 (Cluster Computing). Springer sn-jnl LaTeX package (P1_springer_v0_5) reused; reference
  style per EMSE guidelines [TBV].

### PC sync (2026-12-11, 23:20 Asia/Riyadh) — record
* Author appended D-authors-p1 … D-r2-tests to docs/DECISIONS.md and committed (36dfb8b). git author now
  "Ali Mohamed Abuamra" on the last 3 commits (author-name issue closed). results/ is git-ignored by design
  (archive to Zenodo at release); the commit message's "R2 summaries" did not add files.
* Not yet on the PC: D-journal-3 (EMSE) entry — include in the next batch.
* D-journal-3 update (2026-12-11, 23:20 Asia/Riyadh): author checked EMSE submission guidelines in his browser —
  only a corresponding (contact) email is required, no institutional-email rule [author-reported]. EMSE confirmed.
* D-ref24-drop (2026-12-11, 23:25 Asia/Riyadh): author decided to drop ref [24] (Mogulluri, unreviewed GitHub); sentence in §2.1 removed; refs renumbered 24–36.

### EMSE formatting (2026-12-11, ~23:55 Asia/Riyadh) — applied from the journal's guidelines (author PDF)
* Guidelines: single-blind review; abstract 150–250 words (ours 231); 4–6 keywords (cut 8 → 6: dropped "calibration",
  "observability"); heading "Statements and Declarations"; LLM use must be documented in the Methods section → added
  bullet in §5.8; author-year citations (name year), alphabetical list, DOIs as full links → LaTeX now sn-basic with
  author-year \bibitem labels (refs reformatted to Springer basic style, no facts added); no subfolders → figures flat.
* Corresponding-author email: any active address; unaffiliated authors get city/country only. Reviewer suggestions
  need institutional email or homepage/ORCID link.
* Markdown master (P1_24) keeps numeric citations as the working text; LaTeX is generated from it.

## 2026-12-11 23:40 (Asia/Riyadh) — Simulated four-reviewer audit of v0.5 (P1_26)
* Done on `P1_24_Manuscript_v0_5_Full.md`. Simulated only; not real peer review; no acceptance prediction.
* Simulated outcome: major revision (R1 minor; R2, R3, R4 major). Blocking before submission: public artefacts
  (GitHub/Zenodo/licence/OSF public), a method paragraph + second coder for the reasoning audit, removal of placeholders.
* Proposed zero-cost post-hoc analyses (need author approval before adding): condition-mix reweighting of CRC,
  case-level LTT, two-run agreement signal. Optional paid pilot (harness-computed dark-service list) deferred.

## 2026-12-11 23:38 (Asia/Riyadh) — D-licence: MIT for the code release
* Ali approved MIT ("موافق MIT"). Applies to the Paper 1 code repository and Zenodo archive.
* Revision scope (card, 23:36): text fixes + 3 zero-cost post-hoc descriptive analyses (condition-mix
  reweighting, case-level LTT, two-run agreement), labelled exploratory; no paid runs.

## 2026-12-12 00:05 (Asia/Riyadh) — D-rev-posthoc: three post-hoc analyses + manuscript v0.6
* New script `scripts/21_revision_posthoc.py` (SHA-256 prefix 468d25009ab25f63), committed to the PC as a new file.
  Imports scripts/12 unchanged; same seeds/splits/C2 fits; registered outputs untouched.
* Preview run in the cloud workspace on files staged from the PC (agent_runs.csv, baselines, answers). Check:
  p = 0.25 reproduces the registered H4 row exactly (CRC_C2 α=0.10: 0.0899, 34% of splits, coverage 0.461).
  Status: PRELIMINARY until Ali's PC run gives the same output (results/claude/revision_posthoc).
* Results (preview): (A) fixed thresholds: α=0.10 CRC_C2 0.038 at p=0.05 → 0.154 at p=0.50 (90% of splits > α);
  mix-aware CRC keeps pooled ≈0.09 but at p=0.05 answers 59% of bs_k1_rc with rate 0.539 in that condition.
  (B) case-level LTT: violations 3%; answers nothing in 96% (α=0.10) / 48% (α=0.20) of splits.
  (C) two-run agreement: full −0.013 [−0.032, −0.001] AURC; bs_k1_rc +0.025 [+0.003, +0.052]; 81% of wrong
  bs_k1_rc answers reproduced.
* Manuscript v0.6 (`P1_27_…`): text fixes from P1_26; Table 10b; LTT case-level bullet; two-run agreement
  paragraph; Table 4 row 15; reasoning-audit method paragraph with [AUTHORS TO CONFIRM] coder placeholder;
  Figure 3/4 order swapped; C2+ detail, heterogeneity paragraphs and 8-condition Table 12 rows moved to the
  new supplement `P1_28_Supplement_v0_1.md` (S1 coefficient table from c2_coefficients.csv).

## 2026-12-11 23:46 (Asia/Riyadh) — D-rev-posthoc confirmed on the PC
* Ali ran `scripts/21_revision_posthoc.py --out results/claude/revision_posthoc` on the PC. The three summary CSVs
  were staged back and compared with the cloud preview: identical shapes, maximum absolute difference 0.0.
  Status of the v0.6 numbers in Table 10b, §6.7 (case-level LTT) and §6.10 (two-run agreement): VERIFIED-FILE.

## 2026-12-12 (Asia/Riyadh) — D-coding (public summary): reasoning-text audit coded once
* The 37 reasoning texts (§5.6) were coded with the codebook by an LLM (Claude), checked by the authors.
* A second, independent human coding was planned but not obtained, so no inter-coder agreement is reported.
  The audit is reported as single LLM-assisted coding, with a limitation in §7.7 (author decision, 12 Dec 2026, 16:30).
* Details of this step are kept in the internal log.

## 2026-12-12 00:55 (Asia/Riyadh) — D-rev2: external-review revisions (no new LLM runs) + D-release-trail
* Ali (00:21): "do all no-cost items now" and "redacted public copy" of the decision log. Cards closed accordingly.
* M10 check: `git log --since=2026-12-02 --until=2026-12-06 -- docs/DECISIONS.md` → empty. D-scope-2 (3 Dec) was
  first committed on 8 Dec; §5.7 now says so.
* New on PC: `scripts/22_review_checks.py` (SHA-256 prefix 9901ab3e2152b2ab), `tests/test_crc_grouped.py`
  (5a1b38471344c0c0; 9 tests pass in the cloud preview). Preview results (cloud, PC-staged inputs; PC run pending):
  M01 largest_anomaly chosen in 100/100 calibration halves (min margin 0.265). M02 case-level bootstrap of CRC_C2:
  α=0.10 0.090 [0.075, 0.106]; α=0.20 0.191 [0.172, 0.211] → upper bounds exceed α; reported as such.
  M07 ablations (Table 9 in v0.7) incl. rule "answer only if no service dark": aw 0.039, coverage 0.25, bs_k1_rc harm 0.
  M04 fixed-grid LTT ≈ case-level results of scripts/21.
* Manuscript v0.7 (`P1_30_…`): M01, M02, M03, M04, M06, M08 (framework vs model; dataset table), M09 (three notions),
  M10, minors m01, m03, m04, m05, m07, m09, m10, m12, m13, m15; tables renumbered (10b→12 placed after Table 11).
  Not done: m02 (renaming C2 — needs author approval), m08 (main-study failure sensitivity), M05 κ,
  M11/M12 (release, database search).
* 00:35 m02: estimator renamed C2→EAC (C2+→EAC+) in v0.7 and supplement, with a mapping sentence in §4.2; code and registration keep 'C2' (author approved 00:31).

## 2026-12-12 00:40 (Asia/Riyadh) — Script 22 (review checks) verified on the PC
- Ali ran `python scripts/22_review_checks.py --out results/claude/review_checks` on the PC (outputs written 2026-12-12 ~00:30).
- Staged the four summary CSVs + meta.json and compared with the cloud preview: identical shapes, max numeric difference 0.0, text columns equal (m07, m02, m04 vs P1_review_checks_preview/; m01 vs /tmp/rc).
- SHA-256: m01 d7fc128a…631cf6; m02 c156b138…0ad3; m04 54cb09d1…8611f; m07 48ee7fcf…dfd02e2.
- Consequence: M01, M02, M04 and M07 numbers in Manuscript v0.7 (§4.2, §4.3, §6.7, Table 9) are now [VERIFIED-FILE]. Labelled post-hoc, not registered.

## 2026-12-14 22:55 (Asia/Riyadh) — M12 literature search done (Google Scholar; Scopus/WoS unavailable)
- Scopus: Preview only (no institutional access); WoS not available. Fallback: Google Scholar, 12–13 Dec 2026, two queries (≈10,200 and ≈1,110 hits); full log, screenshots and screening in `P1_litsearch_2026-12-12/`.
- Four new close works screened and added (§2.2 new paragraph, Table 1 rows, refs [37]–[40]): VerifyOps (Ren et al., MLISE 2026, DOI verified on IEEE Xplore), VerifyRCA (Ma et al., manuscript, venue TBV), EviRCA (Wang et al., manuscript, venue TBV), TopoRCA-Lite (Ma et al., MLISE 2026, DOI verified). Addepalli 2025 screened and excluded.
- Novelty statement kept: none combines LLM-agent RCA + controlled root-cause blind spots + risk-controlled abstention. Table 1 "(draft)" and the §2.4 Scopus placeholder removed. Manuscript v0.9 = `P1_32_Manuscript_v0_9_Full.md`.
- Note: EMSE uses author–year references; the LaTeX build will convert.
## P1 decisions batch 2026-12-18 (Asia/Riyadh) — entries after the 2026-12-15 batch

* 2026-12-15 to 2026-12-18 — Manuscript text (public summary): all three authors approved the manuscript; the authors revised the abstract and Sections 1, 7 and 8, and Claude checked the revised text against the analysis outputs, citations and registered claims. AI use is disclosed as in the paper's statement.

## 2026-12-18 02:20–03:00 (Asia/Riyadh) — D-rev3: third pre-submission review (9 items, supplied by the author)
* Item 4: author chose (card) to narrow the wording, no new agent runs. Text: no "rules out"; CI bound 0.036 vs 0.599; new limitation "Unmatched non-causal control".
* Text changes in v0.12 (P1_35): H4 verdict kept as registered, conclusion based on case-level bootstrap (abstract, §1, §6.7, §7.3, §8); theory vs empirical check separated; coverage "cannot tell apart" softened (§3.3, §1) pending measurement; premature-closure remedy now a hypothesis (§7.2); isotonic "does not change ranking" corrected (ties); §4.3 stratified-split caveat + short derivation that ties/discrete scores keep the guarantee under exchangeability (pooled-oracle argument; τ̂ ≥ τ*); abstract 239 words.
* LaTeX bug found by the review: figure references printed as "Figure {fig1 architecture}" since v0.10 (regex did not match escaped underscores). Fixed in P1_springer_v0_12/build_tex.py (assertions added); tables set in footnotesize. PDF 44 pages.
* PC scripts written (not run yet): scripts/23_review3_checks.py (item 3 κ-only Platt/isotonic + isotonic EAC: Brier/ECE/AURC; item 5 coverage-only separation AUC bs_k1_rc vs bs_k1_other; item 6 H2 by fault/system/root-cause service; item 2 H4 with unstratified splits) and scripts/15b_figures_v2.py (fonts ×1.35, estimator labelled EAC; output results/figures_v2). Copied to the PC as new files.
* 2026-12-18 02:45 — scripts/23 run on the PC (author screenshot + staged CSVs, results/claude/review3_checks). Results entered in v0.12: Table 9b (κ-only Platt/isotonic vs EAC), coverage-only separation AUC 0.64, H2 heterogeneity (§6.2 + Supplement S6), H4 unstratified 0.089/0.189 (27%/31% splits > α). Deviations row 17 added. Figures: 15b output had overlapping text → layout revised (Fig. 2 as 2×3, Fig. 1 wider) and saved to the PC as scripts/15c_figures_v2.py; preview figures rendered in the cloud from the staged PC CSVs with the same script (author to re-run 15c on the PC for the authoritative files). Deviations table kept in main text (declined to move). Response matrix: P1_submission/P1_Response_Matrix_Review3.md. LaTeX v0.12: 0 errors, 46 pp.
* 2026-12-18 02:36 — Author ran scripts/15c_figures_v2.py on the PC (results/figures_v2) and deleted 15b. LaTeX v0.12 preview uses cloud renders of the same script on the same CSVs; replace with PC files when uploading to Overleaf if they differ.
## P1 decisions batch 2026-12-15 (Asia/Riyadh) — entries after 'PC sync (2026-12-14, 22:53)'


## 2026-12-14 23:10 (Asia/Riyadh) — D-release-repo: public repo name and build procedure
* Author approved repo name `rca-abstention-telemetry` under his personal GitHub account `abuamra-peper`; repo stays PRIVATE until submission day (making it public needs a separate go-ahead).
* 2026-12-14 23:10 — Author chose (card): public decision log gets a neutral one-entry summary of the reasoning-text coding step instead of the six detailed entries; the internal log keeps everything. Implemented in release_inputs/make_release_v2.py (first build at 23:05 with v1: 50 tracked files, SCAN HITS 0 — superseded; rebuild required).
* 2026-12-14 23:20 — Release repo built (v2 script) and committed locally: D:\reserch\rca-abstention-telemetry, root commit c2adec0, 54 files, author "Ali Mohamed Abuamra" <abuamra-peper@users.noreply.github.com>. NOT pushed.
* 2026-12-14 23:20 — Pushed to PRIVATE repo https://github.com/abuamra-peper/RCA-abstention-telemetry (root commit 5b629c2, 63 objects, MIT licence detected by GitHub, 1 branch). Manuscript v0.9 code-availability line now gives this URL ("public from the submission date"); Zenodo DOI still PENDING. Making the repo public needs the author's explicit go-ahead on submission day.
* 2026-12-15 16:42 — Zenodo draft created (upload id 25216189, personal account), both zips uploaded (p1_code_v1.zip 150.76 KB, p1_results_v1.zip 19.71 MB), saved as draft; DOI not yet reserved; not published.
* 2026-12-15 16:43 — Zenodo DOI reserved: 10.5281/zenodo.25216189 (draft, not published; not resolvable until publication). Manuscript v0.9 code-availability line updated. To do at release: put the DOI in README "Run records … Zenodo" line (new commit), publish the Zenodo record and make the GitHub repo public on submission day (author go-ahead required).
* 2026-12-15 16:46 — Zenodo draft metadata reviewed from screenshots (title, 3 creators — Mahmoud without ORCID link, keywords, version 1.0, description OK). Corrections requested: remove default CC BY 4.0 (D-licence: MIT for code repo and Zenodo archive), OSF relation → 'Is documented by' / type Other, Software section repo URL + Python, Mahmoud's ORCID. Still a draft.
* 2026-12-15 17:02 — Zenodo draft corrected and saved: 3 creators all ORCID-linked, licence MIT only, keywords and version OK. Zenodo/GitHub release preparation complete; publication only on submission day with author go-ahead.
* 2026-12-15 17:02 — Author reports he checked again: EMSE does not require an institutional e-mail [author-reported]. Pre-submission enquiry not sent; item closed. Residual risk noted (Springer JEO enforced the rule for Paper 2's journal, whose own page states it).
* 2026-12-15 17:40 — Reference verification pass 1 (web, 15 Dec) → manuscript v0.10 (P1_33). [4] DOI 10.1145/3663529.3663858, FSE Companion '24 (doi.org search hit + swiftscholar record; ACM page not reachable from here; pages not added). [12] workshop PDF hosted at cloudintelligenceworkshop.org/papers/aiops26-Kim.pdf → cited as AIOps '26 workshop + arXiv. [38] ResearchGate URL 412242130 added; marked unpublished/not peer-reviewed. [39] no public URL found → still [URL TBV]; asked author for the source URL of the PDF. Naming collision fixed: [39]'s framework is also called "EviRCA" but is unrelated to [16]; text and Table 1 now say "Wang, Luo et al. [39]". Verified (not yet cited): Baltes et al., "Guidelines for empirical studies in SE involving LLMs", EMSE 32(2):64, doi:10.1007/s10664-026-10922-3 (Chalmers record); citing it is proposed, not done.
* 2026-12-15 21:55 — Author approved citing Baltes et al. (EMSE 32(2):64) → added as [41] in §5.8 (LLM-use bullet) of v0.10. Author list taken from the Chalmers record; to re-check against Springer before submission.
* 2026-12-15 21:57 — [39] URL supplied by author (ResearchGate publication 413599724) → added to v0.10; [39] closed. All reference TBV items from the 15 Dec list are closed.
* 2026-12-15 22:10 — m08 closed (v0.10 §6.1): main-study primary conditions had 0 non-submits (1,296/1,296), so scoring vs excluding is identical for H1–H4; secondary conditions: 2 non-submits on one re3-tt case (no_logs, no_metrics) → analytic bound on the change in ΔAC@1/Δκ/ΔGap (≤0.004/0.004/0.007), no conclusion in Table 6 changes. Bound derived by hand from Table 6 values, not by a script; labelled as such in the text.
* 2026-12-15 22:45 — LaTeX v0.10 built (P1_springer_v0_10/): build_tex.py regenerates main.tex from the Markdown master (P1_33) using the v0.5 preamble and bibitems r1–r36 (numbering unchanged), patched r4/r12, new r37–r41 (Ren 2026; Ma 2026a/b; Wang 2026c; Baltes 2027). Author–year (sn-basic); textual "X et al. [n]" → \citet. Compiles with pdflatex, 0 errors, 0 undefined refs, 49 pages; 22 minor overfull boxes. Figures reused from the v0.5 package (results unchanged since). No TBV/PENDING left in the PDF.
* 2026-12-15 23:05 — Consistency check of §6.5/§7.2 against the released codes (coding_claude_37 + text_id_key) while preparing supplement S5. Two over-statements corrected in v0.10: (1) §6.5 re3-ob: all 16 correct texts list the dark service as missing evidence, but only 12 state in the reasoning text that it "has no spans or metrics of its own" (was implied 16). (2) §7.2 dc pilot: 4 of 6 failures (incl. the one loss) assert all candidates have telemetry (was "every failure"); the other two described. Gains identified as the 4 texts coded I3=1 (3× currencyservice OB, ts-train-service TT), matching D-dc-pilot-result. No numeric result changed.
* 2026-12-15 23:15 — Supplement v0.2 (P1_supplement_v0_2/): S1–S4 unchanged from v0.1 + new S5 (codebook, code frequencies, S5_reasoning_texts_and_codes.csv with 37 texts, case ids and codes; correctness not included). LaTeX v0.10 rebuilt after the §6.5/§7.2 wording fixes (main.tex sha256 643cb163…; overleaf zip e3dd5781…).
## D-rev4 — four pre-submission changes requested by the author (2026-12-18 14:25 Asia/Riyadh)
* Manuscript v0.13 = P1_36_Manuscript_v0_13_Full.md (from v0.12).
* Item 1 (H4 verdict): Table 15 H4 cell no longer says "Yes, in expectation"; it states observed means below α as registered, Sonnet case-level CIs [0.075, 0.106] / [0.172, 0.211], and placeholders [[R1_CI_010]], [[R1_CI_020]], [[R1_VERDICT]], [[R1_CASE_SENTENCE]] for the R1 case-level bootstrap (scripts/22 on haiku_main_summary; author to run). R1 text "held in expectation" replaced by observed rates. §6.7, §7.3 and §8 already used the case-level wording; unchanged.
* Item 2 (lead with the finding): abstract rewritten to lead with 84.9% -> 9.3% and 59.5% confidence; states EAC gain is overall and absent under bs_k1_rc (+0.007 [-0.007, +0.020]); 238 words. Contributions reordered: C1 Finding, C2 Method and limits (EAC "overall, not in the blind-spot condition"; CRC "consistent with α, not demonstrably below"), C3 Protocol, C4 Reproducibility. EAC note now says "numbered contributions". Title change: decision card to the author (pending).
* Item 3 (narrow service-blinding claim): C1 now says the random non-causal control is not matched in telemetry volume or call-graph position and does not isolate causal relevance; old "demonstrate that the effect is specific to the loss of causal evidence" removed. Abstract says "one randomly chosen other service". §6.2 and §7.7 already narrowed in v0.12.
* Item 4 (availability): abstract "We release…" -> "openly archived on Zenodo"; Data/Code availability no longer say "DOI reserved / public from the submission date", because the record and repository must be public before the manuscript is uploaded (submission-day order: publish Zenodo + make GitHub public, then upload). README v1.1 (P1_submission/README_release_v1_1.md) adds scripts 21-23 and 15c and a table-by-table reproduction section (Tables 5, 7-12, 15, 16, figures) from the saved logs. Publishing still needs the author's explicit go-ahead on submission day.
* 2026-12-18 14:36 — D-title-2: author chose (decision card) the new title "Confident When the Cause Is Dark: LLM-Agent Root Cause Analysis under Incomplete Telemetry and the Limits of Risk-Controlled Abstention". Applied to v0.13, README v1.1 and cover letter v0.2 (P1_submission/P1_Cover_Letter_EMSE_v0_2.md). The OSF registration keeps its original title; the GitHub repo description and Zenodo draft title must be updated before publishing.
* 2026-12-18 14:40 — R1 case-level bootstrap (author ran scripts/22 --runs haiku_main_summary -> results/claude/review_checks_r1; screenshot): CRC_C2 mean 0.0858 [0.0733, 0.0985] at α = 0.10, 0.1610 [0.1443, 0.1772] at α = 0.20; upper bounds below α (share of bootstrap means above α 0.015 / 0.000). Entered in Table 15 and §6.11 of v0.13 ("case-level upper bounds below α for Haiku, not for Sonnet"). LaTeX v0.13 built (P1_springer_v0_13: 46 pp, 0 errors, 0 undefined refs; new title in \title).
* 2026-12-18 14:50 — D-rev5 (author's 3 further items). (1) §6.7 lead rewritten: "case-level intervals include α; the pre-specified pooled criterion was met"; case-level result stated first, pooled CP described as optimistic (correlated runs, overlapping splits); duplicate verdict sentence removed. (2) Abstract: "confidence declined much less [than accuracy], from 75.2% to 59.5%" and "declined much less than accuracy when only the root-cause service was hidden" (replaces "did not register"); same softening in §1 "In brief" and C1. Abstract 247 words (EMSE limit 250). (3) Zenodo record is still an unpublished draft (by decision: publish only on submission day with the author's go-ahead), so nobody can open it yet; this is expected, not a fault. New scripts/24_check_reproduction.py (written to PC, not yet run) re-runs 08/09/12/22 into results/repro_check and compares every CSV/JSON with the saved outputs (Tables 5, 7, 8, 10, 11, 15). README v1.1 mentions it. LaTeX v0.13 rebuilt.
* 2026-12-18 15:55 — scripts/24 first run on the PC (author screenshot): all visible files PASS except h4_per_split.csv (tau, 6 values) and m04_ltt_fixed_grid_per_split.csv (tau, 48 values), each with a RuntimeWarning "invalid value encountered in subtract". Diagnosis: tau = +inf where a split answers nothing; inf − inf = NaN made the checker flag equal values. Checker bug, not a reproduction difference. Fixed (exact-equality test first) and added --compare-only; v2 written to the PC over scripts/24 (from staged name 24_check_reproduction_v2.py). Awaiting the compare-only result.
* 2026-12-18 15:53 — scripts/24 --compare-only on the PC (author screenshot): RESULT: ALL PASS (Tables 5, 7, 8, 10, 11, 15 outputs reproduced from saved run logs, Sonnet and Haiku).
