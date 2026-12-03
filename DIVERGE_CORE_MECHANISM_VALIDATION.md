# DIVERGE v1 — Core Mechanism Validation

**Research implementation & engineering specification for Agent 01**  
**Scope:** MiRAGeNews · DIVERGE `diverge_controlled` · 7 training configurations × 5 seeds  
**Inputs:** `BMRGA-Net(2).zip`, `DIVERGE_results.zip` (round-1 report), original Git repository and Vast.ai run store when available.  
**Status:** Implementation assignment; not a claim of experimental success.  
**Out of scope:** DIVERGE v2, DGO reformulation, CAR redesign, full local training, MM-Health execution, SOTA claims.

---

## 0. Directive to the coding agent

You are the implementation and verification agent for the existing DIVERGE v1 research project. Read this entire specification, inspect the actual repository, identify what already works, then implement and test the missing infrastructure needed to execute the core validation cohort. Do not merely return recommendations, pseudocode, or a new standalone toy pipeline. Reuse the existing production code and deliver executable, integrated changes with tests and a runbook.

The researcher, not the agent, will perform all full-scale training and evaluation on Vast.ai. The local GPU has limited capacity. Your work ends at code readiness, bounded local verification, and a documented handoff. Never launch the full cohort, run an official full split, provision a cloud GPU, or spend credits. Do not silently turn the project into DIVERGE v2.

Use English for code identifiers, CLI output, configuration comments and technical documentation. Keep the existing naming conventions. If an instruction conflicts with the actual repository contract, first establish the conflict from source and tests, preserve the scientific safeguards, then implement the smallest compatible engineering change. Record the decision and any unresolved blocker explicitly. Do not ask the researcher to approve routine engineering choices; stop and flag only scientific identity, missing evidence, or safety-critical conflicts that cannot be resolved honestly.

## 1. Scientific objective and boundary

The first-round pilot does not establish that DIVERGE is superior to static geometry. The aim is to determine whether the **existing** joint evidence-guided discriminative geometry adaptation provides repeatable benefits beyond independent adaptation, direct evidence classification, direct-logit correction and gating controls, with matched evaluation conditions.

The cohort must be able to falsify the following hypotheses; do not program the analysis to confirm them:

| ID | Comparison | Scientific question |
|---|---|---|
| H1 | Full vs Static | Does sample-specific adaptation improve classification over static geometry? |
| H2 | Full vs Independent DGO | Is coupled optimization useful beyond independent modality adaptation? |
| H3 | Full vs JDE-only | Does geometric optimization add value beyond direct joint evidence classification? |
| H4 | Full vs Direct-logit | Does the geometry mechanism outperform the existing displacement-matched score correction? |
| H5 | Full vs Matched gating | Does geometry outperform the existing displacement-matched gating control? |
| H6 | Full vs Conditional gating | Does geometry outperform the existing conventional conditional gating control? |

This is a multi-seed **follow-up pilot** on the already inspected OOD benchmark, not an untouched confirmatory experiment. Five seeds characterize training variability but do not make the benchmark unseen again. A subsequent independently locked validation/test protocol is needed for strong confirmatory claims. No minimum F1, required winning margin, or required ablation drop is an acceptance criterion for this assignment.

### 1.1 Round-1 evidence to preserve

From the attached report archive (seed 42, MiRAGeNews), rounded values in percentage units:

| Training configuration | OOD split-mean Macro-F1 (%) | Evidence |
|---|---:|---|
| Static | 90.7200 | Measured report |
| Full | 89.9222 | Measured report |
| Independent | 88.0917 | Measured report |
| Conditional gating | 84.5257 | Measured report |
| Displacement-matched gating | 81.8514 | Measured report |
| Direct-logit | 81.2230 | Measured report |
| JDE-only (independently trained) | NA | Not yet measured |

Existing same-checkpoint diagnostics include base/no adaptation 88.1164%, JDE-only intervention 90.9311%, and Full with 50 solver steps 91.3848%. These are diagnostics, **not** independent retrainings and **not** eligible replacements for main cohort results. Full uses 10 solver steps. The report archive contains 6 measured and 84 pending registered runs across two datasets; it is not a complete raw run store. It cannot by itself certify reusable training artifacts.

## 2. Mandatory source audit before edits

Inspect at least these actual repository files and relevant tests; use the source, not this document, to resolve implementation details:

| Area | Existing entry points / modules |
|---|---|
| Configuration | `config/diverge_mirage_news.yaml`, `config/diverge_mm_health.yaml` |
| Runbook & plan | `docs/DIVERGE_RUNBOOK.md`, `docs/DIVERGE_PROTOCOL.md`, `docs/DISCRIMINATIVE_PROTOCOL.md`, `docs/diverge_run_plan.json`, `docs/research_evidence_report.md` |
| Execution | `scripts/run.py`, `scripts/check_env.py`, `scripts/prepare_data.py`, `src/bmrga/experiments/diverge.py` |
| Source locks | `src/bmrga/experiments/source_execution.py`, `src/bmrga/utils/diverge_config.py`, `src/bmrga/engine/checkpoint.py` |
| Curriculum & evaluation | `src/bmrga/engine/curriculum.py`, `src/bmrga/engine/runner.py`, `src/bmrga/experiments/roadmap.py` |
| Retention | `src/bmrga/experiments/diverge_retention.py` |
| Reporting | `src/bmrga/reporting/diverge.py`, `diverge_loading.py`, `diverge_metrics.py`, `diverge_statistics.py`, `diverge_tables.py`, `diverge_validation.py` in the same package |
| Test fixtures | `tests/fixtures/diverge_cpu.yaml`, `tests/test_diverge_integration.py`, `tests/test_diverge_protocol.py`, `tests/test_source_execution.py`, `tests/test_diverge_retention.py`, `tests/test_diverge_reporting.py`, `tests/test_diverge_solver.py` |
| Pilot outputs | `run_inventory.csv`, `seed_metrics.csv`, `measured_run_metadata.csv`, `validation_matching_audit.csv`, `paired_seed_effects_raw.csv`, `statistical_plan.json`, `provenance.json`, `consistency_report.json` |

Before changing files, write a short source audit: current commit and working-tree state, numerical source availability, current registered plans, exact variant overrides, existing execution/reuse logic, existing reporting capabilities, and gaps. Do not discard unrelated user edits. Do not use a destructive reset or checkout. Record pre-existing test failures separately.

### 2.1 Source identity (hard gate)

The runbook and round-1 provenance identify the numerical revision as:

```text
Git revision: 636fe17363eaf6c33d98e5d037ef47314ed153f1
Numerical SHA256: bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb
```

The ZIP does not contain `.git`; it does not independently establish that the pinned commit is locally available. The original repository must contain the actual commit or a separately verified immutable source distribution accepted by the existing provenance contract. Verify using `git cat-file -e <revision>^{commit}` and the repository's actual source hashing implementation. Do not fabricate a matching Git history or replace the source hash with a literal. If the pinned commit cannot be obtained, local fixture development may continue but full production execution and cross-source reuse must remain blocked. Provide an actionable recovery instruction for the researcher.

The pinned numerical process imports the actual pinned package. Editing current controller/reporter code is not equivalent to editing that process. Audit the delegated execution path and ensure any new orchestration actually runs, rather than being silently ignored by the older checkout. Never bypass `verify_numerical_compatibility`, checkpoint checks, or `verify_registration`. Avoid adding hashed `scripts/*.py` or numerical-package files that break compatibility; prefer a top-level `tools/` orchestration entry point outside the hashed numerical inventory and existing allowed controller/reporting surfaces, or another demonstrably compatible design. Preserve the existing public single-YAML entry points.

## 3. Fixed cohort and run registry

The target is **exactly 35 unique training runs on MiRAGeNews**; diagnostics are not extra training runs. Use the existing seed roster in this order for reporting: `[7, 13, 42, 44, 46]`.

| Display name | Existing variant key | Existing override | Seeds | Dependency |
|---|---|---|---|---|
| Static | `static` | `model.geometry_mode: static` | 7,13,42,44,46 | None |
| Full DIVERGE | `full` | `{}` | 7,13,42,44,46 | None |
| Independent DGO | `independent` | `model.geometry_mode: independent` | 7,13,42,44,46 | None |
| JDE-only | `jde_only` | `model.geometry_mode: jde_only` | 7,13,42,44,46 | None |
| Direct-logit correction | `direct_logit` | `model.geometry_mode: direct_logit` | 7,13,42,44,46 | Full, same seed |
| Matched gating | `displacement_matched_gating` | `model.geometry_mode: displacement_matched_gating` | 7,13,42,44,46 | Full, same seed |
| Conditional gating | `conditional_gating` | `model.geometry_mode: conditional_gating` | 7,13,42,44,46 | None |

Canonical run ID: `<variant>__seed_<seed>`. Canonical key: `(dataset, mechanism_version, variant, seed)` within this cohort, with physical source/protocol/checkpoint identity retained. JDE-only requires the existing real training variant; never use a Full checkpoint intervention as its result. Preserve the existing variant-specific loss/stage behavior and parameter accounting, including intentional differences. Do not add a new research head, change baseline strength by modifying its algorithm, or share weights between independent variants unless the existing protocol explicitly does so.

### 3.1 Registration trap: existing 45-run suite

The existing YAML registers 29 variants: 4 multi-seed variants (`full`, `static`, `independent`, `conditional_gating`) and 25 seed-42-only variants. This is 45 training runs per benchmark. The existing `validate_suite` requires the full twelve-table variant registry. Adding the three single-seed controls to `multiseed_variants` would produce **57 registered runs**, not 35; removing the other variants breaks the current validation contract. The original pinned `run_suite` selects all registered runs for `execute` and has no arbitrary run-ID selector. Simply executing an edited YAML is therefore not a valid solution.

Implement a dedicated core-cohort registry and dependency-complete execution selection. It may reference a full underlying variant catalog/registration, but its active and reported core roster must be exactly 35 keys, with no unrelated training. The old 45-run plan, its locks and its reports remain unchanged. A new dedicated scoped orchestrator is preferred; use existing pinned `run_configuration`, curriculum, evaluation, completion, validation matching and retention primitives rather than copying numerical logic. If a new controller path is used, test its actual delegation and source identity. Never call the stock all-plan `execute` as a shortcut. A full source registration or catalog can contain inactive entries; the core summary must distinguish those from active work.

Suggested new namespace (not existing infrastructure): `outputs/experiments/mirage_news/diverge_core_validation_v1/`, with separate `outputs/experiments/diverge_core_validation_reports/`. Do not rename the method itself or conflate cohort ID with `mechanism_version`.

### 3.2 Reuse policy (six possible, zero assumed)

The historical physical root is `outputs/experiments/mirage_news/diverge_controlled/`. The new cohort may reference up to six historical seed-42 runs by read-only evidence pointers. If all six qualify, 29 new runs remain; if none qualify, 35 new runs remain. Do not advertise 29 as an unconditional count.

For every historical candidate, verify its original protocol seal, original effective config, original source hash, committed `result_completion.yaml`, `evaluation/evaluation_manifest.yaml`, artifact byte inventory, predictions, split membership, label mapping, data fingerprints, train-role hash, selected checkpoint identity and threshold provenance. Recompute metrics from raw predictions using the current verified reader. Validate matching receipts and same-seed Full references. Distinguish `checkpoint_retired` from a missing or corrupt completion artifact. A retired checkpoint can be valid reporting evidence if the complete receipt and all required artifacts survive; it is not automatically suitable for new inference or new dependent training.

Compare effective scientific configuration field-by-field with the new cohort target, allowing only explicitly enumerated non-numerical registration/path/reporting/retention differences. Do not expect raw config hashes to match across different protocol IDs or roots; preserve both original hashes and prove semantic equality via a documented canonical comparison. Never rewrite a legacy receipt, protocol hash, source identity, checkpoint metadata or config to force reuse. Do not copy old runs into new roots and present them as new runs. A read-only import should use the original physical root and its original definition/config in `load_run` or equivalent verified loader. Maintain an explicit provenance mapping from cohort key to physical origin and receipt hash.

If the original Vast store is unavailable locally, record `reuse_unverified`; ship runtime verification for the researcher. Report-only CSVs are historical context, not valid substitute evidence. If a candidate cannot qualify, mark it with a concrete reason and plan an independent rerun under the new cohort; never silently select between two runs by performance. Select the evidence origin by a deterministic provenance rule before inspecting outcomes. If an old Full reference is retired and needed for newly trained matched controls, determine the actual reference artifacts required; block the dependent or rerun the required Full plus dependent controls in a coherent same-seed group. Preserve old records and avoid mixing incompatible reference checkpoints. Reuse count must reflect that dependency closure.

### 3.3 Execution order, registry and recovery

- Register all 35 target keys, immutable effective configurations, dependencies and a cohort seal before execution. Preflight reports verified reusable / pending / blocked counts, planned training order, data/source IDs and estimated storage availability.
- Execute Full for a seed before either matched control for that seed, including validation displacement references. Other variants may follow a stable documented order. Default sequential execution on one GPU; do not introduce concurrent jobs or distributed training merely to increase utilization.
- Verify a completed run before skipping. A directory, `best.pt`, a log line, CSV or a user-supplied success flag alone does not establish completion. Keep a per-run state machine: pending, reusable_verified, running, completed_verified, failed, blocked_dependency, invalid_artifact (or equivalent). No double counting.
- Resume incomplete training using existing epoch-boundary semantics and compatible source/config/data/optimizer/RNG state. Preserve incomplete evaluation outputs and use the existing recovery flow. If a checkpoint is incompatible, do not silently restart or overwrite it; archive safely and make the recovery action explicit.
- Fail closed on data, provenance, numerical or source-integrity failures. Original validation quality gates remain report-only; a scientifically poor score is not grounds for skipping a run. Runtime failure is different from low performance. A reporting failure must not trigger retraining of committed evidence.
- Prevent concurrent writers to the same cohort, atomic/sealed state writes where feasible, deterministic re-entry, and safe interruption handling. Existing official prepared data and pretrained caches must be reused when valid.

## 4. Freeze numerical and experimental settings

Use `config/diverge_mirage_news.yaml` as the scientific reference; the following is a checked summary, not a replacement YAML. Generate effective configs from the source to retain all unlisted settings. Use explicit diff tests across the seven variants to detect unintended differences.

| Group | Frozen setting |
|---|---|
| Text / vision | `microsoft/deberta-v3-base` / `google/siglip2-base-patch16-224`, pinned revisions in YAML |
| Encoders | Both fine-tuned; gradient checkpointing enabled; existing tokenizer/processor behavior |
| Representation | Text length 256, image size 224, embedding 256, rank 16, 3 subprototypes/class, 2 classes |
| Geometry | `objective: discriminative_utility`; `qp_steps: 10`, backtracking, step size 1.0; existing Armijo/contraction/tolerance |
| Regularization | Proximal 1.0, trust radius 0.45, preservation 0.3, power 4, anchor drift, fraction 0.45, softmin temperature 0.15, epsilon 0.001 |
| Heads | JDE hidden 64; CAR hidden 32; evidence temperature 1.0 |
| Stage caps | Base 4 / evidence 2 / joint 6; patience 3; strict best on validation Macro-F1 |
| Learning rates | Base/evidence encoder 2e-5, head 3e-4; joint encoder 1e-5, head 1e-4 |
| Optimization | Effective batch size 32; auto microbatch/accumulation; weight decay 0.01; warmup 0.06; max grad norm 1.0; existing auto class weights |
| Losses | eta_base 0.5, eta_modality 0.25, eta_evidence 1.0, eta_correctness 1.0, eta_utility **0.0**; existing variant semantics |
| Roles | Calibration fraction 0.2, partition seed 7, existing locked train-role allocation |
| Threshold | Validation Macro-F1; 0.05–0.95, 91 grid points; tie closest to 0.5; selected checkpoint threshold frozen for test |
| Runtime | Existing precision auto, TF32 false, deterministic false, current auto-worker and memory-budget settings |

No DGO, JDE, CAR, preservation, objective, solver, stage schedule, threshold rule or hyperparameter changes are allowed in this task. Do not enable the inactive utility loss. A genuine numerical bug that invalidates the experiment is a blocker for this cohort; document and propose a separately versioned fix, rather than combining old/new numerical results. Report actual hardware, precision, batch resolution, library versions and RNG policy. Do not claim bitwise determinism when `deterministic: false`. Prefer same GPU class and environment as round 1 (reported RTX 5090, bf16); if hardware changes, report the confound and do not claim exact reproduction.

## 5. Data, roles and leakage safeguards

Keep official MiRAGeNews train, validation, and the five official test splits: `test1_nyt_mj` (ID), `test2_bbc_dalle`, `test3_cnn_dalle`, `test4_bbc_sdxl`, `test5_cnn_sdxl` (OOD). Labels: real=0, fake=1. No random resplit, sample deletion, label correction or replacement benchmark. Use full official prepared data on Vast; `max_samples_per_split: null` for production. No data preprocessing or dataset download on local beyond bounded fixtures. Preserve official pair-overlap exceptions (test2/test4 and test3/test5) and existing cross-split duplicate rejection. `reject_cross_split_source_ids: false` means source-level leakage exclusion is not established; report source audit status and known gaps, do not silently change protocol. Preserve group-aware analysis for shared content; do not treat repeated test pairs as independent.

Check locks for all splits, train/validation and test, plus `train_partition.yaml`; ensure roles and labels match across every cohort run. Verify CAR correctness fitting/calibration uses only allowed training-derived roles and preserves held-out group boundaries. Threshold fitting, checkpoint selection, matching and any tuning remain on the prescribed validation/training data. No test label may inform training, calibration, early stopping, control scale, solver settings or run selection. Existing test diagnostics may be reported as exploratory only. Keep validation-only oracles separate; never use their predictions as normal test results.

## 6. Fairness and matching audit

The existing trained controls are valuable but not automatically sufficient to prove geometry-specific superiority. Preserve their exact algorithms. Audit equal data/roles, encoders, training budgets, selection rule, effective batch size, seed roster and actual parameter use. Report trainable/total parameter counts, stage lengths, optimizer updates, selected checkpoint, threshold and compute for each variant; do not invent identical parameter counts or optimize an unfair baseline after test inspection.

For `direct_logit` and `displacement_matched_gating`, preserve the existing minimax-bisection validation-only calibration (bounds 1e-12 to 4.0, max iterations 40, relative tolerance 0.1, absolute displacement tolerance 1e-8, and all other YAML options). Use same-source, same-seed Full reference. Validate initialization before the first joint update and epoch-boundary matching, preservation of global/loader RNG, selected/final match and resume behavior. Direct-logit matches its centered-logit displacement; matched gating uses its existing two-component metric, not an invented common scalar.

Export initial status/scale/target/achieved, scale actually used in training, final status/scale/target/achieved, componentwise tolerances, relative error, zero-target/correction indicators, reference checkpoint hash, RNG receipt and eligibility flags. The existing reader distinguishes endpoint match from strict controlled-training eligibility; maintain both. An initially failed or degenerate zero-budget match cannot become eligible solely because final matching succeeds. Keep all measured classifier scores, including failed matching, but explicitly mark geometry-specific claims unqualified. Never drop a seed to make matching or significance favorable. Show all five individual matching statuses and a cohort-level qualification.

Round 1 showed substantially larger OOD Full displacement than validation. Report test displacement as a diagnostic without fitting to test. A successful validation match does not establish OOD intervention equivalence. Keep this limitation visible. No stronger new score correction, bias-only retraining or alternative gating mechanism in the 35-run cohort; those can be proposed for a separately registered follow-up.

## 7. Evaluation and reporting

### 7.1 Primary and secondary estimands

Primary per seed: arithmetic mean of the four OOD split Macro-F1 scores, with class labels `[0,1]` and the existing frozen validation threshold. Do not include ID, weight splits by size, or compute pooled Macro-F1 and label it split-mean. Use the canonical repository metrics and verify against `sklearn.metrics` on fixtures. For each split compute Accuracy, Macro-F1, class precision/recall/F1/support, confusion matrix, AUROC (when defined), and calibration metrics using existing definitions. Save raw probabilities, prediction, label, stable sample ID, group/pair ID, split, checkpoint/threshold identity. Keep ratios in [0,1] in machine-readable exports; explicitly suffix `_pp` for percentage-point differences and format `%` only in presentation.

Secondary views: ID metrics; per-OOD-split metrics; pooled OOD AUROC and pooled MF1 clearly named; DALL-E and SDXL generator-pooled MF1; worst-generator and generator gap (not confuse with worst-split); class recall and threshold diagnostics (existing fixed 0.5 where available); ECE/Brier and displacement. Report undefined metrics as NA with reason, not zero. Do not derive pooled AUROC from split AUROC averages. Diagnostic thresholds must never replace primary predictions or be picked by test performance.

### 7.2 Same-checkpoint mechanisms

Retain Full's existing diagnostic paths: disable adaptation, JDE-only intervention, independent adaptation, uniform/mean/shuffled evidence, unimodal evidence, CAR/preservation interventions, solver sweep and reliability diagnostics, as available under the existing policy. These do not add training runs. Retain provenance for selected Full checkpoint and frozen threshold; compare same sample keys and labels before computing transitions, WC/CW, net corrections and class-specific effects. Report solver residual, objective gap, convergence/reference qualification, latency scope and failure counts. Keep 50-step and 100-step sweeps exploratory; never substitute them for the 10-step Full result. No new full inference is permitted locally. Missing diagnostics remain pending or unavailable with reason (especially if weights retired), not reconstructed from aggregate summaries.

### 7.3 Five-seed statistics

For each method report all seed scores, mean, sample SD (ddof=1), median, min/max, and completion count. For incomplete cohorts retain measured per-seed rows; complete-cohort mean/SD in main comparison remains NA, with separately labeled provisional summaries if useful. A seed is the training replicate, not a sample or split. Do not pool 4 splits × 5 seeds as 20 independent replicates.

For all six Full-minus-control contrasts, align exactly `[7,13,42,44,46]`; compute paired differences in percentage points, mean, SD, wins/ties/losses, 95% paired t interval, paired standardized effect dz where defined, and two-sided paired t p-value as exploratory under its assumptions. Report exact sign-flip sensitivity (two-sided, enumerated for n=5) and its minimum attainable p-value 2/32=0.0625 for nonzero all-same-direction differences. Do not label lack of significance as equivalence or proof of no effect. Handle zero paired variance and missing data without NaN/Inf or fabricated p-values. Report conditional group bootstrap intervals only if raw group identities and existing method support them; clearly distinguish conditional sample uncertainty from training-seed uncertainty.

Create a **new exploratory six-contrast family for MiRAGeNews only**, using Holm adjustment across all six contrasts when all six eligible p-values exist; otherwise mark family incomplete, retain raw exploratory results. Matching-ineligible contrasts remain visible but cannot establish strict matched superiority; report qualification separately, do not silently shrink the family. Preserve the original `statistical_plan.json` family (Full vs JDE/direct/matched across two datasets) and its pending status; do not overwrite it or represent the new family as a completed confirmatory plan. Five seeds cannot supply a conventional two-sided exact-sign-flip p<0.05. Do not make claims based on the choice of more favorable test.

### 7.4 Deliverable reports (new cohort namespace)

Implement a read-only reporter capable of loading original and new evidence by explicit unique key mapping. Existing `load_sources` rejects duplicate canonical keys and assumes full suite roots; do not concatenate report revisions or pass both old and new roots indiscriminately. Verify raw artifact hashes and compare data memberships across selected records. Use the existing immutable hash-named report revision pattern with an atomic latest pointer, including source manifest, code identity and report inputs. No checkpoint loading or new training for report-only mode.

At minimum export the following (names proposed; document actual paths):

| Artifact | Required contents |
|---|---|
| `core_run_inventory.csv` | 35 rows, keys, status, original/new origin, dependencies, hashes, reuse and failure reasons |
| `core_seed_metrics.csv` | Per-seed/per-split measured scores and clearly labeled estimands |
| `core_main_results.csv` | Seven configurations, five seed columns, complete mean ± sample SD, n/5 |
| `core_paired_effects.csv` | Six paired contrasts, seed differences, CIs, p-values, Holm, effect and eligibility |
| `core_domain_metrics.csv` | ID, each OOD split, pooled generator diagnostics, class recalls |
| `core_matching_audit.csv` | Both matched controls × five seeds, initial/final/reference/RNG and cohort eligibility |
| `core_mechanism_diagnostics.csv` | Available same-checkpoint intervention and solver evidence; role and checkpoint identified |
| `core_run_metadata.csv` | Effective configs, parameter counts, losses, runtime, stages, threshold and selection evidence |
| `core_consistency_report.json` | Independent checks with pass/fail/pending, counts, reasons |
| `core_provenance.json` | Source, data, protocol, report and physical run identities/hashes |
| `core_statistical_plan.json` | Frozen new scope/estimands/family/assumptions, exploratory status |
| `core_tables.md` | Human-readable tables with completeness and limitation notes |
| `report_index.json` | Entire report revision inventory and hashes |

Reuse existing report export components as appropriate. The existing twelve paper tables T1–T8/S1–S4 and original 90-run registration must remain readable and unchanged. If producing updated twelve-table presentations from the core cohort, keep them as a separately identified revision/projection and merge only verified, unique compatible inputs; do not falsely mark unrelated rows or MM-Health complete. Show pending entries as NA. The primary deliverable is the scoped core report, not a fabricated completed paper table suite. Add a claim-status matrix with measured evidence, qualification, paired uncertainty and caveats; no pass criterion based on Full winning.

## 8. Local computational budget (mandatory)

The agent may run targeted unit tests and bounded integration/smoke tests only. Use CPU by default and existing tiny test-only encoders. No production configuration may select a synthetic encoder. Do not download pretrained weights or datasets to run tests; use cached assets only if already present and safe under this budget. If production encoders cannot be instantiated locally, verify adapter contracts using existing tiny fixtures and explicitly report pretrained/CUDA path as unverified.

| Work item | Local limit |
|---|---|
| Synthetic fixture | Prefer existing `tests/fixtures/diverge_cpu.yaml`: 4 train, 2 validation/evaluation per split, embedding 8, rank 4, image 8, batch 2, fp32 CPU |
| Additional synthetic tests | Up to 32 samples per test where necessary; tiny tensors |
| Real-data smoke | Optional; 8–32 total existing local records, no full split or download |
| Batch size | 1–4 |
| Training | 1 epoch per tiny stage, 2–10 optimizer steps per smoke invocation, hard stop at 10; use minimal fixtures to exercise all three stages |
| Model combinations | Only targeted lifecycle checks; registry/dispatch tests use test doubles at boundary, not 35 training executions |
| Full data / full GPU training | Forbidden locally |
| Numerical solver testing | Small tensors, including exact reference comparisons and gradients |
| Device | CPU preferred; small CUDA smoke only when available, no stress/auto-batch search at production scale |

Enforce limits programmatically for smoke mode. A production run action cannot be reachable from a test by a missing argument or default. Use temporary roots and separate identities for synthetic/non-measured results, and prohibit those from entering measured core reports. Avoid touching the actual Vast or local production outputs. Use fixtures with both labels and stable IDs. Do not set production max-sample limits, stage caps or encoder IDs to test settings. Mark tests skipped due to missing dependencies accurately; never fabricate a passing receipt.

## 9. Implementation test matrix

Write or extend automated tests where existing coverage is insufficient. Do not refactor working mathematical modules for style. First run relevant existing regression tests to establish baseline behavior. Keep the test suite bounded by section 8. Use synthetic/mock inputs exclusively at designated test boundaries, not in production code. Test all 35 planned keys without actually training them.

| ID | Required test | Expected behavior |
|---|---|---|
| P01 | Exact roster and deterministic ordering | 35 unique active keys; seven variants × five seeds; no other training dispatched |
| P02 | Dependencies | Same-seed Full precedes matched controls; wrong/missing Full blocked; no accidental cross-seed reference |
| P03 | Configuration immutability | Variant settings match existing overrides; all common numerical settings preserved; production/smoke separation |
| P04 | Existing plan protection | Original 45-run plan, protocol, outputs and report revision unchanged; new namespace only |
| P05 | Numerical delegation | Actual pinned import tree and source hash verified; missing commit, altered cache, incompatible current source rejected |
| P06 | Evidence origin | Original and new physical run IDs remain traceable; duplicate or ambiguous cohort origin rejected |
| P07 | Reuse with valid receipt | Complete compatible historical artifact reused without training/model loading; count reflects all eligible runs |
| P08 | Reuse rejection | Missing/tampered receipt, prediction, split/label/role mismatch, source/config mismatch rejected; no report-only CSV substitution |
| P09 | Checkpoint retirement | Valid retired result readable; unavailable reference blocks new dependent as appropriate; no old cleanup side effect |
| P10 | Resume and idempotence | Incomplete epoch-boundary resume restores compatible state; complete rerun skips; incompatible checkpoint rejected |
| P11 | Failure/recovery | Failed Full blocks dependents; failed evaluation archived safely; report failure does not rerun completed training |
| P12 | Matching | Same-seed provenance, target shape, tolerance, RNG preservation, startup/final qualification, zero-target and failed-start behavior |
| P13 | Mathematics | Existing PSD/positive-definite metric, prototype logits, Jacobian, projected solver constraints and reference objective/gradient tests pass |
| P14 | Forward/backward | Tiny base/evidence/joint lifecycle; intended detach/freeze and optimizer groups; finite losses, active gradients, parameter update |
| P15 | JDE-only path | Independently trained geometry_mode selected; no Full intervention misreported as independent training |
| P16 | Threshold | Selected validation threshold applied unchanged on test; no test fitting; threshold identity consistent |
| P17 | Canonical metrics | Known confusion/probability fixture; sklearn MF1; split mean != pooled where constructed; ID excluded from OOD |
| P18 | Paired statistics | Correct seed alignment, sample SD, CI, Holm, sign flip; missing/zero variance handling; no pseudo-replication |
| P19 | Ineligible matching | All measured scores preserved; strict claim status unqualified; family not quietly reduced |
| P20 | Reporter integrity | Read-only, hash-verified input/output, deterministic revision, pending handling, duplicate key rejection |
| P21 | Synthetic isolation | Smoke result cannot enter measured tables, published refs or production run store |
| P22 | Operational lifecycle | CLI plan/preflight/smoke/summarize do not launch full training; explicit execute only; bounded test output |
| P23 | Logging | tqdm coverage and sklearn classification report after validation epochs when that stage has classifier outputs |
| P24 | Regression | Existing source guards, retention, official role locks and twelve-table reporting not weakened |

Minimum end-to-end local smoke: fixture data → existing encoder adapter contract → representation → prototype geometry → JDE/CAR → DGO or appropriate control → loss → backward → optimizer → checkpoint save/load → resume → validation threshold → test evaluation → report. Use a fixture for a Full run and representative matched control with reference lifecycle; JDE-only and independent/static/gating dispatch logic must be verified with tiny forward checks or existing tests. Ensure required active gradients are finite and nonzero on suitable non-degenerate fixtures; intended frozen parameters and inactive branches may correctly have no gradient. Check finite logits/probabilities, valid class dimensions and bound constraints. Run gradient checks in suitable precision with small tensors, avoiding numerical ambiguity at nonsmooth boundaries. Test production adapter/schema compatibility without claiming real pretrained inference quality.

Suggested bounded commands (inspect tests and actual entry points first):

```bash
python -m unittest discover -s tests -p 'test_diverge_solver.py' -v
python -m unittest discover -s tests -p 'test_diverge_protocol.py' -v
python -m unittest discover -s tests -p 'test_source_execution.py' -v
python -m unittest discover -s tests -p 'test_diverge_retention.py' -v
python -m unittest discover -s tests -p 'test_diverge_reporting.py' -v
python -m unittest discover -s tests -p 'test_diverge_integration.py' -v
```

Run any other impacted existing tests and newly implemented core tests subject to the local budget. Do not execute an unknown test suite until its resource use is inspected. Record actual commands, pass/fail/skip counts, duration, fixture sizes, device, dependency versions and relevant error traces. Distinguish tests not executed from tests passed. A CPU smoke is not a CUDA deployment certificate. No full-scale benchmark metric may be reported from this stage.

## 10. Operational requirements and GPU deployment

Preserve existing `tqdm` infrastructure for preparing/reusing data, planning, loading and verifying sources, training, validation, evaluation, diagnostics, experiment dispatch, and reporting where meaningful. Show run index / total pending, variant, seed, stage, epoch, batch progress, loss and LR without flooding logs. Print `sklearn.metrics.classification_report` for validation after each classifier-bearing epoch (do not handcraft an imitation; preserve any distinct evidence/CAR-stage metrics). If the pinned trainer does not already meet this logging requirement, document the gap; do not edit numerical code in the frozen source to add it. Any logging-only wrapper must not change RNG, gradients, data order, optimizer or decisions. A logging discrepancy is not license to alter numerical identity.

Keep the existing runtime auto-selection of CUDA, compatible precision, memory-aware microbatch and accumulation to target effective batch 32, workers, pinned memory, nonblocking transfer, and gradient checkpointing. No speculative speed-up that changes numerical behavior. Do not install dependencies at runtime. Preserve existing Python environment conventions, `requirements.txt`, pinned pretrained revisions and supported Transformers APIs. Test imports and schemas under available versions; don't claim compatibility with untested releases. Provide exact environment preflight on Vast.ai, including actual Torch/CUDA/driver/GPU capability, bf16 support, dependencies, disk and data availability. Do not assume all Vast GPU instances have identical memory or capability. No new multi-GPU support is required unless already supported and validated. Report deviations in runtime settings.

Preserve full logs, effective configuration, training history, validation predictions/threshold, selected checkpoint metadata, evaluation predictions and diagnostics. For new cohort outputs, retain Full reference checkpoints and all dependency-required artifacts until dependencies finish and scientific verification is committed. Prefer retaining all seven selected best checkpoints when disk budget permits for reproducibility; otherwise apply explicit dependency-aware retention and document what additional inference becomes unavailable. Never delete original outputs, unknown files, prepared data, pretrained cache or historical checkpoints. Reuse the existing verified cleanup/retirement contracts or implement a scoped equivalent with receipts and regression tests. No recursive cleanup. For 29 additional curricula, plan capacity for at most 348 stage epochs before early stopping (12 per curriculum); 35 curricula would have at most 420. Actual GPU hours and storage must be measured or estimated from real comparable profiles, not invented from local fixtures. Check dependencies and disk space before running.

## 11. Required execution interface and Vast.ai handoff

Deliver a simple, documented interface for the researcher. Suggested new entry point: `tools/core_validation.py`, with the cohort configuration `config/diverge_core_validation.yaml`. These are proposed names to implement, not files present in the supplied ZIP. If equivalent names are chosen, the final runbook must provide exact tested commands. A new top-level tool may support subcommands without changing existing public benchmark scripts, which retain their single-YAML argument contract. No hidden manual edits between runs. No user-side ad hoc Python snippets for normal execution.

Recommended command contract:

```bash
# Existing environment and source preflight (on Vast.ai)
python scripts/check_env.py config/diverge_mirage_news.yaml

# Verify/reuse existing data; prepare official data only on Vast if necessary
python scripts/prepare_data.py config/diverge_mirage_news.yaml

# New interface implemented by Agent 01
python tools/core_validation.py plan config/diverge_core_validation.yaml
python tools/core_validation.py preflight config/diverge_core_validation.yaml
python tools/core_validation.py execute config/diverge_core_validation.yaml
python tools/core_validation.py summarize config/diverge_core_validation.yaml
```

Semantics:

- `plan`: deterministic 35-key registry, effective configs, source/data requirements, no model training, no full preprocessing. May work in a plan-only state with explicit unverified source/data; do not represent it as production-ready until preflight passes.
- `preflight`: verify pinned source, data/role locks, production environment, old artifacts, dependency closure, storage, and seal the execution/reuse selection. No training. Display `35 total = verified reuse + pending new + blocked` without overlaps. Clearly identify whether 29, 35 or another number must execute.
- `execute`: explicit full-scale action run **only by the researcher**. Refuse synthetic configs or unresolved mandatory preflight blockers. Execute only pending target runs, preserve source locks, resume and skip verified completed ones. The same command can be rerun after interruption. Print exact final report location; do not make scientific claims automatically.
- `summarize`: read-only, no model load or training, export all available measured core evidence and pending rows. It must work after a training or report interruption.
- Provide a separate safe `smoke` invocation or documented unittest commands with enforced small fixture budget. No accidental full training defaults.

Add explicit guards for local test mode and the production execution command. The agent must not invoke production `execute` even if a GPU is detected. If the original artifact store is on a previous Vast instance, give instructions for mounting/recovering the original complete run directory (not only the result ZIP). Provide a new-run fallback if the old store cannot be recovered, but require compatible numerical source. Do not assume `/workspace/BMRGA` exists on every instance; use it as the existing runbook example and make paths configurable through established mechanisms.

Handoff instructions must include: branch/commit to deploy, required original pinned revision, exact project root and environment assumptions, data/cache directory mapping, where to place the existing raw run store, plan/preflight/execute/resume/summarize commands, expected run counts, logs to inspect, error recovery for missing commit/source mismatch/data mismatch/dependency failure/disk/OOM/report error, result directory to download in full. Any hardware verification not performed locally must be clearly deferred to the researcher preflight. Do not guarantee GPU runtime or full benchmark success.

## 12. Repository deliverables and code quality

Use a dedicated branch (suggested `diverge/v1-core-validation`) from the user's current working state. Preserve existing source and archive branches. Do not commit or push automatically without the user's workflow authorization; provide a diff and commit-ready changes. The implementation should be modular, readable, typed where useful, deterministic in orchestration, and tested. No production TODOs/placeholders, fake metrics, silent exception swallowing, dummy implementations, hardcoded success hashes or unbounded loops. Test doubles belong only in tests. Avoid unnecessary dependencies. Use standard library and existing dependencies wherever possible.

Required handoff artifacts:

1. Integrated source changes, scoped cohort config and runnable orchestrator.
2. Automated test files covering section 9; bounded local test fixture(s).
3. `docs/DIVERGE_CORE_VALIDATION_RUNBOOK.md` — exact commands, expected output, resume/reuse, Vast.ai handoff, and troubleshooting.
4. `docs/DIVERGE_CORE_VALIDATION_AUDIT.md` — source audit, current gaps, design rationale, source/config invariance proof, provenance mapping, matching policy, file changes, test evidence, outstanding blockers.
5. `docs/DIVERGE_CORE_VALIDATION_TEST_RECEIPT.json` (or equivalent) — actual test commands, statuses, environment, budgets, results, exceptions; no fabricated success.
6. A plan/preflight example produced from synthetic or planning-only mode, explicitly identified as non-measured; no mock performance tables presented as experiment results.
7. `docs/DIVERGE_CORE_VALIDATION_HANDOFF.md` — concise readiness decision, checklist for researcher, known caveats and exact final report artifacts.

New files above are requested deliverables, not claimed existing repository files. Use existing tests/modules rather than duplicate logic. Include an implementation traceability matrix mapping each requirement to actual paths/functions/tests. Explain any deviations from suggested filenames or architecture.

## 13. Acceptance gates — implementation readiness only

| Gate | Pass condition |
|---|---|
| G1: scope | Core roster exactly 35; JDE-only real training config; no unrelated training |
| G2: numerical identity | Verified pinned numerical bytes; no mechanism change or weakened source checks |
| G3: protocol safety | Original plans, locks, result stores and report revisions unchanged |
| G4: reuse | Correct origin/receipt verification, explicit status, deterministic selection, safe fallback |
| G5: dependencies | Matching references same seed and correct checkpoint; retirement/resume safe |
| G6: data | Official split/role/label contracts enforced; no test-based selection |
| G7: matching | Existing calibration and qualification semantics retained; ineligible results visible |
| G8: tests | Required bounded tests passed; any missing capability explicitly blocked/unverified, no false pass |
| G9: reporting | Complete scope inventory, correct estimands, seed statistics, provenance, pending states; read-only export |
| G10: deployment | Exact operational commands, environment checks, reproducible logs, clear handoff |
| G11: local budget | No full-scale training/data/evaluation or cloud execution by Agent |
| G12: integrity | No target numbers, synthetic leakage, result cherry-picking or unsupported claims |

Use the following final status vocabulary:

- `LOCAL_IMPLEMENTATION_VERIFIED`: implementation and mandatory available bounded tests verified; not a claim of production execution or performance.
- `READY_FOR_VAST_PREFLIGHT`: code and handoff ready; production source/data/CUDA/old-artifact verification still required on Vast.
- `BLOCKED`: unresolved requirement prevents safe execution; specify exact blocker, evidence and recovery.
- `PRODUCTION_PREFLIGHT_PASSED`: may be issued only after actual production preflight, not from local synthetic tests.

The agent must not claim `FULL_EXPERIMENTS_COMPLETED`, scientific superiority, publication readiness or SOTA. Completion of all 35 actual training runs is the researcher's responsibility; a later scientific analysis evaluates results.

## 14. Scientific decision rules after researcher execution (for analysis, not code acceptance)

Report the findings impartially. If Full consistently beats Static and JDE-only, evidence for adaptation/geometry improves; if not, report the competing mechanisms as viable explanations. If Full beats Independent, report coupling support with effect magnitude and uncertainty; if not, coupling necessity remains unsupported. If matched controls lose but qualification or OOD intervention equivalence is limited, do not claim a decisive geometry-specific result. If Full has higher AUROC but lower MF1, investigate decision calibration as a diagnostic, not a license for post-hoc threshold selection. Preserve domain-specific and class-specific trade-offs, even when average performance improves. Do not infer CAR's contribution from the seven-run cohort alone: trained w/o CAR and preservation ablations are outside its scope. Existing same-checkpoint interventions can inform but not settle this question. Do not choose 50 solver steps based on observed OOD scores.

After the researcher returns complete measured results, recommend DGO changes only in a separately versioned DIVERGE v2 specification. The present assignment ends with a validated v1 engineering pipeline, not a major methodological update.

## 15. Final response required from the agent

After implementation, return a concise engineering handoff with:

- What was already implemented versus what changed, with exact paths and diff summary.
- Cohort plan: exactly seven variants, five seeds, total 35, conditional verified reuse/new/blocked counts and dependencies.
- Numerical-source verification and proof that the original scientific protocol and artifacts were preserved.
- Test matrix outcomes, actual local resource budget, and any tests not executed or skipped.
- Exact commands the researcher can run on Vast.ai, expected registry/logs/reports and resume instructions.
- Known scientific/engineering limitations, any hard blockers, and the readiness status from section 13.

Do not stop after drafting a plan: implement, test, audit and document all feasible requirements. Do not perform full experiments. Do not rewrite this specification to make an unmet requirement appear satisfied.

---

## Appendix A. Source grounding and scope decisions

The specification was prepared from the supplied `BMRGA-Net(2).zip` and `DIVERGE_results.zip`. Directly inspected: original MiRAGeNews YAML, runbook, planner and validator, pinned source execution, read-only reporting loader, paired statistics implementation, fixture configuration, run inventory and result provenance. The original Git history, Vast raw run artifacts and checkpoints are not contained in these two ZIPs. The reported six completed runs are therefore candidate reuse, not independently verified reusable physical artifacts. The actual 35-key scoped controller, proposed new filenames, test matrix, reporting schemas, exploratory six-contrast family and local resource limits are **requirements for future agent implementation**, not features claimed to exist today. The choice to limit this first cohort to MiRAGeNews preserves the researcher's priority of validating core mechanisms before a major update or external benchmark campaign.

**End of specification.**
