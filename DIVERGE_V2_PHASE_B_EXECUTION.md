# DIVERGE V2 — Phase B: Official OOD Core Mechanism Validation

**Research implementation, verification and Vast.ai execution specification**  
Version: 1.0 | Scope: MiRAGeNews, Phase B (`core`) | Status: implementation directive, not a measured Phase B result  
Audience: coding agents maintaining the current DIVERGE V2 repository and the researcher executing full experiments.

## 0. Mandatory directive and division of responsibilities

Implement and integrate the complete Phase B workflow in the actual repository. Do not stop at a plan, recommendations, pseudocode or another specification. Inspect existing code, make minimal compatible changes, debug, test, and produce exact executable commands. The researcher, not the agent, performs all full-scale training and official benchmark evaluation on Vast.ai.

**This is not DIVERGE V3.** Do not invent a new mechanism, replace encoders, tune against official test results, increase prototype rank, change the objective, alter evidence gates, or silently modify training hyperparameters to improve performance. The intended work is verification, repair of execution/evaluation integrity, experimental registry completion, and measured scientific reporting. Any necessary numerical change must be explicitly classified, versioned and approved; invalidate only the evidence actually affected. Do not weaken any control to favor the principal method.

Read this entire file and the existing `DIVERGE_V2_MAJOR_UPDATE.md` before editing. This file supplements its §§6–14 for Phase B, preserving the mathematical definitions and all compatible requirements. It supersedes only Phase B operational decisions explicitly stated here (including the additional A6/A7 comparison and retention safeguards). Resolve conflicts in a written audit; do not silently reinterpret the scientific estimand.

| Responsibility | Coding agent | Researcher |
|---|---|---|
| Repository audit, code changes, tests, local smoke | Required | Review |
| Historical artifact and provenance verification | Required using available artifacts | Provide server-side artifacts if needed |
| Candidate decision and approval of selection lock | Prepare evidence; no autonomous decision | Approve explicitly |
| Phase A checkpoint recovery or full re-execution | Prepare commands only | Execute if required |
| Phase B 5-seed cohort and full OOD evaluation | Implement commands; never execute full jobs | Execute on Vast.ai |
| Reporting, recomputation, scientific interpretation | Implement and audit | Review measured results |
| Final architecture and Phase C authorization | Provide decision report | Decide |

Local limit: CPU preferred; synthetic batches 4–32 examples; real-data smoke 8–32 examples only if already available; batch 1–4; at most 10 optimizer updates per smoke invocation. Small tensor/FP64 unit tests and offline analysis of existing result files are permitted; no full dataset preprocessing, full model training, full development re-evaluation, official test inference, multi-seed training, stress testing, cloud job execution, or automatic launch of dependent experiments. Test the planner and exporter with synthetic manifests. Do not download large datasets or checkpoints without researcher authorization. No fabricated metrics or readiness claims.

## 1. Source of truth and Phase A evidence ledger

Inspect these inputs (or their exact corresponding repository/server artifacts):

- `DIVERGE_V2_MAJOR_UPDATE.md` — mathematical and experimental contract, especially §§3–7, 9–14.
- `DIVERGE_results_v2.zip` — actual Phase A export, including `data_roles.json`, `development/plan.json`, `preflight.json`, `selection_summary.{json,csv}`, 24 top-level `development/A*__seed_*/` run directories and `reports/development/<report_id>/`.
- `DIVERGE_results_v1.zip` — historical V1 comparison context only; not Phase B training evidence. `DIVERGE_CORE_MECHANISM_VALIDATION.md` is the earlier engineering contract.
- Current V2 source tree, Git history, configuration(s), actual server run store, model weights, checkpoints and environment. The Phase A ZIP is a result export, not a complete source/checkpoint distribution. Do not assume that a receipt implies a file still exists.

Observed Phase A registry: dataset `mirage_news`; mechanism `diverge_v2`; phase `development`; protocol `prototype_resolved_initial`; 24 runs, 12 arms × seeds [7,42]. Official test evaluation disabled. Plan SHA-256 recorded in the export: `6f24a0a4ae71899a3c5d200bbb973d5dc2bffa1f4a62df3f6f2d9a9bdbb2b505`. Roles SHA-256: `5abc44e12995968cdc30f0b655c2e0d84ed4e4e4116590e311b1ffd9c3a0a83c`. These are historical logical hashes, not a substitute for validating the actual hash algorithm or current files. Read the canonical serialized values and verify them using repository code.

| Phase A evidence | Observed value / implication |
|---|---|
| A6 independent PR-DGO + directed transfer | Mean dev MF1 98.9488496%; stress 98.3982048% |
| A7 A6 + conditional coupling | Mean dev MF1 98.9488420%; stress 98.7987206% |
| Selection recommendation | A7; `automatic_freeze=false` |
| Locked candidate | None in historical Phase A plan |
| Selection vs diagnostic full predictions | 102 disagreements / 47,952 aligned sample-view-seed records, all 24 runs affected |
| Native-objective FP64 reference qualification | 244/256 in Phase A diagnostics; inspect individual failure statuses |
| A11 metric-gate matching | Both development seeds outside tolerance; do not label matched |
| A10 direct-logit matching | Both development seeds qualified in the historical report; revalidate after any relevant repair |
| Retention | `keep_best_arms=[A6,B8]`; A6 best retained according to receipts, A7 best retired |
| Role grouping | `incomplete_source_ids`; near-duplicate coverage bounded, 2,607 truncated candidate rows |
| Official OOD results in V2 export | None |

The archive has no `.pt` checkpoints. Obtain exact checkpoint availability and hashes from Vast.ai before requiring replay. Historical source continuation receipts exist; inspect actual diffs and bindings rather than assuming equivalence. Phase A's report-level `status=incomplete` reflects no measured test runs; this alone does not invalidate completed development training.

Historical V1 OOD MF1: Full 88.1605 ± 3.2489%, Independent 89.2875 ± 2.6420%. These are contextual targets of comparison, not pass thresholds, and were produced under a different role/training protocol. Do not merge them into the matched Phase B statistical cohort.

**Working hypotheses, not established facts:** PR-DGO can provide non-rank-one task directions; Phase A realized effective rank remains close to one. Directed transfer shows favorable recipient NLL behavior in disagreement subgroups, but downstream classification utility is not established. CAR and conditional coupling have not yet demonstrated robust necessity. Development accuracy is near saturation, and image blur/brightness stress is not equivalent to generator OOD. Do not infer V2 test performance from 98–99% development scores.

## 2. Audit first: exact implementation inventory

Locate actual entry points and definitions for variant dispatch, model construction, PR-DGO objective, v1 references, role partition, stage trainer, auxiliary refits/calibration, checkpoint selection, checkpoint restore, diagnostic forward, matching, numerical reference, retention, plan/freeze/run/report/export and test access. Map each to file path and symbol in `docs/DIVERGE_V2_PHASE_B_AUDIT.md`. Record missing features, current test coverage and source tree revision/hash. Do not assume the earlier proposed `scripts/diverge_v2.py` interface exists unchanged.

Audit all candidate differences using expanded configs, effective runtime flags and actual forward/loss branches rather than names. Check base anchor vs learned targets, local vs directed vs fixed evidence, geometry vs score/gate controls, coupling, radius, cost and supervision. Verify historical V1 remains executable or document exact unavailable dependencies. Record train/eval/report hashes separately; hash relevant source closure, environment, encoder model revisions and data manifests. Ensure old result directories are read-only to new runs. Pin final numerical source and verify dirty-tree handling.

Deliver an execution impact matrix for each repair: `report_only`, `diagnostic_only`, `evaluation_numerical`, `training_numerical`, `data_or_protocol`. Include affected artifacts, replay/retraining requirements and new protocol IDs where needed. A change in checkpoint selection, calibration, inputs or train loss is not report-only. Do not pretend fixed code reproduces previous metrics without evidence.

## 3. Pre-Phase-B verification blockers (P0)

### 3.1 Canonical prediction parity

Reproduce the 102 disagreements offline from the exported CSVs before changing code:

- For each of the 24 top-level runs, join `development_predictions.csv` with `diagnostics/predictions.csv` filtered to `condition=full` using `(id, view, role)`; separately assert equal targets, complete coverage, unique keys, same class mapping, threshold and threshold convention. Exclude stage-level prediction CSVs.
- Compare `prob_0`, `prob_1`, base scores where present, prediction labels, sample/view counts and per-view MF1. Record per-run disagreements, maximum probability/logit difference, threshold distances, input hashes and missing keys. Never drop mismatching rows to obtain agreement.
- Investigate actual code paths; likely causes to test, not assumed facts: mismatched auxiliary/calibrator state, checkpoint saved before/after refit, wrong stage/epoch, dropout/eval mode, inconsistent clean/stress realization, AMP/precision or batch composition, different threshold/rounding, stale cached features or different readout branch.
- Establish one canonical evaluation implementation and immutable evaluation bundle, including model parameters/buffers, CAR and utility states, calibration parameters, preprocessing/view config, threshold metadata, precision, source and checkpoint hashes. Both selection and full diagnostics must use that bundle. Diagnostic `full` must reproduce the canonical forward, not a separately refitted approximation.
- Compare in-memory selected state, serialized/reloaded selected state and diagnostic path on bounded fixtures. Include a deliberately perturbed auxiliary state and altered stress seed as negative tests. Do not fix parity by copying labels from one CSV to another.
- Predeclare numerical tolerances and precision/backend conditions before real replay. Suggested CPU FP32 `atol=1e-6, rtol=1e-5` for probabilities/logits as appropriate; AMP tolerance must be justified and tested separately. Identical deterministic input/state must give the same decision labels; record near-boundary cases explicitly, do not hide flips inside numeric tolerance. Ensure deterministic ordering and batch-size parity within justified tolerance.
- Output `prediction_parity_audit.csv`, `prediction_parity_summary.json`, immutable bundle manifest and regression tests. A passed smoke fixture is not proof that historical full runs have parity.

**Historical recovery decision:** If only diagnostic output was wrong, preserve original selection evidence, replay diagnostics against the authentic retained selected bundle and issue a new receipt. If selection/evaluation changed, regenerate development scores and recommendation from corrected canonical outputs before freeze. If training numerical behavior or role membership changed, register affected Phase A reruns under a new compatible protocol before selecting. If checkpoint/auxiliary state is missing, mark `replay_blocked_missing_artifact` and have researcher restore or rerun explicitly. Never reconstruct missing original evidence by substituting another seed or a new checkpoint. For A6/A7, require qualified canonical development evidence for both seeds before selecting one or treating either as a paired challenger. If repairs affect all 24 selection results, revalidate all affected candidates; do not compare stale and repaired scores as if identical. No official test evaluation until candidate-selection-relevant blockers are resolved.

### 3.2 Checkpoint retention and source continuation

Inspect `completion.json`, `retention.json`, calibration/teacher snapshot receipts, `best.pt`/`last.pt` and stage dependencies. Historical A7 best checkpoints were retired in the exported receipts; verify backup availability on Vast.ai. A fresh Phase B retraining does not magically repair historical Phase A selection/diagnostic consistency. Provide a separately approved development replay/rerun command if recovery is impossible. Do not rerun all Phase A automatically.

Change retention prospectively and with approval: preserve selected best full model **and all required auxiliary/calibration states** for both A6/A7 when available, plus all Phase B arms until reporting, parity, intervention and matching dependencies are complete. Save last resumable state for active jobs. A compact inference bundle may replace optimizer-bearing best checkpoint for completed runs only after strict reload and numerical parity tests; keep full resume state while needed. Archive to researcher-approved storage; no destructive cleanup by default. Verify hash and reload before retirement; write receipts. Never edit old retention receipts. A Phase A receipt lists a best checkpoint of ~3.33 GB; 55–60 such files alone would occupy ~183–200 GB decimal, before stage states, caches and dataset. This is a historical size-based rough estimate, not a guarantee; measure actual free space and per-run storage, plan sequential retention/archival, and fail safely if insufficient. Do not assume one GPU or disk size.

Inspect source-continuation changes, including the reported FP64 confidence-diagnostic patch, via actual revision/diff and tests. Classify whether numerical training, evaluation or reporting changed and issue a continuation receipt only where equivalence is demonstrated. If historical source is unavailable, mark provenance verification blocked; do not invent Git history.

### 3.3 FP64 reference qualification and solver correctness

Read the frozen problems (`diagnostics/frozen_problems.npz`), reference tables and native objective identifiers. Investigate all 12 historical unqualified native references. On small frozen problems verify analytical gradient/Hessian against autograd/finite differences, feasibility, projected gradient/KKT residual, objective recomputation, stability at saturated probabilities and active bounds, and native-vs-reference comparability. Use FP64 independent optimizer, appropriate tolerances, documented iteration budget, multiple starts only if appropriate. Do not classify library success alone as qualification; do not compare different objectives as a meaningful optimality gap. Keep native and alternative reference objectives separate. Report residual, feasibility, signed gap, scale and failure reason. Reference failures may remain explicitly unqualified if irrecoverable; they block claims using those references, not necessarily all classification runs. A systematic objective/gradient/feasibility bug blocks Phase B. Default 10-step solver is a finite-step approximation, not a guaranteed converged solution. Do not change solver budget merely to improve test performance.

### 3.4 Data roles, leakage and stress realization

Verify canonical Phase A role manifest from official training: fit 6,499; reliability_fit 1,501; calibration_A 500; calibration_B 501; development 999. All 10,000 samples accounted for, no group leakage according to available grouping; development clean/stress views share the same IDs, not independent samples. Historical policy uses role seed 7, source ID field `source_id` non-authoritative, bounded near-duplicate candidates. Record actual label support and group sizes; do not change these roles per training seed. Audit exact image/text/pair duplicates, available source IDs, normalization, near-duplicate candidate truncation and potential cross-role/official split leakage using authorized membership metadata only before freeze. No test-label-driven removal or tuning. Agent tests audit logic on fixtures; researcher runs full membership audit as required. Distinguish exact checks, partial source grouping and bounded near-duplicate coverage. Do not claim zero leakage when metadata is incomplete. If material leakage is confirmed, stop and version the corrected protocol with new development evidence; retain original split as historical, not quietly remap. If metadata cannot be recovered, report coverage limitation and predeclare eligible claims.

Inspect deterministic stress transforms from actual config (historical blur radius 1.0 and brightness perturbation 0.15; text unchanged). Fix reproducibility only, without adding new corruptions or selecting a new stress recipe after looking at OOD. Hash transformed input/cache and view identity; seed view transformations independently of loader order and worker count. Ensure test2–test5 receive official preprocessing, not training stress augmentation. Prohibit official test feature/label access by any development-stage selection, auxiliary fit, matching or calibration callback.

### 3.5 Fair control matching

Inspect A10/A11 matching receipts. Preserve native controls; do not treat historical A11 as successfully matched. Recompute on canonical authorized development clean/stress records only, using registered criterion definitions, nonzero reference relative tolerance 10% and declared near-zero floor. Use B8 as Phase B matching reference for the corresponding seed; do not hardcode A6 if A7 selected. Retain actual scales, objective, target/achieved distributions and qualification per criterion, sample hash and reference hash. Direct-logit matching is score-space only; metric gate must change actual geometry and read out exact prototype logits. Train at native meaningful scale (no tiny gradient-starving multiplier); post-training matching does not retroactively prove fair training dynamics. If joint matching is infeasible, keep unmatched arm and mark `outside_tolerance`; do not force matching, drop seeds or relax tolerance after OOD. Treat remaining unqualified matching as a limitation to that contrast, not a reason to suppress native results.

## 4. Candidate lock: A6 versus A7, before any official test

Historical selection policy: mean clean/stress development MF1; tie tolerance 0.0001 on [0,1] scale (=0.01 pp); worst-view MF1 then lower solver steps then arm ID. Historical minimum meaningful delta 0.002 (=0.20 pp). A6 and A7 are effectively tied in mean, and A7 wins the registered worst-view tie-break. A6 is a simpler independent candidate with favorable same-checkpoint diagnostics; those are supplemental, not a silent new tie-break. Neither is automatically frozen.

1. Generate corrected/qualified development selection report under the original policy after §3. Reproduce historical recommendation if inputs are unchanged; otherwise transparently explain change. Use original tolerance and order. No official test outcomes allowed.
2. Present A6 and A7 to the researcher (alongside all eligible arms); report mean and worst-view MF1, seed effects, parity/replay status, native reference qualification, actual checkpoints, matching, mechanism limitations and selection-policy recommendation. Recommendation remains provisional until evidence repaired.
3. Researcher explicitly approves one principal candidate. Default to the qualified registered recommendation (historically A7) if researcher agrees. A6 may be selected for parsimony only through a documented prospective decision/amendment made before Phase B test access; record deviation and rationale, do not pretend it was the original automatic recommendation. If corrected development evidence recommends a different arm, pause for explicit researcher decision and update the registry before test access. No auto-select from official scores.
4. Register the other A6/A7 architecture as a prespecified comparator (B11 below), with five paired seeds, when A6/A7 is the principal candidate. If A7 principal, B11=A6 is a trained coupling removal; if A6 principal, B11=A7 is a trained coupling extension. A fixed-checkpoint zero-coupling intervention is complementary and does not replace this trained comparison. Do not make both co-primary candidates and choose a winner on test. A post-test decision to change architecture is exploratory and requires independent confirmation.
5. Persist immutable `selection_lock.json` binding candidate, exact variant flags, architecture/source/config/role hashes, selection report and completion receipts, candidate rationale, approval record, numerical/training/threshold/matching policies, seed roster, comparison family, eligibility, official test access authorization and protocol ID. Bind the comparator explicitly, not via a mutable alias. Freeze before training/evaluation entry points that may access test. A lock mismatch must fail closed. Never auto-freeze or use `--force` to bypass a missing lock.

## 5. Phase B registry: mandatory full cohort

Use the five paired training seeds `[7,13,42,44,46]` for every distinct arm. Fixed role partition, training schedule, model initialization policy, data augmentations, auxiliary supervision where relevant, early selection and threshold recipe. Retrain each arm from its declared initialization under V2 roles, not from historical V1 final checkpoints or Phase A candidate weights. Phase A development results are not reusable Phase B results merely because seeds overlap. Reuse only if a run is already a fully verified Phase B run with exact immutable identity and all required receipts; default expectation is fresh Phase B training. Never treat fixed-checkpoint interventions as independent training runs.

| ID | Trained configuration | Primary contrast / purpose |
|---|---|---|
| B0 | V1 Full retrained under V2 roles/selection | Matched historical full mechanism reference |
| B1 | V1 Independent DGO retrained under V2 roles/selection | Strong matched historical architecture reference |
| B2 | Static, identical relevant auxiliary supervision | Training-time geometry adaptation necessity |
| B3 | Local evidence-only classifier, no geometry solve | Evidence readout necessity |
| B4 | Class-only affine DGO, selected evidence policy | Isolate prototype-resolved objective; not simply Phase A A2 if evidence differs |
| B5 | PR-DGO with base anchor targets, selected relevant policy | Learned conditional anchors necessity |
| B6 | PR-DGO local only, no transfer | Directed transfer vs local evidence |
| B7 | PR-DGO with fixed transfer | Learned/directed vs unconditional transfer |
| B8 | Locked principal V2 candidate | Main method, declared before official test |
| B9 | Strong learned direct-logit correction, information-matched | Geometry vs conventional score correction |
| B10 | Strong learned bounded metric gate, no iterative solve | Optimization vs direct metric prediction |
| B11 | Other A6/A7 candidate (conditional on §4) | Paired trained coupling extension/removal |

Original registry: 11 arms × 5 = **55** nominal training runs. This directive proposes the additional B11 trained comparison (5 runs), giving **60** nominal runs if all distinct, A6/A7 comparison approved. The extra arm is an explicit proposed pre-test amendment, not a claim about the existing registry. The researcher must approve it in the lock; if omitted, record the missing trained coupling contrast. Deduplicate only exact expanded numerical/config identity, preserving alias map and hypothesis eligibility; never generate distinct-looking duplicate results. If B8 equals B6/B7, H2 cannot be claimed from those arms. If B8 class-only, PR-DGO label not eligible. If adopting dynamic radius/cost or another extension, register isolated removal controls as required by V2 §6.2; do not add unapproved Cartesian grids. A retrained no-learned-reliability arm is necessary if claiming an independent training-time CAR contribution; otherwise restrict inference-reliability claims to interventions and report that no trained CAR removal was tested. A no-utility-loss removal likewise only if actually part of locked mechanism and claimed; register before tests and update count. Do not assume extra arms already exist.

Suggested execution ordering (not a selection policy): Tier 1 B1/B2/B4/B8/B11 = 25 nominal if B11 approved (20 otherwise); Tier 2 B0/B3/B5/B6/B7/B9/B10 = 35. B8 must be available for per-seed matching dependencies; permit dependency scheduling explicitly within researcher-invoked training. The full locked cohort, not only Tier 1, is required for complete mechanism claims. Prefer train and calibrate the entire locked cohort before revealing test outcomes, then explicitly evaluate all. If resource-limited partial evaluation is approved, do not change the locked candidate/arms/hyperparameters on seeing it; record incomplete status and all missing seeds. No early stopping experiments because a result favors or disfavors V2. Five seeds are not untouched replications of design choices.

## 6. Frozen mechanism, schedule and fairness contract

Preserve the existing V2 mathematical specification: positive-definite low-rank prototype metric, exact affine anchor scores, joint class–prototype target `T=q*h`, recipient-specific evidence, directed utility-conditioned transfer, optional conditional coupling, convex conditional anchor objective plus positive proximal term and feasible metric bounds. Use actual solver and readout conventions. Keep V1 class-level references intact. Do not confuse conditional strong convexity with end-to-end training convexity or guarantee of convergence at finite steps. For A6/A7 historical flags, anchor_mix 0.5, directed transfer, fixed dynamic policy, solver steps 10; A6 coupling none/max 0, A7 conditional/max 0.25; nonharm 0.0. These are historical plan values; verify expanded lock. Do not activate dynamic radius/cost/nonharm opportunistically.

Historical training budget from `development/plan.json` (validate current equivalents, no silent override):

| Stage | Epochs | Encoder LR | Head LR |
|---|---:|---:|---:|
| Base | 4 | 2e-5 | 3e-4 |
| Evidence | 2 | 2e-5 (configured; check frozen status) | 3e-4 |
| Joint | 6 | 1e-5 | 1e-4 |

Auxiliary epochs 1, auxiliary LR 3e-4, refit cadence 1, Huber delta 1.0; loss weights anchor .25, base .5, local_class .5, modality .25, nonharm 0.0. Check actual optimizer roles and gradient ownership; configured LR does not imply frozen encoders are updated. Preserve text/image backbones, projections, rank, prototypes, seeds, teacher snapshots, effective batch, update counts, scheduler, precision and early selection. Use exact versioned source and dataset fingerprints. If V1 references cannot consume V2 auxiliary supervision identically without altering their definition, report differences and compare honest matched roles/budgets rather than mislabel the architecture.

B4 vs B8 must share evidence, information and relevant losses so prototype objective is isolated. B5/B6/B7 change only relevant anchor/transfer choice wherever possible; use explicit contrast audit if coupling changes require corresponding flags, avoid compounded removal claims. B2/B3 must not be deliberately undertrained. B9 uses fully learned centered class-score correction with same observable evidence/reliability/utility, no principal-solver outputs at inference. B10 uses learned feasible metric delta from same features, exact prototype readout, no iterative solver. Report active/trainable parameters, losses and gradient norms, actual optimizer updates, FLOPs scope, memory/runtime, capacity disparities. Do not add dormant parameters for fake parity. Verify B9/B10 have nonzero gradient and effective adaptation on synthetic fixtures. Native and qualified development-matched operating conditions reported separately.

Calibration/selection: use only authorized training-derived roles as implemented in V2 contract; correctness and utility teachers, calibration stages and snapshots must have explicit role ownership and no leakage. Historical threshold grid [0.05,0.95], 91 points, Macro-F1, ties closest to 0.5; verify actual comparator (`>=` or `>`) and positive class. Lock per-run threshold **recipe** before training and store actual fitted threshold/bundle before official inference. No test threshold recalibration, label-based fallback, OOD matching or post-hoc selection of best seeds. No use of official validation/test as fitting data unless the existing locked protocol explicitly permits the specific development role; this directive uses training-derived development only.

## 7. Researcher execution lifecycle and release gates

Implement explicit phases/actions (or verified equivalents) with no action that silently starts expensive work. Every command must use the same immutable registry and lock. Planning must not load pretrained encoders, train, or open official test. Test access must be impossible from development jobs even on accidental CLI misuse.

| Gate | Required state | Blocking effect |
|---|---|---|
| G0 — Audit | Source paths, variants, historical manifests and impact classification verified | No candidate lock without relevant source/role identity |
| G1 — Code readiness | Bounded mathematical, parity, lifecycle and negative-access tests pass | No production execution until hard implementation blockers addressed |
| G2 — Development qualification | Correct canonical selection evidence; A6/A7 recovery/replay status resolved; qualified candidate decision | No official test access |
| G3 — Protocol lock | Researcher approval, immutable candidate/arms/seed/roles/threshold and statistical policy | No Phase B execution using unapproved recipe |
| G4 — Vast preflight | Data/encoder availability, storage, GPU/environment, hashes and paths checked | No full training on failed preflight |
| G5 — Trained run qualification | Compatible checkpoint, selected state, per-run development calibrators and thresholds, parity receipt; matching dependency resolved or marked unqualified | No official evaluation of invalid run; honest unqualified matched contrast can remain |
| G6 — Official evaluation authorization | Researcher explicit request; lock and per-run bundles verified | No test access from fit or selection code |
| G7 — Reporting | Raw prediction integrity, full registry accounting, appropriate statistical and diagnostic qualifications | No complete-cohort claim with missing/invalid cells |
| G8 — Scientific decision | Researcher reviews measured Phase B; no automatic architecture replacement | Phase C/final freeze requires explicit decision |

Implementation acceptance by the agent stops at G1 and preparation of G2–G8 interfaces. G2 onward depends on real researcher execution and artifacts. Do not conflate implementation readiness with scientific qualification. A gate can be `pass`, `fail`, `blocked`, `pending`, or `not_applicable` with evidence and owner. Scientific uncertainty or nonsignificant effects are not software errors.

### 7.1 Registry, execution and recovery semantics

- Every canonical run has `dataset`, `phase`, `protocol_id`, `arm_id`, exact variant digest, seed, source/environment/config/role/lock digests, dependencies, output path and status. Support `planned`, `running`, `interrupted`, `failed`, `trained_pending_evaluation`, `evaluated_pending_diagnostics`, `complete`, `invalid`, `unqualified` (run-level or contrast-specific). Do not overload `complete` to mean scientific superiority.
- Separate `train` and `evaluate` actions, or implement equivalent phase gates with an explicit no-test training switch. Prefer full locked cohort training and calibration first, then one explicit evaluation command. Support a researcher-approved subset by exact IDs/seeds; never automatically broaden the roster. No hidden test callbacks during training, auxiliary refitting, matching or report generation.
- Atomic best/last checkpoints, stage/epoch/step, optimizer/scheduler/scaler, RNG, sampler position where supported, selected and auxiliary state, threshold and provenance. Resume only compatible unfinished jobs. If exact mid-epoch resume unsupported, restart from last complete epoch with explicit receipt and deterministic RNG restore; do not claim exact recovery otherwise. Avoid overwriting measured output with retried jobs. Use locks against concurrent duplicate execution and record attempt history.
- Skip only validated completed identity with all required artifacts; partial diagnostics/export can be resumed without retraining if exact checkpoint retained. Detect missing/corrupt files and incompatible locks; explain next action, never silently rerun or mark complete. Require explicit approval for destructive cleanup.
- Dependency handling: same-seed B8 canonical development reference must exist before matching B9/B10. Native control training can precede matching if no circular dependency. Validate fit data and reference hash; mark absent dependency pending. No automatic production job scheduling by agent.

### 7.2 Production engineering requirements

Use existing GPU deployment patterns: CUDA and AMP supported with tested precision islands for solver/calibration; configurable worker count, prefetch, pin memory, gradient checkpointing, nonblocking transfers, accumulation and memory-safe solver chunking if parity-tested. Keep effective batch, update count and scheduler comparable; never silently shrink effective budget after OOM. Expose hardware/config overrides with recorded compatibility rules. Log actual GPU model, VRAM, precision and throughput on researcher server. Do not guarantee GPU utilization percentages without measurement. Avoid loading duplicate backbones where safely possible; report runtime/peak VRAM including scope (head-only versus end-to-end). Support current and compatible Transformers/PyTorch APIs only where tested; supply environment lock and compatibility notes.

Integrate `tqdm` across data preparation, every train/validation stage, auxiliary fit/calibration, matching, evaluation, diagnostics, run progress and export. After each validation epoch, print actual `sklearn.metrics.classification_report` with fixed labels and `zero_division=0`; no custom simulated report. Log losses, learning rates, role/sample counts, selected epoch, MF1, confusion and relevant gradient/solver health. Reporting must not modify training RNG. No excessive device synchronization inside tiny solver loops. Record all exceptions, OOM events, restarts, NaN/Inf and non-finite optimizer skips; no hidden exclusions.

## 8. Official OOD evaluation and statistical analysis

MiRAGeNews primary estimand is unchanged: compute binary Macro-F1 with `sklearn.metrics.f1_score(y, pred, labels=[0,1], average='macro', zero_division=0)` separately for official test2–test5, take arithmetic mean of four split values for each trained seed, then mean across five seeds (sample SD, `ddof=1`). Verify official split mapping and positive class against repository/dataset metadata (historical test1 ID, four OOD combinations BBC/CNN × DALL-E/SDXL). Do not use fabricated names/counts or infer class mapping from scores. Expected historical size 500 per split, 2,000 OOD + 500 ID per run; verify official manifest, not an arbitrary truncation. Report ID test1 separately. Pooled OOD estimates are distinct, not synonyms for split-mean. Where support exists, report pooled generator and source metrics distinctly from split-wise means. Worst-generator definition must be explicit (recommend minimum of two per-seed pooled generator MF1 values, then summarize seeds; also report each generator separately).

Report ACC, Macro-F1, per-class precision/recall/F1/support (including Fake-F1 using actual label mapping), AUROC, NLL, binary Brier, 15-bin ECE with precise event definition, balanced ACC if existing, confusion matrices, operating threshold and role/source provenance. Distinguish prediction probabilities from thresholded labels and argmax ECE from positive-class calibration. Handle one-class/empty subgroups as undefined with support rather than 0 or invented values. No test refitting or threshold optimization. Also report fixed 0.5 operating point as predeclared diagnostic, not the selected main result.

### 8.1 Paired effects and claims

Before test access, lock primary family: B8 vs B0/B1/B2/B3/B4/B5/B6/B7/B9/B10, and B11 if approved; if extra reliability/utility ablation is approved, declare its family membership. For each comparison report common-seed deltas (B8 minus comparator), mean, sample SD, median, wins/ties/losses, 95% paired t interval, paired t-test with assumptions noted, exact two-sided sign-flip sensitivity, effect size `d_z` if defined, raw and Holm-adjusted p-values for the prespecified eligible family with missing/unqualified entries visible. Keep native B9/B10 primary comparisons distinct from matched secondary family. If missing data, report actual paired n and incomplete status; never substitute best seed or historical V1. Do not claim equivalence/noninferiority from nonsignificance; any equivalence margin and confirmatory sample plan must be preregistered. Five nonzero pairs imply minimum two-sided exact sign-flip p=2/32=0.0625, before adjustment. Report uncertainty rather than demanding significance at 0.05 with five seeds.

For source-group bootstrap use actual valid grouping and preserve dependence across related variants; report conditional-on-checkpoints uncertainty separately from training-seed uncertainty. Historical statistical plan includes 2,000 bootstrap draws, seed 2026; validate actual plan. Do not treat four test splits, repeated seeds, stress views or 10,000 seed-sample predictions as independent training replications. No cherry-picking domains. All MiRAGeNews official OOD results are exploratory with respect to V2 design because V1 official test results informed the methodological update. Do not label Phase B as untouched confirmatory data. Phase C external validation should be configured before its test access; if MM-Health was previously inspected, state that limitation too.

## 9. Mechanism diagnostics: required evidence beyond main metrics

Run the original V2 §6.3 diagnostic matrix on every selected principal B8 checkpoint (five seeds); run the corresponding comparable diagnostics on B11 and relevant controls where defined. Use same immutable evaluation bundle and sample keys. Main performance comes from full canonical evaluation on all official splits; expensive Hessian/FP64 numerical analyses may use a predeclared bounded sample subset. No test-label-dependent gate or adaptation. Labels may be used only retrospectively for evaluation/diagnostic grouping, never to decide inference actions, select samples for reported primary metrics or fit parameters. Separate subgroup-targeted retrospective diagnostics from representative sampled geometry estimates. No additional full training arms implied by fixed-checkpoint conditions.

| Mechanism question | Mandatory comparisons / diagnostics | Scientific evidence required |
|---|---|---|
| Geometry-specific utility | B8 vs B4/B9/B10; native and qualified matched; strong scalar margin/bias controls | Incremental utility beyond simpler score/weight readout, not just capacity |
| Prototype-resolved directions | Hessian spectrum/effective rank, centered anchor Jacobian, orthogonal gradient, realized displacement and class margin | Measured non-rank-one behavior AND evidence of utility |
| Learned anchor targets | B8 vs B5; base/uniform/shuffled conditional h with q fixed, native and dose-matched | Improvement attributable to within-class structure, not changed class target or dose |
| Directed transfer | B8 vs B6/B7; no transfer, each direction only, label-blind shuffled donor evidence | Realized downstream benefit and restrained harmful transfer |
| Reliability contribution | Learned vs constant/uniform/entropy/shuffled reliability, calibrated confidence and linear probe; trained removal if claimed | Estimation quality plus actual intervention and downstream utility |
| Coupling | B8 vs B11; zero coupling on coupled checkpoint | Incremental trained and inference effects, not default necessity |
| Inference adaptation | Disable adaptation on same checkpoint, fixed threshold; base/full separately development-selected thresholds; 0.5 | Positive net correction not explainable entirely by operating point |
| Training-time utility | Adaptation-trained vs static-trained, both evaluated with solver off/on where qualified | Separate training representation effect from inference effect |
| Numerical quality | Step sweep 0/5/10/20/50/100 (or locked existing roster), reference solve, residual/gap/bounds, runtime | Stable finite-step mechanism; no test-based budget selection |
| Robustness | Per-split, generator/source groups, cross-modal disagreement, hard cases and per-class transitions | Identify when/why mechanism helps or harms |

### 9.1 Prototype geometry diagnostics and anti-degeneracy

For task-only Hessian (exclude proximal/coupling curvature), report eigenvalue spectrum, numerical rank with explicit absolute/relative cutoff, effective rank formula and zero-spectrum handling; verify stable FP64 reference calculation. Upper bound `min(r, C*K-1)` is capacity, not realized rank. Report gradient fraction orthogonal to binary class-margin Jacobian with denominator/near-zero handling; anchor Jacobian rank, prototype utilization per modality/class, entropy/KL of conditional anchors, near-duplicate prototypes, class and anchor margins, weight/anchor/logit displacement, constraint activity and saturation. Include q-fixed perturbations of conditional h and compare both actual geometry changes and final predictions. Verify that h-only intervention does not inadvertently modify q or gate; apply joint prototype-index permutation to rows and targets and verify invariance. Check K=1, alpha_h=0, identical anchors, zero radius, duplicate anchors and noncollinear synthetic anchors. Report realized rank distribution, not only max or mean; stratify predeclared confidence/disagreement bins, optionally retrospective correctness categories with exact counts. Do not turn positive rank or nonzero gradient into a causal claim of performance.

### 9.2 Transfer and reliability diagnostics

Report direction-specific gates (mean, quantiles, near-zero fraction, saturation), predicted utility, signed realized recipient NLL gain relative to no transfer, MAE, rank correlation, calibration bins with sample support and actual downstream final prediction effect. Group by donor/recipient correctness (both correct, recipient wrong donor correct, recipient correct donor wrong, both wrong) and disagreement/agreement, class and generator. Correctness is retrospective only. Report NLL and final classification separately, including harmful cases and denominator. Do not claim negative transfer prevented solely because mean gate is small. Match intervention dose on authorized development where possible; shuffle within prespecified split using deterministic label-blind permutation, record RNG and no-refitting. Preserve q marginal for h interventions. Report raw vs calibrated confidence and linear probe fitting/calibration role, AUROC/Brier/ECE for modality correctness, predicted vs empirical correctness and support; qualified calibration only. Evaluate learned gate versus simpler alternatives. If learned CAR is not needed, do not protect it as a standalone novelty by suppressing negative ablations.

### 9.3 Correction, threshold and training/inference factorial

For each seed and split report CC/CW/WC/WW (base correctness first, adapted correctness second), ECR=WC/(WC+WW), preservation=CC/(CC+CW), net accuracy change=(WC−CW)/N; zero denominator is NA. Include per-class and direction-specific counts, paired score/NLL changes and base/adapted thresholds. Use same checkpoint, threshold and inputs in fixed-operating-point analysis; for threshold-controlled analysis choose separate thresholds on authorized development before test. Bias-only and scalar-margin correction are fitted on authorized training roles using the locked recipe, never test labels. Include train-adaptation yes/no × infer-adaptation yes/no with shared relevant supervision and report descriptive interaction with paired uncertainty; static-trained solver-on is train/test mismatch diagnostic only when heads are qualified. Distinguish trained ablations from interventions in tables and captions. Use negative results to narrow claims, not rewrite protocol.

### 9.4 Matching and runtime

Log per-example and aggregated centered-logit L2, modality weight MAE, anchor L2, dose distributions and qualification. Use native and matched control settings as distinct rows/conditions. Post-hoc score scaling is not metric adaptation. Re-evaluate the canonical full path from same checkpoint; require hashes and parity. Solver-only and end-to-end time, FLOPs scope and peak VRAM must be reported with hardware, precision, batch size and warmup/synchronization policy. Measurements on local synthetic fixtures are explicitly smoke-only. Finite-step residuals are not convergence guarantees; reference success and global optimum statements are conditional on actual qualification and objective.

## 10. Reporting, result schema and portable export

Preserve all V1 and Phase A reports. Generate new Phase B reports from measured artifacts only. Keep the established 8 main + 4 supplementary table system; adapt actual schemas with migration map, not invented values. Markdown/CSV/TeX and existing DOCX exporter where present; tables must reproduce each other exactly in numeric content, units and qualification. Include all arms, all seeds and every missing/unqualified result. T3 remains pending until Phase C. Do not execute Phase C as part of this file.

| Table | Required Phase B content |
|---|---|
| T1 | Protocol, roles, data identity, candidate lock, variants, active params and qualification |
| T2 | MiRAGeNews official OOD main table: 5-seed mean ± SD; ID separately; historical published comparisons separate/protocol-labeled |
| T3 | MM-Health external table, pending/not evaluated; no fabricated values |
| T4 | Trained ablations and paired B8 contrasts including B11 if approved |
| T5 | Native/matched direct-logit and metric gate controls; matching audit and capacity |
| T6 | Fixed-checkpoint interventions, train/infer factorial, WC/CW, threshold and bias controls |
| T7 | Per-domain/generator and worst-domain results, transfer subgroups and harmful transfer |
| T8 | Solver residual/gap/qualification, efficiency, runtime and memory |
| S1 | Historical/repaired Phase A selection, changes, all candidates and frozen decision |
| S2 | Per-seed/split metrics, paired deltas, CIs/tests/multiplicity, support and missingness |
| S3 | Prototype geometry rank, spectra, gradient/anchor/usage diagnostics and FP64 coverage |
| S4 | CAR/utility calibration, gate behavior, donor/recipient subgroup support |

Main paper may later choose a concise prior-work table, but this implementation does not verify a new SOTA claim. Published results must retain actual metric conventions (Fake-F1 is not Macro-F1; alternative protocols not equivalent). V1 historical results labeled as contextual, not pooled in Phase B paired comparisons. No predetermined favorable ablation drops or numerical targets. Use statuses `pending`, `not_applicable`, `unqualified`, `failed`, `blocked`, not zero placeholders. Smoke output in separate namespace and excluded from all scientific tables.

Required raw/export items, mapped to actual schemas:

- `plan.json`, `selection_lock.json`, roles/split manifests and hashes, source/config/environment manifests, source continuation and approval receipts; repaired Phase A parity and candidate selection reports.
- `run_inventory.csv`, exact registry/alias map, attempts/failures/missing runs; per-run `completion.json`, checkpoint availability/hash, selected epoch/stage, auxiliary state/threshold provenance, matching and diagnostic receipts, retention manifest.
- Canonical raw per-example predictions for every official split and seed/arm: `sample_id` or `id`, role, split, group/source ID where available, domain/generator, target, both probabilities or logits, prediction, threshold and source, run identity; stable key `(run_id, split, sample_id)`; preserve duplicate source relationships rather than collapsing distinct official samples.
- Raw diagnostic predictions keyed by condition and checkpoint; `geometry.csv`, `reference.csv`, frozen reference problems, solver/utility/calibration/prototype/gradient/efficiency metrics, sample-level utility and subgroup support; train/inference factorial and matching audit.
- `seed_metrics.csv`, `domain_metrics.csv` or equivalent, `paired_seed_effects.csv`, `grouped_sample_effects.csv`, `statistical_plan.json`, `validation_matching_audit.csv`, `prediction_parity_audit.csv`, `consistency_report.json`, claim status ledger and report index. Add a per-run/split confusion matrix and raw recomputation verification summary.
- All 12 tables and concise research decision report; machine-readable artifact checksum manifest, evidence status and export manifest. Large checkpoints may stay on Vast.ai with actual location/availability and hashes (no secrets). Do not treat retired checkpoint receipt as recoverability.

Independent recomputation: from raw predictions use sklearn to recompute all 35/55/60 or actual registered distinct results, ID and OOD metrics, compare full diagnostic vs canonical predictions, verify unique keys, supports, thresholds, hashes and completeness. Recompute every table from authoritative records; no manual table edits. Reject corrupt or inconsistent metrics rather than overwrite original. Check percentage/fraction conversion once and rounding only at presentation. Provide claim ledger separating `supported`, `mixed`, `not_supported`, `not_tested`, `unqualified`, with specific contrasts and uncertainty; no fabricated scientific conclusion.

## 11. Mandatory local implementation test matrix

Execute feasible bounded tests on CPU and available local GPU; report exact commands, counts, elapsed times, device, skipped reasons and actual output receipts. Do not claim full benchmark or GPU compatibility based solely on mocks. Reuse prior V2 unit tests and add Phase B regression tests. Recommended mandatory groups:

| ID | Test group | Acceptance condition |
|---|---|---|
| T01 | Existing V1 regression | No unintended V1 code/result change; exact source audit |
| T02 | Archive parity audit | Correctly reproduces historical disagreements, detects missing/duplicate keys |
| T03 | Canonical in-memory/reload/diagnostic parity | Same state/input/threshold, probabilities within declared tolerance, identical decisions |
| T04 | Auxiliary snapshot mismatch negative test | Reject wrong CAR/utility/calibration state |
| T05 | Deterministic preprocessing | Repeated clean/stress views and loader order/worker fixtures consistent |
| T06 | Precision and boundary test | Finite outputs, documented threshold convention and near-boundary behavior |
| T07 | Role separation | No group leakage on fixture; test access rejected from train/dev/calibration |
| T08 | Candidate selection | Historical tie-break/tolerance reproduced; no test selection |
| T09 | Candidate lock | No automatic freeze; altered hash/variant/seed rejected |
| T10 | Registry exact counts | 55 original, 60 with B11 if distinct; aliases and explicit extras validated |
| T11 | Phase B control identities | B4 evidence policy, B5 anchor target, B6/B7 transfer, B11 coupling contrast verified |
| T12 | Planner no execution | Plan/status/export do not initialize encoders/train/open test |
| T13 | Source continuation | Incompatible hashes fail, report-only changes preserve numerical evidence |
| T14 | Gradient ownership | Intended nonzero gradients, no accidental detach, auxiliary/teacher roles respected |
| T15 | PR-DGO algebra | CE decomposition, affine anchor distances, PD metric, gradient/Hessian correct |
| T16 | Limiting cases | K=1, zero radius, duplicate/permuted anchors, fixed q/h perturbation |
| T17 | Solver feasibility/reference | FP64 objective/KKT/residual/gap validated, unqualified cases explicit |
| T18 | Directed utility controls | Correct donor/recipient direction, no oracle labels, shuffled donor label-blind |
| T19 | Reliability interventions | True gate input replacement; constant/shuffle/entropy and qualified baseline behavior |
| T20 | Native score/gate control | Meaningful gradients; no solver dependency in score/gate arm; gate feasible |
| T21 | Matching qualification | Synthetic match success/failure, near-zero floor and no test fitting |
| T22 | Fixed-checkpoint intervention | Base/full same bundle and threshold; conditional coupling zero works |
| T23 | Train/infer factorial | Distinct trained identity vs intervention; unqualified mismatch not hidden |
| T24 | Resume/skip/attempt integrity | Compatible checkpoint resumes; corrupt/missing/wrong seed rejected |
| T25 | Retention | Active dependencies protected; verified archive and no destructive default |
| T26 | End-to-end tiny lifecycle | Loader→forward→loss→backward→step→save/reload→eval→report |
| T27 | Statistical reporting | Known synthetic paired deltas, n, intervals/sign-flip/Holm, missing data |
| T28 | Raw metric recomputation | Detect mismatched rows, probabilities, labels, supports, unit conversion |
| T29 | Export and table consistency | Hashes, all 12 tables, smoke excluded, pending states visible |
| T30 | CLI failure modes | Missing lock, wrong phase, insufficient storage, unauthorized full job safe rejection |

Agent may run offline CSV/manifest checks over historical result archive and small frozen numerical problems; no full re-inference/training. If real encoder/CUDA tests cannot run locally, state blocked with researcher smoke command. The researcher must execute any required full development recovery/replay and production preflight on Vast.ai before freezing/evaluating. Ensure tests cannot accidentally access official OOD data. Fix actual bugs or explicitly report unresolved implementation blockers; a passing toy test never closes a full-data qualification gate.

## 12. CLI and Vast.ai runbook — required executable handoff

The following command interface is **proposed**, derived from earlier V2 specification, not verified against the current V2 source tree (not present in the supplied Phase A result ZIP). Agent must implement these commands or provide exact tested equivalents and update runbook accordingly. Do not present unsupported flags as working. Test parsing, safety gates and small fixture workflows; do not execute production actions yourself. Prefer a single entry point and explicit `--phase core` alias for Phase B. Resolve repository root, dataset/cache paths and output root via validated configuration; never hardcode credentials or a specific Vast instance.

### Step 0 — local engineering (agent only)

```bash
# Illustrative interface; replace with actual verified commands in the runbook.
python scripts/diverge_v2.py audit --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py smoke --device cpu --max-samples 16 --max-steps 3
python scripts/diverge_v2.py audit-phase-a --results <phase_a_export_or_run_store>
```

Offline audit may operate on exported CSVs without checkpoint. Deliver exact test commands and receipts. Local smoke must never open official test. Provide explicit instructions to deploy source/diff, install pinned environment, verify GPU/CUDA and model cache, point to data and archive Phase A results. Provide an estimate based on actual artifacts for required disk and expected live checkpoints. Do not launch full work or give unsupported runtime estimates.

### Step 1 — researcher pre-freeze verification on Vast.ai

```bash
# Researcher-only; exact names/flags to be verified by agent.
python scripts/diverge_v2.py preflight --phase development --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py replay --phase development --config config/diverge_v2_mirage_news.yaml --run-ids <approved_ids>
python scripts/diverge_v2.py summarize --phase development --config config/diverge_v2_mirage_news.yaml
```

If retired A7 or other necessary selected bundles cannot be recovered, provide separate `rerun`/`run --phase development --run-ids ...` command under a recorded compatible or new protocol. Rerun only required authorized development runs, never silently replace original files. If parity repair changes training or selection, follow §3.1 and issue fresh report. No official test access. Researcher reviews corrected recommendation and approves principal candidate, B11 amendment and any extra isolated controls. Resolve hard blockers before next step.

### Step 2 — freeze and plan the complete Phase B cohort

```bash
# Researcher substitutes approved A6/A7 (or separately approved corrected candidate).
python scripts/diverge_v2.py freeze --candidate <approved_id> --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py plan --phase core --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py preflight --phase core --config config/diverge_v2_mirage_news.yaml
```

Agent must supply how B11 and any extras are explicitly approved (config/flag/lock), how to review generated arm definitions and expected count, and how to verify that plan does not train. The immutable plan contains candidate and comparator identity, exactly five seeds per canonical arm and dependency order. Show registry counts, aliases, storage estimate, role/data hash and hard/pending gates. Provide exact command for status and missing-run list. Freeze is researcher action; cannot be inferred from selection_summary.json.

### Step 3 — researcher full training, **no official test yet**

```bash
# Preferred: train entire locked cohort; resume verified unfinished runs.
python scripts/diverge_v2.py train --phase core --config config/diverge_v2_mirage_news.yaml --resume
# Optional: explicitly approved initial tier, no unregistered arms.
python scripts/diverge_v2.py train --phase core --config config/diverge_v2_mirage_news.yaml --arms B1 B2 B4 B8 B11 --resume
python scripts/diverge_v2.py status --phase core --config config/diverge_v2_mirage_news.yaml
```

The second command is an alternative subset, not an instruction to rerun completed arms; omit B11 if not approved. Implement compatible CLI for exact run IDs/seeds, resume, dependency handling, native/matched development calibration and safe retries. A `run --phase core` equivalent is acceptable only if it supports explicit separate training/test authorization; no implicit OOD evaluation in development or during training. For multiple GPUs, document tested launch and deterministic run locking; single GPU sequential execution must remain available. Use terminal/tmux/logging as researcher choice; do not start background jobs on behalf of researcher. Report actual production commands in copyable order, including environment activation, preflight, full cohort, subset, resume, failed run recovery, status and output directories.

### Step 4 — explicit official evaluation and diagnostics

```bash
# Researcher only after frozen training and G5 qualification.
python scripts/diverge_v2.py evaluate --phase core --config config/diverge_v2_mirage_news.yaml --resume
python scripts/diverge_v2.py diagnostics --phase core --config config/diverge_v2_mirage_news.yaml --resume
python scripts/diverge_v2.py report --phase core --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py verify --phase core --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py export --phase core --config config/diverge_v2_mirage_news.yaml --output DIVERGE_results_v2_phase_B.zip
```

Exact authorization and subcommands must be implemented/tested or replaced by actual safe equivalents. Evaluation must use saved immutable per-run bundle, threshold and matching receipt; no training/refitting/test-informed tuning. Diagnostics can resume independently; preserve checkpoint dependencies until complete. Reporting/export must not trigger training or refit. Export actual raw predictions plus manifests and all relevant diagnostics/reports. Provide result archive path and verification receipt. User returns ZIP for independent scientific analysis. Phase C is out of scope; no auto-run or recommendation to select architecture based solely on official test outcome.

Suggested output layout (map to actual repository):

```text
outputs/experiments/mirage_news/diverge_v2/<locked_protocol_id>/
  source_manifest.json
  data_roles.json
  selection_lock.json
  core/plan.json
  core/B0__seed_7/...   # and all registered canonical runs
  core/B8__seed_42/...
  core/<arm>__seed_<seed>/diagnostics/...
  reports/core/<report_id>/...
  exports/DIVERGE_results_v2_phase_B.zip
  smoke/...              # excluded from science
```

No in-place overwrite of `prototype_resolved_initial` historical development artifacts. Report artifact paths actually used; the layout above is illustrative, not evidence of existing files.

## 13. Scientific decision framework after Phase B (researcher review)

Do not implement an automatic pass/fail scientific score or optimize for a predetermined paper story. Establish a mechanism claim only if the corresponding controlled evidence, consistency and limitations support it. A model can lead main performance while failing a mechanism claim. The converse can motivate a narrower method; no required SOTA result, artificial ablation drop or significance.

| Claim / decision | Evidence to examine | If unsupported |
|---|---|---|
| Overall method competitive | B8 vs matched B1/B2 and protocol-compatible prior works, mean and paired uncertainty | Report actual effects; do not cite development MF1 as OOD |
| PR-DGO provides geometry-specific utility | B8 vs B4, B9, B10; anchor interventions, non-rank-one realized behavior and stronger controls | Narrow claim or investigate objective; no claim solely from Hessian capacity |
| Learned anchors valuable | B8 vs B5 and q-preserving native/dose interventions | Consider base targets or limit claim |
| Directed transfer useful | B8 vs B6/B7, subgroup NLL and downstream classification, negative transfer | Limit or remove transfer claim; inspect donor/recipient utility |
| Learned reliability necessary | Learned vs simple/shuffled controls, calibration, trained removal if claimed | Do not advertise independent CAR novelty without support |
| Coupling necessary | Trained B8/B11 and zero-coupling intervention | Simpler independent design may be appropriate in subsequent documented research; don't relabel locked B8 after seeing test |
| Inference-time adaptation helpful | Same-checkpoint base/full at fixed and separately dev-selected threshold, net corrections | Consider training-only interpretation; no unsupported inference reasoning claim |
| Robustness | Worst-domain and generator effects, support, calibration | State failures and domain dependence |

Architecture freeze is reasonable if overall classification is competitive, central PR-DGO and directed transfer claims are meaningfully supported with consistent paired/subgroup evidence, inference-time utility is supported for the stated mechanism, and remaining technical/provenance issues are resolved or transparently scope-limited. A small or nonsignificant delta does not by itself establish absence or presence of a mechanism; evaluate uncertainty and multiple evidence sources. Five seeds on previously observed MiRAGeNews are exploratory; do not portray a successful Phase B as final independent validation. Conditional coupling and independent CAR novelty are not mandatory for a coherent final method if evidence does not support them; any architectural change after test access becomes a new exploratory recipe and requires fresh independent evaluation before strong confirmation. Phase C MM-Health (minimum seven arms × five seeds under the V2 specification, subject to distinct identities and future approval) plus literature/novelty audit and final manuscript are separate. No V3 by default; no changes merely to chase score.

## 14. Deliverables and acceptance checklist for coding agent

Deliver actual integrated code and test receipts, not only explanations. Use repository conventions and record precise paths. Minimum deliverables:

- `docs/DIVERGE_V2_PHASE_B_AUDIT.md`: source inventory, differences, historical parity analysis, blocker resolution, evidence impact matrix, unresolved issues and exact researcher steps.
- `docs/DIVERGE_V2_PHASE_B_RUNBOOK.md`: commands actually implemented and verified locally at bounded scale, environment, Vast.ai data/cache/storage setup, replay/rerun decision, candidate approval, plan/lock, full run, subset/resume/status, evaluation/report/export.
- Generated Phase B registry/schema, exact expanded B0–B10 definitions and approved conditional B11 configuration, seed roster, immutable lock mechanism, comparison plan, candidate selection report; no fabricated researcher approval or measured results. Include explicit optional-arm count handling.
- Canonical evaluation bundle implementation, parity regression tests, deterministic view/threshold logic, corrected retention and safe provenance lifecycle, reference/matching qualification and fail-closed access guards.
- Completed reporting pipeline and 12-table fixtures, all raw evidence export fields, metric/statistics consistency checks and decision ledger; fixtures clearly marked smoke, real cells pending until user runs.
- Test logs and manifest: pass/fail/blocked with exact commands and actual output. Patch/diff summary and source hash; no undocumented numerical change. List local CPU/CUDA/real-encoder status separately.
- A concise `PHASE_B_HANDOFF.json` or equivalent machine-readable gate summary including G0–G8, blocker owner, status, exact next command, dependencies, expected planned unique runs and artifact paths. If G2 requires server-side replay, mark pending/blocked; do not imply ready to open test.

Acceptance gates: all feasible bounded tests pass; candidate/registry logic exact; Phase A historical evidence preserved; repaired selection and diagnostics can be qualified by researcher; test paths isolated; valid source/config/data locks; strong controls and mandatory diagnostics available; no fake matching/reference qualification; resume/retention/export safe; no local full experiments. Report any blocked requirement explicitly and provide precise remediation. A code delivery can be implementation-ready while researcher-side verification gates remain pending; it cannot be labeled official-evaluation-ready if hard gates are unresolved.

## 15. Required final response from the agent

Respond in the following order, concise but evidence-backed:

1. Executive summary: what was implemented and what remains blocked; explicitly state no full training/official evaluation was executed by agent.
2. Phase A audit: parity mismatch reproduced, root cause if actually confirmed, code fix and replay requirements; A6/A7 checkpoint availability, numerical and matching qualification, source/role issues. Distinguish observed facts from hypotheses.
3. Code changes: file paths and actual variant dispatch, test access, candidate lock, reporting and lifecycle modifications. Classification of numerical impact and affected historical artifacts.
4. Exact registry: B0–B10 plus proposed/approved B11 status, seeds, canonical counts, aliases, optional arms, dependencies, comparison eligibility. No unauthorized automatic freeze.
5. Verification: actual tests run, outcomes, skipped/blocked cases, local resource usage and remaining server checks.
6. Researcher runbook: exact copyable commands in order, starting with Phase A recovery/verification if needed, then approval/freeze, plan/preflight, full Phase B training, explicit official test, diagnostics, verification and ZIP export. Identify any user input/paths needed without inventing them.
7. Readiness verdict: G0–G8 with status and owner; state whether next action is Phase A replay, freeze approval, training or evaluation. Do not claim statistical superiority, final novelty validation, SOTA, or publication readiness from smoke tests or development results.

**Final instruction:** Complete all feasible implementation and testing work now, preserve scientific evidence, and hand off an executable reproducible pipeline. The researcher performs the real GPU experiments and decides architecture freeze only after reviewing measured results. Do not manufacture favorable results, bypass blockers, alter the locked protocol, or start full training on local hardware/cloud.
