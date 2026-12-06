# Phase B implementation audit

This audit follows the user's execution-scope override of 2026-12-06. Local
checks use synthetic fixtures of at most eight pairs, batches of one or two and
three optimizer steps total for the pipeline. Full historical CSV audits,
reference replay, dataset processing, multi-seed training and official inference
are delegated to the researcher on Vast.ai. No scientific result is inferred
from the local tests. See `PHASE_B_HANDOFF.json` for current gate status and
source identities, and `DIVERGE_V2_PHASE_B_RUNBOOK.md` for executable commands.

## Source and implementation inventory

| Area | Actual entry point / symbol |
|---|---|
| Public interface | `tools/diverge_v2.py`, `src/diverge_v2/cli.py:main/phase_b_main` |
| Strict config and isolated protocol | `config.py:load/validate`, `config/diverge_v2_phase_b_mirage_news.yaml` |
| Expanded arm dispatch | `registry.py:development_arms/core_arms/build_plan/register`, `model.py:DIVERGEv2` |
| PR-DGO objective, gradients and bounds | `geometry.py:make_problem/objective_gradient/task_hessian/lipschitz_bound/solve` |
| Independent FP64 value/gradient/Hessian | `reference.py:value_gradient/value_hessian/solve_reference` |
| Local targets and directed transfer | `evidence.py:recipient_targets`, `model.py:_budgets/classify_embeddings` |
| V1 matched references | `model.py:_legacy_forward`, unchanged `src/bmrga/models/discriminative.py` |
| Role ownership and deterministic views | `data.py:build_roles/PairedViews/role_loader`, unchanged `bmrga.data.partition.TrainingRole` |
| Stage trainer and auxiliary sequencing | `training.py:train_run/validate`, `auxiliary.py:refit`, `calibration.py` |
| Selected state and strict optimizer resume | `checkpoint.py:state/save/inspect/load/verified_completion` |
| Canonical prediction and inference bundles | `canonical.py:capture/classify/parity/write_bundle/load_bundle` |
| Gate requests and candidate lock | `phase_b.py:prepare_development/prepare_selection/freeze/approved` |
| Historical audit / authentic replay | `phase_b_audit.py:audit`, `phase_b_replay.py:prepare/replay` |
| Remote numerical and membership qualification | `phase_b_verification.py:verify_numerics/independent_derivatives`, `phase_b_membership.py:audit_membership` |
| Production environment/cache/storage | `controller.py:preflight`, `phase_b_preflight.py:cached_encoders`, `phase_b_retention.py:storage_plan` |
| Native/matched controls | `controller.py:_match`, `matching.py:match_control`, `phase_b.py:qualify_run` |
| Official access guard and resumable evaluation | `phase_b.py:require_evaluation/authorize_evaluation`, `phase_b_evaluation.py:evaluate_run` |
| Interventions, geometry and utility diagnostics | `diagnostics.py:encode/diagnose/development_diagnostics`, `activation.py`, `probes.py` |
| Attempt history / OS writer exclusion | `phase_b_lifecycle.py:begin/finish`, `tools.diverge_core.common.writer_lock` |
| Retention and archive reload | `retention.py:retire` → `phase_b_retention.py:retire/available_bundle` |
| Statistics, 12-table reporting / raw recomputation | `statistics.py`, `reporting.py:recompute/report/render`, `phase_b_reporting.py:enrich` |
| Portable export | `controller.py:export` |
| Bounded verification and delivery | `tools/verify_phase_b_local.py`, `tools/phase_b_handoff.py` |

The scientific formulation is unchanged: SPD prototype metrics, exact affine
anchor distances, target `T=q*h`, fixed ten-step production solver, directed
utility/reliability gates and the separate conditional-coupling extension.
Backbones, revisions, dimensions 256/16/3, stages 4/2/6 and auxiliary/threshold
recipes remain as declared in the repository. No test-informed hyperparameter
change or larger rank has been introduced.

## Numerical and execution impact matrix

The prospective `exact_a2_reference` core amendment adds 5 fresh core runs to
the A7/B11 cohort, giving 13 unique arms and 65 runs. B4 preserves A7's directed
transfer/conditional coupling; `B_A2_reference` is the exact local/no-coupling
A2 recipe. A2 remains the development recommendation, and the approval records
the researcher's A7 decision and twelve primary contrasts before test access.
No model YAML, training code or completed development identity is changed.

Only registry, approval/CLI and storage files in the evaluation closure change.
The exact transition descriptor compares original/current inventories and
protected existing callable hashes. Numerical matching, canonical inference,
membership and reference-solver code remains unchanged. Old remote receipts
keep their source IDs, reference failures and coverage limits; the continuation
is not a rerun and is explicitly bound into the new selection approval.
Any unknown source, training change, modified input or derivative failure fails
qualification. The optional core archive path is signed separately from the
unchanged development retention config. The metadata-only review export reads
the active protocol and excludes model checkpoints/raw predictions/frozen NPZ.

The subsequent disk fix is an execution/retention change: stage-specific byte
estimates from cached meta-device architectures, observed-size lower bounds,
actionable storage errors and a separately named compact profile. Training
formulas and training source identity are unchanged. Evaluation/orchestration
source closure changes are recorded in the new local receipt; no old measured
metric is relabeled. Completed best/last states are retired only after stage
dependencies, full bundle reload and both parity checks, with prospective
policy approval. The full reusable inference state and historical evidence
remain intact. The storage test fixtures use two pairs and zero optimizer
updates; the default scientific and compact configs have identical numerical
recipes.

| Repair / integration | Impact | Required evidence action |
|---|---|---|
| Literal soft-target CE target-mass factor in analytic gradient, task Hessian and bound | `training_numerical` for geometry branches | New protocol and explicit approval; fresh A2–A9 development training under the corrected arithmetic; no equivalence claim for old checkpoints |
| Independent FP64 reference uses the literal objective/gradient/Hessian, feasibility and scaled KKT checks | `diagnostic_only` for recomputation; linked to the geometry repair above | Recheck frozen historical and new problems separately on Vast.ai; retain failed references and signed gaps |
| Selection, selected reload and cached diagnostics share native batch layout and selected-epoch view realization | `evaluation_numerical` / `diagnostic_only` | Canonical parity and replay qualification; if corrected selection changes, regenerate selection evidence before freeze |
| Immutable full inference bundle, auxiliary buffers, view/input and threshold identities | `evaluation_numerical` integrity | Strict reload plus selection/full diagnostic parity; no approximation by copying labels |
| Cross-chunk donor context, gate inputs and label-blind numerical sampling | `diagnostic_only` | Bounded intervention tests locally; actual checkpoint interventions remotely |
| B4/B5/B6/B7 inherit the selected evidence policy; conditional B11 and extras are prospectively approved | `data_or_protocol` | New exact registry/selection lock, fresh Phase B training; no reuse of historical V1/Phase A results as core runs |
| Reference-bound matching, native meaningful control scale, per-seed B8 dependency | `evaluation_numerical` qualification | Refit/qualify matching on authorized development only; preserve native and failed matched operating points |
| Stage-marker recovery restores saved resolved runtime before bundle/diagnostics | lifecycle / `evaluation_numerical` | No new optimizer work when stages are complete; real full-stage/CUDA recovery remains a remote check |
| Six resumable stage archives, cumulative storage, atomic reserve and archive policy accounting | lifecycle | Preflight measurement; compaction only with prospective source/config-bound researcher approval |
| Cache-only pin/shard/processor verification | execution preflight | No local downloads; hash actual cached server files and run the optional two-example real-encoder check |
| Source/config/roles-bound remote membership/numerical gates, separate official authorization | `data_or_protocol` integrity | G2 before freeze, G5 before G6; missing remote evidence never blocks G1 code delivery |
| NaN/undefined summary rejection, logits/probability/decision/confusion/full parity recomputation | `report_only` integrity | Remote raw recomputation; inconsistent originals are rejected, never silently rewritten |
| Status distinction, durable attempt history, provenance-complete ZIP and matching families | `report_only` / lifecycle | Metadata fixtures and remote full report/export; do not label trained-only runs officially complete |

The target-mass correction preserves the literal CE already written in the
objective. For stored soft targets with floating-point mass `s=sum(T)`, its
derivative is `J^T(s*pi-T)`, not `J^T(pi-T)` unless `s=1` exactly. The old branch
remains executable with its original default arithmetic; Phase B explicitly
sets `literal_target_mass: true`. Tiny FP64/autograd/finite-difference tests
establish this implementation issue. They do not establish that it explains
every historical failed reference or prediction disagreement. Source changes are
not silently declared equivalent.

## Historical Phase A evidence and outstanding recovery

The execution specification records 24 runs, 102 disagreements among 47,952
aligned selection/full diagnostic records, 244/256 qualified native references,
unmatched A11 seeds, retained A6 and retired A7 best states. These are inherited
observations, **not** a new local full-archive verification. Existing
`docs/verification/diverge_v2_phase_b_initial_audit.json` and
`diverge_v2_phase_b_numerics.*` are preserved prior receipts; the latter records
four archived small numerical problems and zero optimizer/encoder executions.
This turn did not replay them or rerun a full historical CSV analysis.

Confirmed source-path differences include selected-epoch stress versus the old
epoch-zero diagnostic view, and per-loader-batch forward versus full cached
head evaluation. The canonical path repairs those differences and regression
fixtures pass. Attribution of the exact historical 102 disagreements still
requires the server audit and authentic checkpoints. No root-cause measurement
or repaired historical MF1 is fabricated.

`audit-phase-a` produces strict joined coverage/target/threshold checks and
historical reference rechecks in a **new** recovery directory. `prepare-replay`
and `replay-development` require original plan/completion/source inventory and
best checkpoint hashes, strict assembled-state reload and explicit researcher
approval. Missing artifacts remain blocked. Geometry replay cannot substitute
for corrected training; non-geometry historical controls require measured
canonical parity or explicitly approved fresh reruns. Every one of the 24
candidate-selection records must qualify before G2 can pass.

The registered train roles remain fit 6,499; reliability_fit 1,501;
calibration_A 500; calibration_B 501; development 999 in the historical contract.
Their actual server hash/content must be verified. Roles are fixed by role seed
7, not reallocated per training seed. Exact grouping is implemented; source IDs
are incomplete and near-duplicate search is bounded. New remote membership
receipts explicitly preserve this limitation and block material train/test or
cross-role overlap. No labels drive membership removal or tuning.

## Registry, controls and scientific scope

`docs/DIVERGE_V2_PHASE_B_REGISTRY.json` contains exact expanded numerical
definitions, variant digests, aliases, seeds and dependencies for both A6 and A7
proposals, with and without B11. No proposal is an approval or selection lock.
B0–B10 give 55 distinct runs; approving the opposite A6/A7 B11 comparison gives
60 for either default candidate. Seeds are exactly [7,13,42,44,46]. Extra
controls are empty; any additions require a prospective config/lock amendment.

| Arm | Effective contrast |
|---|---|
| B0/B1 | V1 Full/Independent freshly trained under V2 roles, not historical results |
| B2 | Static geometry with relevant auxiliary supervision |
| B3 | Local evidence classifier without geometry solving |
| B4 | Class-only affine objective with selected evidence/coupling policy |
| B5 | Selected PR-DGO with base anchor targets (`anchor_mix=0`) |
| B6 | Selected PR-DGO with transfer disabled |
| B7 | Selected PR-DGO with fixed transfer |
| B8 | Researcher-locked A6 or A7, not selected by the agent |
| B9/B10 | Learned native centered-score correction / bounded metric gate; no iterative solver; development-matched secondary conditions |
| B11 | Opposite A6/A7 trained coupling comparison, only if explicitly approved |

For A7, B6 also makes conditional coupling vanish because its mathematical gate
product is zero; this is a mediated consequence of transfer removal, not an
isolated coupling claim. B11 supplies the trained coupling contrast. B0/B1 use
their honest inherited V1 losses/geometry; they are not mislabeled as having the
V2 anchor-head architecture. No trained CAR-removal arm is implemented or
claimed. Inference reliability interventions alone cannot establish a training
CAR contribution. Optional unsupported architectures fail instead of being
silently dispatched. Exact aliases, if a future approved variant creates any,
remain visible and cannot support a comparison against itself.

## Verification evidence and limits

The current executable test receipt is
`docs/verification/diverge_v2_phase_b_local.json`, with its actual log and source
closure hashes: 93 tests, 92 passed and one remote-only test skipped. The
storage and YAML subsets are indexed in `diverge_v2_phase_b_storage.json` and
`diverge_v2_phase_b_yaml_launcher.json`; both point to that same executed suite.
The bounded suite covers canonical reload/decisions and negative
input/threshold/state cases; 12-arm forward/backward; target-mass derivatives;
independent tiny FP64 references; role/membership and approval rejection;
source-only V1 preservation; storage and attempt semantics; two-record raw
recomputation corruption cases; and the eight-pair pipeline.

Twenty amendment tests additionally cover the exact 65-run registry, unchanged
24-run development identity, immutable selection and approval scopes, A2/A7
decision disclosure, twelve primary contrasts, strict source continuation,
source/input/derivative rejection, phase-specific archival and current metadata
export. The two-pair core archive test deletes all six redundant resume files
and reloads the archived full bundle with identical predictions. Its optimizer
step count is zero. `diverge_v2_phase_b_core_amendment.json` indexes these tests
within the executed 93-test suite; it does not claim a separate execution.
Prior-release receipts and logs are preserved under their historical names or
the `before_65` suffix. They do not qualify new remote experiments.

The pipeline performs one joint, one CAR and one utility optimizer update. It
checks preprocessing, selected save/reload, optimizer/scheduler restore,
canonical/full diagnostics, one two-item official-schema fixture serialization,
all 12 tables and smoke exclusion. Fixture observations are synthetic and reused
within those eight pairs. No real official sample is read. This is not a
full 4/2/6 curriculum, benchmark estimate or proof of production CUDA behavior.
Tiny temporary checkpoints are removed; TEMP/TMP/TMPDIR and cache locations are
inside the D: project outputs during the harness.

Existing small mathematical/model contracts are reused, including exact metric
distances, CE decomposition, rank/limiting cases, hard bounds, permutation,
unrolled gradients, ownership and active gate/control influence. The 2,500-step
convergence study, ten-item role fixtures, old seven-update pipelines and
archived/full-data tests are excluded from local execution. The one archived
numerical replay test is explicitly skipped. No full cohort, cloud job, real
encoder download, real test inference or historical artifact cleanup ran.

The metadata-only report example under
`docs/verification/diverge_v2_phase_b_report_example/` contains all 12 pending
tables, no fabricated scientific scores, and an explicit `SMOKE_ONLY.json`.
Markdown/TeX/DOCX share presentation fields; CSV retains full precision and
provenance. `Table_T3` remains pending. Raw exports, signed gaps, native versus
matched conditions, missing seeds and fixed Holm families remain explicit.
The claim ledger does not promote artifact completeness into scientific support;
measured claims require researcher interpretation at G8.

## Readiness and ownership

G1 is the local software acceptance gate. Historical source/role recovery,
canonical full-data qualification, production CUDA/cache/storage checks,
candidate approval and all measured experimental gates are owned by the
researcher. A6/A7 is not frozen and official inference remains closed.
Run qualification checks plan, config, numerical source, phase, variant, seed
and role identity. A directed geometry/score/gate recipe with unavailable
qualified CAR/utility calibration cannot silently qualify its no-transfer
fallback as the registered method.
`PHASE_B_HANDOFF.json` separates local readiness, remote verification and the
exact next commands. Existing historical output files were not modified by this
implementation; full byte-level re-verification is a server action. The
pre-existing deletion of `outputs/.gitkeep` has been left untouched.
