# DIVERGE executable protocol

The authority is [DIVERGE_IMPLEMENTATION_GUIDE.md](../DIVERGE_IMPLEMENTATION_GUIDE.md).
The preserved baseline is commit `cc84716`; its original canonical YAMLs and
historical alignment configurations remain available. New experiments use
`config/diverge_mirage_news.yaml` or `config/diverge_mm_health.yaml` and a separate
`outputs/experiments/<dataset>/diverge_controlled/` root for new runs.
Prior `diverge_matching/`, `diverge_backtracking/` and `diverge/` roots remain historical protocols.
Their YAMLs are preserved under `config/archive/`. The Python package remains `bmrga`;
`models.network.DIVERGE` is a compatibility alias of `BMRGANet`. There is no
checkpoint source-hash exemption or relabeling of historical measurements.

## Mechanism and controls

Full retains the canonical positive low-rank metric, exact prototype softmin,
constant proximal coefficient 1, radius .45, preservation strength .3, quartic
hinges and ten unrolled projected steps. The new backtracking policy checks
per-sample sufficient decrease; archived YAMLs preserve global-bound Lipschitz
steps. The frozen conditional objective
is CE on affine class logits plus proximal and soft drift penalties. Final Full
decisions use the exact adapted prototype logits. This is not a QP and finite
PGD has no promised accuracy or residual at ten steps. Positive weights and the
box are hard constraints; preservation is a soft penalty. Binary CE coupling can
have rank one and can degenerate to score modulation.

Solver parameters and derivative limitations are derived in CORE_SPEC.md.
No new penalty, radius, loss or threshold was selected using test-label gains.
Existing real pilot results retain their original source/config identity.

CAR/JDE are the existing MLPs. CAR receives detached features and held-out train
correctness targets. JDE is supervised on the fit role. Text/image-evidence
ablations mask all other-modality and cross-modal input fields before their JDE
MLP; CAR keeps its declared joint features. Fixed evidence is the explicit
uniform vector in YAML. Entropy replacement removes CAR and its BCE pass.

The independent direct-logit arm trains a fresh run and predicts
`center(JDE_logits + W_CAR sigmoid(CAR_logits))`, added to its own base logits.
It uses the exact same 1,046-dimensional observable schema, JDE-64/CAR-32 heads,
fit/CAR roles and supervision as Full. The functional 2-to-C CAR readout adds
four parameters for binary classification: 100,712 head parameters versus
Full's 100,708, or 112,008 versus 112,004 with shared geometry parameters. There
is no dormant padding or per-example solver output input. Its readout is frozen
in base/evidence stages and trained in joint; initialization preserves the shared
base/head RNG stream. JDE/CAR evidence training and joint auxiliary losses match
Full. The correction is independently learned under its own final classification
loss. Equal main/CAR update schedules do not mean equal FLOPs, since the direct
control has no iterative solve. Validation fits its centered-logit displacement
scale independently of the test cases.

The alignment-objective control uses identity-relation anchor alignment
`0.5 ||D_text(w_text)-D_vision(w_vision)||^2`, retaining the same proximal, CAR,
drift penalty, positivity and box. No relation parameters are added. This isolates
the inner task term; it is not a reproduction of historical learned-R BMRGA.
JDE auxiliary training is retained to disclose the same auxiliary budget, but
its q has no pathway into this control's alignment objective.

Conventional controls reuse `FusionBaseline`, official train roles, encoders,
validation selection and evaluation. Their classification loss is the actual
control CE. Evidence-stage epochs refine their heads with frozen encoders.
Text/image-only controls do not load or preprocess the inactive tower; inactive
empty tensors are structural missing-modality markers and never classifier
inputs. Cross-attention uses projected token sequences with text masks. Late
fusion averages unimodal logits. Capacity-matched MLP width and actual parameter
difference are recorded in the effective run configuration.

## Roles and correctness selection

The existing image-byte-grouped official-train fit/CAR split is retained. Actual
counts are derived from the locked partition, not assumed to be exactly 80/20.
Official validation and test membership never changes. Base/JDE use fit; CAR uses
the held-out role and is refitted after joint base updates. CAR never contributes
BCE to the main fit pass, and its optimizer learning rate remains positive while
the main scheduler advances on fit updates only.

In the new protocol, evidence-stage JDE still selects by validation Macro-F1.
CAR independently selects the shared two-output head by mean modality Brier on
validation, while the base is frozen; both modality Briers remain visible. The
CAR snapshot is stored alongside the complete epoch checkpoint. A separate
`car_handoff.pt` composes that head with the JDE-selected checkpoint for the next
stage and diagnostics. It is explicitly model-only and non-resumable. Original
best/last optimizer checkpoints are not rewritten with another epoch's weights.
Joint-stage CAR cannot be mixed across changing base checkpoints.

S4 keeps the actual deployed CAR sigmoid unchanged. It is not declared calibrated
without results. A group-disjoint subdivision of the held-out train role fits a
linear probe, followed by a sigmoid calibrator on the reserved subdivision. The
scalar maximum-class-confidence calibrator uses that same reserved subdivision.
These estimator roles, feature schema and model states are persisted. Actual CAR
used all held-out train observations; probe fitting and post-calibration divide
those observations. This difference in fitting budget is explicit. No official
validation/test labels fit these estimators. Unavailable one-class estimators
produce pending records, not a fake constant or a substituted CAR proxy.

Frozen modality-specific auxiliary evidence classifiers are fit once on the
authorized fit role for T7, using only masked unimodal observable fields. They
are fixed before any test intervention. Missing auxiliary heads remain pending.

## Validation matching and inference diagnostics

The current `settings.match_training` timing is
`before_joint_and_epoch_boundary`, with mandatory RNG preservation. A matched
control fits its positive scalar on validation before any joint optimizer update;
the scalar stays fixed through that epoch's fit/CAR passes, then is recalibrated
before validation/threshold selection. Original post-epoch timing remains the
behavior of archived YAMLs without this optional setting.

Calibration snapshots/restores Python, NumPy, Torch/CUDA RNG, the validation
loader generator, and model training mode. Deterministic validation transforms
remain required; this does not promise restoring arbitrary random state inside
custom persistent workers. The initial and last receipts, epoch, reference/ID
lineage and actual training scalar are serialized in `training_matching` in
checkpoints and evaluation manifests. Resume restores and validates this state,
never repeats startup fitting. Per-epoch `matching_*` fields enter JSON history
and selected-stage audits. Missing lifecycle, failed initial matching and a
numerically zero reference remain explicit claim-qualification limitations.

Matched gating uses per-modality mean absolute metric-weight displacement.
Independent direct logits use centered logit L2 displacement, a different unit.
Both fit against same-seed Full on validation before threshold selection. The
historical grid is retained for YAMLs without `settings.match_search`. The current
protocol corrects a demonstrated numerical failure: a grid starting at 0.25 can
select zero when a small positive correction is required. Saving zero also
multiplies the correction branch's next-epoch classification gradient by zero.

The new scalar search minimizes
`max_j |mean_displacement_j(s) - target_j| / (relative_tolerance * target_j + absolute_tolerance)`.
Both relative tolerances remain 0.10. The declared absolute allowance is 1e-8
in each statistic's own unit. YAML bounds are [1e-12, 4], at most 40 geometric
bisections, relative scale interval tolerance 1e-6. These settings address
resolution/representability, not test-score tuning. Search minimizes the worst
component, correcting the earlier mean-relative-error objective, which did not
optimize its own maximum-component acceptance criterion.

With representations, direction and feasible base fixed, mean absolute projected
box displacement is nondecreasing along a nonnegative scalar; centered logit L2
has the same property in exact arithmetic. The under/over-shoot envelopes give a
one-dimensional minimax search. Finite iterations and FP32 plateaus/roundoff
remain limitations. One scalar cannot necessarily match both modality targets.
Unattainable/saturated cases remain `outside_tolerance`; positive targets outside
the absolute zero allowance never select zero. Zero scale is permitted only when
every target is within the explicit absolute allowance. A zero direction with a
positive target retains a positive scale so future gradient updates remain possible.

Each epoch encodes validation once, caches FP32 correction directions and small
representations on CPU, searches without encoder reruns, and verifies the chosen
FP32 stored scalar through the actual native head. Native achieved values decide
status; cache/native discrepancies, candidate trace, tolerance definitions,
target/achieved quantiles, reference checkpoint and evidence hashes are saved.
Labels never enter scalar fitting. Validation membership/source/protocol/seed and
Full selection guards remain strict. Test never refits the scale.

Reporting independently checks the stored tolerance, same-seed Full checkpoint
and target mean from Full's validation geometry records. Missing/failed matching
blocks complete consistency. `validation_matching_audit.csv`, raw seed metrics,
group-bootstrap records and T3/T5/T8/S1 carry qualification fields. Unqualified
controls retain their measured scores, numerical differences, confidence intervals
and p-values, but cannot support matched-control superiority or ranking emphasis.
Rendered tables identify them as `[matching unqualified]`. Family-wise numerical
adjustment does not repair an unsuccessful experimental control.

Validation logit budgets use stored raw base and final logits. Reconstructing
them with `log(clipped probability)` is invalid at probability saturation and
is explicitly covered by regression tests.

T4/T7's logit intervention is a separate same-checkpoint diagnostic. Its direction
is normalized centered `log(clipped q)-base_logits`, with explicit zero-direction
handling; its scalar displacement budget comes from validation. It never copies
the per-example test solver displacement or exact DIVERGE logits. Surrogate-vs-
exact logits are a third, separately named numerical diagnostic.

The new optional `settings.evidence_matching` adds three more T7 diagnostics:
uniform, validation-mean and shuffled q. For a raw evidence intervention, let
`delta = raw_geometry_logits - base_logits`. On validation only, fit a scalar
`a` to match mean `||center(a*delta)||_2` to Full's mean centered displacement,
with the same bounded search/tolerance definitions. At test use the unchanged
validation scalar and predict from `base_logits + a*delta`, with the selected
Full threshold. No test labels, test magnitude fitting or per-instance Full
displacement enter this rule. The independent NumPy verifier reconstructs the
score transform and its validation target/achieved magnitude from stored logits.

This operation is **post-geometry score interpolation**, not a newly solved
metric, a retrained method or exact preservation of the raw metric's logits.
Stores explicitly retain raw/native logits, weights, evidence, scale and score
origin; `geometry_weights_explain_final_logits` is false for these rows.
`evidence_matching.csv` per split and the joint
`evidence_budget_seed_metrics.csv` retain validation status plus actual Full/raw/
scaled test displacements. A matched validation mean does not imply matched OOD
displacement distributions. Failed/zero-budget cases remain visible. Oracle
conditions are rejected from test stores even if their diagnostic flag is forged.

Correctness exports additionally record incorrect support, mean probability of
correctness, signed bias `mean(p_correct)-mean(is_correct)` and average precision
for error detection (`1-is_correct`, `1-p_correct`). Undefined one-class cases
retain explicit statuses. The CAR network, BCE objective and fitting roles are
unchanged; these diagnostics do not assert improved CAR calibration.

The mixed seed plan registers five seeds for Full/static/independent/conditional
gating and seed 42 for the other 25 settings, totaling 45 runs per benchmark.
Exploratory single-seed means have no SD and are labeled in tables; they do not
receive ranking emphasis against five-seed cohorts. S1 keeps the full declared
paired-seed requirement and cannot invent uncertainty from a single pair.

S2 uses budgets 0/5/10/20/50/100, an outcome-independent class-stratified ID-hash
roster, unit-step projected residuals and an independent FP64 L-BFGS-B reference.
References are residual-qualified individually. Failed cases and negative gaps
remain visible. Iteration traces and reconstruction arrays preserve frozen
coefficients/weights; exact class logits are independently reconstructed during
report verification. Solver-only synchronized timings and ordinary end-to-end
profiles have different declared scopes. CPU tests do not establish GPU costs.

Every solver profile preserves CUDA high-water marks before resetting counters.
Evaluation aggregates those marks with the measured solver and end-to-end
peaks. Cached validation-profile memory is not replayed as a fresh measurement
in a later process. Mocked bookkeeping tests do not constitute GPU measurement.

Numerical store version 1 also saves the selected PGD weight trajectories.
The report verifier independently evaluates every saved objective/gradient with
NumPy, reconstructs unit-step residuals and hard/soft violations, checks each
projected update and objective descent, and verifies FP64 reference weights.
Unqualified references remain visible and make numerical coverage incomplete.
Historical stores without trajectories remain readable with pending numerical
checks; they are never awarded a blanket consistency pass.

S3 deduplicates OFAT/default/grid cells: 13 inference configurations plus four
independent rank/utility retrainings give 17 distinct settings. Rank is 8/16/32;
utility is 0/.10/.25, with canonical zero shared with Full. Radius/proximal/
preservation/evidence-temperature sweeps are conditional inference, not retraining
claims. Temperature one preserves the compatibility computation.

Oracles remain validation-only. Final-checkpoint validation oracles have their
own subtable and are never pooled with ordinary OOD interventions. The original
roadmap's validation performance heuristics are recorded as PASS/FAIL in the new
completion protocol; they do not hide prespecified negative comparisons. Data,
source, checkpoint, numerical and constraint failures still raise exceptions.

## Experimental and reporting scope

The complete registry has 29 training settings per benchmark, five pilot seeds
`[7,13,42,44,46]`, hence 145 training runs per benchmark. The shipped action is
`pilot`: Full/static/independent/gating/JDE-only/matched gating/direct logits at
seed 42, seven runs. `execute` selects the entire registered cohort; `plan` writes
only protocol/config/plan artifacts; `summarize` imports verified evidence only.
No execution time is predicted before actual hardware profiling. Checkpoint
cleanup uses a YAML-declared dependency policy. After complete test/diagnostic
evidence and consumed stage handoffs are verified, `last.pt` and intermediate
weights are retired. Only the selected best for configured future diagnostics
or pending registered dependents remains. Default retained variants are Full
and the three extra backbone settings. CSV-only baselines retain their evidence
and provenance, not weights; unfinished runs keep resume state. Sealed deletion
intent supports interruption recovery without retraining.

MiRAGeNews primary OOD score is equal mean over its four official OOD splits.
Pooled OOD and generator-pooled metrics are exported separately. Test1 remains
separate. T6 uses actual sample-seed counts, not independent observations. T8's
worst-generator value is the minimum of generator means. Six primary S1 contrasts
are Full against JDE-only/direct logits/matched gating on both datasets, with
Holm across the complete family. Legacy four-control statistics remain separate.
Five seeds are a pilot; confirmation needs a new locked plan. No outcome-driven
optional stopping or test-driven default selection is implemented.

The twelve-table exporter verifies completion inventories, sample keys, labels,
pair hashes, checkpoints, thresholds, full/default/zero-step identity and paired
sign reversal before rendering. It retains unrounded seed vectors and separate
conditional grouped-sample uncertainty. Missing cohorts produce NA with missing
seed IDs; their partial means are not silently substituted. Immutable report
revisions have input hashes and a report-source identity. Read-only import under
new report code does not permit loading old weights under new training code.

Supporting `intervention_seed_metrics.csv` and `solver_seed_metrics.csv` expose
single-seed MF1/Accuracy, transitions and continuous/numerical diagnostics.
They are not cohort estimates. T4/T7/S2/S4 retain raw seed vectors while means
remain NA if any declared seed is missing. `curriculum_stage_metrics.csv` reads
existing validation selections and update counters without loading weights or
running epochs. The existing `calibration_seed_metrics.csv` exposes per-seed CAR
quality. A report index identifies the files for complete download.

Published observations retain their own metric and protocol definitions. Generic
F1 is not assigned to Fake-F1/Macro-F1, and Health group-level MF1 is not class F1.
Non-comparable rows carry a dagger and cannot win matched-result styling. No
historical, synthetic or target score enters a measured DIVERGE table.
# Immutable numerical execution with an independently versioned reporter

The main YAMLs pin the numerical process to Git revision `636fe17`, whose actual
source hash is `bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb`.
The controller materializes verified local Git bytes as a code-only snapshot and
starts a fresh process in the same Python environment. All model, data, engine,
solver and non-controller utility bytes must match that checkout. The loaded
package and source hash come from the snapshot; project data/output paths stay
at the original root. Exact original checkpoint and registration guards execute
inside that process. This is execution of the original implementation, not an
assertion that arbitrary new code is checkpoint-compatible.

The scientific configuration must equal the sealed original configuration.
The optional `experiments.diverge.execution` is operational and is removed before
passing the configuration to the original controller. Action, reporting and
retention operations retain their existing non-scientific status. No data
membership, seed, loss, threshold, stage budget, raw receipt or source field is
rewritten. Source cache tampering, mismatched numerical files or a different
scientific configuration stops before training.

The numerical process commits a report handoff and exits before the current
reporter renders tables. Execution receipts distinguish numerical completion,
report failure and complete invocations. Numerical/model provenance remains the
original source; report provenance identifies the current reporter independently.
The source cache is a reproducibility artifact, not a duplicate dataset or model
cache. Native GPU/worker continuation still requires deployment verification.
