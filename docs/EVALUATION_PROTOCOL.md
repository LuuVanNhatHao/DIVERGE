# Validation-locked evaluation and paper reporting

## Active discriminative evaluation (2026-11-28)

The shared evaluator now dispatches to discriminative diagnostics for canonical
YAMLs. Tests restore the validation-selected threshold and print direct sklearn
reports before summary serialization. Validation-only oracle conditions never
run on tests. Mean evidence is bound to checkpoint validation fingerprints;
shuffling covers the entire split. Completed CSV/dependency receipts precede
checkpoint retirement, and corrupt/incomplete results cannot authorize deletion.
Measured exports use immutable evidence revisions. See
[DISCRIMINATIVE_PROTOCOL.md](DISCRIMINATIVE_PROTOCOL.md). The alignment-specific
research tables and source-recovery descriptions below remain historical.

This document describes the current reliability-aware scientific pipeline.
Historical symmetric runs remain attributable to their archived configuration;
they are not evidence that the revised mechanism has been measured. Software
checks and real benchmark measurements are recorded separately in
[STATUS.md](STATUS.md). Execution and cohort commands are in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Checkpoint selection and threshold lock

Both benchmark YAMLs enable `training.early_stopping.selection_rule: strict_best`.
Each strict improvement of the configured validation metric selects `best.pt`;
metric ties preserve the earlier checkpoint. Patience uses its own anchor and
`min_delta`, so a small strict improvement may select a new best checkpoint
without resetting the patience counter. This distinction is reconstructed and
validated from saved history on resume.

Binary thresholds are fitted on validation predictions only. YAML specifies the
objective, search bounds, grid resolution and tie breaking. The threshold
associated with the selected epoch is saved in that checkpoint. Every validation
epoch prints `sklearn.metrics.classification_report` directly. Evaluation restores
the saved threshold and never calls the tuner, compares checkpoints on test
labels or chooses a separate threshold for a test split or intervention.

The binary decision rule is `prob_1 >= threshold`. Decisions compare the actual
forward probabilities in float64, preserving serialized FP32 values without
rounding the threshold down to FP32. Analysis must use those saved probabilities,
not recompute softmax in another precision. Multiclass classification uses argmax
and records that the binary threshold is not applied. Calibration ECE is explicitly
an argmax-based probability diagnostic, distinct from the tuned binary rule.

`python scripts/evaluate.py config/<dataset>.yaml` loads `best.pt` by default.
An explicit `evaluation.test_only_best_checkpoint: false` selects `last.pt` for a
declared diagnostic; it does not search for a better checkpoint. Standard
scientific comparisons use the validation-selected best checkpoint.

Before loading model state, the evaluator checks checkpoint format, configuration,
selection/threshold association, history and optimizer/scheduler counters.
Floating and complex tensors, NumPy arrays and numeric scalars in serialized
model, optimizer, scheduler, scaler and history state must be finite. Integer RNG
state and an empty disabled-scaler state remain valid. Full state-dict loading is
strict. These checks also run before accepting a completed no-op training resume.
A checkpoint SHA256 and file identity bind the results; changed weights during
evaluation cause an explicit failure.

Configuration compatibility covers project/data identity, pairing and split
protocol, encoder revisions/preprocessing, geometry, inference precision and TF32.
Documented runtime-only changes such as workers, device or model-cache location
are recorded. They do not authorize changing the inference mechanism. Resume
restores optimizer, scheduler, scaler, RNG, epoch, history and early-stopping state;
changing the planned scientific budget is not an exact resume.

## Dataset scope and provenance

The test list comes from the dataset YAML, in its declared order.

| Benchmark | Evaluation splits | Required interpretation |
|---|---|---|
| MiRAGeNews | `test1_nyt_mj`, `test2_bbc_dalle`, `test3_cnn_dalle`, `test4_bbc_sdxl`, `test5_cnn_sdxl` | Preserve official membership. The four non-NYT test splits define the configured OOD mean. |
| MM-Health | `test` | Train independently under `clean_exact_pairs_v1` (prepared folder `prepared_clean_original_v1`): Task 1 reliability labels, original text and the first original image, with documented cross-split exclusions. This is a restricted clean protocol, not the complete official Task 1 protocol. |

MM-Health raw label `0` maps to `unreliable`, and raw label `1` maps to `reliable`;
the model order is `[reliable, unreliable]`. Cleaning retains distinct same-label
articles within the selected original split and excludes cross-split exact-pair
copies according to the YAML priority. The original metadata and memberships are
not overwritten. Reuse requires a completed cleaning report with consistent input
inventory, exclusions, overlap groups, per-split counts and class counts.

Preparation reports, normalized records, decoded image bytes and split hashes
identify the exact material evaluated. Documented image-content overlap
exceptions remain visible in the output identity. Integrity checks support claims
about the checked identities and content; they do not establish absence of all
semantic, near-duplicate or pretraining contamination. See
[DATA_CONTRACT.md](DATA_CONTRACT.md) for the verified mappings and unresolved
benchmark-specific risks. Evaluation does not silently repair membership.

## Evaluation outputs

For each test split the evaluator prints
`sklearn.metrics.classification_report` directly. All standard test reports finish
before prediction/confusion CSVs and `summary.csv` are written. Tqdm or explicit
logging covers checkpoint hashing, integrity checks, batches, metric/report
computation and serialization. The reported test loss is the sample mean of the
declared supervised classification terms, including configured auxiliary terms;
the separate training relation regularizer is excluded.

An evaluation destination is reserved exclusively inside its run directory.
Existing results are refused, even for the same checkpoint. A deliberate new
evaluation needs a fresh YAML `evaluation.output_subdir`. Scientific post-families
use their registered destinations, rather than mixing intervention, solver or
robustness results into a standard evaluation directory. Failed attempts remain
incomplete and are not reused as completed evidence. The approved terminal-run
repair below may preserve an incomplete destination before retrying it.

`evaluation_manifest.yaml` changes from `running` to `complete` only after output
publication. Consumers verify completion, artifact hashes/coverage, saved
configuration, source identity, checkpoint identity and current data fingerprints.
Atomic individual writes do not make an incomplete directory a valid snapshot.
Changes in source/configuration or data are detected rather than silently mixed.
Training and evaluation version identities are both retained; cross-version
identity does not imply bitwise reproducibility.

Conventional-head observations are exported only when the head defines them.
Text-only/image-only models have one unavailable unimodal output; Concat-MLP,
capacity-matched MLP and cross-attention have two. Late fusion defines both.
Research capture skips softmax only for absent logits and exports their values
as `None`/NA (blank CSV fields), preserving actual available probabilities.
Unavailable observations do not acquire synthetic logits or geometric results.

| Artifact | Content |
|---|---|
| `summary.csv` | One row per test split, full-precision metrics, actual parameter counts, checkpoint/seed/protocol/threshold identity and applicable diagnostics. |
| `predictions_<split>.csv` | Original sample ID, target, prediction, all class probabilities, split, threshold, checkpoint and grouping identities. |
| `confusion_matrix_<split>.csv` | True-class rows and predicted-class columns with the same provenance. |
| `evaluation_config.yaml`, `evaluation_manifest.yaml` | Effective configuration, completion status, version/data/checkpoint attribution and output inventory. |
| Scientific family artifacts | Condition-specific predictions, intervention changes, adaptation transitions, solver/reference results and measured profiling, as applicable. |

The current scientific policy enables dependency-aware retirement through YAML
and a sealed execution policy. Both weights remain during partial training.
After terminal history and completed exports are verified, last weights are
removed and best weights remain only for declared checkpoint dependencies.
The default keep list contains 12 best checkpoints. The original per-run
`retain_for_science` flag and immutable model/data registrations are unchanged;
the explicit dependency policy overrides blanket retention only for completed
runs. Without that policy the historical scientific protection still applies.

Retirement receipts bind all preserved CSV/validation/research artifacts to the
selected checkpoint hash and threshold before unlinking any weights. Receipts
distinguish kept best files, fully retired weights and interrupted cleanup.
Suite reuse and paper loading accept retired weights only after receipt
verification; missing weights without proof remain errors. No threshold is
retuned, no score is recomputed with different weights, and incomplete training
is not retired. Enabled post-training studies retain their required best weights.

## Approved evaluation repair of terminal runs

The 2026-11-24 capture repair has one pinned source-compatibility exception.
`engine/evaluation_recovery.py` checks `config/evaluation_recovery.yaml` against
Git releases `6ac4c36`, `00ffee0`, `8a62dbe`, `5c4f5eb` or `667211a` and the exact reviewed
hashes of twelve allowed files. The additions cover initialization, execution
scope and completed-checkpoint retirement; model/training objectives stay fixed.
All other protected training/model/data code, scripts and requirements must be
unchanged. Suite, workflow and scientific guards use that proof; an arbitrary
source change is not accepted by declaring it evaluation-only.

Recovery requires terminal `last.pt` (the configured epoch limit or recorded
early stopping) and retained validation-selected `best.pt`. It validates their
saved configuration, finite state, history/counters, selected epoch/score and
threshold association, plus the unchanged training environment record. It writes
an attributable recovery receipt, preserves only incomplete evaluation output,
and evaluates the retained best checkpoint with its saved validation threshold.
Training checkpoints, history and environment metadata are not rewritten.
Unknown terminal source identities are rejected before fresh training can run.
Partial training remains subject to exact-source resume rules. The exception
repairs existing evaluation; it does not authorize optimizer continuation under
changed code or certify bitwise cross-version reproducibility.

## Fixed-checkpoint mechanism tests

The registered intervention family evaluates these 13 conditions from one Full
checkpoint, without retraining its encoders, projections, prototypes or head:

| Condition | Controlled change |
|---|---|
| `full` | The checkpoint's configured inference rule. |
| `disable_adaptation` | Zero-step base geometry. |
| `disable_preservation` | Remove the preservation term during adaptation. |
| `identity_relation` | Replace the relational operator by identity. |
| `bias_only`, `linear_only` | Retain only the declared affine-relation component. |
| `text_side_only`, `vision_side_only` | Permit only the named geometry side to adapt. |
| `mean_relation` | Substitute the relation/bias mean computed on validation only. |
| `shuffled_relation` | Substitute relations using a deterministic split-wide derangement of sample IDs. |
| `equal_budgets` | Equalize the two trust-region budgets under the declared rule. |
| `disable_alignment` | Remove cross-modal alignment from adaptation. |
| `displacement_matched_preservation` | Remove preservation and use a validation-fitted displacement-matching scale. |

Mean relation and shuffled relation are distinct measured conditions. They do not
share an invented null result. Permutations are global to the evaluated split,
label-independent and independent of batch partitioning. Fixed head-state guards
reject in-place mutations and restore the original state. Measured tensor deltas,
probability changes and decision changes are reported even when predictions do
not flip. A test does not manufacture nonzero effects to validate a hypothesis.

Validation displacement matching binds the Full reference checkpoint, validation
predictions/IDs, model/regime, seed and declared training budget. The reference
manifest preserves `selected_config`, the actual configuration saved with the
selected best checkpoint. This may differ in permitted resume/logging fields from
the initial `resolved_config.yaml`; the permitted resume differences are validated
without replacing scientific settings. Checksums remain tied to the selected
checkpoint configuration. No test labels or test displacement targets are used
to fit a scale. An infeasible or unmatched target is reported with its measured
status rather than silently called matched.

Validation references may also reuse those explicitly approved source revisions.
The calibration source must match the current source in the verified proof;
unknown source or changes outside the exact reviewed file hashes are rejected.
Dataset, seed, selected configuration, training/selection budget, validation
membership, checkpoint and prediction checksums remain mandatory. A mismatch
now identifies the failing field rather than combining every identity check into
one message. Fits record reference/candidate source hashes and the compatibility
proof in their sealed bindings. Full's checkpoint, selected validation manifest,
predictions and threshold are never rewritten. This is reference-evidence reuse,
not optimizer resume across different code or permission to change the objectives.

Per-sample scientific records preserve base/adapted class probabilities, the same
locked threshold, unimodal probabilities where defined, reliability, directional
displacements, margin drift, preservation violation, objective and projected
residual. A conventional head with no geometric optimization has unavailable
geometry fields; zeros are not substituted for missing measurements.

Transitions are paired under one threshold: CC and WW retain correctness status,
WC is beneficial adaptation, and CW is harmful adaptation. Beneficial and harmful
rates use `100 * count / N`; net gain is `100 * (WC - CW) / N`, exactly the accuracy
change in percentage points. Macro-F1 change is computed separately from both
prediction vectors. These two effects are not interchangeable. Label-dependent
correctness strata are retrospective analyses, not an inference-time input.

## Solver and probability metrics

The unrolled projected-gradient implementation is approximate. PSD metric
parameterization and box/trust-region feasibility are hard properties distinct
from the soft anchor-drift preservation penalty. A nonzero preservation violation
is not mislabeled as failure of the box constraint, or vice versa. The configured
solver sweep records zero-step base and 5/10/20/30/50/100-step conditions, objective
changes, projected residuals, feasibility and stopping metadata. An independently
solved small FP64 numerical reference is accepted only with its actual numerical
status/residual; it does not establish exact-QP guarantees for production PGD.
Adaptive stopping remains a declared configuration choice, not a post-test tuning
option. Detailed traces and CPU references run on demand, outside the normal
training hot path.

Accuracy, macro/weighted precision, recall and F1 are computed with configured
class indices and `zero_division=0`. Defined metrics remain finite; an undefined
AUC remains absent rather than becoming zero. ROC-AUC and PR-AUC require raw
probabilities. The reporting layer defines PR-AUC as trapezoidal area under the
precision-recall curve and preserves average precision as a distinct quantity;
confusion matrices cannot reconstruct either ranking metric. Calibration Brier
uses its declared class-vector convention. Optional Wilson intervals concern
within-split correctness under their independence assumption and do not estimate
training-seed uncertainty; dependent observations use grouped analysis.

## Normalized paper tables

The enabled final scientific `statistics` family uses the normalized exporter
when `paper_reporting` is configured. Its standalone refresh command,
`python scripts/generate_paper_tables.py config/mirage_news.yaml`, reads the
configured `paper_reporting.source_configs`, currently both benchmark YAMLs.
The same exporter can be invoked with the MM-Health YAML. It does not train,
retune a threshold or modify a run. It normalizes experiment identity by dataset,
method, mechanism version, encoder regime, seed, checkpoint, protocol, split and
intervention/solver condition. Archived symmetric results are not relabeled as
reliability-aware Full. A separately registered symmetric ablation remains a
valid distinct method in the new study. Published reference rows retain their
own protocol/source and never enter paired experimental statistics. Development
illustrations or desired numerical outcomes are not experimental inputs.

Raw CSVs preserve numeric precision and distinguish missing evidence from zeros.
Rendered tables convert scores to percentages only at presentation and report
mean/sample SD where enough independent training seeds exist. MiRAGeNews OOD
metrics first average the four OOD splits within each seed, then aggregate those
seed scores with `ddof=1`. They do not pool all test rows or treat four splits as
four training seeds. Table 8 is explicitly matched seed 42; its DALL-E and SDXL
views average splits 2/3 and 4/5 respectively. Shared unimodal reliability strata
use references from the same declared seed and protocol. Paired bootstrap follows
sample/group identities rather than treating repeated pairs across seeds as
independent observations. Confirmatory seed cohorts remain distinct from the
initial matched cohort and are not independent test sets.

| Output | Scope |
|---|---|
| `Table_01.csv` | Dataset statistics and integrity. |
| `Table_02.csv`, `Table_03.csv` | MiRAGeNews and independently trained MM-Health benchmark comparisons. |
| `Table_04.csv`, `Table_05.csv` | Backbone regimes/capacity and independently retrained mechanism ablations. |
| `Table_06.csv`, `Table_07.csv` | Within-checkpoint adaptation and fixed-checkpoint interventions. |
| `Table_08.csv` | Matched-seed generator robustness. |
| `Table_S1.csv` | Paired training-seed statistical comparisons. |
| `Table_S2.csv` | Numerical optimization and measured profiling. |
| `Table_S3.csv` | Independently retrained hyperparameter sensitivity. |
| `Table_S4.csv` | Measured geometric behavior and reliability strata. |

The exporter also writes `tables.tex`, `tables.docx`, consistency results and
provenance under `outputs/paper_tables`. Cross-table equality checks compare
matching complete scopes, protocols, checkpoints and seed sets; different scopes
are not forced equal. The default `require_complete: false` permits an explicitly
partial report for diagnosis. It does not certify research completeness. An
artifact can have `artifact_status: complete` because writing finished while its
`consistency_status` is `incomplete` because required measurements are absent.
With `refresh_derived: true`, owned prior exports are archived under report
revisions before an atomic refresh. Run predictions, manifests and checkpoints
are not rewritten to make a table agree.

Current default `scientific.phase: matched` executes 41 selected runs: Full,
static, independent and conditional gating each use `[7,13,42,44,46]`; the
other 21 methods use seed 42 only. The immutable catalog retains 125 available
entries. Optional `pilot` runs just seed 42, with 16 additional runs needed when
returning to `matched`. Paper tables distinguish intentional single-seed scores
from incomplete five-seed coverage, with no SD inferred from one seed. Main,
intervention, solver, robustness and statistics families are enabled by default;
frozen/alternative backbones, sensitivity and confirmatory cohorts are optional.
A completed pilot execution can therefore coexist with partial registered
coverage. One measured seed does not support a five-seed SD or a paired five-seed
significance claim. Software implementation of a table is separate from actually
measuring the experiments needed to populate it.
