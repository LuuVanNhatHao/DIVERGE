# Scientific experiment framework

## Current formulation and evidence boundary (2026-11-28)

The active design is CAR/JDE-guided discriminative geometry, not affine anchor
alignment. Its CE surrogate is strongly convex but not a QP. Five-seed primary
comparisons include JDE-only; oracle labels are validation diagnostics only.
The shared infrastructure and scientific provenance are retained, with separate
output identity for the new objective. See
[DISCRIMINATIVE_PROTOCOL.md](DISCRIMINATIVE_PROTOCOL.md) and the active section
of [CORE_SPEC.md](CORE_SPEC.md). The alignment-family catalogs below are archived.

Task 3 connects the canonical `statistics` family to the normalized
`bmrga.reporting` backend. It produces `outputs/paper_tables/Table_01.csv` through
`Table_S4.csv`, Word/LaTeX tables, consistency checks and provenance. The standalone
`generate_paper_tables.py` command refreshes the same export. Configurations
without `paper_reporting` retain the original derived table schema. Current
execution defaults to a seed-42 pilot; `phase: matched` extends the same registered
design to all five initial seeds and reuses completed seed-42 runs. See
[RESEARCH_UPDATE_V2.md](RESEARCH_UPDATE_V2.md) for the final Task 3 audit and
[EXPERIMENTS.md](EXPERIMENTS.md) for executable commands.

The framework implements Task 2 over the existing BMRGA architecture and immutable run
ledger. The supplied twelve-table reporting specification is represented by
T1–T8 and S1–S4. The local document available for inspection was
`BMRGA_results.docx`; no file named `BMRGA_target_results.docx` was present.
Its illustrative numerical values are **not experimental evidence**, targets,
baseline results, or inputs to the reporting code.

## Protocol and interpretation

Both canonical dataset YAMLs use one implementation. MM-Health is separately
supervised and fine-tuned on its own registered clean protocol; it is not a
zero-shot transfer experiment. Official MiRAGeNews split names remain intact.
Existing dataset caveats in DATA_CONTRACT.md still apply. A byte fingerprint
locks the selected data; it does not establish the absence of leakage.

The primary pair is pinned DeBERTa-v3-base and SigLIP 2 Base, projected to 256
dimensions. The initial matched seed roster is `[7,13,42,44,46]`. The additional
roster `[101,211,307,401,503]` is registered before those runs execute. New seeds
on the same test set are additional training replications, not independent test
data. Prior MiRAGeNews test exposure during development is explicitly recorded.
An independent confirmatory set is currently declared unavailable.

Protocol registration is immutable. Train/validation image-content and record
fingerprints are locked before optimization; test fingerprints are checked
before prediction. Registrations without actual fingerprints are labelled as
such and cannot be silently upgraded in place. Output namespaces under
`outputs/experiments/<dataset>/scientific/` preserve historical results.

## Experimental controls

Conventional controls are independently trained text-only, image-only, late
fusion, concatenation MLP, cross-attention and capacity-matched MLP. Actual
parameter counts distinguish towers, projections and classification heads,
including their trainable subsets. The matched MLP width is recalculated from
actual BMRGA head parameters; the binary 256-dimensional formula is
`515*h+2`, giving 82,402 at width 160 against 82,378 in the current Full head.

Retrained geometric controls include symmetric, static, conditional gating,
validation displacement-matched gating, independent, reliability-independent,
both fixed directions, reliability-aware one-way, no preservation, legacy
preservation, no learned relation and no reliability. Removing learned relation
parameters during retraining differs from substituting identity on a frozen
Full checkpoint. Text-to-vision freezes textual weights; image-to-text freezes
visual weights. Reliability-aware one-way freezes the more confident modality;
an exact confidence tie freezes both, with no arbitrary directional preference.

Fine-tuned, frozen and alternative-backbone regimes have distinct protocol IDs.
The approved alternative is DeBERTa-v3-small plus SigLIP-base-patch16-224, with
the same 256-dimensional shared space. Every selected architecture is trained
independently in its regime. Frozen audits hash weights **and buffers** and
retain the actual trainable parameter names; any unexpected change fails.

## Fixed-checkpoint interventions and matching

The immutable intervention API exposes Full, disabled adaptation, disabled
preservation, identity relation, bias only, linear only, each modality side,
validation mean relation, shuffled relation, equal trust budgets, disabled
alignment and displacement-matched disabled preservation. The problem and
curvature bound are rebuilt after changing coefficients. Predictions need not
flip for an intervention to be valid: actual relation, bias, weight and logit
changes are measured separately from locked-threshold decision changes.

All interventions retain the same checkpoint SHA256 and its selected validation
threshold. Mean relations use validation inputs only. Shuffling uses a sealed,
split-wide deterministic derangement, independent of labels and batch size.
Matching fits measured candidate displacements over a YAML grid on validation
only. Preservation matching retains the Full threshold. Genuine solver-free
gating is calibrated before the candidate's validation threshold/checkpoint is
selected; the deployment scale is stored in its state dictionary and does not
change the following epoch's training budget. OOD displacement mismatches are
reported after evaluation and never used to adjust the scale. A grid outside
the declared tolerance is recorded as `outside_tolerance`, not called matched.

## Selection, retention and resume

Scientific suites use strict best-score checkpoint selection. Early stopping
uses a separate `min_delta` patience anchor, so a smaller genuine score
improvement can select best.pt without resetting patience. Max/min metrics,
ties, selected threshold/epoch associations and reconstructed resume state are
validated. Historical checkpoints without the new selection setting keep their
original selection semantics.

The new task explicitly supersedes automatic checkpoint retirement: scientific
suites retain best.pt and last.pt, JSON training history, selected-validation
predictions and provenance, resolved configuration, data/source identities,
test predictions and interventions. This uses more disk than historical CSV-only
runs. Automatic cleanup refuses to remove scientific evidence. Training CSV
logging remains disabled; validation CSV is now required research evidence.

## Reporting contract

| Table | Measured sources and estimand |
|---|---|
| T1 | Actual manifest counts, labels, data protocol, fingerprints and available seed support |
| T2 | Five MiRAGeNews splits; split metrics first, equal OOD split means within seed, then seed aggregation |
| T3 | Independently fine-tuned MM-Health accuracy, Macro-F1, both class F1 values and AUC |
| T4 | Actual encoder regime, measured parameter budgets and evaluation scores |
| T5 | Independently retrained mechanism controls and dataset-specific Macro-F1 |
| T6 | Each checkpoint's own base/adapted predictions and CC/CW/WC/WW transitions |
| T7 | Same-checkpoint interventions, locked threshold, actual deltas and change relative to Full |
| T8 | Seed 42 only; BBC/CNN means for DALL-E and SDXL, fake recall, worst generator and gap |
| S1 | Paired training-seed differences, t intervals, paired tests, effect size dz and Holm correction |
| S2 | Same-checkpoint solver budgets, objective reductions, independent-reference gaps and measured profiling |
| S3 | Only genuinely retrained one-factor sensitivity configurations; shared default is not retrained |
| S4 | Observed metric displacements, preservation violations, decision changes and margin-sign preservation |

Per-sample diagnostics preserve IDs, input-pair hashes, class-wise probabilities,
checkpoint, seed, split and threshold. Base and adapted decisions use the same
rule, with float64 comparisons against serialized probabilities. Macro-F1 is
computed separately from accuracy. For N samples, net gain in percentage points
is `100*(WC-CW)/N`, equal to the accuracy change in percentage points. These
transitions measure co-adaptation utility within a fixed checkpoint; they do not
prove superiority over independently trained Static geometry.

Retrospective strata cover class, publisher, generator, confidence, baseline
margin and disagreement. Shared text-only/image-only predictions define the
four exclusive reliability subsets separately for each matched seed; memberships
are reused across candidate models. Controlled corruptions modify actual tokens
or image pixels with declared severity and seeds, then rerun encoders.

Seed inference and sample bootstrap uncertainty are separate. The latter
resamples repeated input groups jointly across MiRAGeNews subsets; predictions
from multiple training seeds are not treated as independent test samples.
Insufficient seeds and zero paired variance are explicit unavailable statuses.
No single-seed p-values or fabricated missing scores are generated.

Solver steps are `[0,5,10,20,30,50,100]` at a fixed checkpoint. Reference
optimization is an independent FP64 NumPy/SciPy numerical solve, with actual
stationarity/convergence recorded. Neither that numerical reference nor the
finite FP32 projected-gradient training solver is described as exact. Absolute
objectives across different formulations do not establish optimizer superiority.
Profiling declares scope, batch, precision, warm-up, repetitions and hardware;
CUDA timing synchronizes and resets peak allocation statistics.

## Execution and verification status

All public scripts accept exactly one YAML argument. Scientific families expose
planning, validation, dry run, execution, resume and summarization through YAML.
Checkpoint-dependent families never silently train missing models. Completed
artifacts are checksum-validated; pending, failed and blocked families remain
explicit in the family manifest. Shared main/mechanism configurations and the
sensitivity default reuse their actual source runs rather than duplicate training.

No new full benchmark, alternative encoder, frozen encoder, confirmatory-seed or
full-data sensitivity result has been measured locally for Task 2. Historical
results remain historical; they are not relabelled as revised controls. The
local CPU environment cannot validate CUDA/BF16 or actual pretrained backbones.
Bounded Task 2 verification remains recorded in TASK2_VERIFICATION.md. Current
Task 3 outcomes and limitations are recorded in STATUS.md and RESEARCH_UPDATE_V2.md.
