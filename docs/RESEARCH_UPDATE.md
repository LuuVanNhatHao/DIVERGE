# Research evidence framework and implementation map

Updated 21 November 2026 from the user-supplied
`BMRGA_Net_Research_v2_10Tables.docx`. The document is a research narrative and
experimental proposal, not a source of newly measured results or instructions to
replace the repository's coupled geometry. Its ten-table framework is implemented
within the existing modules and two canonical dataset configurations.

Core redesign follow-up: current canonical full BMRGA now follows
[RELIABILITY_GEOMETRY.md](RELIABILITY_GEOMETRY.md), with 26 variants / 42 runs
and fresh `reliability/main` output namespaces. The supplied 29-run numerical
results below concern the archived symmetric model, not measurements of the new
mechanism. All newly proposed comparisons remain unmeasured until execution.

## Research question and evidence boundary

The proposed contribution is **sample-conditioned bidirectional adaptation of
discriminative geometry through one coupled constrained optimization problem**.
Prototypes, metric learning, low-rank PSD parameterizations and projected gradient
have prior art individually. Their composition is a potential contribution whose
utility must survive controlled tests; implementation alone does not establish
novelty or superiority.

The inner optimization is label-free. Its coefficients depend on embeddings,
learned prototypes and a relational operator; the same cross-modal residual
couples text and visual metric weights. Proximal displacement, nonnegative
trust-region weights and soft preservation of baseline-selected stable margins
constrain adaptation. Finite projected-gradient unrolling remains the training
solver. The outer supervised loss backpropagates through that unroll.
[CORE_SPEC.md](CORE_SPEC.md) contains the actual objective and its limitations.

The document's evidence codes remain useful:

| Code | Meaning | Treatment in this update |
|---|---|---|
| I | Implementation inspected in the repository | Describe behavior; distinguish local verification from deployment |
| E | Measured supplied CSV evidence | Preserve source identities and original protocol |
| E-old | Historical report-only measurement | Attribute its date/protocol; do not merge into new run tables |
| P | Published comparison | Cite the paper; do not import its scores into measured result CSVs |
| H / TBD | Hypothesis or missing experiment | Keep unresolved until actual execution |

The ten tables form an evidence chain: protocol validity, competitiveness,
attribution, component necessity, direct effectiveness and applicability, followed
by uncertainty, solver behavior and sensitivity. Filling a table is not itself a
positive result.

## What the existing measurements establish

The supplied MiRAGeNews CSVs describe 29 runs across 13 variants and 145 test rows,
with five seeds for full/static/independent/gating. Their reported OOD Macro-F1
means and sample SDs are:

| Method | Seeds | OOD Macro-F1, percent |
|---|---:|---:|
| Full BMRGA | 5 | 87.57 +/- 4.75 |
| Static geometry | 5 | 89.29 +/- 2.51 |
| Conditional gating | 5 | 89.68 +/- 1.30 |
| Independent adaptation | 5 | 86.46 +/- 3.12 |

Full does not establish an OOD advantage over the two simpler controls. Paired
intervals for the three primary comparisons include zero in the document's
exploratory analysis. Non-significance does not establish equivalence. Strong
single-seed concat and cross-attention results cannot be compared as if they had
five-seed uncertainty. Existing decreasing inner objectives and feasible weights
do not explain discriminative benefit: the reported ten-step full-model
convergence fraction was zero under its recorded tolerance.

MM-Health numbers must remain separate. The DOCX inherits an older seed-42 result
of 96.03% Accuracy / 93.82% Macro-F1, threshold 0.32, best epoch 4; its underlying
CSV is unavailable here. A later user-supplied server report shows 97.67% Accuracy /
96.28% Macro-F1, threshold 0.05, over 1,159 test examples. That is a different
reported run, not confirmation of the historical AUC or multi-seed stability.
Neither report is inserted into newly generated tables. The new controlled
MM-Health comparisons require actual evaluation artifacts.

The current update is motivated by observed test outcomes and is exploratory.
If independent confirmatory data are unavailable, disclose repeated test exposure
rather than presenting later tuning as a locked confirmatory experiment.

## Ten-table implementation map

| Table | Question and implementation | Evidence required before a paper claim |
|---|---|---|
| 1: dataset statistics/protocols | Existing adapters retain official MiRAGeNews splits and authorized MM clean original/original pairing. Suite `dataset_statistics.csv` reads actual checkpoint/evaluation fingerprints and test class support. | Inspect deployment preparation snapshots, MM retained counts/cleaning report, exact-pair and near-duplicate audit limits. Raw counts are not cleaned counts. |
| 2: MiRAGeNews published competitiveness | Normal test `summary.csv`/`aggregate.csv`, all five named tests, ID separate from equal-weight OOD split mean. Published scores remain attributed prose/paper evidence. | Verify same metric definitions, especially Fake F1 versus Macro-F1, supervision, backbones and compute. No automatic SOTA inference. |
| 3: external MM-Health supervised controls | The same 31-run allocation, encoders, common loader/engine and validation selection as the main benchmark, evaluated on the declared clean Task 1 protocol. | Actual controlled multi-seed outputs; distinguish separate fine-tuning from zero-shot cross-domain transfer and prompted-VLM evaluation. |
| 4: backbone/capacity attribution | Existing conventional fusion controls plus `capacity_mlp`; optional frozen and pinned smaller-backbone studies in the same YAML. Measured head counts and end-to-end profiles are retained. | Run optional studies on GPU. Approximate parameter matching does not imply equal capacity or FLOPs. Metadata checks are not pretrained model validation. |
| 5: mechanistic necessity | Static, independent, directional, no-preservation, no-relation and conditional-gating configurations are independently trained with the common protocol. | Matched-seed contrasts for the three primary controls; single-seed removal controls remain exploratory. |
| 6: direct adaptation effectiveness | Checkpoint-bound base/adapted logits and probabilities, fixed validation threshold, per-sample W-to-C/C-to-W indicators, true and threshold-aware margins; fixed-checkpoint relation/preservation/direction interventions. | Measure positive and harmful effects on actual trained checkpoints, with support and uncertainty. Intervention sensitivity does not establish semantic causality. |
| 7: disagreement/degradation/operating regions | Fixed shared text/image references, four retrospective correctness groups, raw image/token corruptions with deterministic per-ID seeds, normalized severity areas and prespecified operating bins. | Confirm corruption label validity, inspect N/class balance, and compare the same groups across methods. Exact pairs are not complete article-family annotations. |
| S1: statistical reliability | Paired per-seed differences with t intervals, prespecified Holm family, per-seed paired group bootstrap of equal split means, and diagnostic calibration/threshold curves. | Run all paired seeds; report effect sizes and uncertainty separately for seed and sample estimands. Do not select thresholds using test curves. |
| S2: solver and cost | Same-checkpoint 0/5/10/20/30/50/100-step sweep, objective reduction, residual/feasibility, independent float64 numerical reference, geometry-only and end-to-end timing. | Check reference convergence, actual GPU latency/VRAM, and classifier utility. No exact-QP or universal convergence claim. |
| S3: sensitivity/interactions | YAML one-at-a-time geometric grids and radius-by-preservation, rank-by-prototypes, relation-scale-by-proximal interactions, each with independent run identity. | Enable and execute the optional study; retain failed settings. Validation chooses configurations; already-observed OOD tests remain exploratory. |

The primary literature sources are
[MiRAGeNews, Findings of EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.959/)
and [MM-Health, Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1316/).
Their published tasks and experimental regimes differ from several proposed
controlled comparisons here. No publication score is fabricated or relabeled as
an execution of this repository.

## Controls without altering the central objective

The prior integration preserved the symmetric full model, archived in
`config/archive/`. The current core redesign preserves its PSD/affine foundation,
encoders and default outer loss, while changing conditional inner coefficients
and preservation as specified in RELIABILITY_GEOMETRY.md. The new forward interface exposes encoded modalities and
fixed-checkpoint geometric interventions without mutating parameters or changing
the normal prediction path.

The older post-experiment audit established an outer-regularizer mismatch:
original full BMRGA penalizes relation/bias deviation, whereas conditional gating
penalizes metric displacement. The new **optional**
`geometry.regularization_space: metric_displacement` is used only by the declared
`full_metric_regularizer` control. It retains the original logits and inner
optimization for the same weights while replacing that outer penalty. This
tests a confound rather than silently redefining the full method. See
[POST_EXPERIMENT_AUDIT.md](POST_EXPERIMENT_AUDIT.md).

Capacity matching uses an actual concat MLP with hidden dimension 160, rather
than unused padding parameters: approximately 82,402 head parameters versus
82,378 for the current binary full/gating heads. Actual counts are exported and
can change with class/prototype settings. Frozen studies freeze encoder towers
while leaving projection/head learning active. The approved alternative pair is
`microsoft/deberta-v3-small` and `google/siglip-base-patch16-224`, with immutable
revisions in YAML. Model metadata and architecture families were checked; weights
were not downloaded or tested locally.

## Measurement definitions

For the same trained checkpoint and threshold, W-to-C and C-to-W rates use the
entire split size N as denominator. The implementation verifies the identity

```text
net_gain_pp = 100 * (N_wrong_to_correct - N_correct_to_wrong) / N
            = adapted_accuracy_pp - base_accuracy_pp
```

Raw true-class margin is `logit_y - max_other_logit`. For binary threshold theta,
the signed decision margin is
`(2*y-1)*(logit_1-logit_0-log(theta/(1-theta)))`. Argmax flips and actual
threshold-decision flips are exported separately. The base is the checkpoint's
own fixed geometry, not a separately trained static model.

Fixed-checkpoint interventions include identity relation, no preservation, each
direction, validation-mean relation and a whole-split shuffled relation. The mean
is estimated without labels on train or validation only; it is not fitted to the
test set. Shuffling uses a fixed derangement over sorted sample identities, so
batching cannot create self-pairs or change donor assignments. These results must
remain distinct from retrained Table 5 ablations.

Every method and seed uses the same text-only/image-only seed-42 reference
decisions for natural disagreement groups. Labels are used retrospectively to
define correctness groups, not supplied to the solver or used to learn test-time
reliability. Shared-reference operating regions use a declared probability-mean
baseline; within-checkpoint regions use that checkpoint's own pre-adaptation
scores. Both report support, utility and harmful effects. Shipped edges are
prespecified YAML constants, not claimed to have been fitted on validation.

Image blur/noise/JPEG is applied to decoded RGB before the image processor.
Token masking and trailing-token removal occur before encoding while preserving
special tokens/nonempty attention. A per-sample seed depends on split, ID and
condition. Zero severity is exact clean prediction reuse. Each kind's
Macro-F1-versus-severity curve is integrated over its declared severity range and
normalized by that range; this robustness area is **not ROC-AUC**. Combined area
uses fixed YAML weights. Such perturbations remain a test of engineered
degradation, not proof of real-world modality reliability.

For MiRAGeNews the primary per-seed estimand is the arithmetic mean of the four
OOD split metrics. Seed contrasts and sample bootstrap both preserve that
definition. Exact-pair clusters span repeated test rows, with resampling strata
preserving split-membership patterns. They do not assume 2,000 OOD rows are
independent articles. Primary paired-seed Holm correction covers full versus
static, conditional gating and independent on OOD Macro-F1; MM uses test
Macro-F1. Seed uncertainty and conditional sample uncertainty are separate.

The high-accuracy reference uses independent NumPy float64 objective/gradient
expressions and SciPy L-BFGS-B over the same box. Its status, unit projected
residual and feasibility are recorded. Objective gaps are withheld when the
reference fails its configured stationarity criterion. The reference is
inference-only, outside the training gradient path, and is never described as an
exact solution. CPU optimizer elapsed time and geometry-only GPU latency have
different timing scopes and must not be equated.

Actual-checkpoint geometry capture includes minimum metric eigenvalues, entropy
and participation effective ranks, normalized within/between-class prototype
separation, and sufficient class-logit perturbation bounds. The binary evaluator
also records threshold-boundary certificates. With rank below embedding dimension,
the epsilon complement fixes the minimum eigenvalue structurally; FP32 Gram
roundoff is reported separately. These diagnostics do not establish cross-seed
prototype correspondence or classifier utility. Subgroup, operating-region and
robustness seed-statistic exports provide t intervals across available training
seeds, with single-seed and empty strata marked unavailable rather than assigned
sample-level certainty.

## One configuration and one lifecycle per benchmark

Both canonical YAMLs now declare main studies, optional studies, research capture
and analysis in one `experiments` section. Source modules have generic names;
there are no duplicated versioned implementations or per-table entrypoint trees.
The same commands drive both datasets:

```bash
python scripts/run.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

The main allocation is 42 trainings per benchmark: full/static/independent/gating
on seeds 7/13/42/44/46 and twenty-two other controls on seed 42. Frozen, alternative
and sensitivity studies are nested and disabled by default, with separate output
paths. The main full model runs first on a fresh plan. See
[EXPERIMENTS.md](EXPERIMENTS.md) for all stages, settings and command details.

Weight-dependent research capture finishes and its artifact inventory is verified
before completed checkpoints are retired. Preserved probabilities and diagnostics
then support CSV-only tables, group bootstrap and curves without keeping multiple
large training checkpoints. `best.pt`/`last.pt` are the only owned completed
weights deleted; incomplete resumes remain protected. No training-epoch CSV is
exported. Text logs, console reports and checkpoint histories while active remain
available.

New suites use `outputs/experiments/<dataset>/reliability/main/`, with per-run
`evaluation/research/`, suite `research_tables/` and
`outputs/analysis/<dataset>/reliability/main/`. They do not rewrite the prior 29-run suite,
its results or retention receipts. Historic deleted weights cannot produce the
new checkpoint-bound evidence. Completed current results can be reused only
after configuration, threshold, data and artifact identities are verified.

## Verification scope and remaining research gates

Local verification uses tiny synthetic tensors and schema-valid temporary data,
at most four examples per split and one bounded training epoch. It does not
substitute synthetic encoders for validation of the real pretrained pair.
Exact executed commands and observed test outcomes are recorded in
[STATUS.md](STATUS.md); these tables are not populated with smoke metrics.

Full-data execution, alternative-backbone pretrained compatibility, GPU timing,
corruption validity and empirical mechanism utility remain deployment/research
gates. The MiRAGeNews raw audit found four train-validation photo-reuse pairs and
documented repeated real pairs between OOD tests; the official splits are retained
and these limitations must be disclosed. MM clean retained counts and current
remote fingerprints require the actual preparation/evaluation artifacts. Neither
the framework nor this implementation warrants a claim of complete leak absence,
SOTA performance, causal reasoning or demonstrated core novelty.
