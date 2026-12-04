# DIVERGE research evidence report

## Controlled six-run pilot, inspected 2026-12-03

`outputs/DIVERGE_results` is the complete supplied report revision
`9c269a9263a9c6c27ff752bfd5541058e548054c13a2adcb906fff7f2249d86f`.
The revision digest and all 32 inventoried file hashes match. Independently
reconstructing Accuracy/Macro-F1 from all 30 native test confusion matrices,
and recomputing the four-split primary means, gives maximum discrepancy zero.
This verifies supplied aggregate consistency, not independently rerun models,
raw predictions, raw solver trajectories or source-level leakage absence.
All six measured runs use MiRAGeNews seed 42, the same source hash `bd1c345d...`,
protocol ID, validation fingerprint, label mapping and backbone pair. Health
has zero measured runs. The report contains 58 passing checks and 14 pending:
three numerical reference coverage checks, four missing paired-seed checks and
seven missing Health data/role audits. Four of 80 requested references across
all tests are unqualified; OOD coverage is 61/64.

The primary metric is mean per-split Macro-F1 over tests 2--5. Test1 is separate;
generator columns below pool samples within DALL-E or SDXL. All values are
single-seed percentages, not five-seed estimates.

| Independently trained configuration | OOD Accuracy | OOD split-mean MF1 | DALL-E pooled MF1 | SDXL pooled MF1 | MF1 minus Full (pp) |
|---|---:|---:|---:|---:|---:|
| Static | 90.75 | 90.7200 | 89.5980 | 91.8850 | +0.7978 |
| Full | 89.95 | 89.9222 | 86.2553 | 93.5979 | 0 |
| Independent | 88.15 | 88.0917 | 83.1075 | 93.0957 | -1.8305 |
| Conditional gating | 84.85 | 84.5257 | 76.3643 | 92.7000 | -5.3966 |
| Displacement-matched gating | 82.25 | 81.8514 | 73.3198 | 90.4000 | -8.0709 |
| Direct-logit, validation budget matched | 81.75 | 81.2230 | 72.4525 | 89.9942 | -8.6993 |

Full trails static overall but leads it on SDXL by 1.7129 pp pooled MF1, while
trailing on DALL-E by 3.3426 pp. Full's OOD real recall is 91.9% versus static
87.9%, but fake recall is 88.0% versus 93.6%. In DALL-E, fake recall is 80.6%
versus static 91.0%: 97 versus 45 missed fake observations among 500 fake samples.
Static makes 121 false fake accusations and misses 64 fakes over all OOD; Full
makes 81 and misses 120. Thus the overall deficit is a concrete class/domain
tradeoff, not uniform failure across every split. Test1 MF1 is 99.8% for Full
and 100% for the other five systems, so it cannot substitute for OOD performance.

### Matching and training selection

Both matched controls now pass before their first joint update and at selection.
Gating initial/final scales are 0.0003796695/0.0003278295; final relative mean
displacement errors are 5.7258%/5.7250%. Direct-logit initial/final scales are
0.0007921050/0.0004164424; final relative error is 1.0075e-7. Both have nonzero
correction, preserved RNG receipts and Mirage-specific matching eligibility.
The earlier post-first-epoch timing confound is addressed in the supplied
controlled protocol. Validation mean matching does not certify per-instance or
OOD distributional matching, or equal optimization conditioning.

Full selects joint epoch 3/6 at validation MF1 99.72%, threshold .17; static
selects 4/6 at 99.76%, threshold .42. Direct-logit selects 4/6 at 99.84%, threshold
.50, yet has the weakest OOD score. The near-ceiling validation ordering is not
the OOD ordering. All base stages select epoch 4 with 99.84% validation MF1;
these equal aggregate metrics are not a claim of bitwise-identical checkpoints.

The reported exact-pair-group conditional 95% MF1 intervals for Full minus
direct-logit and matched gating are [7.0151,10.3935] and [6.4734,9.6774] pp
(1,580 pair groups). These condition on the fitted seed-42 models and do not
measure training-seed variance. There is no corresponding supplied interval
against static. Source-level grouping is explicitly not certified.

### Within-checkpoint mechanism evidence

Full's fixed validation threshold .17 gives OOD base MF1 88.1164% and adapted
89.9222% (+1.8058 pp). Among 2,000 OOD entries, 43 wrong decisions become correct
and eight correct decisions become wrong: net +35, Accuracy +1.75 pp, ECR
18.22%, PPR 99.5465%, WC/CW=5.375. All 43 corrections concern fake samples;
all eight corruptions concern real samples. These are pooled transition counts;
the primary Macro-F1 remains a split mean. Pooled MF1 is instead
88.1761% -> 89.9462%.

| Inference intervention on the same Full checkpoint | OOD split-mean MF1 (%) | Change from native Full (pp) |
|---|---:|---:|
| Disable adaptation | 88.1164 | -1.8058 |
| Native Full, 10 steps | 89.9222 | 0 |
| Independent optimization | 90.0726 | +0.1504 |
| Disable preservation | 89.9222 | 0 |
| Constant or entropy reliability | 89.9222 | 0 |
| JDE-only head | 90.9311 | +1.0088 |
| Raw uniform evidence | 90.3661 | +0.4439 |
| Raw shuffled evidence | 86.6432 | -3.2790 |
| Validation-budget uniform/mean/shuffled evidence | 88.1164 | -1.8058 |

The independently trained Independent model above is a different comparison
from independent inference on Full's frozen representations. Full winning the
former and losing the latter does not establish necessity of coupled inference.
Text-only and vision-only adaptation score 89.2998%/88.6376%; both directions
participate, but their superiority to optimized independent inference is unproven.

At the configured fixed threshold .5, base/full MF1 is 83.2677%/83.8833% and
Accuracy is 83.80%/84.35%. A decision change at .5 is inconsistent with *only*
positive temperature scaling of the fused logits. However, text and vision
unimodal argmax preservation is 100% on the 2,000 OOD entries. Confidence/margin
modulation remains a plausible account; this does not rule out conditional
gating or ordinary class-dependent correction. Larger gains at .17 also show
the relevance of the prespecified validation threshold protocol.

CAR enters the implemented Full problem's preservation penalty weights; trust
box bounds and proximal strength are fixed. The zero decision effects of
constant reliability and disabled preservation, together with zero sampled
endpoint drift violations, are consistent with an inactive/negligible penalty
channel. This is a code-supported interpretation, not proof that the penalty
is inactive on every training sample/iterate. Radius .3/.45/.6 also gives the
same measured inference decisions. Retrained no-CAR/no-preservation runs are
still pending and must not be replaced by these inference observations.

### Evidence-budget transfer and numerical fidelity

All three label-free evidence controls match the *validation* budget, but Full's
mean OOD centered-logit displacement is .0805653. Their scaled OOD means are
.0031972 (uniform), .0031928 (mean), .0029057 (shuffled): Full is 25.20x, 25.23x,
27.73x larger. Raw uniform/mean corrections are about 18x larger than Full.
Their validation scalars were not refit using test data. These measurements
expose distribution shift in the magnitude control, so neither the raw nor
the globally scaled conditions isolate evidence semantics at equal OOD strength.
Zero corrected decisions under the scaled controls does not by itself prove
that Full's evidence *direction* is uniquely useful.

| Solver steps, fixed checkpoint/threshold | MF1 (%) | Mean normalized qualified-reference gap | Mean projected residual | Converged fraction |
|---|---:|---:|---:|---:|
| 0 | 88.1164 | 1.0000 | .18739 | 29.6875% |
| 10 | 89.9222 | .42558 | .09831 | 31.2500% |
| 20 | 90.4802 | .25400 | .04873 | 31.2500% |
| 50 | 91.3848 | .08613 | .00804 | 35.9375% |
| 100 | 91.2335 | .02088 | .00197 | 65.6250% |

Numerical reference diagnostics use 64 OOD cases, with 61 qualified independent
references; the Macro-F1 column summarizes the full four-split OOD evaluation.
Sampled hard/soft endpoint violations are zero. More solver iterations reduce
numerical error but Macro-F1 is not monotone: 100 steps scores below 50.
Reported solver-only latency rises from 18.35 ms at 10 steps to 86.67/188.14 ms
at 50/100; these are profiling-batch solve timings, not end-to-end sample latency.
The 50-step result exceeds independently trained static by .6648 pp in this
post-hoc intervention, but selecting 50 because of these test scores would be
test-set tuning. Keep it as a diagnostic; any prospective solver selection must
use validation and an independently specified confirmation procedure.

### Correctness estimation

| Modality | CAR AUROC | Calibrated-confidence AUROC | Linear-probe AUROC | CAR mean predicted correctness | Actual correctness | CAR Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|
| Text | .8152 | .7215 | .9246 | .9197 | .8225 | .1350 / .0972 |
| Vision | .7274 | .7309 | .9265 | .9592 | .6575 | .3056 / .3017 |

These are pooled OOD sample metrics, not seed means. CAR improves text ranking
over calibrated confidence but not vision ranking. Vision correctness is
overestimated by 30.17 pp. Both probes rank correctness better than CAR; no
probe is substituted into Full here. Full's selected validation CAR Brier
.04054/.01119 degrades to .13499/.30563 OOD, motivating calibration/shift
analysis without tuning on these test outcomes.

### Reporting scope and remaining conclusions

Compact tables intentionally leave incomplete five-seed means NA; supporting
seed CSVs contain the measured pilot values. Metadata's summary scope is Test1,
not the OOD mean. Table5's global matching flag is false because Health is missing,
while Mirage-specific control flags are true. Threshold-control aggregate rows
retain the checkpoint threshold identity; their configured intervention threshold
is .5. These scope distinctions must be preserved in a manuscript.

Current evidence supports nonzero discriminative adaptation and a seed-42
advantage over the two validation-matched controls. It does not establish
overall superiority to static, coupled-inference necessity, useful active
CAR/preservation contributions, or research readiness. Complete the registered
remaining 39 Mirage runs without changing numerical settings using test results.
That yields five seeds for Full/static/independent/conditional gating, while
direct-logit and matched gating remain single-seed under the user's budget;
the original five-seed S1 matched-control family therefore remains incomplete.
Preserve all negative ablations and finish real Health/data-role verification.

Exact machine-readable calculations/checks:
`verification/diverge_results_analysis.json`. Original supplied result files are
unchanged. The historical sections below retain their original source/protocol.

## Complete supplied e87 pilot records, inspected 2026-11-30

`outputs/results` supplies nine result files plus provenance for revision
`e87e403bdde0cd74c91eb5ac3e085ebaa686faeb86f95dd1c8e251779af1ea11`.
All supplied result hashes and the revision digest match. Three MiRAGeNews
seed-42 runs are measured: Full OOD split-mean MF1 86.1177%, direct-logit
84.2573%, matched gating 83.3499%. Both controls pass final validation matching;
their reference checkpoint is the selected Full. Conditional pair-group CIs
are positive but do not estimate training-seed uncertainty.

The added curriculum records expose a remaining training protocol confound:
controls trained their first joint epoch at the initial scalar 1, then fit the
very small evaluation scale. Gating mean training displacements were .325696
and .341946, versus validation .000124745/.000128614 after fitting. These are
different datasets/times, but the source independently confirms post-epoch
calibration ordering. A positive final receipt does not establish budget-matched
training from the first update. The new controlled protocol addresses ordering;
its empirical performance is not supplied yet.

All three runs select base epoch 4 and evidence epoch 1. Full selects joint
epoch 5 of 6 (1,255 main/315 CAR updates); controls select epoch 1 of 4
(251 main/63 CAR updates), consistent with patience 3. Full validation MF1
99.68% trails gating 99.76%/direct 99.72% despite its higher OOD score. Relative
to the previous Full, base-stage metrics match and evidence-stage metrics are
almost identical; selected joint epoch changes 3 to 5 and threshold .17 to .23.
Of the 3.8046 pp OOD MF1 decrease, 3.2220 pp is already present in the base of
the joint checkpoint. This is an arithmetic decomposition, not causal proof.

CAR OOD AUROC text/vision is 85.5530%/74.9583%, ahead of calibrated confidence
74.3291%/67.4095%, behind the linear probe 89.0415%/91.0262%. CAR Brier is
.120829/.291982 vs validation .032395/.009988. Correctness prevalence changes
with domain, so Brier ratios alone do not isolate calibration quality. These
observations motivate better diagnostics, not silently substituting a probe
for CAR or claiming proven preservation utility.

At 10 solver steps, mean normalized qualified-reference gap is .393507,
projected residual .093898 and convergence fraction 28.125% on 64 diagnostic
samples (61 qualified OOD references). At 100, those become .023308, .002734
and 67.1875%; MF1 changes only 86.1177% to 86.3640%. Hard/soft endpoint
violations are zero in the sampled summaries. Increasing solver budget is not
established as the main classification remedy. Uniform/mean evidence improves
MF1 substantially but changes correction magnitude; the new budget diagnostics
are needed before attributing those changes to evidence semantics.

New release scope is controlled training and observability. There are no new
real-data results, multi-seed claims, CAR improvements or novelty guarantees.
All earlier results and source protocols below remain historical records.

## Backtracking pilot and failed control matching, inspected 2026-11-30

Current downloaded provenance revision is
`11ca1f7fc5a1212056ab35e263f2995254c76560c075791d002404aeaa0c2318`.
`seed_metrics.csv`, `grouped_sample_effects.csv` and `consistency_report.json`
were rehashed locally against that manifest. They match; other downloaded
tables/inventories from an older revision must not be mixed into this analysis.
Seven MiRAGeNews runs, seed 42, are measured; there is no paired training-seed
replication or Health result in this revision. Current training source is
`7297c2d9bbf18e0da6580dde1dd0aa525f5d71d2e7e5953f3f3b048b86c3964d`.

| Independently trained setting | OOD split-mean MF1 (%) | Matching interpretation |
|---|---:|---|
| Supervised static | 90.7200 | Ordinary static control |
| Full | 89.9222 | Measured Full, below static by 0.7978 pp |
| Independent | 88.0917 | Ordinary independent control |
| Direct-logit correction | 85.9267 | Validation matching failed; correction scale zero |
| Conditional gating | 84.5257 | Ordinary unmatched gating |
| Displacement-matched gating | 83.7173 | Validation matching failed; correction scale zero |
| JDE-only | 82.0523 | Independently trained evidence classifier |

User-supplied server inspection of the two saved evaluation manifests reports:

| Run, seed 42 | Target validation mean(s) | Scale | Achieved | Relative error |
|---|---|---:|---|---|
| direct_logit | 0.003908062992365376 (centered logit L2) | 0 | 0 | 1 |
| displacement_matched_gating | 0.00010769833326339722, 0.0001289779305458069 (mean absolute metric weights) | 0 | 0, 0 | 1, 1 |

Both receipts explicitly say `outside_tolerance`. These receipt values were
provided as server stdout; the underlying evaluation-manifest bytes are not
present in the downloaded report and were not independently rehashed locally.
The source audit independently confirms the coarse grid and the zero-scale
gradient defect. Without raw validation directions, the precise attainable
scale/error on those historical checkpoints cannot be reconstructed locally.

Full minus direct/matched-gating numerical differences and conditional sample
bootstrap CIs remain measurements of those fitted systems. They **do not
establish superiority over successfully matched correction controls**. This
qualification does not alter Full's measured scores, its same-checkpoint
43 corrected/8 corrupted OOD observations, or its deficit to static. A matching
repair is not evidence that geometry, coupling or CAR will improve.

New matching development uses a separate `diverge_matching` protocol. No old
weights, receipts or scores are relabeled. Default repair pilot retrains Full
and the two affected controls on seed 42 with the unchanged objectives/budgets;
their real matching feasibility, classification results, CUDA behavior and
training-seed uncertainty remain unverified. All exposed benchmark results are
development evidence, not an untouched confirmatory evaluation.

The sections below are retained historical evidence, not the latest result.

## Recovered original Lipschitz pilot, inspected 2026-11-30

`outputs/DIVERGE_Output/provenance.json` identifies revision
`f9c6fdacff387c0b432fdb4c97200e86cb561297f46240d0b65eececccd8d2da` and report
source `f2fea3c646e4a58d5e822673d18e93e4d9eab159ad0f8ba15cdb3d99440057c8`.
Nine supplied report files match the manifest hashes and the revision digest
recomputes correctly. Raw predictions, solver arrays and fitting stores remain
on the server; their verification is reported by the original exporter, not
independently rerun locally. `aggregate.csv` is byte-identical to the older
top-level aggregate and must not supply current DIVERGE means/SDs.

Seven MiRAGeNews runs are measured, all seed 42; Health has none in this report.
Primary OOD split-mean MF1: Full 86.3659%, static 90.7200%, independent 87.3782%,
direct-logit 85.9267%. Same-checkpoint T6 corrects 1 of 272 initial errors,
corrupts none, and increases pooled Accuracy from 86.40% to 86.45%. T7 disabling
preservation corrects 19/corrupts 8; direct JDE within Full corrects 49/corrupts
8. These are inference interventions, not independently trained controls.

S2 has 62/64 qualified OOD references (76/80 across five tests). The original
export reports independently checked trajectories/exact logits; three splits
have incomplete reference qualification. Mean normalized gap remaining is
99.58% at 10 steps and 95.97% at 100. This supports auditing conservative steps,
not changing penalties using test scores. The sample-group conditional 95% MF1
CI for Full minus independently trained direct logits is [-1.04,1.87] pp;
training-seed uncertainty is unmeasured. Geometry superiority, coupling necessity
and CAR utility remain unsupported. Test scores selected no new losses, penalty
coefficients, thresholds, seeds or dataset memberships.

Backtracking has no benchmark measurements yet. Component checks concern
numerical progress/gradients only. Per-seed exports expose existing records
without imputing cohort means. New-source experiments have fresh roots and
identity; original observations/checkpoints/receipts retain their provenance.

The following sections preserve migration-time evidence and limitations.

Revision date: 2026-11-29. This document separates executable capability,
synthetic verification and benchmark evidence. The migration does not establish
research readiness or empirical superiority.

The final software regression passed 614 tests, with zero failures/errors and
five explicit platform/CUDA skips. This includes all twelve reporting builders
and the one-epoch injected-encoder pipeline. The complete result/provenance is
in `DIVERGE_VERIFICATION.md`; it does not establish G2/G4-G6 scientific completion.

The bounded actual-data inspection decoded four records per split (40 images)
and verified named MiRAGeNews footer totals and sampled Health original-pair
paths. It did not parse the full Health JSON or certify leakage absence.
All sampled first-four raw labels were 1; both-class processing tests are
synthetic. See `verification/diverge_real_schema_audit.json` and DATA_CONTRACT.

## Claim and evidence ledger

| Claim | Evidence available locally | Status / required dependency |
|---|---|---|
| Existing discriminative core is preserved | Bitwise state/output regression against cc84716 for eight modes and p=2/4 | component verification; no performance inference |
| PSD/Jacobian/conditional gradients and boxes are correct | Tiny mathematical tests and independent FP64 reference | synthetic_test; finite-PGD convergence remains budget-dependent |
| Geometry beats independently trained score correction | Direct-logit, matched gating and JDE-only runs are executable | pending real matched cohorts and S1 |
| CAR improves correctness probabilities | Actual CAR records plus train-only probe/calibrator implemented | pending real S4; vision degradation in earlier user log is retained as an unresolved observation |
| Full corrects more than it corrupts | Same-checkpoint T6/T7 keyed stores and transition equations | pending attributable current Full test predictions |
| CE guidance helps more than alignment | Matched identity-alignment replacement implemented | pending T5; not identical to historical learned-R mechanism |
| Solver is useful and efficient | Traces, reference roster and separate timing scopes implemented | pending real S2 hardware measurements |
| Backbone robustness | Explicit RoBERTa/ViT adapters and FT/Frozen runs | tiny randomly initialized transformer schema tests only; real pretrained/GPU execution pending |
| Hyperparameter stability | S3 retraining/inference registry with default/grid deduplication | pending measured sensitivity; no test-driven selection |
| Competitive classification | Twelve schemas and verified published references with protocol flags | no local current DIVERGE receipts/checkpoints; no SOTA claim |

Historical BMRGA alignment CSVs remain historical. Their four top-level checksums
are preserved in the migration verification record. No local current DGO weight
file or prepared manifest was available at the initial audit. Server artifacts
must be recovered under their original checkout/namespace; retired weights cannot
be reconstructed from CSV. Source mismatches remain hard errors for execution.

## Numerical limitations retained

On the two-case mathematical test, maximum PGD-minus-qualified-reference objective
gap after 100 iterations was `3.14285218e-7` for p=2 and `0.102994741` for p=4.
Maximum reference residuals were approximately `3.24e-10` and `4.12e-9`.
This exposes slow convergence of a conservative global bound in this fixture;
it does not establish a universal failure or justify choosing a penalty using
test performance. Full defaults stay quartic. Residuals, stalls and failed
references must accompany future results. A converged local surrogate need not
improve exact CE or classification. Binary coupling can behave like one-dimensional
score modulation; direct controls are required to assess the candidate novelty.

## Verified primary sources and discrepancies

- [MiRAGeNews](https://aclanthology.org/2024.findings-emnlp.959.pdf), Tables 1–2
  and Appendix B, defines generated-vs-real pairs and official OOD domains.
  Rounded class recalls do not supply exact per-seed class-F1/Macro-F1. Missing
  compact-table metrics remain unverified rather than inferred.
- [MM-Health](https://aclanthology.org/2025.findings-emnlp.1316.pdf), Table 3,
  Text & Image / Human, reports prompting MF1 by reliability group. These are
  retained in distinct columns. Its LLaVA table header differs between groups;
  the precise version is unresolved. Clean single-original-pair supervised
  results are not a matched reproduction of that prompting experiment.
- [PCGR](https://arxiv.org/html/2603.25203v1), Table 1 and Appendix C, reports
  a 70/20/10 repartition. Its reported MiRAGeNews accuracy and baseline
  reproductions are not the official four-OOD-split estimand. Generic F1 stays
  in source metadata, with class/Macro-F1 unavailable in the compact table.
- [ReVR](https://arxiv.org/html/2609.33195v1), Table 1 and section 2, combines
  two concept-verification paths and a supervised correctness resolver.
  Correctness prediction alone is therefore not a novelty claim. Its official
  five-test membership has not been established for matched reproduction.
- Original [C3N](https://www.sciencedirect.com/science/article/pii/S0306457325000627)
  and [MGCA](https://ojs.aaai.org/index.php/AAAI/article/download/31999/34154)
  metadata were located. MiRAGeNews values in PCGR are later reproductions,
  not results from the original papers. Independent official-protocol external
  reproductions remain pending, including dependencies/API costs and code access.

No graph/GNN or generative-model dependency was added to the repository for these
literature comparisons. Prior-work reproduction requires an available external
implementation, target compute and compatible data protocol; labels in a table are not
implementations of those methods.

## Reproduction and remaining gates

See `DIVERGE_RUNBOOK.md` for exact one-YAML commands and retained-checkpoint
requirements. G4–G6 require actual Vast runs on both real prepared datasets,
followed by the registered cohorts and a new confirmatory statistical plan.
G2 remains pending actual manifest/role/cleaning/overlap artifacts, including
Health train/validation support. G7 can render complete schemas and pending
statuses now; populated measured tables require those experiments and independent
consistency checks. Negative or tied results must be retained, even if they do
not support geometry-specific utility.
