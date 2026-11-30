# DIVERGE research evidence report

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
