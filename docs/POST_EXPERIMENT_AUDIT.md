# Post-experiment implementation audit, 2026-11-21

This audit follows the user's completed MiRAGeNews experiment suite. It asks
whether the observed OOD deficit of full BMRGA has a demonstrated implementation
cause. **No implementation defect was established by the checks below.** This
does not certify the trained server checkpoints, explain the deficit, or establish
the scientific usefulness of the coupled objective.

Production mathematics, hyperparameters, dataset membership and result files were
not changed. In particular, no test-driven threshold or iteration change was
applied. The only correction was to stale documentation about automatic batching.

## Available evidence

The local `outputs/summary.csv` has 145 rows: 29 runs across five test splits.
`outputs/aggregate.csv` has 2,106 rows. Recomputing aggregates, sample SDs and
matched-seed deltas from the summary gave maximum absolute discrepancy
5.551115123125783e-17. These are summary-to-aggregate checks, not recomputation
from original per-sample predictions.

| File | SHA256 |
|---|---|
| `outputs/summary.csv` | `25dc9df9c849940c8d38b0fe5872a311dcbd0b784d0e7ee1d79ac9868e9e7c94` |
| `outputs/aggregate.csv` | `2acd15c4db11596ecabd2336aeade4c48963c0cb6f0c3e3438e4484efcc3d3d7` |

OOD Macro-F1 is the mean of Test2--Test5 within a run, followed by mean and sample
SD across training seeds. Full is 87.5721 +/- 4.7516%; static is 89.2863 +/-
2.5070%; independent is 86.4645 +/- 3.1181%; conditional gating is 89.6764 +/-
1.3048%. Full wins against static in 2/5 matched seeds, gating in 2/5, and
independent in 3/5. These observations are not statistical-significance claims.

## Audit findings

| Area | Verified finding | Limit |
|---|---|---|
| Metric/anchors | PSD parameterization, affine distances and explicit matrix construction agree | Does not guarantee useful learned prototypes or identification of all metric directions |
| Objective/derivative | Analytic gradients agree with independent autograd and finite differences | Conditional convexity does not imply a globally optimal trained network |
| Solver/projection | Safe curvature step, every-iteration box projection and attached unroll derivatives pass | Ten steps are a finite algorithm, not a stationarity guarantee |
| QP reference | Small long-unroll solutions agree with an independent active-set reference | Not a trained d256/r16 exact-optimum comparison |
| Training loss | Weighted CE/regularizer accumulation matches a combined three-example reference | Does not reproduce the full GPU training trajectory |
| Optimizer/scheduler | Encoder/head grouping, skipped AMP updates and state continuity pass | CUDA BF16 and actual server resolved microbatches were not re-executed |
| Selection | Thresholds use validation; evaluation restores the saved best-checkpoint threshold and rejects reassignment | Cannot audit original epoch trajectories without their histories/checkpoints |
| Ablation routing | Static equivalence, independent cross-block removal and directional freezes pass | Equal parameter count is not equal FLOPs, optimization difficulty or regularization |
| Reporting | Per-run checkpoint/threshold fields and paired comparison IDs are consistent in the supplied tables | Tables alone cannot authenticate server source/runtime/data bytes |

`runner._selection_update` applies `min_delta` to checkpoint replacement as well
as early-stopping patience. With the current configuration, best means a
min-delta-qualified validation best, not necessarily the raw numerical argmax of
every epoch. This is the implemented selection semantics, not an established
cause of the OOD deficit; it was not changed after seeing test results.

## Solver diagnostics and an independent finite-budget witness

All 25 full-model summary rows report zero `test_geom_converged_fraction`.
The OOD mean unit projected residual is about 0.47849 and the hard-box violation
is zero. Objective decreases on all 25 reported rows. Thus feasibility and
descent are observed, while the configured stationarity criterion is not met.
Soft squared-hinge preservation is not a hard margin constraint.

A separate CPU illustration used two analytically solvable test-only box QPs,
not encoder outputs or trained weights. For each example, base x0=(1,1), bounds
[0.55,1.45], lambda=1, no hinge rows, and

```text
F(x) = 1/2 ||A x||^2 + 1/2 ||x-x0||^2,
A = diag(20,-1) or diag(5,-1), with two extra zero rows.
x* = clip(lambda*x0 / (diag(A^T A)+lambda), lower, upper) = (0.55,0.55).
```

The existing `_solve` helper used the shipped step policy/cap/safety; only this
test-only call's iteration count was varied. The complete 10-step objective
traces were nonincreasing and all iterates were feasible.

| Example | Step | Residual after 10 | Objective gap after 10 | Residual/gap after 2,000 |
|---|---:|---:|---:|---:|
| `diag(20,-1)` | 0.00223880597 | 0.42805770 | 0.22603916 | 0 / 0 |
| `diag(5,-1)` | 0.012 | 0.34216441 | 0.15129293 | 0 / 0 |

This reproduces large residuals under a short budget with a correct solver.
It does not explain the trained models' residuals or show that increasing
iterations improves classification. No production setting was increased to
2,000. Changing inference iterations changes the finite model, and is not a
reproduction of the original reported checkpoint protocol.

## Ablation comparability

At d256/C2/K3/r16, full, independent and gating have 82,378 head parameters;
static has 11,296. Shared prototype, basis and base-weight initialization is
bit-identical for seed 42 across all four constructions. Each of the five seeds
has a common comparison ID across those four modes in the supplied summary.

Full regularizes relation/bias deviations, whereas gating regularizes actual
metric displacement. This difference is explicit in `geometry.py` and
[ABLATIONS.md](ABLATIONS.md). Matched capacity alone therefore does not isolate
the effect of solving the joint problem. Subsequent dropout streams, auto-selected
physical microbatches and actual FLOPs are not certified equal by these CSVs.
Current YAMLs use automatic batching with effective batch size 32; the old
documentation's fixed batch16/accumulation2 description has been corrected.

## Executed verification

All tests used CPU, at most four examples per tensor/data fixture, no pretrained
downloads and no full benchmark processing. There were no end-to-end training
epochs; the accumulation unit performs one two-minibatch synthetic update window,
and optimizer-continuity checks use tiny explicit update steps.

| Command or selected test runner | Actual outcome |
|---|---|
| `python -B -m unittest discover -s tests -p test_geometry.py -v` | 16 passed, 5.560s |
| `python -B -m unittest discover -s tests -p test_qp_reference.py -v` | 4 passed, 0.212s |
| `python -B -m unittest discover -s tests -p test_ablations.py -v` | 6 passed, 7.148s |
| `python -B -m unittest discover -s tests -p test_fusion_controls.py -v` | 5 passed, 7.750s |
| `python -B -` targeted runner described below | 22 passed, 7.959s |

The targeted runner used `unittest.TestSuite` containing all ten unit methods of
`TrainingEngineTests`, excluding its two one-epoch integration methods; all nine
`MetricsTests`; and these three `EvaluationTests` methods:

- `test_inference_mismatches_fail_before_loading_encoders_or_writing_results`
- `test_threshold_and_best_selection_metadata_cannot_be_reassigned`
- `test_comparison_id_pairs_modes_but_detects_changed_budget_and_seed`

Total: **53 tests passed**. The geometry suite reported analytic/finite-difference
maximum error 3.098e-10 and full-unroll input finite-difference absolute errors
5.791e-05 / 1.448e-05. Tiny long-unroll/reference comparison reported maximum
weight error 9.770e-15, objective gap 6.939e-17 and projected residual 9.104e-15.
Test fixtures were removed; original result files and the user's existing
deletion of `outputs/.gitkeep` were left untouched.

## Remaining scientific verification

The local download contains neither trained weights nor per-sample predictions,
evaluation manifests or resolved-runtime snapshots. Completed weights were
intentionally retired on the server. Consequently this audit cannot reconstruct
the learned conditional problems, compare their exact optimum against ten steps,
establish actual server source identity, or quantify prediction-level effects.

A future solver-budget comparison needs a separate recorded experiment with
settings chosen from numerical/validation evidence and a fixed evaluation
protocol. Inspect objective gaps, residuals, classification behavior and cost
together. It must not choose thresholds or checkpoints from these test results,
overwrite the existing 29-run evidence, or assume that more accurate inner
optimization necessarily yields better OOD accuracy. The existing dataset audit
caveats, including the four train--validation photo-reuse findings, remain.
