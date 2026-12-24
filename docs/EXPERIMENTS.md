# Experiments and results

The mechanistic study uses ten paired seeds per benchmark. For each seed, a shared base/evidence warm-up initializes six joint-training branches. The registration specifies the roles, conditions, calibration budgets and run order. [Study configuration](../config/study.yaml)

| Arm | Intervention |
| --- | --- |
| PR | Prototype-resolved geometry with vision as recipient |
| PR_TEXT | Same geometry objective with text as recipient |
| AFFINE | Affine-class objective with vision as recipient |
| EVIDENCE_ONLY | Calibrated class-evidence readout |
| SCALAR | Scalar correction to the decision margin |
| GATE | Feed-forward metric adjustment |

The procedure locks checkpoint and readout settings on train-derived development roles. The evaluator records clean inputs and controlled corruptions separately within each domain. On MiRAGeNews, the primary OOD score averages the four OOD domains within each seed. On MM-Health, the score uses the registered 1,159-example test split.

## Native performance

Recorded Macro-F1 mean ± sample standard deviation over ten seeds. Each arm uses its registered decision threshold.

| Arm | MiRAGeNews clean OOD | MiRAGeNews stress OOD | MM-Health clean | MM-Health stress |
| --- | ---: | ---: | ---: | ---: |
| PR | 85.16% ± 6.98% | 85.53% ± 5.40% | 93.32% ± 1.19% | 93.17% ± 1.30% |
| PR_TEXT | 78.11% ± 7.98% | 79.78% ± 6.56% | 91.77% ± 1.99% | 91.72% ± 2.21% |
| AFFINE | 83.29% ± 9.98% | 84.18% ± 7.75% | 93.59% ± 0.94% | 93.56% ± 1.16% |
| EVIDENCE_ONLY | 84.14% ± 8.82% | 84.80% ± 6.88% | 93.98% ± 0.56% | 93.95% ± 0.60% |
| SCALAR | 81.40% ± 8.41% | 82.44% ± 6.90% | 92.13% ± 2.24% | 91.78% ± 2.24% |
| GATE | 82.94% ± 8.42% | 83.58% ± 6.50% | 92.27% ± 2.34% | 92.14% ± 2.09% |

At the original threshold and on the same PR checkpoint, correction increased clean Macro-F1 over the uncorrected base by **5.54 percentage points** on MiRAGeNews and **2.88 points** on MM-Health. All ten seeds improved in each benchmark. EVIDENCE_ONLY had the highest native average on MM-Health. On MiRAGeNews, fitting thresholds under the same readout protocol gave **89.23%** for evidence-only and **87.06%** for the PR geometry readout.

The report covers 120 completed model runs across 20 seed evaluation units. The reported result scope is retrospective. In the registered mechanism comparisons, five contrasts remained inconclusive at the matching or shift-strength checks. The MM-Health geometry plug-in changed Macro-F1 by **−1.05 points**, with a hierarchical 95% interval of **[−2.39, 0.02] points**. The numerical study retained 18 unqualified references among 3,520 cases.

## Metrics and paired comparisons

| Measure | Definition |
| --- | --- |
| Macro-F1 | Mean of the class-specific F1 scores |
| Error correction rate | Wrong-to-correct transitions divided by the number of base errors |
| Preservation | Correct-to-correct transitions divided by the number of initially correct predictions |
| Net accuracy gain | Wrong-to-correct minus correct-to-wrong transitions, divided by the sample count |
| Output dose | Norm of the centered logit change |
| Readout quality | AUROC, negative log-likelihood, Brier score and expected calibration error |

Controlled comparisons record shift strength and output-dose support on policy-selection data. The primary dose criterion uses 98.00% preservation and 10.00% relative tolerance on the mean and five quantiles of output displacement. Inference uses paired seed effects and the registered Holm-adjusted contrast family. [Statistics](../src/diverge/statistics.py) · [Operating points](../src/diverge/dose.py)

## Selective correction on development

The pilot reuses all 20 retained PR checkpoints. Evidence, fixed PR and confidence selection provide references for the utility policy. The affine, scalar and metric-gate comparisons share its action levels and fitting procedure. The audit reports Macro-F1, repair, harm, preservation, coverage and observed dose support on held-out train-derived panels. An independent evaluation requires its own locked protocol and dataset. [Study configuration](../config/study.yaml)

In the completed pilot, the learned utility policy and the confidence policy selected the evidence action on every audit observation. The PR utility coverage was **0.00%** across 20 checkpoints. Positive output-displacement matching qualified in **0/60** selection comparisons and **0/120** audit comparisons. The pilot characterizes policy behavior on the registered development panels.

The [reproduction guide](REPRODUCTION.md) lists the commands for running both stages and locating their result archives.

## Rank-conditioned efficacy

E3 measures the FP64 task Hessian at the uncorrected vision-recipient metric weights, using the original absolute/relative tolerance and the free coordinates of the trust box. Every readout shares the PR-defined rank stratum and decision threshold. The rank-one control optimizes the anchor objective along the leading eigenvector within the original trust box. The full, affine and rank-one readouts use ten solver steps on the same inputs.

Native scores cover rank zero, rank one and rank greater than one. On MiRAGeNews, E3 pools each rank stratum across the four clean OOD domains within each seed. The primary matched contrasts compare PR Full with PR Rank-1 in each positive-rank stratum and compare their differences across strata. Pair-specific output doses are locked on `policy_selection`, audited and measured again on the held-out test inputs. The supplementary affine comparison uses its own matched operating point. Complete seed pairs enter the shared-group bootstrap and Holm-adjusted sign-flip family for Macro-F1 and error correction rate. Reports retain unsuccessful matching attempts and reference cases. [E3 runbook](REPRODUCTION.md#e3-rank-conditioned-geometry)

In the archived development spectra at the solver endpoint, the PR anchor objective exceeded rank one in 25 of 160 MiRAGeNews cases and 44 of 160 MM-Health cases. The same-checkpoint affine objective had rank at most one on both panels. These spectra measure task curvature in the numerical diagnostic subset. The clean E3 development matched Full–Rank-1 comparison qualified in zero of ten seeds in both positive-rank strata on both benchmarks.

The stress follow-up uses the registered image transform and the same PR checkpoints. It reports original errors and correct predictions by rank and role, fits positive dose pairs on `policy_selection`, and scores those locked pairs on `validation_audit`. Development eligibility requires complete rank-one matching and qualified FP64 references. [Stress runbook](REPRODUCTION.md#e3-stress-development-follow-up)

## MAMI Task A

The supplementary MAMI protocol registers PR, AFFINE and EVIDENCE_ONLY over five paired seeds. The endpoint is clean official-test Macro-F1. PR uses two additional readouts from its own checkpoint for a shared-threshold comparison. The report records paired effects descriptively and identifies the answer source. [Runbook](REPRODUCTION.md#mami-task-a)
