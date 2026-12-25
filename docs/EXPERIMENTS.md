# Experimental protocols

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

Selective correction uses the registered vision-recipient PR checkpoints. Evidence, fixed PR and confidence selection provide references for the utility policy. The affine, scalar and metric-gate comparisons share its action levels and fitting procedure. The audit reports Macro-F1, repair, harm, preservation, coverage and observed dose support on held-out train-derived panels. An independent evaluation requires its own locked protocol and dataset. [Study configuration](../config/study.yaml)

The [reproduction guide](REPRODUCTION.md) lists the commands for running both stages and locating their result archives.

## Rank-conditioned efficacy

E3 measures the FP64 task Hessian at the uncorrected vision-recipient metric weights, using the original absolute/relative tolerance and the free coordinates of the trust box. Every readout shares the PR-defined rank stratum and decision threshold. The rank-one control optimizes the anchor objective along the leading eigenvector within the original trust box. The full, affine and rank-one readouts use ten solver steps on the same inputs.

Native scores cover rank zero, rank one and rank greater than one. On MiRAGeNews, E3 pools each rank stratum across the four clean OOD domains within each seed. The primary matched contrasts compare PR Full with PR Rank-1 in each positive-rank stratum and compare their differences across strata. Pair-specific output doses are locked on `policy_selection`, audited and measured again on the held-out test inputs. The supplementary affine comparison uses its own matched operating point. Complete seed pairs enter the shared-group bootstrap and Holm-adjusted sign-flip family for Macro-F1 and error correction rate. Reports retain unsuccessful matching attempts and reference cases. [E3 runbook](REPRODUCTION.md#e3-rank-conditioned-geometry)

The stress follow-up uses the registered image transform and the same PR checkpoints. It reports original errors and correct predictions by rank and role, fits positive dose pairs on `policy_selection`, and scores those locked pairs on `validation_audit`. Development eligibility requires complete rank-one matching and qualified FP64 references. [Stress runbook](REPRODUCTION.md#e3-stress-development-follow-up)

## MAMI Task A

The supplementary MAMI protocol registers PR, AFFINE and EVIDENCE_ONLY over five paired seeds. The endpoint is clean official-test Macro-F1. PR uses two additional readouts from its own checkpoint for a shared-threshold comparison. The report records paired effects descriptively and identifies the answer source. [Runbook](REPRODUCTION.md#mami-task-a)
