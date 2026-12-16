# DIVERGE recipient study: end-to-end 45-run Vast runbook

This is a new exploratory Mirage-news cohort. The historical 65-run source and
outputs are preserved. Only the researcher runs full data, training, numerical
verification and evaluation on Vast. Local evidence is bounded synthetic smoke.

## Locked roster and scope

Five paired seeds per arm: `[7, 13, 42, 44, 46]`. Nine distinct recipes, **45 fresh
training runs**, sequential in one Python process. Verified completed runs are
skipped on resume. No historical checkpoints are silently substituted.

| Arm | Training and native inference recipe |
| --- | --- |
| D0 | A7 principal, both recipients, conditional coupling |
| D1 | A7, vision recipient only, conditional coupling |
| D2 | A7, text recipient only, conditional coupling |
| D3 | A7, text-to-vision transfer only; both local recipients remain allowed |
| D4 | Native metric gate, both recipients |
| D5 | Metric gate, vision recipient only |
| D6 | **Affine-class objective, vision recipient, no transfer, no coupling** |
| D7 | Anchor objective, vision recipient, no transfer, no coupling |
| D8 | Anchor objective, vision recipient, directed transfer, no coupling |

D6 is deliberately recipient-matched to D7. It is **not** the old both-side
exact A2 run. All recipes use both inputs and both readouts. A recipient mask
restricts geometry deltas, not encoder training. Base/evidence/joint caps remain
4/2/6 epochs with the existing stopping, optimizers, backbone revisions and roles.
D8 is the prespecified clean candidate; scientific review may select the final
independent-validation recipe later. No automatic selection from test scores.

The primary exploratory family has **11 fixed contrasts**: D1 against each other
arm, plus D8-D7, D8-D5 and D7-D6. Paired t tests and Holm correction retain every
member; exact sign flips are sensitivity analysis. Five seeds do not guarantee
power. Failed numerical references and failed matching remain visible.

Setting either directed gate to zero also disables conditional coupling.
Therefore D3-D0 is not a pure direction-only contrast. D8-D7 holds coupling at
zero to test transfer; D1-D8 tests the remaining structured regularization.
Transfer-vs-none does not establish the necessity of learned utility conditioning.

## Before starting on Vast

Use the existing project virtual environment, prepared Mirage-news data and
pinned cached encoders. Do not unzip/copy the dataset again. Do not upgrade the
working environment unnecessarily. Production preflight validates CUDA, cache,
roles, dataset hashes and the remaining disk budget before training.

On a **fresh** Vast workspace only, install requirements once, acquire raw data
before preparing Parquet, and explicitly populate the pinned encoder cache:

```bash
pip install -r requirements.txt
python data_unzip.py config/data_download.yaml
python scripts/prepare_data.py config/mirage_news.yaml
python scripts/check_env.py config/diverge_mirage_news.yaml
python tools/cache_pretrained.py config/diverge_mirage_news.yaml
```

Skip acquisition/preparation when the existing prepared dataset is intact.
The cache command reuses a complete existing cache without network access; if
files are missing it fetches one supported weight format plus required processor
metadata at the exact pinned revisions. It initializes no model and does not
train. Run it on Vast, not on the local development machine. Installing packages
or populating an empty cache must precede production preflight.

From `/workspace/BMRGA`:

```bash
git pull origin main
python tools/diverge_direction.py config/diverge_direction_jobs/plan.yaml
```

Expected: `unique_runs: 45`, nine distinct arms, no exact aliases and the five
seeds above. Planning loads no pretrained encoders and dispatches no training.

Optional reproduction of the bounded implementation check (CPU fixtures only):

```bash
python tools/verify_direction_local.py config/diverge_direction_local.yaml
```

Its receipt is `docs/verification/diverge_direction_local.json`. This does not
verify real pretrained CUDA inference or the complete production curriculum.

## 1. Prepare, review, approve and freeze the exact cohort

```bash
python tools/diverge_direction.py config/diverge_direction_jobs/prepare.yaml
```

Inspect the printed request and `proposed_registry.json`. The request includes
the exact roster, source/config identities, contrasts and checkpoint retention.
The approval templates intentionally have `accept: false`. Copy before editing:
editing a shipped configuration after the proposal changes its source identity.

```bash
cp config/diverge_direction_jobs/approve_training.yaml outputs/direction45_approve_training.yaml
sed -i 's/accept: false/accept: true/' outputs/direction45_approve_training.yaml
python tools/diverge_direction.py outputs/direction45_approve_training.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/freeze.yaml
```

`researcher: luuvannhathao` comes from the researcher's earlier identity. Edit
the copied file if a different researcher is approving. Setting `accept: true`
is the explicit researcher action, not automatic approval by the agent.

## 2. Train all 45 and perform mandatory remote checks

```bash
python tools/diverge_direction.py config/diverge_direction_jobs/train_all.yaml
```

This command performs, sequentially:

1. Training-role preparation and label-blind membership/overlap audit.
2. CUDA/cache/storage preflight.
3. All 45 training runs, including development-only auxiliary fitting,
   calibration, threshold selection, strict selected-bundle parity and diagnostics.
4. Native plus development displacement matching for D4/D5 against both D8 and D1.
5. Completed-run best/last compaction after the preserved inference bundle,
   stage-handoff chain and diagnostic parity have been verified.
6. Independent FP64 gradient/Hessian/reference verification of **all 35 iterative
   geometry runs**. The 10 metric-gate runs have no PR-DGO solve and are explicitly
   not applicable to solver-reference coverage. All 45 still require bundle,
   role, source, calibration and parity qualification.
7. Creation of an evaluation approval request bound to the actual completed
   models and numerical verification.

**Official test inference has not run when this command finishes.** It prints
`official_test_opened: false`; the next section produces the final OOD results.

The FP64 gate requires zero derivative failures and complete applicable archive
coverage. Unqualified optimizer references are retained with their residuals and
unchanged tolerances; they do not become convergence claims or fabricated passes.

Do not run a second training/evaluation process against this cohort. An OS writer
lock rejects concurrent writers. Restart the same command after a disconnect:
verified completed training is skipped, interrupted stages resume from the last
completed epoch, and verified numerical results are reused. Exact mid-epoch
recovery is not claimed.

## 3. Approve the completed-model OOD scope, then finish everything

Review the evaluation request printed by `train_all.yaml`. It must bind all 45
completed models and the current-source verification record. Then:

```bash
cp config/diverge_direction_jobs/approve_evaluation.yaml outputs/direction45_approve_evaluation.yaml
sed -i 's/accept: false/accept: true/' outputs/direction45_approve_evaluation.yaml
python tools/diverge_direction.py outputs/direction45_approve_evaluation.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/finish_all.yaml
```

`finish_all` authorizes the approved scope, evaluates all 45 models on all five
official splits, runs the required diagnostics, recomputes metrics from raw
predictions, checks G7 and exports the complete results ZIP. Failed matching is
reported separately and cannot establish strict matched superiority.

Each test split additionally records:

- Both/text/vision recipient interventions on the same selected checkpoint,
  with the native threshold fixed; mismatched train/inference cells are labeled.
- Clean, vision shift, text shift and both shift. Vision uses the existing
  prescribed stress brightness/blur. Text uses a fixed label-blind hash-phased
  20% attention dropout, preserving first/last valid tokens and source labels.
  These diagnostics do not fit a router, estimator, scale or threshold on test.
- WC/CW, error correction and preservation, per-class/calibration metrics,
  geometry displacement, task spectrum and rank restricted to coordinates that
  are actually permitted to move. Hessian rank is not proof of classification utility.
- Native and separately labeled matched D1/D8 control outputs.
- Encoder-inclusive single-pass timing, including loading, separately from
  head-only timings. Full-operator FLOPs remain limited to measured coverage.

The supplementary stress evaluations and diagnostic sweeps make this more
expensive than training alone; they do not add new training runs.

## Status, individual steps and resume

```bash
python tools/diverge_direction.py config/diverge_direction_jobs/status.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/verify.yaml
```

`status` is metadata only. `verify` requires complete measured results and raw
consistency. `REMOTE_EXPERIMENT_VERIFIED: true` is earned only after that check.
G8 scientific review remains separate and never automatically claims superiority.

For individual stages or to resume directly after a failure:

```bash
python tools/diverge_direction.py config/diverge_direction_jobs/membership.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/storage.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/preflight.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/train.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/numerics.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/prepare_evaluation.yaml
# Complete the evaluation approval in section 3 before the next commands.
python tools/diverge_direction.py config/diverge_direction_jobs/authorize.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/evaluate.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/report.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/verify.yaml
python tools/diverge_direction.py config/diverge_direction_jobs/export.yaml
```

## Storage and results

Canonical root:

```text
/workspace/BMRGA/outputs/experiments/mirage_news/diverge_v2/recipient_geometry_45_v1/
```

- `core/D*__seed_*/`: training selection, parity, retained inference bundle,
  matching and official evaluation.
- `reports/latest.json`: points to the sealed final report revision.
- `reports/<revision>/summary.html`: readable results and links to all CSVs.
- `reports/<revision>/ranking.csv`, `seed_metrics.csv`, `paired_effects.csv`,
  `matched_effects.csv`, `interventions.csv`, `recipient_factorial.csv`,
  `stress_metrics.csv`, `restricted_spectrum.csv`, `numerical_failures.csv`.
- `exports/direction_45_<report-sha>.zip`: final raw predictions, diagnostics,
  reports, approvals and source/config snapshot; **no checkpoints**.

Keep the final printed ZIP path and SHA256. Download this export after
`finish_all`; a training-only snapshot does not contain the final OOD results.

Inference bundles remain until all evaluation, matching and scientific-review
dependencies are satisfied. Best/last and optimizer states are deleted after
each completed run; active/interrupted run states are preserved for resume.
Preflight budgets all remaining inference bundles plus an atomic-write working
set and the original reserve. If disk is insufficient, review the printed
storage plan or provide an archive root on a genuinely separate filesystem
**before preparing/freezing a new protocol**. This workflow does not delete
historical experiments or datasets to bypass storage checks.

Local implementation readiness and remote experiment verification are separate.
The release has bounded synthetic evidence; full real-encoder execution, all 45
training runs, applicable FP64 checks, all test splits and final reporting remain
researcher-executed on Vast. This cohort does not replace independent Phase C.
