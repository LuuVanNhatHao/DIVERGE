# DIVERGE PTS-0 — common-input, common-threshold evidence

PTS-0 is the first implementation step of Pre-Confirmatory Training Stabilization.
It reuses completed models, inventories historical stage snapshots and measures
correction at fixed decision thresholds. It does not train J0/J1/J2, replace the
architecture, create a new independent validation split or open Phase C.

All code is additive in `src/diverge_pts` and `tools/diverge_pts.py`. Existing
V2, direction-study and MRV files/locks remain byte-identical. New outputs use:

```text
outputs/experiments/mirage_news/diverge_v2/pts0_common_threshold_v1/
```

## 1. Prerequisites on Vast

Use the same Vast checkout and Python environment as the completed direction
study and MRV investigation. The protocol pins:

- Original report SHA:
  `31c6fbef42450a96d7fa9f6abb3018fac4071a3a13915aa55d5e6507f2fb6344`.
- MRV investigation SHA:
  `cfa2f67b9e970e3ed7da631913b9272125b9099e22bd3829606d84eade1fd16e`.
- MRV development SHA:
  `6f64c1f1544bc81c9fae97a763b5af057d739cf4486874a5e6f2d4744f2efe5d`.

Required retained models: D8, D4 and D5, each with seeds 7/13/42/44/46, including
their original completion/bundle metadata. Keep the original prepared Mirage-news
data, original data roles and encoder cache. The final inference bundles are
needed; retired best/last optimizer checkpoints are not needed for PTS-0.

Keep both original protocol roots:

```text
outputs/experiments/mirage_news/diverge_v2/recipient_geometry_45_v1/
outputs/experiments/mirage_news/diverge_v2/recipient_refinement_development_v1/
```

A reports-only local download is insufficient for real inference. The launcher
enforces offline pretrained loading and does not download model weights.

```bash
cd /workspace/DIVERGE
git pull origin main

# Read the execution scope; no model is initialized.
python tools/diverge_pts.py config/diverge_pts_jobs/plan.yaml

# Inventory -> common-panel evaluation -> raw verification -> report -> export.
python tools/diverge_pts.py config/diverge_pts_jobs/run_all.yaml
```

No data preparation or dependency reinstall is needed if the original environment
still works. Do not run the old train_all/finish_all jobs to perform PTS-0.

## 2. What runs

One Python process executes sequentially with tqdm progress.

### Snapshot inventory

Inventory all 45 original run records. Record the availability of final assembled
bundles and base/evidence best/last candidates. Validate original completion and
stage metadata against the source report/inventory. Candidate optimizer weights
are **not loaded or certified as assembled pre-joint models** during inventory.

Missing pre-joint candidates are reported as absent, not reconstructed from logs
or frozen inner problems. They do not block the existing-final-bundle diagnostics.
Missing required final D8/D4/D5 bundles block the relevant execution honestly.

### Canonical input panel

Use the original official-train development role, with clean/stress, a shared
`panel_seed: 2026`, and `panel_epoch: 0`. Every example has both declared views.
Store IDs, targets and transformed input hashes in an immutable panel manifest.
All 15 models must reproduce identical input membership, labels and hashes.

The new panel differs from each checkpoint's historical selected-epoch stress
realization. Its scores must not overwrite the original development/OOD results.
It is an exploratory diagnostic on previously used development examples, not a
new independent validation set. Grouping/near-duplicate limitations remain visible.

Native inference is captured through the original canonical `model.forward`.
A temporary encoder hook caches the already-computed embeddings, so an extra
encoder pass is unnecessary. Each cached native head must match canonical output
with zero decision disagreement. Hooks are removed even on failure. Parameter/
buffer version counters and the recipe must remain unchanged during readouts;
this guard is distinguished from a full cryptographic rehash after inference.

### Readouts and controls

On each of five D8 bundles:

1. Base/no adaptation.
2. D8 native: anchor, utility transfer, 10 steps.
3. Anchor, no transfer, 10 steps.
4. Anchor, fixed transfer, 10 steps.
5. Anchor, no transfer, 20 steps.
6. Affine-class, no transfer, 20 steps.
7. Existing train-fit bias-only score correction.
8. Existing train-fit scalar-margin correction.

These make **40 scored readout policies**. The native D4/D5 control bundles add
10 scored policies, for **50 total** across **15 retained models**. Canonical
native passes used for parity are additional head computations within the same
encoder pass; this is not a claim of exactly 50 low-level forward calls.

No optimizer updates occur. Score-control coefficients are reused with their
original fit-role identity; they are not refit. The affine readout remains a
counterfactual on an anchor/transfer-trained D8 backbone. D4/D5 have separately
trained backbones and are supplementary controls, not within-checkpoint swaps.

### Thresholds and metrics

Primary: the saved D8 threshold for each seed, shared across every policy/model
and both views. Second common operating point: 0.5.

Secondary: a separately fitted development threshold per policy, labeled
`policy_refit`; native metric controls also retain a `source_model` threshold
comparison. Refitted scores are fitted and evaluated on this same development
panel and cannot be treated as independent validation.

Every readout's own base is scored at the same threshold as that readout. Report
Macro-F1, per-class metrics, AUROC, NLL, Brier and own-base gains. For the two
common-threshold modes, also use D8's same base/error set as a reference and save
CC/CW/WC/WW, correction and preservation. Refitted-policy results are not labeled
as shared error-set comparisons.

Same threshold does not alone prove geometry-specific utility: score transforms
can alter decisions at that threshold too. The report carries forward 0/10 MRV
matching qualifications and 24 unqualified references without relaxing criteria.
No old matching receipt is promoted to qualified on this new panel.

### Verification and reporting

Save each policy's logits, probabilities, base logits/probabilities and identities
once. Recompute all 320 policy/threshold/view metric rows from these saved outputs
on Vast. Check probabilities/logits within existing FP32 tolerances, canonical
decisions, immutable thresholds, input coverage and native parity. Verification
does not reload pretrained models or refit thresholds.

Reporting produces descriptive five-seed means/SD and 14 fixed-threshold paired
contrasts. It does not run new hypothesis tests, select a winner or freeze a recipe.

## 3. Individual commands and resume

Run sequentially if inspecting each stage:

```bash
python tools/diverge_pts.py config/diverge_pts_jobs/inventory.yaml
python tools/diverge_pts.py config/diverge_pts_jobs/evaluate.yaml
python tools/diverge_pts.py config/diverge_pts_jobs/verify.yaml
python tools/diverge_pts.py config/diverge_pts_jobs/report.yaml
python tools/diverge_pts.py config/diverge_pts_jobs/export.yaml
```

Restart `run_all.yaml` after a disconnect. Completed model receipts are reused
only after file and source/panel bindings pass. An interrupted model is evaluated
again; completed models are retained. No epoch/optimizer resume is required. A
writer lock prevents concurrent writers to this new namespace.

## 4. Results-only download

Canonical server root:

```text
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/pts0_common_threshold_v1/
```

Download:

```text
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/pts0_common_threshold_v1/pts0_results_only.zip
```

It includes inventory, PTS predictions/metrics, parity/verification receipts,
panel/registration and the source snapshot. It excludes pretrained weights,
training/optimizer checkpoints and runtime/training logs.

Important files:

- `inventory/snapshots.csv`: available stage candidates and their limits.
- `panel_manifest.json`: common source identities and input hashes.
- `runs/<run_id>/metrics.csv`, `policy_results.json`, `predictions/*.csv`.
- `verification/coverage.csv`, `verification/receipt.json`.
- `reports/summary.html`, `reports/summary.json`.
- `reports/threshold_comparison.csv`: keep primary/secondary threshold modes apart.
- `reports/fixed_threshold_contrasts.csv`: descriptive mechanism comparisons.

## 5. Local readiness versus remote evidence

```bash
python tools/verify_pts_local.py config/diverge_pts_local.yaml
```

Local tests use two synthetic pairs with four view observations, batch two, zero
optimizer updates and no pretrained weights. The CPU fixture covers canonical
hook/cache parity, immutable panels, state preservation, role/threshold guards,
corruption detection and the actual PTS evaluate/verify/report/export workflow
using mocked metadata/loaders and tiny encoders. Fixture-generated verification
receipts are not evidence of real remote execution.

The local receipt records `LOCAL_IMPLEMENTATION_READY` independently from
`REMOTE_PTS0_VERIFIED`. Real model loads, common-panel inference and raw-output
verification remain researcher-executed on Vast.

## 6. Boundary before PTS-1 and Phase C

PTS-0 does not implement or start the paired J0/J1/J2 training pilot. First review
common-threshold effects, strong controls and whether genuine pre-joint states
exist. If a fresh pilot is required, register its grouped validation roles,
snapshot retention, shared warm-up, paired branch budgets and decision rules
separately. Old checkpoints cannot validate a new held-out split they already saw.

Keep D8 baseline, affine comparator and the original numerical/matching acceptance
criteria. No architecture freeze, new validation-independence claim or Phase C
test access is authorized by any PTS-0 command.
