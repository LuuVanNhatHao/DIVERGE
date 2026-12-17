# PTS-1: paired joint-training stabilization pilot

This is a development pilot, not Phase C. It holds D8 fixed: vision recipient,
prototype-resolved anchor objective, learned directed utility transfer, coupling
off, 10 solver steps. Affine-class at 20 steps is a diagnostic comparator.
All historical source namespaces, weights, reports and approval locks remain
read-only. The new output namespace is `pts1_paired_joint_v1`.

## Question and registered budget

Does joint training change representation separability, the discriminative
readout, or the usefulness of geometric correction? A larger adapted-minus-base
gain alone does not establish improvement: inspect absolute base quality Q and
adapted quality F before their difference G.

| Snapshot | Definition | Training dispatched |
| --- | --- | --- |
| J0 | Best base then best evidence, assembled before joint | Shared warmup once per seed |
| J1 | Original D8 joint; encoders, projectors and original geometry/local heads train | One joint continuation per seed |
| J2 | Entire encoder/projector mapping frozen, including buffers and training modes; original geometry/local heads train | One joint continuation per seed |

Seeds are `[7,42]`: **two shared warmups plus four joint continuations** produce
six retained inference snapshots. Maximum stage epochs remain base 4, evidence 2,
joint 6; original strict-best checkpoint and patience/min_delta rules remain.
Early stopping may change total exposure. No six-copy full training cohort is
dispatched. Both joint forks receive identical assembled J0 weights, calibration,
CAR/utility states and auxiliary optimizer states. Main joint optimizers and
schedulers restart empty in both forks. J1 establishes the common joint batch,
evaluation batch and accumulation plan; J2 reuses it. Epoch RNG seeds and ordered
actual minibatch input hashes are recorded and checked. Frozen encoder dropout
means identical dropout masks across treatments are not claimed.

The new orchestration calls the existing V2 optimizer/loss/training/refit,
canonical inference, reference solver and derivative kernels. It does not edit
the historical implementation. PTS-1 deliberately changes the training-role RNG,
selection/audit separation, fixed selection panel, and paired epoch RNG policy.
These changes are part of its new source-bound registration.

## Validation and measurements

The original official training pool is allocated into fit/reliability/calibration/
development using the original group audit and fractions, with a new allocation
seed 20261217. The development allocation is split by whole source/duplicate
groups, approximately half selection and half audit, using seed 20261218. This
preserves total training exposure fractions; approximate selection/audit fractions
are 5%/5% of official train. Actual class/group counts are printed by `prepare`.
Fresh warmups are mandatory because previous models cannot establish a holdout
they may already have used. Official test membership and labels are not opened.

Selection alone chooses checkpoints and thresholds. All six snapshots and all
diagnostic fit coefficients/thresholds are sealed before audit inference. Audit
labels never enter an optimizer, auxiliary fit, early stopping, threshold fit,
or recipe selection. The audit is a development holdout within the same benchmark;
incomplete source IDs and bounded near-duplicate coverage remain visible. It is
not domain-held-out or independent confirmatory evidence. Clean/stress remains
the original brightness/blur proxy, without pretending it predicts OOD reliably.

Every selection epoch and final comparison uses the same actual input panel
(seed 2026, epoch 0). Primary thresholds are J0's adapted selection threshold per
seed, fixed across J0/J1/J2, base/adapted readouts, clean/stress, and audit. Secondary
outputs use fixed 0.5 and separately selection-fitted policy thresholds.

Metrics include Q, F, G, NLL, binary Brier, AUROC, and correction/harm on both own
base and common J0-base error sets. Every joint epoch saves selection-panel logits
at the shared J0 threshold, so matched-epoch comparisons remain available even
when selected epochs differ. Audit is evaluated only at the previously selected
snapshots; it cannot be used to choose another epoch.

Linear probes use the exact same clean fit examples, procedure and regularization
for each snapshot. They are diagnostic readouts, not inference modules. Compare
both snapshot-refitted probes and a J0-fixed probe: coordinate drift alone does
not establish information loss. Additional readouts compare none/fixed/utility at
10 steps, anchor/affine with none at 20 steps, and fit-only bias/scalar controls.
An unqualified fit is explicitly preserved and excluded; tolerances are not relaxed.
This pilot does not retrain or establish strict matching for metric gates.

Native FP64 references use the existing tolerances and retain unqualified cases.
Prior MRV's 24 unqualified references and 0/10 strict matching remain unresolved.
There is no automatic winner, significance claim, architectural freeze or test
authorization from a two-seed pilot. Registered contrasts are J1-J0, J2-J0, J2-J1.

## Exact commands on Vast

From the existing repository root, usually `/workspace/DIVERGE`:

```bash
git pull origin main

# Only if prepared Mirage-news files are absent/changed; do not reprepare completed data unnecessarily.
python scripts/prepare_data.py config/mirage_news.yaml

# Read-only roster; no model or training is dispatched.
python tools/diverge_pts1.py config/diverge_pts1_jobs/plan.yaml

# Bind reviewed PTS-0, audit the new roles, and write the concrete training proposal.
python tools/diverge_pts1.py config/diverge_pts1_jobs/prepare.yaml
```

`prepare` requires the existing remote PTS-0 verification receipt matching the
registered SHA. Do not copy incomplete reports into the experimental root or
overwrite old registration files. Review the printed role/group counts and the
new `registration.json`. Explicit researcher approval is required by this
scientific protocol, not by a model-weight freeze:

```bash
# This generated file is outside the source closure. The registered code stays unchanged.
sed -i 's/accept: false/accept: true/' outputs/experiments/mirage_news/diverge_v2/pts1_paired_joint_v1/approve_training.yaml
python tools/diverge_pts1.py outputs/experiments/mirage_news/diverge_v2/pts1_paired_joint_v1/approve_training.yaml

# GPU/cache/storage checks, training, selection fits, locked audit, verification,
# report and results-only ZIP. Jobs run sequentially in one Python process.
python tools/diverge_pts1.py config/diverge_pts1_jobs/run_all.yaml
```

Cache checks never download weights. If the existing pinned cache is missing,
run the following on Vast before re-running preflight. It reuses cached pinned
files and downloads only missing assets. No download is authorized locally.

```bash
python tools/cache_pretrained.py config/diverge_mirage_news.yaml
```

For separate stages (use these instead of `run_all`, not concurrently):

```bash
python tools/diverge_pts1.py config/diverge_pts1_jobs/preflight.yaml
python tools/diverge_pts1.py config/diverge_pts1_jobs/train.yaml
python tools/diverge_pts1.py config/diverge_pts1_jobs/evaluate.yaml
python tools/diverge_pts1.py config/diverge_pts1_jobs/verify.yaml
python tools/diverge_pts1.py config/diverge_pts1_jobs/report.yaml
python tools/diverge_pts1.py config/diverge_pts1_jobs/export.yaml
```

Re-run the same job after an interruption. Complete snapshots are checked and
skipped; incomplete stages resume at the last saved epoch. A source/config/role/
environment change after registration is rejected rather than silently resumed.
The project writer lock prevents two instances from writing the pilot together.

## Disk retention and download

J0's complete inference bundle plus a small auxiliary-optimizer/RNG fork file are
saved and checked before warmup best/last are retired. Each joint branch is
assembled and replayed before its best/last are retired. All six inference bundles
remain available for later diagnostics. No historical files are deleted by PTS-1.
The cache-only storage estimate includes six bundles, current-stage states,
atomic-write headroom and at least 24 GiB reserve; it does not accumulate six full
optimizer archives per completed run.

Download **this results-only archive**, not the `runs` folder:

```text
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/pts1_paired_joint_v1/exports/pts1_results_only.zip
```

The ZIP extracts to `pts1_results_only/`, containing `reports/summary.html`,
`reports/summary.json`, `reports/per_seed.csv`, `reports/paired_contrasts.csv`,
`verification/joint_epoch_panel.csv`, policy metrics/raw predictions, numerical
references, role/threshold manifests, snapshot provenance and the new source.
It contains no model weights, optimizer archives or training directories.

## Local evidence and remote status

```bash
python tools/verify_pts1_local.py config/diverge_pts1_local.yaml
```

Only two synthetic pairs, batches at most two and at most three total torch
optimizer updates are permitted. Fixtures use tiny injected encoders and no real
dataset/pretrained weights. Local evidence is written to
`docs/verification/diverge_pts1_local.json` and its `.txt` log.

`LOCAL_IMPLEMENTATION_READY` describes source/fixture readiness.
`REMOTE_PTS1_EXECUTION_COMPLETE` requires actual execution and artifact checks on
Vast. `REMOTE_PTS1_NUMERICS_QUALIFIED` is separate and stays false when reference
cases fail the unchanged criteria. `REMOTE_EXPERIMENT_VERIFIED` remains false for
independent confirmation: this pilot never opens or authorizes Phase C.
