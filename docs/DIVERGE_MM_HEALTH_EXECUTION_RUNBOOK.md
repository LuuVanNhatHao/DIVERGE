# Locked MM-Health execution after PR recipe approval

The completed preparation protocol is
`871ece74edee195cb7bf5cf773fc052e0900b3d2c565ed7f43067023a61285c2`;
its actual approved PR lock is
`a8d79c02c2595237005f5e52b13f5ae643620a87b89694302352b37f297a746c`.
Both are checked at every execution entry. Historical A/B, PTS and preparation
code/config/job files are unchanged. Their completed experiments are not rerun.

If a preparation audit was interrupted, use the
[CPU audit recovery procedure](DIVERGE_MM_HEALTH_RECOVERY.md). It preserves the
completed role allocation and records the exact runtime-only source continuation
when an older external registration already exists.

## Fixed design and scope

Exactly 50 fresh MM-Health models: ten arms × seeds `[7,13,42,44,46]`.
The candidate is PR (vision recipient, anchor, directed utility, no coupling,
10 steps, original J1 joint training). Controls are V1_INDEPENDENT, STATIC,
EVIDENCE_ONLY, AFFINE, LOCAL, DIRECT_LOGIT, FIXED, SCALAR and GATE.
V1 retains its original bilateral reference; score controls have no latent
recipient. DIRECT_LOGIT and SCALAR remain distinct trained heads. No capacity
matching is claimed. No MiRAGeNews checkpoint supplies MM-Health weights.

The original base/evidence/joint caps are 4/2/6 epochs. All main/auxiliary losses,
learning rates, teacher targets, CAR/utility sequence, calibration criteria,
early stopping and native ten-step inference are inherited. The original PTS-1
half-development audit split is preserved inside the MM-Health official-train
roles. It uses seed 20261218 and fraction 0.5; the official validation split is a
separate diagnostic. Controls inherit their same-seed PR joint batch/accumulation
plan. Earlier stages retain the original automatic batch policy. Actual updates,
epochs, runtime plans and native parameter counts are retained.

The historical Phase-B validator intentionally supports Mirage only. The new
external schema validates the common V2 contract and installs only the unchanged
literal target-mass, parity, derivative and numerical-sampling contracts used by
the existing kernels. It does not alter that validator or make Phase B accept a
different benchmark. Exact native-head parity with all ten existing models is
covered by the synthetic checks.

Data uses `clean_exact_pairs_v1`, original text/image variants, raw labels
0=unreliable / 1=reliable, and internal positive index 1=unreliable. Full prepared
train/validation/test metadata, cleaning config/report and original raw metadata
are hashed. The source/content audit includes validation/test overlap and bounded
near-duplicate coverage; no samples are automatically removed by this controller.
Source article IDs do not establish independent publisher-wide sampling.

## Commands on Vast

Use `/workspace/DIVERGE` and the environment that completed A/B. If MM-Health
preparation has already completed, **do not repeat** `prepare_data.py`.

```bash
git pull origin main

# Read-only roster: 50 models, no encoders or dataset execution.
python tools/diverge_external.py config/diverge_external_jobs/plan.yaml

# Verify approved PR/protocol; bind real prepared data and frozen train roles.
# Audit source/content overlap and create the concrete training approval YAML.
python tools/diverge_external.py config/diverge_external_jobs/prepare.yaml
```

Review the resulting registration and concrete 50-model budget. Accepting this
job approves fresh training, development diagnostics and the registered resume
checkpoint retention policy. It does not open test inference:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/approve_training.yaml
python tools/diverge_external.py outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/approve_training.yaml

# CUDA/cache/disk preflight -> fresh sequential training -> bundle verification
# -> development matching/thresholds -> current FP64 checks -> validation diagnostics
# -> concrete official-test request. Stops before test inference.
python tools/diverge_external.py config/diverge_external_jobs/run_training.yaml
```

Run the long job inside an existing `tmux`/`screen` session when SSH is unstable.
Re-run the same YAML after interruption. Complete verified models/phase receipts
are skipped; incomplete training resumes from its last saved epoch. Source,
config, data, environment or request changes fail closed rather than silently
rerunning or replacing existing evidence. Run one writer at a time.

After `run_training` prints `approve_evaluation.yaml`, review its exact snapshot,
numerical and matching qualification records. This second explicit approval
controls first model inference on the untouched official test:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/approve_evaluation.yaml
python tools/diverge_external.py outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/approve_evaluation.yaml

# Frozen test -> raw-output integrity -> conditional group bootstrap
# -> paired reports -> full results-only ZIP and smaller summary ZIP.
python tools/diverge_external.py config/diverge_external_jobs/run_evaluation.yaml

# Optional: retire the 45 control inference bundles only after verified full
# reporting/export. Keep all five final PR bundles and all small evidence.
python tools/diverge_external.py config/diverge_external_jobs/retire_controls.yaml
```

No test threshold, amplitude, checkpoint, solver budget or candidate is fitted
or selected in the evaluation phase. Its authorization check precedes creation
of the official-test dataset/loader/model. Complete native results remain
visible when a magnitude match is outside tolerance.

## Separate stage commands and remote verification

These are alternatives for inspection/recovery, not additional experiment grids:

```bash
python tools/diverge_external.py config/diverge_external_jobs/preflight.yaml
python tools/diverge_external.py config/diverge_external_jobs/train.yaml
python tools/diverge_external.py config/diverge_external_jobs/verify_training.yaml
python tools/diverge_external.py config/diverge_external_jobs/fit_development.yaml
python tools/diverge_external.py config/diverge_external_jobs/verify_numerics.yaml
python tools/diverge_external.py config/diverge_external_jobs/diagnose_validation.yaml
python tools/diverge_external.py config/diverge_external_jobs/prepare_evaluation.yaml

# Requires the separately approved exact official-test request:
python tools/diverge_external.py config/diverge_external_jobs/evaluate.yaml
python tools/diverge_external.py config/diverge_external_jobs/verify.yaml
python tools/diverge_external.py config/diverge_external_jobs/bootstrap.yaml
python tools/diverge_external.py config/diverge_external_jobs/report.yaml
python tools/diverge_external.py config/diverge_external_jobs/export_results.yaml
python tools/diverge_external.py config/diverge_external_jobs/export_summary.yaml
```

FP64 verification covers all 25 iterative models (20 V2 geometry and five V1
independent references), up to 16 label-blind development problems per model.
References and derivatives use the unchanged numerical tolerances. Zero current
derivative failures and complete coverage are mandatory before test authorization.
Unqualified references stay visible and limit reference-based claims, consistent
with the existing gate contract. Default ten-step production output remains an
approximate solver; high-budget/reference convergence is never fabricated.

Magnitude matching has 30 non-reference cases: AFFINE/LOCAL/FIXED/SCALAR/
DIRECT_LOGIT/GATE × five seeds. Geometry/gate use weight/anchor/logit means;
the two direct-score heads use logit mean only. Quantiles are also exported.
STATIC/EVIDENCE_ONLY/V1 do not acquire invented magnitude-match certificates.
No tolerance, maximum amplitude or fitting budget is loosened to get a pass.

The primary family is PR versus the six original external controls on clean test
MF1. FIXED/SCALAR/GATE form the secondary family. Seed SD, paired t intervals
and p-values with assumptions, exact two-sided sensitivity, and Holm families
retain missing/ineligible entries. Five pairs have minimum exact p=0.0625.
The 2,000-draw group bootstrap uses shared source/input-group resampling across
all 50 locked models, conditional on those models; it does not create more
training replicates. No automatic superiority, equivalence or recipe change is
inferred from artifact completeness or a p-value.

## Storage, cache and retention

Preflight never downloads weights. It checks the existing pinned encoder cache
and measures architecture shapes on meta tensors. Missing cache files can be
populated on Vast only:

```bash
python tools/cache_pretrained.py config/diverge_mm_health.yaml
```

Disk accounting includes all remaining inference bundles, current full stage
best/last states, atomic-write headroom, estimated CSV/results ZIP growth, bounded
embedding caches and at least 24 GiB reserve. Existing files already consume free
space and are not charged twice. If blocked, provide disk/archive capacity or
review separate historical retirement; this code never deletes historical runs
or bypasses the estimate.

Every completed run first writes/reloads its inference bundle and verifies exact
decision parity. Only then are its six optimizer-bearing best/last states removed.
Its inference bundle stays until matching, numerical checks, frozen evaluation,
raw verification and a full results export are complete. The optional final
retirement job confines deletion to the new external namespace, records exact
deleted hashes, keeps all five PR bundles and retains every small scientific
artifact. Receipt-backed completed controls are not retrained after retirement.

Development/evaluation processes complete datasets in bounded latent chunks.
Temporary caches live in this protocol's outputs, obey the existing maximum
cached-sample count per chunk and are deleted after phase output verification.
No observation is truncated to satisfy the GPU memory bound.

## Results-only downloads

Download the smaller ZIP first for analysis of the precomputed scores, contrasts,
calibration/correction metrics and numerical/matching qualifications:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/exports/mm_health_summary_only.zip
```

The complete results archive also contains raw development/validation/test outputs:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/exports/mm_health_results_only.zip
```

Both exclude weights, optimizer checkpoints and training directories.
`REMOTE_NATIVE_COHORT_OUTPUTS_VERIFIED` records complete functional output
verification. `REMOTE_EXPERIMENT_VERIFIED` additionally requires all current
magnitude/reference qualifications. Its false value preserves limitations; it
does not automatically schedule more training. Earlier A/B failures are retained
separately and are not recast as MM-Health measurements.

## Local evidence and outstanding remote work

```bash
python tools/verify_external_local.py config/diverge_external_local.yaml
```

The bounded local verifier uses two synthetic pairs, batches at most two, three
actual optimizer updates total, and two tiny FP64 derivative/reference cases.
The fifty-model fixture only creates synthetic metadata/predictions on the same
two pairs; it never trains fifty models and is not experimental evidence.
See `docs/verification/diverge_external_local.json` and `.txt`.
The final coverage ledger is `docs/verification/diverge_external_handoff.json`:
13 distinct checks, a three-update lifecycle run, subsequent zero-update
metadata/forward checks, and a focused mixed-snapshot gate check. The passed
optimizer lifecycle was not repeated. Configuration parsing was also checked
against the actual downloaded protocol; it did not execute remote/data gates.

`LOCAL_EXTERNAL_IMPLEMENTATION_READY` does not certify real data preparation,
actual GPU/backbone behavior, fresh training, matching, numerical references,
official test inference or scientific results. Those remain mandatory researcher
executions on Vast. No production datasets/weights or historical predictions
are processed locally.
