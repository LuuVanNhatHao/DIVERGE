# MM-Health membership resolution and Vast execution

The completed failed audit has SHA
`dfeaa00c2a681f9e1c923f12e3f8af7287c545198d0f511ce2f7603ffa488790`.
It reported 3,200 findings on 3,188 unique cross-split pairs: 3,114 pairs share
decoded image pixels and 74 share normalized text. Twelve near findings concern
pairs already reported by exact modality checks. Affected memberships are 387
train, 56 validation and 141 test rows. These are membership facts, not predictive
results or evidence that all these rows are identical multimodal pairs.

The old preparation contract removes exact complete text/image pairs. It does not
promise separate modality disjointness. The existing stronger audit is retained.
This resolution is an explicit prospective data-qualification amendment, not a
change of model, scientific acceptance thresholds, outcomes or benchmark labels.

## Membership policy

The fixed priority remains **test, validation, train**. For every pair in the
original saved audit, exclude its lower-priority endpoint. All original findings
participate, including a train/validation edge whose validation endpoint is also
excluded by a different validation/test edge. This conservative rule is fixed
before fitting and uses only IDs, split membership and audited content digests.

Every one of the 1,159 original clean test IDs, its order, pair and label remains
unchanged. All 387 affected train IDs should be excluded, leaving **3,765** train
rows for this exact audit. Only validation rows involved with test are excluded;
the number must be computed from the actual pair list on Vast, rather than
assuming all 56 affected validation IDs must be removed. No label, class balance,
model output, metric or prediction chooses exclusions. Class/schema viability
and independent-role coverage are checked afterward and can still fail.

The implementation stores an approved ID view; it does not remove source files,
rewrite prepared JSONL, duplicate datasets, copy images or reuse Mirage weights.
All ten arms and five seeds use this same view. Original prepared manifests still
pass their original cleaning/schema checks before the view is applied. Training
roles are rebuilt in the new namespace, not inherited from the changed train set.

The namespace is:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2
```

The original failed audit, roles, raw dataset, preparation and parent protocol
remain intact. Reports and results exports bind the exclusion request, consent,
view, old audit and new passing audit. They explicitly describe subset training
and filtered validation diagnostics, with the original full clean test retained.
Do not present the result as training on the original full clean train membership.
Test input membership is inspected for disjointness; test labels/outcomes never
choose this policy or the recipe. The test-exposure declaration is not upgraded
to a stronger claim that test inputs were never inspected.

## 1. Make the concrete exclusion request

From `/workspace/DIVERGE` on Vast:

```bash
git pull origin main &&
python tools/diverge_external_resolution.py config/diverge_external_resolution_jobs/plan.yaml
```

This only reads saved metadata and original cleaning provenance. It prints exact
original/excluded/retained counts and creates:

```text
outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/data_resolution/request.json
outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/data_resolution/approve_dataset.yaml
```

No dataset, training state or test predictions are changed. Review the exact
exclusion IDs and counts in the request. Its source and input hashes are immutable.

## 2. Accept that concrete membership amendment

This separate acceptance is required because the original audit explicitly says
`no_automatic_removal_or_protocol_change: true` and the original protocol binds a
different membership. It does not confer training or test permission.

After reviewing the request, run:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/data_resolution/approve_dataset.yaml &&
python tools/diverge_external_resolution.py outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/data_resolution/approve_dataset.yaml
```

## 3. Apply the view, rebuild roles and require a fresh audit

```bash
python tools/diverge_external_resolution.py config/diverge_external_resolution_jobs/prepare_qualified.yaml
```

This validates the exact approved request/source again, records the ID view,
rebuilds role partitions, runs the unchanged image/text/source/near audit and
creates the new external registry only if the audit passes. The original full
test is retained. No pretrained model or optimizer is needed by this command.

The near-duplicate candidate cap and thresholds remain unchanged. Filtering can
expose candidates that the original bounded search did not test. Additional
findings remain failures and are never silently appended to an accepted request.
Their resolution requires a further explicit review; this tool cannot claim
zero global leakage from bounded candidate coverage.

## 4. Accept the new training registry and run the same 50 models

Only after step 3 succeeds, review and accept the generated training registry:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/approve_training.yaml &&
python tools/diverge_external.py outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/approve_training.yaml &&
python tools/diverge_external_resolution.py config/diverge_external_resolution_jobs/run_training.yaml
```

This uses the unchanged CUDA/CPU auto configuration, original base/evidence/joint
curriculum and all 50 registered arm/seed models, sequentially in one main Python
process. Storage/CUDA/cache preflight still applies. It runs development matching,
current numerical qualification and validation diagnostics, then stops before
official test inference. It is the originally intended external cohort with an
explicit membership amendment, not an additional model/recipe sweep.

For live sklearn precision/recall/F1/support tables without interrupting an active
cohort, use the separate [read-only validation monitor](DIVERGE_VALIDATION_MONITOR.md).

If post-training matching stops with `Finite nonnegative scales required`, use
the [matching recovery runbook](DIVERGE_MM_HEALTH_MATCHING_RECOVERY.md). It verifies
and resumes the existing native cohort without retraining or repeating approvals.

Stage best/last states retire only after verified completed inference-bundle
parity. Bundles remain until their matching/test/report dependencies complete.
The source-bound checkpoint retention and scientific qualification gates are
unchanged. Do not remove bundles still required by this cohort.

## 5. Review the final test request, then evaluate and export results

After training/qualification has completed, review its exact test request and:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/approve_evaluation.yaml &&
python tools/diverge_external.py outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/approve_evaluation.yaml &&
python tools/diverge_external_resolution.py config/diverge_external_resolution_jobs/run_evaluation.yaml
```

The command runs test inference, raw verification, registered paired statistics,
reporting and both results-only exports. Separate export commands are:

```bash
python tools/diverge_external_resolution.py config/diverge_external_resolution_jobs/export_summary.yaml
python tools/diverge_external_resolution.py config/diverge_external_resolution_jobs/export_results.yaml
```

Download:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/exports/mm_health_summary_only.zip
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/exports/mm_health_results_only.zip
```

No checkpoints or training directories are included. The first ZIP is the compact
report; the second also includes raw predictions and scientific provenance.
Original matching failures, derivative/reference limitations, paired seeds,
Holm families and separate native-output/strict-experiment qualification remain.

## Local evidence and outstanding remote work

```bash
python tools/verify_external_resolution_local.py config/diverge_external_resolution_local.yaml
```

The local check uses six synthetic digest records and existing two-sample mocked
integration checks, batch at most two, zero optimizer steps, zero real dataset
samples and no pretrained weights. It verifies exact exclusions, acceptance and
input/source bindings, unchanged full test/order, original-cohort behavior,
source-continuation scope and report/export/test-gate integration. Synthetic
cohort metadata is not evidence of fifty experimental model runs.

`LOCAL_IMPLEMENTATION_READY` is separate from `REMOTE_MEMBERSHIP_RESOLUTION_VERIFIED`
and `REMOTE_EXPERIMENT_VERIFIED`. The actual exclusion request, filtered role
partition, fresh audit, CUDA training, numerical/matching qualification and test
outcomes must all be executed on Vast. No remote success is inferred locally.

The optional membership extension preserves old cohorts only through an exact
published source-continuation descriptor and explicit recovery receipt. It
cannot insert a new data view into an already registered original cohort or
rewrite its membership, scientific acceptance or original approvals.
