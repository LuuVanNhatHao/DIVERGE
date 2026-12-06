# Phase B: prospective A7 / A6 / exact-A2 core amendment

This runbook starts from the completed 24 development runs in
`phase_b_core_validation_compact`. It does not repeat development training,
change its model YAML, or reuse its checkpoints as core training results.
All full data checks, training and evaluation below run on Vast.ai only.

The proposed core cohort is 13 distinct arms with seeds `[7,13,42,44,46]`:
65 runs. B8 is A7, B11 is A6, and `B_A2_reference` is the exact A2 numerical
recipe with fresh core initialization. B4 remains class-only with the selected
directed-transfer/coupling policy; it is not replaced by A2. The primary
comparison family contains the original ten controls, B11 and
`B_A2_reference`, all bound before official evaluation.

A2 remains the registered development recommendation. Selecting A7 is a
prospective researcher decision, recorded as a deviation rather than a changed
score or tie rule. No job automatically approves, freezes or opens official OOD.

## 1. Update source and reuse prepared data/cache

Run in the existing server checkout after any active writer has finished:

```bash
git pull --ff-only origin main
export PHASE_B_CONFIG=config/diverge_v2_phase_b_compact_mirage_news.yaml
export PHASE_B_RESEARCHER=YOUR_NAME
```

Reuse prepared data, pinned pretrained cache, data roles and all 24 completed
development bundles. Do not run preparation/unzip again for this amendment.
The unchanged training identity is
`8379f0675555613b49b61cd4de493ec343c0a5b326aa6eb1f416e2d1c6695c00`.

Registry, approval/CLI and storage edits change the evaluation closure. The
exact transition descriptor is
`docs/verification/diverge_v2_phase_b_65_source_transition.json`. It validates
the old/new file inventories, unchanged training/numerical audit/matching files
and unchanged protected recipe, inference and approval callables. Original
matching/membership/numerical receipts retain their original source hashes and
limitations. The selection approval explicitly binds the continuation proof.
This is source compatibility evidence, not a claim that reference solves were
rerun. Any unsupported numerical/source change fails closed and needs actual
affected verification on Vast.ai.

## 2. Check capacity before approving or freezing

```bash
# No training, model weights or deletion: estimates the full future 65-run cohort.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/storage_core_65.yaml
```

Read `storage.status`, `free_GiB`, `required_GiB` and `shortfall_GiB`.
Completed optimizer best/last archives are retired, but all needed inference
bundles remain available. Existing 24 development bundles already consume
space. A development preflight does not establish capacity for 65 core runs.
Keep the configured reserve, scientific cohort and accuracy tolerances.

If local capacity is insufficient, either provision enough disk at the same
existing paths, or use an existing researcher-provided archive mount. A separate
filesystem can hold the core bundles while active resume files remain local:

```bash
# Replace this with an actual existing mounted directory; this is not a download.
export PHASE_B_CORE_ARCHIVE_ROOT=/mnt/your_existing_archive
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/storage_core_65_archive.yaml
```

The archive diagnostic checks both local and archive free space and reports
whether their filesystems differ. A directory on the same disk does not reduce
the required total capacity. The approved archive branch copies and verifies
the assembled model before removing its local duplicate. No development
archive policy or historical artifact is changed.

## 3. Review current diagnostics and prepare the exact proposal

```bash
# Packages current compact-protocol metadata and diagnostic summaries only.
# Prints the ZIP's absolute archive path and checksum; no checkpoint/raw CSV/NPZ.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/export_development_review.yaml

# Use this proposal when the default local-storage budget is adequate.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_core_65.yaml
```

If using the archive mount, run this proposal instead of `prepare_core_65.yaml`:

```bash
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_core_65_archive.yaml
```

Check the complete sealed request: candidate A7, B11 approved, exact A2
reference, five seeds, `proposed_run_count: 65`, G2 qualification, twelve primary
contrasts, retention/archive path, A2 recommendation and A7 deviation. The
latest pointer is narrowly typed to this 65-run selection request; it cannot
reuse an old sixteen-run/eight-run training approval. No request hash needs to
be copied into a shell variable.

The review ZIP is a metadata subset for scientific analysis. It includes
current completion IDs, selected metrics, auxiliary/calibration summaries,
parity, matching, geometry/solver/reference summaries, roles, source/approval
metadata and an explicit `EXPORT_SCOPE.json`. It omits all `.pt`, raw prediction
CSVs and frozen `.npz` problems. It is not a full G7 experimental export.

## 4. Researcher approval and immutable freeze

Only after reviewing and accepting the printed scope:

```bash
# Keep the repository template accept:false; acceptance is an explicit user action.
cp config/diverge_v2_phase_b_jobs/approve_core_65.yaml outputs/approve_core_65.yaml
sed -i 's/accept: false/accept: true/' outputs/approve_core_65.yaml
python tools/diverge_v2_phase_b.py outputs/approve_core_65.yaml

# Uses the canonical approved response for that exact latest 65-run request.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/freeze_core_65.yaml

# Confirm: 13 declared arms, 0 aliases, 65 unique runs; no model is trained here.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/plan_core_65.yaml
```

An existing incompatible core selection lock is preserved and rejected; these
commands do not rewrite a 60-run lock or restart its runs. This researcher
confirmed that core has not yet been frozen or trained. If that state changes,
inspect the existing scope before attempting a new amendment.

## 5. Production preflight and full sequential training

```bash
# Requires the approved 65-run lock; checks CUDA/environment, pinned cache, data
# identity, both storage locations and the complete remaining cohort budget.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/preflight_core_65.yaml

# Run only after preflight passes. One writer, 65 sequential runs, explicit resume.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/train_core_65.yaml
```

B8 is available before same-seed B9/B10 matching. Valid completed core runs skip
training on resume. Three stages retain their registered caps: base 4, evidence
2, joint 6 epochs, plus the existing auxiliary, calibration and diagnostic work.
No numerical formulation, encoder, role, seed, effective-batch, threshold or
acceptance criterion is changed. No runtime promise follows from epoch caps.

After each completed run and qualified bundle/parity/stage handoffs, all six
redundant best/last files may be retired under the signed policy. Active resume
states stay available. The full assembled inference bundle stays locally or at
its verified approved archive locator. Unqualified reference or matching cases
remain explicitly unqualified.

## 6. Separate official evaluation approval

Only after the entire locked cohort has qualified training bundles:

```bash
# Creates a fixed-bundle evaluation request; does not open official test.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_evaluation.yaml
```

Review the printed evaluation request. Set the following values to its actual
paths; do not use a development request or a response template:

```bash
export PHASE_B_REQUEST=/exact/printed/evaluation_request_file.json
export PHASE_B_RATIONALE="Authorize fixed-bundle official evaluation of the locked 65-run cohort; no test fitting, threshold calibration, seed selection or architecture change."
cp config/diverge_v2_phase_b_jobs/approve.yaml outputs/approve_evaluation_65.yaml
sed -i 's/accept: false/accept: true/' outputs/approve_evaluation_65.yaml
python tools/diverge_v2_phase_b.py outputs/approve_evaluation_65.yaml

export PHASE_B_EVALUATION_APPROVAL=/exact/printed/approval_file.json
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/authorize_evaluation.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/evaluate_core.yaml
```

`evaluate_core.yaml` uses the actual frozen 65-run registry, including the A2
reference, and runs its corresponding diagnostics. For an interrupted
evaluation/diagnostic stage, resume it with:

```bash
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/diagnostics_core.yaml
```

## 7. Remote verification, reporting and full experimental export

```bash
# Produce all twelve tables, explicit missing/unqualified states and locked families.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/report_core.yaml

# Vast.ai only: full raw-prediction recomputation, provenance/parity and consistency.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/verify_core.yaml

# Full experimental result export with checksum; large model checkpoints stay remote.
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/export_core.yaml
```

Return the printed result ZIP and checksum for analysis. All 65-run OOD results
remain pending until these steps are actually executed. Source readiness and
bounded local tests do not establish `REMOTE_EXPERIMENT_VERIFIED` or scientific
superiority. Original membership coverage/source-ID limits and unresolved
reference cases still limit their corresponding claims. Phase C is separate.

## Local implementation verification only

```powershell
python -B tools/verify_phase_b_local.py
python tools/phase_b_handoff.py config/diverge_v2_phase_b_compact_mirage_news.yaml
```

The harness uses at most eight synthetic pairs, batch size two and three total
pipeline optimizer steps; other amendment checks use metadata and a two-pair
archive reload with zero optimizer steps. No pretrained weights, full dataset
processing, historical prediction replay or Vast execution is performed locally.
