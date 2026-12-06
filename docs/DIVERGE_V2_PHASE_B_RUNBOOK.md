# Phase B execution on Vast.ai

This runbook uses the implemented `tools/diverge_v2.py` interface. The local
machine is for implementation and bounded tests only. Full artifact audit,
membership processing, reference verification, development recovery, training
and official evaluation below are researcher actions on Vast.ai. Do not run the
old 22/32-item, seven-update V2 integration harness locally for this handoff.

`LOCAL_IMPLEMENTATION_READY` does not imply `REMOTE_EXPERIMENT_VERIFIED`.
The latter requires real measured artifacts, G2–G7 and separate researcher
evaluation authorization. Phase C is excluded.

The prospective A7/A6/exact-A2 amendment has a separate, fully annotated
[65-run runbook](DIVERGE_V2_PHASE_B_65_RUNBOOK.md). It preserves the existing
24-run development identity, adds `B_A2_reference` through approval rather
than editing the model YAML, includes an exact evaluation-source continuation
and supports an approved core-only archive mount. The original 55/60-run
interfaces below remain available; they do not silently expand to 65 runs.

## Compact checkpoint storage

For the researcher-approved policy of deleting finished, no-longer-needed
`best.pt` and `last.pt`, choose the separate compact profile **before training**:

```bash
export PHASE_B_CONFIG=config/diverge_v2_phase_b_compact_mirage_news.yaml
python tools/diverge_v2_storage.py config/diverge_v2_phase_b_compact_mirage_news.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/preflight_development.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_development.yaml
```

All job YAMLs use `${PHASE_B_CONFIG:-config/diverge_v2_phase_b_mirage_news.yaml}`.
Without the variable, their original config is unchanged. The compact profile
uses `phase_b_core_validation_compact`; the original failed plan and any old
artifacts are preserved. Scientific models, data roles, seeds and training
budgets are identical. New approval requests bind this prospective retention
policy. An approval from the other config/protocol is not reused.

After a completed run has three closed stage handoffs, valid completion hashes,
strict reload parity and full diagnostic parity, compaction removes **both best
and last from all three stages** (six redundant resume files). Active runs keep
their resume state. The full selected model, auxiliary heads, calibration and
threshold remain in one verified `evaluation_bundle.pt` for matching, official
evaluation and diagnostics. No predictions, audit receipts, historical run
artifacts or still-needed inference state are removed. Deletion has immutable
prepared/completed receipts and is safe to repeat.

The storage diagnostic never trains or deletes files. Production preflight now
counts model/buffer shapes on `meta` using the cached, pinned configurations,
with zero pretrained weight storage or forward passes. It accounts for Adam
states separately by stage, all future inference bundles, atomic writes, a 15%
serialization margin, 16 MiB metadata/file reserve and the configured free-space
reserve. Actual observed checkpoint sizes override smaller estimates. Without
valid cached architecture metadata it retains the conservative historical
fallback. An architecture estimate is not a measured training/checkpoint result.

The previous fallback treated every inference bundle like a 3.33 GB full
optimizer checkpoint; retaining all six resume files for 24 runs budgeted about
615 GB decimal. That explains failure even with roughly 90 GB free. The new
preflight prints actual free/required/shortfall figures and stores them in
`<protocol>/development/preflight.json`. It still blocks insufficient storage.
Do not lower the reserve or change the scientific roster to force a pass. The
55/60-run core cohort may still need approved external archival; a passed
development preflight is not a guarantee of capacity for that larger cohort.

## Positional YAML command format

The supported form is `python tools/diverge_v2_phase_b.py FILE.yaml`.
Passing the model YAML performs a source audit only. Each job YAML below selects
one explicit action; no YAML silently trains and then opens official test.
The scientific model config, existing approvals and numerical source identities
are unchanged. The lower-level CLI examples in later sections remain supported.

After updating `main`, start with these commands on Vast.ai:

```bash
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_mirage_news.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/plan_development.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/preflight_development.yaml
```

Set `PHASE_A_RESULTS` to the authentic Phase A directory containing
`data_roles.json` and `development/plan.json`, then run its read-only audits:

```bash
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/audit_phase_a.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/verify_historical_numerics.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_development.yaml
```

Jobs may reference explicit environment values using `${VARIABLE}`. An unset
value is rejected before dispatch. Alternatively replace that YAML value with
its literal path/value. This substitution never invokes a shell. All paths
relative to the repository keep the existing repository-root convention.

The approval template is **not an approval**. Copy `approve.yaml` to a user-owned
YAML, set `PHASE_B_REQUEST`, `PHASE_B_RESEARCHER`, `PHASE_B_RATIONALE` (or edit its
values directly), review the sealed request and explicitly change `accept` to
`true`. Run that YAML with the same three-part command. Use the resulting printed
approval file in `PHASE_B_DEVELOPMENT_APPROVAL`, `PHASE_B_REPLAY_APPROVAL`,
`PHASE_B_SELECTION_APPROVAL` or `PHASE_B_EVALUATION_APPROVAL` as appropriate.
No shipped YAML accepts a research decision on the user's behalf.

When the sixteen geometry runs have completed and the original A0/A1/A10/A11
checkpoints cannot qualify for historical replay, the separate remaining-control
jobs request and train exactly those eight IDs (each with seeds 7 and 42):

```bash
export PHASE_B_CONFIG=config/diverge_v2_phase_b_compact_mirage_news.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_development_remaining.yaml
```

Review the printed `request_file`, set `PHASE_B_REQUEST` to that path, and use
the explicit approval job described above with the researcher's identity and a
rationale for fresh training of these missing controls. Keep the existing
sixteen-run approval and completed artifacts. The new response uses a different
request hash; set `PHASE_B_DEVELOPMENT_APPROVAL` to the **new** printed
`approval_file` under `approval_responses/`. The old geometry approval cannot
authorize these eight control runs.

```bash
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/train_development_remaining.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_selection.yaml
```

Both remaining-control jobs explicitly exclude A2-A9. They keep the same model
config, protocol, numerical source and retention policy. Existing valid
membership/numerical receipts remain eligible; `prepare_selection` rechecks
their source/config/input hashes. These command-only additions do not change
training or evaluation source identities. Completed runs still skip training
on resume. A10/A11 use the existing same-seed A6 bundle for matching. G2 still
requires all 24 qualified records, including matching and transfer qualification;
core still requires the reviewed candidate freeze and production preflight.
The 16 metadata-only scope/launcher checks for these jobs are recorded in
`docs/verification/diverge_v2_phase_b_remaining_jobs.json`; they use zero data
samples and optimizer steps. The earlier 68-test scientific-source receipt is
preserved, with unchanged source and existing test-file hashes.

```bash
# After explicit approval of the selected development recovery scope:
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/train_development.yaml
# For authentic source-bound replay of the eight non-geometry controls:
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_replay.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/replay_development.yaml
# Verify new development evidence before choosing the candidate:
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/audit_membership.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/verify_development_numerics.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_selection.yaml
```

Set `PHASE_B_CANDIDATE` to the researcher's reviewed A6/A7 decision. Approve the
request from `prepare_selection_candidate.yaml` before invoking `freeze.yaml`.

```bash
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_selection_candidate.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/freeze.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/plan_core.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/preflight_core.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/train_core.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/status_core.yaml
```

After G5 and a separate approved official evaluation request:

```bash
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/prepare_evaluation.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/authorize_evaluation.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/evaluate_core.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/diagnostics_core.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/report_core.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/verify_core.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/export_core.yaml
```

Use `run_ids` and `seeds` lists inside the relevant job YAML for a restricted
scope. Empty/duplicate lists, unknown fields, quoted boolean values and Phase C
actions are rejected. Actual registered identities and approved scope are still
checked by the existing Phase B engine. These files configure execution only;
they cannot override scientific model hyperparameters.

## 1. Deploy the reviewed source and reuse existing storage

For the published GitHub release, update the existing checkout on Vast.ai:

```bash
# Run inside the existing repository, with no training job using its source.
git status --short
git switch main
git pull --ff-only origin main
git log -1 --oneline
```

`git pull origin main` updates the currently checked-out branch. Switch to
`main` explicitly and use `--ff-only` to avoid an unintended merge. If local
source edits or divergent commits prevent this update, inspect them before
continuing; do not reset/delete historical artifacts or experiment locks.
The local test receipts refer to their actual pre-publication source snapshot;
the numerical source hashes, rather than the parent Git SHA alone, identify
the tested implementation.

The existing commands `python scripts/prepare_data.py config/mirage_news.yaml`,
`pip install -r requirements.txt` and `python data_unzip.py` prepare inputs and
dependencies; they do not qualify Phase A evidence or authorize Phase B training.
The checked `mirage_news.yaml` and Phase B reference YAML share
`data/Mirage-news/prepared`, image paths, class mapping and official split names.
Reuse valid prepared data. After pulling, run the environment/code checks below;
repeat installation only if their output identifies a missing dependency.

As an alternative to Git deployment, use the source ZIP captured by the handoff:

Upload `outputs/phase_b_delivery/phase_b_source.zip` and its
`source_delivery.json` receipt to the existing instance. The ZIP contains the
working tree implementation, including new untracked source files; checking out
the recorded base Git commit alone does **not** deploy this work. It contains no
datasets, weights or historical predictions. Compare its SHA-256 with the
receipt, review `SOURCE_FILES.json`, then extract into the existing checkout.
Stop running jobs before replacing code. Keep a source copy for each protocol.

```bash
cd /path/to/existing/BMRGA-Net
export REPO="$PWD"
sha256sum /path/to/uploaded/phase_b_source.zip
unzip -o /path/to/uploaded/phase_b_source.zip -d "$REPO"
# If an existing virtual environment is needed, set PHASE_B_VENV to its directory.
if [ -n "${PHASE_B_VENV:-}" ]; then source "$PHASE_B_VENV/bin/activate"; fi
export PYTHONDONTWRITEBYTECODE=1
export PHASE_B_CONFIG=config/diverge_v2_phase_b_compact_mirage_news.yaml
export CFG="$PHASE_B_CONFIG"
export RUNROOT=outputs/experiments/mirage_news/diverge_v2/phase_b_core_validation_compact
mkdir -p "$RUNROOT/environment" "$REPO/outputs/tmp"
export TMPDIR="$REPO/outputs/tmp"
export HF_HOME="$REPO/outputs/huggingface"
export TORCH_HOME="$REPO/outputs/torch_cache"
git rev-parse HEAD
git status --short
python --version
python -B tools/diverge_v2.py --help
python -B tools/diverge_v2.py audit --config "$CFG"
python scripts/check_env.py config/diverge_mirage_news.yaml
```

Use the existing CUDA wheel if the environment check passes. When dependencies
are missing, install the repository constraints in this server environment,
rerun the check, then record the exact installed environment. The range in
`requirements.txt` is not a claim that every release was tested. The local CPU
environment is not a production CUDA environment lock.

The measured local Transformers version is 4.48.3, below the production 4.49
floor. Synthetic encoder injection passes locally; real checkpoint loading
still requires the validated server environment.

```bash
# Only when required, on Vast.ai:
python -m pip install -r requirements.txt
python scripts/check_env.py config/diverge_mirage_news.yaml
python -m pip freeze > "$RUNROOT/environment/requirements.freeze.txt"
python -m pip check
nvidia-smi > "$RUNROOT/environment/nvidia-smi.txt"
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0))'
```

Reuse `data/Mirage-news/prepared/*.jsonl`, existing images and
`outputs/pretrained_cache`. No data duplication is needed. All configured data
paths must remain under the configured `data.storage_root`/`data.root`.
For a different mount layout, create a new versioned reference YAML and set
`reference_config` in a new Phase B YAML **before** generating plans/approvals.
Do not edit the historical YAML or manifests. Recovered historical checkpoints
also require the authentic original role/input identity; path changes that
change those fingerprints require explicit new evidence.

The pinned backbones are:

| Modality | Repository | Revision |
|---|---|---|
| Text | microsoft/deberta-v3-base | 8ccc9b6f36199bec6961081d44eb72fb3f7353f3 |
| Vision | google/siglip2-base-patch16-224 | 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2 |

Preflight checks exact cached revisions, weight files/shards and processors with
local-only loading, without downloading. If absent, the researcher can populate
the **server** cache explicitly, once:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
for repo, revision in [
    ('microsoft/deberta-v3-base', '8ccc9b6f36199bec6961081d44eb72fb3f7353f3'),
    ('google/siglip2-base-patch16-224', '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'),
]:
    snapshot_download(repo_id=repo, revision=revision, cache_dir='outputs/pretrained_cache')
PY
```

If prepared data are genuinely missing, the existing full preparation command is
`python scripts/prepare_data.py config/diverge_mirage_news.yaml`, on Vast.ai
only, after checking the configured raw inputs. Existing valid preparation is
reused. Neither planning nor the bounded harness performs this action.

For a separate, cached real-encoder/GPU check (two examples, no optimizer steps):

```bash
DIVERGE_V2_REAL_ENCODER_PREFLIGHT=1 python -B -m unittest discover -s tests -p test_diverge_v2_hardware.py -v
```

This validates the inherited encoder path; full Phase B CUDA/AMP numerical parity
must also qualify in the real run receipts. The generous AMP parity tolerances
in the proposed config are prospective, not a measured local AMP qualification.

## 2. Historical Phase A audit: read only

Set `HIST` to the directory containing `data_roles.json` and
`development/plan.json`. A ZIP must first be extracted on Vast.ai into a separate
directory; `--results` takes a directory, not a ZIP. Retain the archive itself.
Set `phase_b.historical_checkpoints` before registering this new protocol if
authentic checkpoints are stored outside its default historical run store.

```bash
export HIST=/path/to/authentic/Phase_A_export_or_run_store
python -B tools/diverge_v2.py audit-phase-a --config "$CFG" --results "$HIST" --remote-verification
python -B tools/diverge_v2.py verify-numerics --config "$CFG" --phase development --results "$HIST/development" --remote-verification
```

Review `recovery/<revision>/prediction_parity_summary.json`,
`prediction_parity_audit.csv`, `historical_fp64_recheck.csv` and the separate
`numerical_verification/<revision>/reference_verification.csv`. These commands
never rewrite the historical evidence. They must establish the actual mismatch
counts, reference failure reasons and source continuation bindings. The 102
disagreements and 244/256 historical native qualifications stated in the
execution specification have not been reverified during this local handoff.

The target-mass gradient repair affects geometry training, so historical A2–A9
scores cannot qualify as corrected training merely by replaying a checkpoint.
Historical A6/A7 availability must be checked on the server. Missing A7 best
states remain `replay_blocked_missing_artifact`; a receipt is not a checkpoint.

## 3. Explicitly approve development recovery; no official inference

The default proposal requests the 16 geometry reruns, A2–A9 × [7,42], in the
new `<protocol_id>/development` namespace (`phase_b_core_validation_compact`
for the compact profile). It does not dispatch them.
All 24 selection records must eventually qualify. The remaining eight
non-geometry records need authentic, qualified replay or separately approved
fresh reruns. Review this scope before approving it.

```bash
python -B tools/diverge_v2.py plan --config "$CFG" --phase development
python -B tools/diverge_v2.py prepare-development --config "$CFG"
```

Every `prepare-*` response prints `request_file` and an unsigned response
template. Copy the printed request path into the next variable **after reviewing
that file**. Approval requires the researcher's identity and prospective
rationale. An untouched template is rejected. These are scientific execution
approvals; the coding agent has not provided them.

```bash
export DEV_REQUEST=/exact/printed/path/development_REQUEST_HASH.json
python -B tools/diverge_v2.py approve --config "$CFG" --request "$DEV_REQUEST" --researcher "YOUR_NAME" --rationale "Reviewed literal-CE repair, exact recovery IDs and retention; authorize only this development scope" --accept
export DEV_APPROVAL=/exact/printed/path/development_REQUEST_HASH.json
python -B tools/diverge_v2.py preflight --config "$CFG" --phase development
python -B tools/diverge_v2.py train --config "$CFG" --phase development --approval "$DEV_APPROVAL" --resume
```

`DEV_APPROVAL` is the `approval_file` printed by `approve`, under
`approval_responses/`, not the request file under `approval_requests/`.
The three default `config/approvals/...` paths are optional lookup defaults;
using the printed `--approval` paths avoids moving or editing any receipt.

To rerun a smaller or different reviewed subset, prepare its exact IDs; repeat
`--run-id`. There is no `--arms`/`--run-ids` flag:

```bash
python -B tools/diverge_v2.py prepare-development --config "$CFG" --run-id A6__seed_7 --run-id A6__seed_42 --run-id A7__seed_7 --run-id A7__seed_42
# Review and approve this newly printed request, then pass its approval file.
# It does not make the remaining selection records qualified automatically.
```

For the eight unchanged non-geometry branches, use exact source-bound original
best checkpoints, including assembled auxiliary/calibration buffers:

```bash
python -B tools/diverge_v2.py prepare-replay --config "$CFG" --results "$HIST" --run-id A0__seed_7 --run-id A0__seed_42 --run-id A1__seed_7 --run-id A1__seed_42 --run-id A10__seed_7 --run-id A10__seed_42 --run-id A11__seed_7 --run-id A11__seed_42
export REPLAY_REQUEST=/exact/printed/request/path.json
python -B tools/diverge_v2.py approve --config "$CFG" --request "$REPLAY_REQUEST" --researcher "YOUR_NAME" --rationale "Authorize authentic model-only development replay, no optimizer updates or test inference" --accept
export REPLAY_APPROVAL=/exact/printed/approval/path.json
python -B tools/diverge_v2.py replay-development --config "$CFG" --results "$HIST" --approval "$REPLAY_APPROVAL" --remote-verification --run-id A0__seed_7 --run-id A0__seed_42 --run-id A1__seed_7 --run-id A1__seed_42 --run-id A10__seed_7 --run-id A10__seed_42 --run-id A11__seed_7 --run-id A11__seed_42
```

If checkpoint/source/state/parity qualification fails, request fresh reruns for
those exact IDs with `prepare-development`, approve the new request and execute
only that approved scope. Do not bypass hashes or substitute a different seed.
All-24 fresh recovery is available by passing all 24 explicit IDs to
`prepare-development`; it is an alternative researcher decision, not automatic
re-execution of completed work.

## 4. Remote pre-freeze verification and candidate decision

```bash
python -B tools/diverge_v2.py audit-membership --config "$CFG" --remote-verification
python -B tools/diverge_v2.py verify-numerics --config "$CFG" --phase development --remote-verification
python -B tools/diverge_v2.py prepare-selection --config "$CFG"
```

`audit-membership` reads official manifests/images for label-blind membership
checks only; it performs no inference, metric fitting or label-driven removal.
It verifies train roles and checks train/test exact text/image/source overlap
and bounded near duplicates. Material overlap blocks freeze and requires a
reviewed new protocol. Incomplete source IDs and bounded candidate coverage
remain explicit limitations even if the implemented checks pass.

The second numerical command verifies the **new development** frozen problems,
including every geometry run. A historical verification receipt cannot satisfy
this gate. Derivative/objective failures block freeze; individual unresolved
reference solves limit reference-based claims without inventing qualifications.
Changing source/config/roles or the verified inputs invalidates these receipts.

Review the corrected selection report, all 24 records, both A6/A7 seeds,
transfer calibration, checkpoint availability, reference/matching limitations
and the registered tie rule. The agent does not select A6 or A7. The following
example uses a researcher-chosen variable:

```bash
export CANDIDATE=A7  # Replace with your reviewed A6 or A7 decision.
python -B tools/diverge_v2.py prepare-selection --config "$CFG" --candidate "$CANDIDATE"
export SELECTION_REQUEST=/exact/printed/selection/request.json
python -B tools/diverge_v2.py approve --config "$CFG" --request "$SELECTION_REQUEST" --researcher "YOUR_NAME" --rationale "Reviewed G2 evidence, candidate, B11 amendment, families and retention before official inference" --accept
export SELECTION_APPROVAL=/exact/printed/selection/approval.json
python -B tools/diverge_v2.py freeze --config "$CFG" --candidate "$CANDIDATE" --approval "$SELECTION_APPROVAL"
python -B tools/diverge_v2.py plan --config "$CFG" --phase core
python -B tools/diverge_v2.py preflight --config "$CFG" --phase core
python -B tools/diverge_v2.py status --config "$CFG" --phase core
```

The shipped YAML proposes B11 and no optional extras. Approval of the printed
selection request explicitly includes the opposite A6/A7 coupling candidate:
12 distinct arms × [7,13,42,44,46] = **60 runs** for either candidate.
Without B11: B0–B10, **55 runs**. To omit it, set `propose_b11: false` in a new
Phase B config/protocol **before any plan/approval**; do not edit an existing
immutable plan. Extras require the same prospective registration and approval.
No trained CAR-removal arm is claimed; constant/shuffled/entropy reliability
remain inference interventions.

## 5. Storage and checkpoint retention

Preflight prints a cumulative storage plan and fails safely. It counts all
remaining runs, six best/last archives for the active run, retained inference
bundles and atomic write reserve. The original profile keeps completed resume
archives too; the compact profile retires them after verified completion.
Cached architecture metadata gives separate stage/model estimates, with
observed file sizes as lower bounds. If that metadata is unavailable, the
historical 3.33 GB/file fallback applies conservatively. It is not a measured
Phase B bundle size. Default 60-run preservation can require roughly 1.45 TB
decimal under that fallback. Remeasure on the server; there is no promised
hardware size or runtime.

For a smaller live working set, decide **before requesting approvals** whether
completed optimizer archives may be retired:

```yaml
phase_b:
  retention:
    compact_completed: true
    delete_resume_states: true
    archive_root: /existing/researcher-approved/archive
    require_report_before_bundle_retirement: true
    preserve_arms: [A6, A7, B8, B11]
```

This is a fragment to apply to a new versioned Phase B YAML, preserving all its
other required fields. Create/mount the archive directory first. The complete
policy is bound into the development/selection approvals. Compaction requires
completed stages, checksum and reload parity. Active resume states are kept.
The full inference state, all auxiliary/calibration buffers and immutable
archive locator remain available for matching/evaluation/diagnostics. No
historical file is retired. An archive mount alone does not remove the storage
cost of optimizer states when `delete_resume_states` is false.

## 6. Full Phase B training; official inference stays closed

```bash
python -B tools/diverge_v2.py train --config "$CFG" --phase core --resume
python -B tools/diverge_v2.py status --config "$CFG" --phase core
```

The registry orders B8 before its same-seed B9/B10 matching dependencies. Native
control training may finish before matching; a missing reference stays pending.
Repeat the explicit training command with `--resume` after the reference exists
to finish matching, without repeating validated completed training.

An alternative, explicitly chosen initial tier (only when B11 is approved):

```bash
ids=()
for arm in B8 B1 B2 B4 B11; do
  for seed in 7 13 42 44 46; do ids+=(--run-id "${arm}__seed_${seed}"); done
done
python -B tools/diverge_v2.py train --config "$CFG" --phase core --resume "${ids[@]}"
```

This is an alternative subset, not a second instruction to redo full training.
Omit B11 from the loop if it was omitted from the lock. Exact per-run/seed retry:

```bash
python -B tools/diverge_v2.py train --config "$CFG" --phase core --run-id B8__seed_42 --seed 42 --resume
```

Resume is from the last completed epoch with optimizer/scheduler/scaler/RNG
restore. Exact mid-epoch recovery is not claimed. Corrupt, missing selected or
incompatible states are rejected. Never delete locks/receipts to force a retry;
restore the authentic artifact or prepare a new approved protocol. Attempts,
failures and interruptions are recorded separately. A protocol-level OS lock
prevents simultaneous writers; single-GPU sequential execution is supported.
Same-root multi-GPU parallel launches are intentionally rejected, not claimed
as validated distributed training. Do not change numerical source/environment
while running a protocol.

## 7. Explicit official evaluation, diagnostics, recomputation and export

After the full locked cohort is trained and G5-qualified:

```bash
python -B tools/diverge_v2.py prepare-evaluation --config "$CFG" --phase core
export EVALUATION_REQUEST=/exact/printed/evaluation/request.json
python -B tools/diverge_v2.py approve --config "$CFG" --request "$EVALUATION_REQUEST" --researcher "YOUR_NAME" --rationale "Authorize fixed-bundle official evaluation of the reviewed locked cohort, no test fitting" --accept
export EVALUATION_APPROVAL=/exact/printed/evaluation/approval.json
python -B tools/diverge_v2.py authorize-evaluation --config "$CFG" --phase core --approval "$EVALUATION_APPROVAL"
python -B tools/diverge_v2.py evaluate --config "$CFG" --phase core --resume
python -B tools/diverge_v2.py diagnostics --config "$CFG" --phase core --resume
python -B tools/diverge_v2.py report --config "$CFG" --phase core
python -B tools/diverge_v2.py verify --config "$CFG" --phase core --remote-verification
python -B tools/diverge_v2.py export --config "$CFG" --phase core
```

`evaluate` performs fixed-bundle official inference and the corresponding
diagnostics, with per-split receipts. `diagnostics` resumes this same workflow;
it does not launch training, refit calibrators or select thresholds. Completed
splits/manifests are checked and skipped; an interrupted split may need to be
encoded again. Partial evaluation requires explicit IDs in
`prepare-evaluation` and a researcher rationale; missing runs stay visible.

Native B9/B10 and their qualified/unqualified development-matched operating
points remain separate. Same-seed B8 is the matching reference. Historical A11
does not become matched automatically. Fixed 0.5 and base-development thresholds
are diagnostics, not new test-selected operating points.

The full `verify --remote-verification` checks training bundles and regenerates
the reporting pipeline from raw predictions: membership/unique keys, threshold
decisions, finite probabilities/logits, canonical-vs-full parity, confusion
matrices, metric summaries, paired statistics and all 12 tables. It fails on
inconsistency instead of overwriting raw evidence. Plain `verify` is a small
metadata inventory and never claims remote qualification.

The primary metric remains mean Macro-F1 across test2–test5 per seed, then mean
and sample SD across five seeds; test1 is separate. Five nonzero pairs have
minimum exact two-sided sign-flip p=0.0625. Missing/unqualified entries remain in
the fixed Holm families. No superiority, equivalence or final novelty decision
is inferred from artifact completeness. T3 stays pending for Phase C.

`export` prints the content-addressed ZIP receipt. Files are written to
`$RUNROOT/exports/core_<report_index_sha256>.zip` with a sibling checksum JSON.
Return both files for independent analysis. The export includes raw core and
development records, all 12 tables, matching/diagnostics, locks, approvals,
attempt history, source manifests, recovery and numerical/membership audits.
Large checkpoints stay at their verified server/archive locations. Reporting
and export never initialize encoders or open datasets.

## 8. Local commands for this delivery only

```powershell
python -B tools/verify_phase_b_local.py
python -B tools/diverge_v2.py smoke --config config/diverge_v2_phase_b_mirage_news.yaml --device cpu --max-samples 8 --max-steps 3
python tools/phase_b_handoff.py config/diverge_v2_phase_b_compact_mirage_news.yaml
```

Use the first command for the full bounded suite. The second is the same tiny
pipeline fixture as a standalone alternative; it need not be repeated after the
suite passes. The third only regenerates metadata, pending table examples and
the source delivery ZIP. It does not run experimental verification or approve
anything. Receipts record actual outcomes, exact source hashes and CPU/CUDA
limitations in `docs/verification/diverge_v2_phase_b_local.*` and
`PHASE_B_HANDOFF.json`. Temporary files are placed under the project `outputs/`
on D: locally, and tiny model archives are removed after tests.
