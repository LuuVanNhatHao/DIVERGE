# DIVERGE v1 core validation on Vast.ai

Authority: [DIVERGE_CORE_MECHANISM_VALIDATION.md](../DIVERGE_CORE_MECHANISM_VALIDATION.md).
This is a seven-configuration, five-seed **exploratory follow-up pilot** on an
already inspected benchmark. It is not DIVERGE v2, an untouched confirmatory
experiment, or the old 45-run twelve-table suite.

## Deployment and environment

Implementation branch: `diverge/v1-core-validation`, based on
`31f12084047c4b94d9f46aee7bbe09a6cadad660`. The branch was published after the
researcher's explicit push instruction. Fetch its latest commit on Vast.
The agent does not start cloud work. Do not stage the
pre-existing deletion of `outputs/.gitkeep` with a blanket `git add -u`.

After the implementation branch has been published, use the existing Vast
Python environment and clone/project directory. `/workspace/BMRGA` is an
example, not an assumed universal mount point:

```bash
cd /workspace/BMRGA
```

```bash
git fetch origin
```

For a newly fetched branch:

```bash
git switch --track origin/diverge/v1-core-validation
```

If it already exists locally, use `git switch diverge/v1-core-validation`, then
`git pull --ff-only`. Do not switch source while another experiment is running.
All existing benchmark scripts keep their single-YAML contract. The new tool
requires an explicit action and one cohort YAML; there is no default execute.

Check packages, actual GPU/driver/CUDA capability, BF16 and Blackwell support:

```bash
python scripts/check_env.py config/diverge_mirage_news.yaml
```

Install `requirements.txt` once in the existing environment only if the check
identifies missing/incompatible packages. Use a CUDA-enabled Torch wheel suited
to the actual Vast image; do not replace it with a CPU build. Runtime never
installs packages. Local fixture tests do not certify real encoders or CUDA.

## Required immutable source and data

The actual Git object must be available:

```bash
git cat-file -e '636fe17363eaf6c33d98e5d037ef47314ed153f1^{commit}'
```

Its numerical inventory must hash to
`bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb`.
The tool independently materializes/verifies the Git bytes and imports that
package in a fresh process. No hash is substituted and no checkpoint metadata
is rewritten. If the Git object is missing, fetch the original repository's
history. A shallow clone may require `git fetch --unshallow origin`; a complete
clone can fetch the explicit revision with `git fetch origin 636fe17363eaf6c33d98e5d037ef47314ed153f1`.
If the object remains unavailable, execution stays blocked. A report ZIP cannot
replace the source or the raw run store.

The reference YAML supplies every numerical setting and production data/cache
path. Defaults are `data/Mirage-news`, its `prepared/` child, and
`outputs/pretrained_cache`. Keep official 10,000 train, 2,500 validation and
500 examples in each of the five named tests. Production sample limits remain
null. All five test memberships and real=0/fake=1 are preserved.

On Vast only, safely prepare/reuse the official manifests if necessary:

```bash
python scripts/prepare_data.py config/diverge_mirage_news.yaml
```

The core preflight itself never extracts a benchmark or loads encoders. It
verifies existing preparation provenance, decodes images, checks official
counts/duplicates, computes fingerprints and invokes the original grouped
train-role allocator. Its data, partition and split locks live under the new
cohort root. Source-level isolation remains uncertified because the original
protocol does not reject cross-split source IDs. Known official test-pair
overlap exceptions remain in force.

## Recover candidate historical evidence

If available, restore the **entire original** store at its original configured
location, normally:

```text
outputs/experiments/mirage_news/diverge_controlled/
  protocol.yaml
  plan.yaml
  configs/<variant>__seed_42.yaml
  all_splits_lock.yaml
  train_validation_lock.yaml
  train_partition.yaml
  test_lock__<split>.yaml
  runs/<variant>__seed_42/
```

Each candidate run needs its committed result receipt, all inventoried raw
predictions/diagnostics, evaluation/configuration manifests, stage receipts,
history, selected validation predictions/manifest and any retirement receipt.
Restoring only CSV report exports is insufficient. Retained selected weights
are hash-verified; retired weights need valid retirement evidence and cannot
be used for new inference. Do not copy historical results into the new run root.

Historical fields/paths remain unchanged. If their absolute configured paths
differ on a replacement server, mount/restore the original configured location
or use the independent-new-run fallback. The tool does not rewrite old paths,
receipts or fingerprints to force compatibility.

At most six seed-42 runs can qualify. Full/direct-logit/matched gating are reused
as one coherent physical-reference group. If any of those three cannot qualify,
all three are independently rerun under the new protocol. This preserves the
frozen calibrator's same-seed/source/protocol checks. Static, Independent and
Conditional gating can qualify independently. JDE-only is always a real,
independently trained core variant, never a Full inference intervention.

## Plan, preflight, execute and resume

```bash
python tools/core_validation.py plan config/diverge_core_validation.yaml
```

This writes `core_plan.json`, a separate `protocol.yaml` and 35 immutable
effective YAMLs in the new namespace. It dispatches no training. The retained
full catalog has 57 entries, of which 22 are inactive; stock all-plan execute
is never called. Plan-time source requirements are declarations, not a passed
production preflight.

```bash
python tools/core_validation.py preflight config/diverge_core_validation.yaml
```

Preflight verifies actual pinned imports and all 35 generated configs,
production dependencies/CUDA, prepared data/roles/split locks, candidate raw
evidence and disk. It seals the deterministic evidence-origin mapping before
execution. Read the exact counts and rejection reasons in `preflight.json` and
`evidence_origins.json`. No origin is chosen by score. A successful first
preflight reports **35 = verified reuse + pending new**, with no overlap.
After resumed work it additionally reports verified new completions.

- Six eligible historical origins: 29 new curricula, at most 348 stage epochs.
- No eligible origins: 35 new curricula, at most 420 stage epochs.
- Other counts are possible after dependency closure or partial reuse.
- A source/data/environment/storage failure is `BLOCKED`, with a nonzero CLI
  exit status. It does not certify production readiness.

Only the researcher runs this full-scale command on Vast:

```bash
python tools/core_validation.py execute config/diverge_core_validation.yaml
```

It requires a successful explicit preflight, then rechecks the actual source,
environment, data and selected origins. Execution is sequential on one GPU.
Full precedes both same-seed matched controls. Base/evidence/joint caps remain
4/2/6; patience is 3; validation chooses checkpoints, thresholds and matching.
Quality heuristics are report-only; poor scientific scores do not skip arms.
Runtime/provenance/numerical errors preserve artifacts and stop by default.

After an interruption, use **the same execute command**. Existing trainer
semantics resume compatible epoch-boundary state. Complete evidence is verified
and skipped. Complete training with interrupted evaluation uses the existing
non-overwriting evaluation archive/recovery flow. A report error does not
invalidate committed results or authorize retraining them.

Any new source/config/data incompatibility is a blocker, not permission to
silently restart. Preserve the failing run and inspect its error. Restore its
correct source/data/environment or register a separately identified new cohort;
do not delete just the lock or edit checkpoint fields.

## Storage and logs

The default keeps selected `best.pt` for the five Full runs, including all
same-seed matching references and future Full interventions. Other selected
best checkpoints retire only after test serialization, committed core audit
and dependency verification. Additional inference on retired control weights
requires an independent rerun; the complete raw results remain usable.
After raw evidence and independent numerical checks are committed, the pinned
retention manager removes only registered NEW `last.pt`, consumed base/evidence
checkpoints and CAR handoffs, file by file. Logs, histories, configs, validation
evidence, test predictions and diagnostics remain. Original historical files,
unknown files, prepared data and pretrained caches are never cleanup targets.
Interrupted deletion uses the original sealed retirement/recovery contract.
After a new run, cleanup verifies that run and its dependencies using the
original `after_run` primitive. A full sweep occurs on startup/resume, avoiding
quadratic rehashing of all retained multi-GB weights during normal execution.

The YAML sets a 24 GiB free-space floor, checked before each new curriculum.
If verified selected checkpoints are available, preflight also estimates all
pending retained best files using the largest observed checkpoint size plus
that working-space floor, and blocks an estimated capacity shortfall. The
pending retained count follows the active YAML policy, not all pending arms.
Without
comparable checkpoint files it reports the total estimate as unknown. These
are measured-size planning estimates, not guarantees. Keeping 35 best
checkpoints can require substantial additional disk. Extend the volume before
the floor is reached. An alternative explicit best-retention roster must be
declared explicitly in YAML; Full retention is mandatory. Neither runtime nor
GPU-hour estimates are inferred from synthetic fixtures.

Only `storage.minimum_free_gib` and `storage.keep_best_variants` may change
after core registration. Registration verifies the original protocol, all 35
effective configs and every other plan field, then keeps the original
`core_plan.json` byte-for-byte. It seals the active storage policy separately
in `storage_policy.json` and `storage_policy_revisions/<sha256>.json`. Preflight
and numerical-job authorization bind the active policy hash. The raw report
provenance includes these policy records. This does not alter an experiment's
source, hyperparameters, seed roster, threshold, results or evidence origins.

For an older run stopped at `Measured-checkpoint storage estimate exceeds
current disk`, pull the updated branch and preserve the whole existing cohort.
The old default attempted to retain all 35 best checkpoints; the updated
default retains five Full best checkpoints. Run:

```bash
git pull --ff-only
```

```bash
python tools/core_validation.py preflight config/diverge_core_validation.yaml
```

```bash
python tools/core_validation.py execute config/diverge_core_validation.yaml
```

Verified completed runs are skipped. After only Full seed 7 completed,
preflight should show 1 completed and 34 pending, with four future retained
Full checkpoints in the storage forecast. Existing training/data/role locks
remain in place. The new log prints actual free GiB, observed checkpoint size,
pending retained count and required reserve. A real capacity shortfall still
blocks before the next curriculum; extend the volume if necessary. Increasing
retention cannot recreate a best checkpoint that was already retired.

Inspect:

- `core_state.json`: last known per-run state and failure/dependency reason.
- `storage_policy.json` and `storage_policy_revisions/`: active operational
  retention policy and immutable policy history, separate from scientific locks.
- `source_execution/<invocation>/`: request, actual pinned catalog, source IDs,
  execution receipt, numerical result and `console.log`. The parent tees raw
  stdout/stderr to that log and the terminal, preserving tqdm and the direct
  sklearn reports without changing the frozen trainer.
- `runs/<run_id>/training.log`, `history.json`, stage subdirectories,
  `validation_predictions.manifest.yaml` and `evaluation/evaluation.log`.
- `runs/<run_id>/core_verification.json`, `result_completion.yaml` and
  `checkpoint_retention.json`.

An OS advisory lock prevents concurrent cohort writers. Its `.writer.lock`
file intentionally survives process exit; the OS releases ownership on exit.
Do not remove the file to bypass a live writer.

## Summarize and download

```bash
python tools/core_validation.py summarize config/diverge_core_validation.yaml
```

This loads no model, fits no threshold/scale, starts no training, and does not
modify source runs. It exports an immutable hash-named report and an atomic
`outputs/experiments/diverge_core_validation_reports/latest.yaml` pointer.
It works with an incomplete cohort after plan/preflight/training interruption.
Checksum/provenance failures remain errors, not manufactured missing scores.

Download the entire revision directory, plus the cohort plan, preflight,
evidence-origin and state records. Primary artifacts are:
`core_run_inventory.csv` (35 keys), `core_seed_metrics.csv`,
`core_main_results.csv` (seven rows), `core_paired_effects.csv` (six contrasts),
`core_domain_metrics.csv`, `core_matching_audit.csv` (ten seed/control rows),
`core_mechanism_diagnostics.csv`, `core_run_metadata.csv`, `core_predictions.csv`,
`core_curriculum_stages.csv`, `core_claim_status.csv`,
`core_calibration_seed_metrics.csv`, `core_grouped_sample_effects.csv`,
`core_consistency_report.json`, `core_statistical_plan.json`,
`core_provenance.json`, `core_tables.md`, and `report_index.json`.

Machine scores use proportions; `_pp` fields use percentage points. Main mean,
sample SD, median and extrema remain NA until all five seeds are available.
The primary MF1 is a mean of four OOD split MF1s; generator/pooled metrics are
separate. Six paired t comparisons are exploratory; Holm requires all six
eligible p-values. Exact two-sided sign flips at n=5 cannot give p<.05. Failed
matching remains measured but unqualified, never dropped from the family.
The original two-benchmark statistical family and twelve-table reports stay
unchanged and may remain incomplete.

Conditional group bootstrap records reuse the existing JDE/direct-logit/matched
gating diagnostic support. Their intervals condition on each fitted model pair,
not training variability; they are separate from the complete six-contrast seed
family. Preflight revisions are retained under `preflight_revisions/`.

## Safe local verification

```bash
python tools/core_validation.py smoke config/diverge_core_validation.yaml
```

This invokes only the dedicated CPU unittest harness: four synthetic train
samples, two validation/two per test split, batch two, one epoch per tiny stage,
and a hard limit of ten total optimizer updates across Full and a matched
control. Test-only encoders/processors are injected at the existing boundary.
Temporary datasets, checkpoints and predictions are deleted. Synthetic evidence
is rejected by measured core reporting. This is not pretrained/CUDA validation.

For source/registry/report checks without training:

```bash
python -B -m unittest discover -s tests -p 'test_diverge_core_cohort.py' -v
```

```bash
python -B -m unittest discover -s tests -p 'test_diverge_core_source.py' -v
```

See the test receipt and audit for actual executed checks and limitations.
