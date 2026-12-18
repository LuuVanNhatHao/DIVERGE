# Resume preparation after Ctrl+C

The completed role/group manifests are saved before the cross-split membership
comparison. Interrupting that later comparison does not delete prepared data,
frozen roles, completed runs or checkpoints. Do not remove the output namespace.

The CPU runtime patch adds visible progress and spawned comparison workers
(capped at 16 and the available CPU/cgroup quota). It preserves the original
candidate order, the cap before filtering, image-Hamming threshold, normalized
text direction, `autojunk=False`, ratio threshold, exact/near findings order and
coverage counters. Length and character-count upper bounds only reject pairs
whose full SequenceMatcher ratio cannot reach the unchanged threshold.

Completed role allocations are reused only after settings, sample order, labels,
pair fingerprints, normalized text, canonical group IDs, class coverage, group
separation and counts are verified. The original deterministic development/audit
subdivision is reconstructed and checked against its immutable existing file.
This avoids repeating the completed slow train-group search in later train and
evaluation commands. A changed input or policy fails rather than silently
rebuilding a different partition.

The cross-split audit checkpoints completed pair chunks every five seconds and
on interruption. Cache context binds the actual input records, settings, ordered
candidate tasks and exact implementation. No dataset text is copied into this
cache. Only unfinished matching chunks run again after a later interruption.

## Vast commands

After the interrupted terminal has returned to a shell prompt, run:

```bash
git pull origin main &&
python tools/diverge_external_recover.py config/diverge_external_recover.yaml
```

This command takes the exclusive cohort writer lock. It reuses the completed
train-role cache and finishes the pending overlap audit when registration is
missing. It preserves a registration that already exists, repairing only a
missing approval template when needed. No training or test inference is launched.

After recovery completes successfully, approve the exact training registry and
continue the original workflow:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/approve_training.yaml &&
python tools/diverge_external.py outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_v1/approve_training.yaml &&
python tools/diverge_external.py config/diverge_external_jobs/run_training.yaml
```

The `&&` separators stop this chain on an error. A material-overlap failure is
still a real gate failure; the runtime patch never removes samples or loosens
the audit. Review its `membership/overlap.csv` rather than bypassing it.

If recovery reports `training_already_approved: true`, that consent is preserved;
the original `run_training.yaml` can be resumed directly. The original separate
official-test approval remains mandatory. See the main execution runbook for
test/report/export commands and receipt-backed bundle retirement.

## Exact source continuation, without rewriting completed experiments

For an existing registration made with commit `0c7ecd2`, recovery writes an
explicit continuation receipt for only the published CPU/runtime delta described
by `docs/verification/diverge_external_audit_patch.json`. The four permitted
file changes are the new audit runtime module, external data plumbing, strict
continuation validation and export of that provenance. Training/model/solver,
experiment YAMLs, matching thresholds, seeds, calibration and statistical rules
remain unchanged. Unexpected source changes fail closed.

The old registration, approvals, role/audit hashes and model bindings are never
rewritten. Further commands accept the old source only with its exact descriptor
and registration/config/role/audit-bound continuation receipt. Results exports
include both that receipt and the original/current source inventories. A new
registration made after recovery binds the new runtime source normally.

## Bounded verification

```bash
python tools/verify_external_audit_local.py config/diverge_external_audit_local.yaml
```

Eight tests use at most six synthetic records, two actual CPU worker processes,
zero real dataset samples, zero pretrained weights and zero optimizer updates.
They compare complete results with the authentic pre-patch source, including
threshold/cap variations and asymmetric text order; verify checkpoint reuse,
input-change rejection, role-cache invariants, strict continuation scope and
results-only provenance export. Full real-corpus execution remains on Vast.

## If preparation stops on material overlap

Do not approve training or remove rows to bypass the gate. The number printed
by `Serialize v2 overlap.csv` counts finding rows, not unique pairs or samples.
One pair can be found by text, image, source ID and near-duplicate checks.
The existing clean-exact-pairs preparation removes only its declared exact
text/image-pair overlaps; it does not guarantee separate text or image disjointness.

Summarize the completed audit without repeating image/text comparisons:

```bash
git pull origin main &&
python tools/diverge_external_overlap.py config/diverge_external_overlap.yaml
```

This reads only `membership/audit.json`, `inputs.json` and `overlap.csv`, verifies
their sealed input bindings and exact witnesses, and exports digest-bound
`summary.json` plus one-row-per-pair `pairs.csv` under `membership_review/<sha>/`.
It reports finding kinds, unique affected samples, split combinations and whether
the saved normalized text, decoded images or source IDs coincide. It opens no
image, dataset text, labels, model or predictions, and grants no training consent.

Send the printed summary for review. Shared image or text alone is not proof of
an identical multimodal pair; actual findings still require review under the
unchanged registered acceptance rules. The diagnosis does not resolve overlap,
authorize exclusions or turn a failed audit into a passed audit.

For the completed 3,200-finding MM-Health audit, the prospective reviewed
membership-view workflow is documented in
[DIVERGE_MM_HEALTH_MEMBERSHIP_RESOLUTION.md](DIVERGE_MM_HEALTH_MEMBERSHIP_RESOLUTION.md).
It keeps every original test ID and requires an exact exclusion consent and
fresh passing audit in a separate namespace before the fixed 50-model cohort.
