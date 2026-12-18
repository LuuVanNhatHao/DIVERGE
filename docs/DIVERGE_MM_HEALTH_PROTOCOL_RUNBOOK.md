# Locked PR and prospective MM-Health protocol

This handoff ends development refinement and prepares a concrete external study.
It does not launch training, authorize test inference or claim a completed Phase C.
The researcher declared on 2026-12-18: “Chưa xem kết quả test MM-Health; dùng benchmark này”.
That declaration is recorded. Actual data membership, source grouping and execution
qualification remain pending; untouched eligibility is not inferred from a config.

## Preserved recipe and source

The reviewed native candidate is PR: vision recipient, anchor objective, directed
utility, coupling off, ten solver steps, original J1 joint curriculum. Its request
is `848f84fa5cf950b38fc0c28fe9439175796d30919e9a592ab3a606390757a937`.
The request uses selection only and the registered 0.20-pp incumbent margin.
Neither the audit score nor failed matching is a reason to change the candidate.

The original closure CLI performs the real immutable recipe lock on Vast. The
new approval YAML is outside the closure source inventory; old code/config/job
bytes, historical experiments and source-bound receipts stay unchanged.
Running `freeze_pr.yaml` is the researcher's explicit acceptance of this reviewed
request, with `accept: true`; the command only locks the native candidate.
It preserves all failed matching cases and does not confer Phase C permission.

## Proposed external cohort

The original mandatory external roster is seven arms × five seeds = 35 models:
PR, V1_INDEPENDENT, STATIC, EVIDENCE_ONLY, AFFINE, LOCAL, DIRECT_LOGIT.
Keeping FIXED, SCALAR and GATE from the completed A/B adds 15 models.
The concrete proposal is therefore **50 fresh models** on MM-Health,
with seeds `[7,13,42,44,46]`. No MiRAGeNews weights are reused.

DIRECT_LOGIT is the existing MLP on the full control features. SCALAR is the
existing smaller-input MLP on base margin and modality disagreement. They are
different controls; dropping DIRECT_LOGIT by calling SCALAR an alias would weaken
the original required roster. This is a budget proposal for review, not permission
to execute fifty jobs, and not another architecture or solver grid.

Original binary contract: `clean_exact_pairs_v1`, original image/text variants,
raw 0→unreliable and raw 1→reliable; internal positive index 1=unreliable.
Keep cleaning exclusions, original source grouping and cross-split rejection.
The candidate training schedule, losses, thresholds policy and ten-step inference
are inherited. Auxiliary fitting, checkpoint selection and threshold/magnitude
fits use MM-Health official train roles only. Official validation is a diagnostic;
test never selects the recipe, threshold, amplitudes, seed roster or checkpoint.
Target-benchmark retraining is not zero-shot transfer.

Primary outcome is clean official test MF1. The six original controls form the
primary contrast family; FIXED/SCALAR/GATE form the secondary family. Keep the
original alpha, paired-seed uncertainty, exact two-sided sensitivity and Holm
families. Five seeds cannot obtain exact two-sided p<0.05 (minimum 0.0625).
Do not change tails, pool views as replicates, claim equivalence from nonsignificance
or add seeds after seeing test outcomes. No minimum winning F1 is manufactured.

The A/B 10/20 matching result stays in the parent limits. Fresh matching on
MM-Health development must use the same tolerances and scopes; unsuccessful
matches stay visible and cannot support strict matched superiority. Native tests
and matched-claim eligibility remain separate. Scalar/direct-logit controls match
logit magnitude only and are not declared latent-recipient or capacity matched.

## Exact commands on Vast

Run from `/workspace/DIVERGE`, with the same environment used to complete A/B:

```bash
git pull origin main

# 1. Explicitly approve/lock this one reviewed native PR request. No retraining.
python tools/diverge_closure.py config/diverge_confirmatory_jobs/freeze_pr.yaml

# 2. Read-only external roster and budget proposal. No data/model loading.
python tools/diverge_confirmatory.py config/diverge_confirmatory_jobs/plan.yaml

# 3. Validate the real PR lock and reviewed A/B metadata/source; create the draft.
python tools/diverge_confirmatory.py config/diverge_confirmatory_jobs/prepare_protocol.yaml

# 4. Check that the proposal, parent locks/source and exported metadata agree.
python tools/diverge_confirmatory.py config/diverge_confirmatory_jobs/verify_protocol.yaml

# 5. Export only the protocol and small parent provenance, without checkpoints.
python tools/diverge_confirmatory.py config/diverge_confirmatory_jobs/export_protocol.yaml
```

All five Python commands can be repeated. The recipe lock and protocol records are
immutable: a changed source, request, configuration or qualification count stops
the command, rather than overwriting previous scientific records.

Do not repeat `run_A`, `run_B` or old development/core training commands.
No additional package install, pretrained cache download or data preparation is
needed for these metadata-only commands. Existing inference bundles needed by the
original lock verification must still be present; do not retire them before lock.
If any original source/bundle is absent, restore it rather than bypassing a check.

The existing complete A/B results export can optionally be refreshed after lock:

```bash
python tools/diverge_closure.py config/diverge_closure_jobs/export_AB.yaml
```

The new protocol-only ZIP is the smaller handoff for reviewing the next design.
Both export commands operate on Vast; full A/B export verification is not run locally.

## Artifacts to review/download

Real native recipe lock:

```text
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/geometric_value_ab_v1/recipe_lock.json
```

External protocol directory:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_confirmatory_protocol_v1/
```

This contains `protocol.md`, `protocol_draft.json`, `preparation_receipt.json`,
small parent provenance and the results-only handoff:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_confirmatory_protocol_v1/exports/mm_health_protocol_only.zip
```

The ZIP explicitly excludes weights, optimizer states, raw predictions and
training directories. It contains no experimental performance from MM-Health.

## Gates still required before Phase C execution

1. Review and lock the concrete external design and fifty-model budget.
2. Verify real prepared MM-Health schema, label mapping and cleaning provenance.
3. Audit source/pair/group overlap and freeze the train role allocation.
4. Validate the separate MM-Health training/evaluation controller, source bindings,
   numerical environment, existing pinned encoder cache and actual disk policy.
5. Approve fresh target-benchmark training; verify each bundle, parity, selected
   checkpoint, auxiliary fits and thresholds before test access.
6. Run target-benchmark FP64 references and magnitude matching on development.
7. Obtain separate explicit test authorization binding the eligible snapshots.
8. Execute locked test evaluation, verify raw outputs and export results only.

The new CLI deliberately exposes only plan/prepare/verify/export. It is **not a
Phase C training/evaluation controller**. No nonexistent `train_C.yaml` or test
command is advertised. The pending experiment controller and real remote gates
must be completed before a Phase C execution runbook is issued.

Retire optimizer-bearing best/last only after a verified inference-bundle handoff.
Keep bundles needed by matching, evaluation, diagnostics or a dependent run until
those outputs are verified. Preserve all small scientific evidence. Any bundle
retirement after final reporting requires a concrete receipt; no automatic cleanup
of historical directories is added by this protocol-preparation change.

## Bounded local evidence

```bash
python tools/verify_confirmatory_local.py config/diverge_confirmatory_local.yaml
```

Twelve metadata-only tests cover the immutable lifecycle, missing locks, source
tampering, matching limits, the distinct score controls, label/pair contract,
namespace confinement and metadata-only export. Zero real samples, pretrained
weights, numerical replays or optimizer steps. See
`docs/verification/diverge_confirmatory_local.json` and `.txt`.

`LOCAL_PROTOCOL_PREPARATION_READY` concerns this preparation tool only.
`REMOTE_EXPERIMENT_VERIFIED`, test authorization and actual Phase C execution
remain false/pending. Completed A/B results are preserved and are not restarted.
