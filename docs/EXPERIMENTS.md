# Reproducible experiments

`scripts/experiments.py` turns a dataset YAML into independently trained,
paired-seed experiments. It uses the existing data preparation, training,
validation threshold selection and best-checkpoint test evaluation. Planning
does not download backbones or launch training.

## Current MiRAGeNews continuation: one YAML, 29 active runs

Stop the old running suite with **Ctrl+C** before updating its code. Run the new
controller from the repository root in the existing Vast environment:

```bash
python scripts/experiments.py config/mirage_experiments.yaml
```

The shipped YAML targets `outputs/experiments/mirage_main_v1` and uses this
predeclared allocation:

| Variants | Seeds per variant | Runs |
|---|---|---:|
| `full` | 7, 13, 42, 44, 46 | 5 |
| `static`, `independent`, `conditional_gating` | 7, 13, 42, 44, 46 | 15 |
| `text_only`, `image_only`, `concat_mlp`, `late_fusion`, `cross_attention`, `text_to_vision`, `image_to_text`, `no_preservation`, `no_relation` | 42 | 9 |
| **Total** | | **29** |

These are total planned active runs, including attributable runs already
completed. They are not 29 additional trainings. The full reference retains
the same five seeds as the three selected mechanistic controls. All scientific
settings remain those of `config/mirage_news.yaml`; the controller does not tune
this seed selection using test results.

For a fresh destination, planning materializes exactly 29 independent YAMLs.
For an existing 21- or 39-run suite, `plan.json`, its checksums, existing generated
YAML bytes and existing result identities remain unchanged. A sealed
`plan_extension.json` adds only the 16 missing variant/seed entries: four new
seeds (7, 13, 44 and 46) for each of full, static, independent and conditional
gating. The effective run catalog then contains 37 or 55 entries, respectively;
only **29** are active. Catalog size is not the number of remaining trainings.
Completed seed-42 runs can therefore be reused without relabeling or restarting
them. No existing seed-123/2026 result is deleted or renamed to another seed.

The extension is bound to the base-plan checksum. Its durable
`plan_extension.pending.json` journal retains the intended new configuration
bytes so an interrupted extension can be completed consistently. Existing
ledger records and their base-plan binding are retained. The new sealed
`execution_policy.json` binds the active IDs and retention setting to both base
plan and extension; previous policies remain in `execution_policy_revisions/`.
This separates an appended experiment definition from changes to an already
measured scientific run.
Existing scientific base-config differences are rejected rather than rewriting
old results or their provenance. Extra completed seeds remain in their original
run directories and are listed in `inactive_runs.csv`; their measured rows are
exported to `inactive_summary.csv`. They are not silently counted as part of a
single-seed control's main result.

`config/mirage_experiments.yaml` keeps all controller paths and runtime choices
in YAML. `action: execute` applies the policy, verifies/reclaims completed-run
checkpoints, continues selected runs and updates reports. Optional
`action: configure` applies the policy and completed-run cleanup without starting
training; `action: summarize` reads the existing plan/policy and refreshes its
reports without training or checkpoint deletion. The controller adds no package
requirements and creates no VM or virtual environment.

## Completed-run checkpoint retention

Dataset YAMLs now default to `logging.save_history_csv: false`. The controller
copies this boolean into the sealed execution policy, so it also controls future
runs from an existing plan. Only this declared reporting difference is accepted
between a generated config and the effective saved evaluation config; other
configuration differences still fail. The legacy base-config compatibility check
allows only a true-to-false change of this flag, with every other byte-normalized
setting covered by the original base digest.

New runs therefore export test prediction/confusion CSVs, `summary.csv` and suite
aggregates, without a training-epoch CSV. Checkpoint/threshold selection metadata
remains necessary provenance in test tables. Training history remains inside
checkpoints until their retirement; early stopping, resume, console progress and
text diagnostic logs are unchanged. Completed historical runs keep their exact
saved config and existing history CSV/retention hashes. No historical research
artifacts are removed or rewritten by this reporting change.

With `cleanup_checkpoints: true`, startup examines **all completed original run
entries**, including extra seeds now outside the active policy. Existing run
CSVs and result provenance are validated, and suite-level CSVs/reports are
serialized before reclaiming their weights. Subsequent active runs train and
evaluate normally, serialize their result CSVs and update suite reports before
their completed checkpoints are retired.

Cleanup targets only the completed run's regular `best.pt` and `last.pt` after
verification. It keeps predictions/probabilities and sample IDs, confusion
matrices, `summary.csv`, evaluation/configuration manifests, training history,
logs, runtime/source/data identities and any inference profile. A durable
`checkpoint_retention.json` records the checkpoint identities and preserved
artifact hashes. A partial cleanup can be resumed using that receipt; changed
or missing evidence is an error. Missing checkpoints without an attributable
retention receipt are not treated as successful completion.

Datasets, pretrained caches, inactive partial attempts and arbitrary checkpoint
files outside the explicitly owned completed-run targets are not removed.
No recursive checkpoint deletion is used. Archived results remain usable for
aggregation and paired prediction analysis; the deleted weights cannot support
new model inference or optimizer resume. Re-running the suite verifies archived
evidence and current test fingerprints, then skips completed training rather
than recreating deleted checkpoints. Standalone `train.py` checkpoint saving
remains unchanged.

## Partial attempts, source changes and locks

Same-source interrupted runs use the original epoch-boundary resume checks,
including optimizer/scheduler, RNG, early stopping and source/runtime identity.
`restart_incomplete_after_code_update: true` is an explicit fresh-restart policy
for **selected incomplete** runs whose recorded source hash changed. The whole
old run is preserved by a confined atomic rename into `interrupted_runs/`, with
a durable move receipt, before training from initialization under the same
planned run identity. This does not bypass or relax exact resume validation.
Completed evaluations and retired-checkpoint receipts are never overwritten by
this path; malformed result artifacts still stop execution.

An inactive partial attempt, such as the observed `concat_mlp__seed_123`, is left
in place with its checkpoint. It is outside the new seed selection and is not
resumed or discarded automatically. Preserved interrupted attempts still occupy
disk; their checkpoints are not included in completed-result cleanup.

The suite uses an exclusive `.execution.lock` for configuration/cleanup and
training execution. Stop the old process before updating or continuing. A lock
is not removed automatically merely because it exists. Following a forced
termination, confirm that the recorded process has stopped before deliberately
removing a stale lock. Ordinary Ctrl+C cleanup releases the lock.

## Optional legacy uniform-seed interface

The earlier CLI remains available for separate uniform-seed plans:

```powershell
python scripts/experiments.py plan config/mirage_news.yaml --output outputs/experiments/mirage_main --preset main
python scripts/experiments.py execute outputs/experiments/mirage_main
python scripts/experiments.py summarize outputs/experiments/mirage_main
```

Use `config/mm_health.yaml` or `config/snli_ve.yaml` to create separate suites.
Legacy default seeds are `42 123 2026`; uniform main planning creates 39 runs.
A newly planned suite directory must be fresh; `configs/` holds a distinct YAML
for every variant/seed. `plan.json` hashes the definition and exact YAML bytes.
Changing a generated YAML is refused; create a new plan after changing its base
configuration. All variants share backbone revisions, preprocessing, data,
optimizer and effective batch budget. Actual head sizes and runtime may differ.

## Experiment presets

| Preset | Purpose | Variants |
|---|---|---|
| `main` | Research Tables 4 and 5 | Full; text-only; image-only; concatenation MLP; late fusion; cross-attention; static; independent; text→vision; vision→text; no preservation; no relation; conditional gating |
| `mechanism` | Table 5 and conditional transformation control | Full and the seven geometry controls above |
| `solver` | Table 7 | Full default steps; independently trained static; independently trained 5/10/20/30/50-step models, deduplicated against full |
| `sensitivity` | Table S3 | Full; one-at-a-time grids; trust radius × preservation and rank × prototype interactions |

The legacy uniform main suite contains 39 training runs; the shipped selective
MiRAGeNews controller activates 29. `static` and `no_joint` are
equivalent in the current mathematics; only `static` is included. Conditional
gating uses the geometry head's exact active parameter budget. Other fusion
baselines report their actual head sizes without claiming compute equivalence.
The directional controls pin one modality to its base metric. Independent
optimization does not feed the adapted opposing metric back into either solve.

The sensitivity grids are rank `[8,16,32]`, prototypes `[2,3,5]`, trust radius
`[.20,.45,.80]`, preservation `[0,.10,.30,.60]`, proximal `[.25,.50,1,2]`,
softmin temperature `[.07,.15,.30]`, steps `[5,10,20,30,50]`, relation scale
`[.05,.10,.20]`, and relation regularizer `[0,.02,.05]`. Full and duplicate
configurations are deduplicated. Incompatible grids, such as rank larger than
embedding dimension, fail production validation instead of silently changing
the experiment. Configuration selection must use validation results; these
test tables are for final reporting.

Solver plans enable fixed-input profiling using the base YAML's profile settings
(defaults: batch size 8, five warmup forwards, 20 measured forwards). See the
evaluator's `inference_profile.yaml` for device,
precision, batch size and timing provenance. This profiles model inference on
preprocessed inputs; it excludes loading/tokenization, optimizer and backward.
Keep the same hardware and batch size across methods. CPU GPU-memory fields
remain unavailable. Solver stationarity and classification accuracy are
separate measurements; finite PGD unrolling does not certify an exact solution.

## Selecting work and resuming

```powershell
python scripts/experiments.py plan config/mirage_news.yaml --output outputs/experiments/small --preset main --only full static no_preservation --seeds 42
python scripts/experiments.py execute outputs/experiments/small --only full__seed_42
python scripts/experiments.py execute outputs/experiments/small --continue-on-error
```

`plan --only` selects variant names. `execute --only` selects concrete run IDs
from `plan.json`. Execution is sequential on the current machine. A per-suite
exclusive `.execution.lock` prevents simultaneous writers. Following a process
crash, first confirm the recorded process no longer runs, then remove its stale
lock. `execution.json` records attempts, start/end times and failure messages.
Retries use the normal verified epoch-boundary checkpoint resume contract.
Incomplete evaluation destinations still require a deliberate fresh destination
or artifact repair under the evaluator's exclusive-output policy; they are never
silently deleted. Completed evaluations are skipped only after checking their
configuration, checkpoint identity, validation-only threshold, split coverage
and test fingerprints. Execution rehashes an existing selected checkpoint, or
verifies the authorized retention receipt and saved artifact hashes after its
deletion, and checks current prepared test records/images before reuse; changed
live inputs are refused. Archive-only summarization does not reopen checkpoints
or raw inputs. Once a selective policy is present, `execute --only` must choose
active IDs from that policy.

## Reporting

Summarization writes suite-level `summary.csv` with one row per completed active
run/test split, `aggregate.csv` with seed-level statistics, and `report.json` /
`report.md` with completion counts and measured tables. An active seed-42 run
therefore contributes five measured rows to MiRAGeNews's flat summary, not five
independently trained models. When no run has completed, the flat summary has
headers and no fabricated result rows. Reports use only complete evaluation
artifacts. They do not import document scores or published
baselines. Missing runs remain `TBD`; one measured seed has no sample SD.
Completed counts remain visible even when only part of a suite has finished.
Available-seed means must not be described as complete planned-seed replications.
Expected seed counts follow each variant's active allocation: five for full
and the three selected ablations, one for the other controls. Their one-seed SD
is `TBD`; a paired delta uses only the common seed, rather than comparing a
single-seed score with the full model's five-seed mean. Previously completed
inactive seeds are disclosed in `inactive_runs.csv` and the JSON report, with
their completed per-split measurements preserved in `inactive_summary.csv`.

Every metric is aggregated separately by variant and test split. Classification
scores retain the evaluator's `[0,1]` scale; loss, timing, memory and counts retain
their native units. Sample SD uses `n-1`. `delta_vs_full` is **variant − full**
on exactly the available matched seeds; `paired_seeds` reports its sample count.
This is a paired effect estimate, without a significance claim.

For MiRAGeNews, `ood_mean` averages the four OOD split scores within each seed,
then averages those seed-level values and computes their SD. Repeated real
articles across generator splits are not pooled into an independent-article
confidence interval. Wilson intervals are deliberately not averaged. All runs
must have identical exact test fingerprints before comparison. Binary-only
metrics are excluded from three-class tables. Reported head parameters,
calibration, solver residual and fixed-input profile fields are aggregated when
the evaluator actually provides them; missing measurements remain `TBD`.
Profile aggregation also requires identical recorded hardware, precision, input
shapes, warmup and repetition budgets; mixed devices are refused.
Generic or unknown CPU names cannot establish comparable hardware and are
refused for profile aggregation.
