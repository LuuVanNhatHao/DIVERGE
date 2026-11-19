# Reproducible experiments

`scripts/experiments.py` turns a dataset YAML into independently trained,
paired-seed experiments. It uses the existing data preparation, training,
validation threshold selection and best-checkpoint test evaluation. Planning
does not download backbones or launch training.

```powershell
python scripts/experiments.py plan config/mirage_news.yaml --output outputs/experiments/mirage_main --preset main
python scripts/experiments.py execute outputs/experiments/mirage_main
python scripts/experiments.py summarize outputs/experiments/mirage_main
```

Use `config/mm_health.yaml` or `config/snli_ve.yaml` to create separate suites.
Default seeds are `42 123 2026`. Every suite directory must be fresh; a plan
materializes complete YAMLs under `configs/`, with a distinct run directory for
every variant/seed. `plan.json` hashes the definition and exact YAML bytes.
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

The default main suite contains 39 training runs. `static` and `no_joint` are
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
and test fingerprints. Execution also rehashes the selected checkpoint and
current prepared test records/images before reuse; changed live inputs are
refused. Archive-only summarization does not reopen checkpoints or raw inputs.

## Reporting

Summarization writes `aggregate.csv`, `report.json` and `report.md` using only
complete evaluation artifacts. It does not import document scores or published
baselines. Missing runs remain `TBD`; one measured seed has no sample SD.
Completed counts remain visible even when only part of a suite has finished.
Available-seed means must not be described as complete three-seed replications.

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
