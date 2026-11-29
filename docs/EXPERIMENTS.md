# Reproducible experiment execution

## Current execution (2026-11-28)

Canonical configs use the discriminative roadmap, shipped at `phase: all`.
The same one-YAML `scripts/run.py` entrypoint performs validation-gated staged
training, 28 registered comparisons, evaluation and retirement. Stages continue automatically as validation gates pass; select an explicit
endpoint or summarize in YAML when needed. No test outcome changes the schedule. The
manual component namespace and generated exact run configs remain separate.
See [DISCRIMINATIVE_PROTOCOL.md](DISCRIMINATIVE_PROTOCOL.md). The catalogs and
continuation policies below describe archived alignment experiments.

The two canonical dataset YAMLs use the same implementation. Run commands from
this repository's root in the existing Vast Python/CUDA container. No additional
VM or virtual environment is created, no installer runs during training, and raw
datasets are not downloaded implicitly. Benchmark entrypoints in scripts/ accept
exactly one YAML argument. The explicit root acquisition utility also supports
`python3 data_unzip.py` without arguments, using config/data_download.yaml.
The settings below are edited in the benchmark YAML; they are
not extra command-line options or separate implementation versions.

## Server preparation and the default execution budget

Run each command separately:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mirage_news.yaml
```

Use `config/mm_health.yaml` in the same commands for MM-Health. Skip explicit
preparation when a matching completed preparation already exists. The workflow
checks its data configuration and clean-protocol audit before reuse; incomplete
or mismatched preparations are rejected rather than overwritten.

The current defaults are `experiments.scientific.action: execute` and
`phase: matched`. `experiments.multiseed_variants` contains only `full`, `static`,
`independent` and `conditional_gating`: each runs seeds `[7,13,42,44,46]`.
The other 21 methods run only `experiments.single_seed: 42`. The total is
`4*5 + 21 = 41` independent trainings per benchmark. The immutable 125-entry
catalog remains available for compatibility; its other 84 entries are inactive.
The maximum 12 epochs remains subject to validation early stopping, patience 3.

An optional `phase: pilot` executes only the 25 seed-42 runs first. Returning to
`matched` adds just 16 trainings, reusing verified completed pilot results.

Default enabled families are `main`, `interventions`, `solver`, `robustness` and
`statistics`. In pilot phase, interventions and solver use Full's seed-42
checkpoint. Robustness has an explicit seed-42 list and eight selected methods.
These post-training families do not add training runs or substitute trained
ablation checkpoints for fixed-checkpoint interventions.

A completed pilot can have `execution_status: complete` while the main family
remains `partial`: the other four registered training seeds are still pending.
Pilot metrics do not acquire a five-seed SD or a valid paired training-seed test.
Paper reporting declares the same four multi-seed methods. S1 compares Full
against static, independent and conditional gating; single-seed controls retain
their observed score with no training-seed SD or paired five-seed claim.

## Validation, planning and execution modes

Edit the existing `experiments.scientific.action` value, then invoke the same
`python scripts/run.py config/<dataset>.yaml` command:

| Action | Behavior |
|---|---|
| `validate` | Validate declared configuration/design without training or a dataset scan |
| `plan` | Materialize immutable configurations and preregistration; no training |
| `dry_run` | Plan and identify missing checkpoint-dependent work; no training |
| `execute` | Execute requested families; verify completed results before reuse |
| `resume` | Resume interrupted training; preserve incomplete post-evaluation output before retry |
| `summarize` | Derive reports from existing evidence without training |

Actions do not change the registered model, dataset or training budget. Changing
only execution phase or family enable flags is distinct from changing the
scientific design. Never edit generated run configurations to accommodate a new
model, dataset split or optimization budget.

If initialization stopped before `plan.json` was published, rerun the same
command. The controller can finish an empty suite or a `configs/` directory
containing only byte-identical generated YAMLs for the current design. It keeps
those files and adds missing configurations before publishing the plan. Every
configuration is validated before publication; generated files are published
atomically without overwriting existing files. A parent-directory initialization
lock prevents simultaneous creators. A lock left by a killed process requires
checking that process before manual removal; it is never expired automatically.

Recovery refuses checkpoints, `runs/`, ledgers, extensions, unknown files,
symlinks and changed/truncated YAMLs. Such files remain untouched: recover the
original plan rather than reconstructing the history of existing results.

## Continue with matched seeds

Set `experiments.scientific.phase: matched` and retain `action: execute` or
`resume`. A programmatic edit in the existing container is:

```bash
python - <<'PY'
from pathlib import Path
import yaml
config_path = Path('config/mirage_news.yaml')
config = yaml.safe_load(config_path.read_text(encoding='utf8'))
config['experiments']['scientific'].update(phase='matched', action='execute')
config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf8')
PY
```

Then run:

```bash
python scripts/run.py config/mirage_news.yaml
```

Use the MM-Health YAML for its independently supervised experiment. The existing
seed-42 results are verified and reused, not retrained. If the pilot completed all
25 methods, matched execution has 16 remaining trainings and 41 active initial
runs. Full is ordered before its controls. Shared unimodal references use the
same training seed and encoder regime as each compared method.

Both `main` and `mechanism` refer to the same fine-tuned catalog. Enabling the
mechanism family does not create a second copy of its independently trained
configurations. Each conventional baseline is genuinely trained; capacity-matched
MLP uses a measured head count rather than copied Concat-MLP scores.

## Optional registered families

Change the existing `experiments.scientific.families.<name>.enabled` flags and
rerun the common command. Disable unrelated families when only one stage is
wanted. Frozen, alternative, sensitivity and confirmatory are disabled by default.

| Family | Scope |
|---|---|
| `frozen` | Independent selected architectures with both pretrained towers frozen; trainable projections/head retained and frozen state audited |
| `alternative` | Independent selected architectures with pinned DeBERTa-v3-small and SigLIP-base; shared projection dimension remains 256 |
| `sensitivity` | Seed-42 OFAT retraining of non-default configurations; Full's actual default run is shared |
| `confirmatory` | Five additional preregistered seeds for Full/eight primary contrasts: 45 extra runs |

Frozen and alternative have separate bases, protocol identities and output
namespaces. Pilot/matched phase selects their requested initial seeds in the same
way as the main family. Sensitivity is always seed 42, not a five-seed study.
Its conceptual-to-active mappings are in `scientific.sensitivity_mapping`.
Preservation strength zero sets the base and confidence-dependent penalties to
zero; `margin_tolerance` targets the active `drift_budget_fraction` in relative
margin units. Structural rank/prototype changes require retraining.

The additional roster is `[101,211,307,401,503]`, registered before its results.
Confirmatory is a separate cohort; complete the initial comparison first. Its 45
new pairs preserve the original 125 run/configuration bytes, producing 170
available entries. Its execution policy activates those 45 extra pairs plus
the 41-run initial allocation, leaving other initial pairs inactive.
New training seeds on an already inspected test set are not
an independent confirmatory test set. Prior test exposure is recorded, and an
independent test set is currently declared unavailable.

## Fixed-checkpoint stages

These commands use retained checkpoints and never silently train missing models:

```bash
python scripts/evaluate_interventions.py config/mirage_news.yaml
```

```bash
python scripts/evaluate_solver.py config/mirage_news.yaml
```

Both accept the MM-Health YAML. Their requested seed scope follows pilot/matched
phase; robustness remains seed 42. Missing plans/checkpoints are explicit blocked
states. The solver sweep uses `[0,5,10,20,30,50,100]` on one checkpoint, with a
separately identified numerical reference. See EVALUATION_PROTOCOL.md for fitting,
threshold locking, diagnostics and profiling scopes.

## Selection, resume and retention

Canonical configurations explicitly set
`training.early_stopping.selection_rule: strict_best`. Every strictly better
validation score selects best.pt, while an independent `min_delta` patience
anchor controls early stopping. Ties retain the earlier best. Threshold and score
remain bound to that checkpoint's exact validation epoch.
Both canonical benchmarks use patience 3 and min_delta 0.0005: three consecutive
epochs without a qualifying patience-anchor improvement trigger early stopping.

Resume restores model, optimizer, scheduler, scaler, epoch, history, patience and
RNG state under the recorded source/runtime/data identity. Floating checkpoint
state and numeric history are checked for NaN/Inf before acceptance, including a
completed-epoch no-op resume. A resumed Full's selected-validation manifest retains
its exact selected configuration; calibration does not confuse it with the
initial resolved configuration when allowed resume/logging/environment controls
have changed.

Scientific suites enable `experiments.cleanup_checkpoints: true` and
`experiments.retention.mode: dependency_aware`. The sealed execution policy
derives its keep list from enabled intervention/solver/robustness families and
validation displacement-calibration dependencies. The current list has 12 best
checkpoints: Full at five initial seeds plus seven other robustness methods at
seed 42. It remains valid when progressing from pilot to matched execution.

After CSV/probability/confusion/validation/research integrity and terminal
training history are checked, `last.pt` is removed. `best.pt` is removed unless
listed as a dependency. Both checkpoints stay during unfinished training.
Needed best checkpoints stay available after post-training analysis, permitting
repeat analysis; disabling cleanup retains all weights. Planning, dry-run,
validation and summarization never delete weights. Startup cleanup includes
previously completed runs and leaves incomplete attempts alone.

Each removal first writes an atomic, hashed intent receipt binding checkpoint
hashes, kept weights, exported files and the saved threshold. Interrupted cleanup
can resume. Completed-run reuse and paper loading verify this receipt when
weights have been retired, instead of retraining or accepting unexplained missing
files. No raw data, pretrained caches, CSVs or JSON history are deleted.
Incomplete old-source attempts are preserved before an explicitly
configured fresh restart; they are not exact optimizer resumes under new code.

Scientific design/registration, generated run files, data locks and evidence
inventories are immutable. Failures remain recorded and re-raised. A changed
scientific model/protocol requires a fresh registered namespace: update
`scientific.root_dir` together with its declared design, registration and
training/test/all-data lock paths. Executable source changes require the same
unless they exactly match the approved terminal-run evaluation repair below.
That exception does not authorize continuing partial training across code changes
or mixing old completed training with newly trained seeds under changed model or
training code.

## Recover the conventional-head evaluation failure

The 2026-11-24 repair fixes research capture of absent unimodal logits. After
pulling it into the existing server checkout, run the same canonical YAML:

```bash
git pull
```

```bash
python scripts/run.py config/mirage_news.yaml
```

Use `config/mm_health.yaml` for that benchmark. Keep the existing prepared data,
environment, generated run files, checkpoints and history; this repair requires
no preparation, package installation or checkpoint deletion.

The common command verifies the exact reviewed file hashes in
`config/evaluation_recovery.yaml` against pinned releases `6ac4c36`, `00ffee0`,
`8a62dbe`, `5c4f5eb` or `667211a`, with all other
protected training/model/data code, scripts and requirements unchanged. Only
verified terminal training is reused. Its retained `last.pt`, selected `best.pt`,
history/counters, threshold association and training environment record must
agree. Recovery preserves an incomplete evaluation directory, records a receipt
and reevaluates with the saved validation threshold without training or rewriting
training artifacts. Completed evaluation evidence retains its ordinary reuse
checks. Unknown terminal source identities are rejected instead of restarted;
partial training still follows strict resume rules. See
[EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) for the pinned exception.

The displacement-matched gate applies the same pinned-source proof to its Full
validation reference. Full can therefore remain trained under a reviewed earlier
release while the control runs under the current orchestration repair. The fit
records both source identities; dataset/seed/backbone/budget/validation/hash
checks remain strict. A source exception never retunes the Full threshold or
rewrites its saved artifacts. After pulling a repair, rerun the same benchmark
command; completed Full results are reused, while the existing source policy
can preserve and restart a failed partial control.

## Generate the twelve paper tables

With the canonical `paper_reporting` settings, the enabled final `statistics`
family runs the normalized paper-table exporter automatically. The standalone
entrypoint below provides an explicit refresh of the same derived report without
training or rerunning inference:

```bash
python scripts/generate_paper_tables.py config/mirage_news.yaml
```

The `paper_reporting.source_configs` list declares both benchmark sources, so
using either canonical YAML reads the same two-dataset report design. It loads
verified normalized evidence, recomputes metrics from probabilities, performs
scope-aware cross-table checks and exports to `paper_reporting.output_dir`
(default `outputs/paper_tables/`):

- `Table_01.csv` through `Table_08.csv` and `Table_S1.csv` through `Table_S4.csv`.
- Academic three-line `tables.tex` and `tables.docx`.
- `consistency_report.json` and `provenance.json`.

CSV calculations retain full precision. Mean plus sample SD is rendered only
when the corresponding training seeds exist. Missing experiments remain explicit
incomplete statuses. `require_complete: false` permits an incomplete report;
setting it to true requires complete consistent evidence. Identical evidence
reuses verified exports. With `refresh_derived: true`, changed evidence under the
same report design preserves previous owned exports in revisions before a new
publication; run results and checkpoints are never modified.

Published reference rows remain externally attributed under their own reporting
protocol. Historical symmetric results are not renamed as the revised mechanism.
`config/research_objectives.yaml` is a separate development reference and is not
an input to training, metrics, selection, significance or paper-table generation.

## Local verification and archived controllers

A local full regression command is:

```bash
python -B -m unittest discover -s tests -v
```

The connected fixture smoke can be selected separately:

```bash
python -B -m unittest discover -s tests -p test_pipeline_integration.py -v
```

The fixture uses test-only towers and tiny data; it does not validate real
pretrained encoders or measure benchmark performance. Do not launch full server
experiments merely to verify installation on the limited local machine.

`config/archive/*_symmetric.yaml` and the legacy controller remain available for
reproducing archived studies. A legacy controller still uses a single YAML:

```bash
python scripts/experiments.py config/mirage_experiments.yaml
```

Its historical seed/retirement policy is not the policy of the current scientific
suites. No old multi-argument `plan/execute/summarize` CLI is required. Actual
verification outcomes and unresolved scientific gates are recorded in STATUS.md.
