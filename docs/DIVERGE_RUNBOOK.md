# DIVERGE execution on Vast

Run from the cloned repository root in the existing Python environment. Do not
create a virtual server/environment. Install requirements once if needed;
runtime never installs packages. The original dataset YAMLs are compatibility
configs. Do not change the numerical source of an existing locked experiment.

```bash
pip install -r requirements.txt
```

Check the actual Torch/CUDA wheel, Blackwell architecture when applicable,
processor dependencies and available hardware:

```bash
python scripts/check_env.py config/diverge_mirage_news.yaml
```

Prepare or safely reuse the same official datasets:

```bash
python scripts/prepare_data.py config/diverge_mirage_news.yaml
```

The pilot action selects six seed-42 runs: Full, static,
conditional gating, independent, matched gating and direct-logit correction.
The current MiRAGeNews YAML selects `execute` after the user's pilot; Health
still selects `pilot`. Check the selected YAML's action before launching a new
registration. Both actions use the same scientific plan and source guards.
Original quality-gate failures
are recorded and do not suppress prespecified comparisons. Data/provenance/
numeric failures still stop execution. Failed runs retain artifacts for diagnosis.

New YAMLs select `geometry.qp_step_policy: backtracking`, identity
`diverge_controlled`, and fresh roots
`outputs/experiments/<dataset>/diverge_controlled/`. Data, pretrained caches,
4/2/6 stage caps, patience 3, losses, thresholds and seeds are unchanged. Previously
completed `diverge/`, `diverge_backtracking/` and `diverge_matching/` runs remain
preserved. Their YAMLs remain in `config/archive/`. Do not update
an active run, delete protocol locks, or resume old weights under a new source.

```bash
python scripts/run.py config/diverge_mirage_news.yaml
```

Use the identical pipeline for Health:

```bash
python scripts/check_env.py config/diverge_mm_health.yaml
```

```bash
python scripts/prepare_data.py config/diverge_mm_health.yaml
```

```bash
python scripts/run.py config/diverge_mm_health.yaml
```

In the selected YAML, `experiments.diverge.action: plan` materializes immutable
protocol, dependencies and effective configurations without training. Changing
only action to `pilot`, `execute` or `summarize` preserves scientific identity.
`execute` selects 45 training runs per benchmark: four main settings on five
seeds, and the other 25 settings once at seed 42. The explicit
`multiseed_variants` list contains Full/static/independent/conditional gating.
Missing this optional list preserves archived all-variants/all-seeds plans.
Completed pilot runs are reused only when source/data/config hashes match.
The configured immutable numerical-source snapshot makes this reuse possible
after a controller/reporter update; source guards themselves remain strict.
S2/T7 and inference S3 reuse those weights; they are not additional training runs.
The rank and utility arms are genuine retrainings. Three extra backbone/regime
settings are also genuine retrainings. No elapsed-time guarantee is inferred from
old GPU logs or another model's epoch speed.

The controlled pilot is **6 curricula / 18 training stages**, each curriculum
with base/evidence/joint caps 4/2/6 and patience 3: at most 72 total epochs before
early stopping. It selects seed 42 only. Full runs first to
provide same-source, same-seed validation displacement evidence. Existing source
guards deliberately require a fresh Full reference; old measured CSVs remain
historical. No new dataset extraction or dependency install is needed if the
existing prepared files/environment pass their normal reuse checks.

After running, inspect `seed_metrics.csv` and `validation_matching_audit.csv` in the report revision
named by `outputs/experiments/diverge_reports/latest.yaml`. For both controls,
check initial fit/status, scale used for training, final status, target, achieved
values and reference checkpoint. A failed
match is retained as measured but does not establish geometry-specific utility.
The receipt remains inside `evaluation/evaluation_manifest.yaml` even after the
control checkpoint is retired.

Both matched arms calibrate before their first joint update, and preserve the
global and validation-loader generator RNG. Resume restores the committed scale
and lifecycle without refitting startup. Epoch history remains JSON and records
scale before/after calibration; checkpoint and evaluation manifests retain the
complete initial/selected receipts. A failed initial match or zero reference
budget cannot substantiate a strict controlled-training claim, even if final
calibration reports `matched`. Failures remain visible and are not score filters.

For mechanism analysis download the entire report revision. In particular:
`evidence_budget_seed_metrics.csv`, `intervention_seed_metrics.csv`,
`curriculum_stage_metrics.csv`, `calibration_seed_metrics.csv`,
`measured_run_metadata.csv`, `consistency_report.json` and `provenance.json`.
The evidence budget controls interpolate frozen geometric output logits under a
validation-fit magnitude; metric weights retain the raw intervention. Test
achieved displacements may differ from Full and are reported without refitting.
Metadata's `summary_metrics_scope` identifies its first-split score fields;
use `seed_metrics.csv` for the OOD split-mean estimand.

The mixed seed policy does not complete five-seed S1 comparisons against
JDE-only/direct-logit/matched gating. These remain exploratory until those
controls are explicitly included in a newly locked multi-seed plan. A complete
45-run inventory is not a guarantee of a complete confirmatory twelve-table suite.

To re-export the historical backtracking pilot with the new matching audit,
without loading weights, training, evaluating or altering old receipts:

```bash
python scripts/generate_paper_tables.py config/archive/diverge_mirage_news_backtracking.yaml
```

It writes a new immutable report revision. Keep the entire revision directory;
copying individual CSVs from different revisions prevents a valid joint analysis.

For the previous three-run matching pilot, the corresponding read-only command is:

```bash
python scripts/generate_paper_tables.py config/archive/diverge_mirage_news_matching.yaml
```

**Storage:** both DIVERGE YAMLs enable `cleanup_checkpoints: true` and
`retention.mode: dependency_aware`. After test CSVs, enabled diagnostics and
stage handoffs are verified, the controller deletes `last.pt`, intermediate
base/evidence checkpoints and the consumed model-only CAR handoff. It preserves
only `best.pt` for `retention.keep_best_variants` (Full, original frozen,
alternative FT and alternative frozen by default), or a run with an unfinished
registered dependent. The complete registered plan, including runs outside the
current pilot, determines dependencies. An ordinary completed baseline retains
its CSVs/provenance and no weights. An incomplete/failed run keeps checkpoints
for resume. Unknown files, datasets, pretrained caches and result tables are not
deleted. Checkpoint removal is file-by-file, never recursive.

Each run has a sealed `checkpoint_retention.json`. Deletion intent is committed
before unlinking, interrupted cleanup is repeatable, and the controller prints
actual reclaimed bytes. Changing retention settings does not change numerical
hyperparameters or authorize loading checkpoints under a different source.
`result_completion.yaml` remains the immutable evidence committed before cleanup;
the separate retirement receipt records current checkpoint presence/retirement.
`training.checkpoint.retain_for_science` continues to protect unmanaged/manual
cleanup; the explicit suite dependency policy authorizes these verified deletions.

### Continue the registered 45-run plan after reporter updates

The main YAMLs configure `experiments.diverge.execution` with immutable Git
revision `636fe17363eaf6c33d98e5d037ef47314ed153f1`, code cache
`outputs/source_snapshots`, and audit subdirectory `execution`. That source has
SHA256 `bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb`,
matching the completed controlled pilot. Runtime uses local Git history only;
it never downloads a model/dataset or installs a dependency for this handoff.

In `/workspace/BMRGA`, update:

```bash
git pull --ff-only
```

Then continue with the same public command:

```bash
python scripts/run.py config/diverge_mirage_news.yaml
```

The controller verifies the snapshot byte-for-byte against Git and against the
existing protocol's source hash. It also verifies the original scientific
configuration, allowing only operational action/reporting/retention/execution
settings to differ. Models, data, engine, solver and non-controller utility code
must remain identical to the pinned checkout. A numerical edit requires an
explicit new-source registration, rather than silently running an older method.

The numerical process imports the actual pinned package. Dataset/output path
resolution stays bound to the original project; source hashing uses the actual
imported code tree. No hash is substituted, checkpoint metadata rewritten or
protocol lock deleted. A completed six-run pilot is verified/reused and the
other 39 registered comparisons execute. All original checkpoint retirement
rules remain active. Each source snapshot is small code only, shared between
invocations; datasets, pretrained caches and output directories are not copied.

After numerical execution exits and releases model memory, its committed report
request is consumed by the current controller's reporter. This avoids a third
concurrent Python process and records separate numerical/controller/reporting
identities. The suite's `execution/<invocation>/` contains both YAML snapshots,
request, numerical result, final result and execution receipt. Interrupted,
numerically failed and report-failed invocations remain distinguishable. A
report failure never invalidates already committed test CSVs.

Health uses the same implementation and pinned numerical revision. Its YAML
currently selects the six-run pilot. No manual checkout switch, virtual
environment, extra CLI argument, protocol rename or dataset preparation is
needed for this source-only continuation. Configurations without the optional
execution block retain their historical exact-source behavior.

### Re-export the completed pilot after the per-seed oracle/role error

The log `DIVERGE registered comparisons: 6/6` followed by
`Validation-only/oracle rows cannot enter ordinary per-seed OOD diagnostics`
indicates a report-construction bug after training, evaluation, CSV commitment
and checkpoint cleanup. Registered `*_budget_matched` score diagnostics were
being confused with validation-only oracle rows. The corrected reporter retains
their explicit diagnostic role and all validation/reference/numerical checks;
actual test oracles remain prohibited.

In `/workspace/BMRGA`, update the reporter:

```bash
git pull --ff-only
```

Then read the existing stores and export the tables, without loading weights,
training, evaluating or fitting another threshold:

```bash
python scripts/generate_paper_tables.py config/diverge_mirage_news.yaml
```

Keep the existing `diverge_controlled` suite and all its receipts. This repair
does not require moving/deleting it or rerunning any of its six comparisons.
Download the complete hash-named report revision printed by the exporter;
`latest.yaml` identifies it. `consistency=incomplete` is expected when only six
of the joint 90 registered benchmark runs exist and other required evidence is
pending; it is not a reason to invent or suppress results.

The reporter's new source hash is recorded separately from every original
training source. This command can read historical-source results without
executing models. For further numerical work, the execution policy above now
supplies the required original checkout automatically. Configurations without
that explicit policy still require their preserved numerical checkout or a new
registered source; no source guard is bypassed.

### Recover the pilot diagnostic `KeyError: source_sha256`

The Full pilot's roadmap diagnostic omitted the selected-stage source and used
a historical mechanism name. The corrected caller passes checkpoint-bound
source/configured identity, and diagnostics validate required provenance before
expensive work. All three pilot diagnostic paths were exercised with two local
validation fixtures and no training.

This specific failure occurs after base training. Its selected base weights
remain valid artifacts of the original source; a new-source run cannot resume
them under the repository's strict source guards. In `/workspace/BMRGA`, update:

```bash
git pull --ff-only
```

Preserve the entire failed suite, including its checkpoints, once:

```bash
mv -T --no-clobber outputs/experiments/mirage_news/diverge_controlled "outputs/experiments/mirage_news/diverge_controlled_diagnostic_failed_$(date +%Y%m%d_%H%M%S)"
```

Then run the corrected six-run pilot from its beginning:

```bash
python scripts/run.py config/diverge_mirage_news.yaml
```

The rename preserves all contents without copying/deleting weights; it does not
alter prepared data, pretrained caches or historical benchmark results. Keep
the old source checkout if investigating or resuming that archived partial run.
Do not remove just the protocol lock or rewrite checkpoint source fields.

### Recover the mixed-seed startup failure at commit 7ee6082

The error `Retention plan must include every registered variant/seed` occurred
because the retirement constructor still expected 145 Cartesian pairs after
the planner switched to the declared 45-run mixed-seed policy. The corrected
constructor accepts both protocols and retains all integrity checks. This
specific invocation stopped before training, after writing its registration.

In `/workspace/BMRGA`, update the source:

```bash
git pull --ff-only
```

Preserve the old-source startup directory once, using a fresh timestamped name:

```bash
mv -T --no-clobber outputs/experiments/mirage_news/diverge_controlled "outputs/experiments/mirage_news/diverge_controlled_startup_failed_$(date +%Y%m%d_%H%M%S)"
```

This renames the directory without deleting its contents. Do not remove just
`protocol.yaml` or bypass source guards. Prepared data and historical experiment
roots are outside this directory and remain available. Then execute:

```bash
python scripts/run.py config/diverge_mirage_news.yaml
```

No dependency reinstall or dataset preparation is needed for the reported
failure: both checks already passed. The corrected command still selects six
seed-42 curricula, not the entire 45-run registration. This recovery is for the
reported pre-training failure; an active/incomplete trained run must retain its
original code/configuration for resume.

To reclaim completed runs without model loading, training or evaluation,
set `experiments.diverge.action: cleanup` in the same YAML, then run:

```bash
python scripts/run.py config/diverge_mirage_news.yaml
```

This reads the original sealed protocol, plan and effective run configurations.
It can verify/clean completed artifacts from an earlier source revision while
preserving their original provenance. It does not migrate their model or resume
unfinished old-source training. An unfinished run still requires its original
code revision; do not update a running process. Set action back to `pilot` or
`execute` for training under a compatible registered source/new namespace.

Generate all twelve tables jointly from both configured benchmark sources:

```bash
python scripts/generate_paper_tables.py config/diverge_mirage_news.yaml
```

The Health YAML invokes the same joint exporter. Table paths are immutable
hash-named revisions under `outputs/experiments/diverge_reports/`, with a
`latest.yaml` pointer. Missing experiments yield explicit pending values and
`consistency=incomplete`. They are not benchmark results. The exporter can read
byte-verified historical-source DIVERGE artifacts without loading their models;
training/resume/evaluation keep strict source guards.

Re-export the original Lipschitz pilot from existing raw artifacts, without
training, downloading models or loading weights:

```bash
python scripts/generate_paper_tables.py config/archive/diverge_mirage_news_lipschitz.yaml
```

Its source list points to both archived YAMLs and original roots. New code cannot
resume old optimizer checkpoints. To clean those completed old runs, set
`action: cleanup` in the archived YAML, then invoke
`python scripts/run.py config/archive/diverge_mirage_news_lipschitz.yaml`.

Download the entire hash-named report directory; `report_index.json` lists the
files. Start with `intervention_seed_metrics.csv`, `solver_seed_metrics.csv`,
`curriculum_stage_metrics.csv`, `calibration_seed_metrics.csv` and
`consistency_report.json`. They expose a pilot before five-seed means exist.
Supporting raw scores use proportions; named `_pp` differences use percentage
points. Missing-cohort means remain NA. Reference failures, missing runs and
dataset-audit gaps have separate counts. Export cannot reconstruct absent raw
predictions or new solver results from summary CSVs alone.

Every public benchmark script takes exactly one YAML argument. Do not append
mode/seed/epoch flags. Edit the corresponding YAML before registration; changes
to scientific settings require a new output namespace. Checkpoint resume is
epoch-boundary within a stage; stage initialization and CAR composition are
documented model-only handoffs, not optimizer resumes.

## Local verification

```bash
python -m unittest discover -s tests -v
```

The dedicated mathematical tests and `tests/fixtures/diverge_cpu.yaml` use small
tensors, injected test-only encoders, at most four train/two validation/two per
test-split records and one epoch. No production YAML can select a synthetic
encoder. Tests delete their temporary datasets/checkpoints/exports. Tiny
randomly initialized RoBERTa/ViT checks establish adapter schemas, not pretrained
performance. The verification log states the actual local package environment;
it is not a CUDA deployment certificate.

## Before manuscript claims

Recover the real manifests, cleaning/overlap audits and checkpoint receipts;
verify actual Health train/validation and all internal roles. Run both real-data
pilots and inspect source identities, finite values, matching receipts, solver
reference qualification, and S4 estimator availability. Complete registered
cohorts without outcome-dependent omissions. Use a new locked confirmation plan
when pilot variance justifies more seeds. Independently reproduce feasible
published competitors on the official OOD/clean-pair protocols; existing
incompatible published scores cannot establish matched superiority.
