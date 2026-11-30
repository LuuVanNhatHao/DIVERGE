# DIVERGE execution on Vast

Run from the cloned repository root in the existing Python environment. Do not
create a virtual server/environment. Install requirements once if needed;
runtime never installs packages. The original dataset YAMLs are compatibility
configs; do not point the new source at old locked experiment roots.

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

The default action is a three-run, seed-42 repair pilot: Full, matched gating,
and direct-logit correction. Original quality-gate failures
are recorded and do not suppress prespecified comparisons. Data/provenance/
numeric failures still stop execution. Failed runs retain artifacts for diagnosis.

New YAMLs select `geometry.qp_step_policy: backtracking`, identity
`diverge_matching`, and fresh roots
`outputs/experiments/<dataset>/diverge_matching/`. Data, pretrained caches,
4/2/6 stage caps, patience 3, losses, thresholds and seeds are unchanged. Previously
completed `diverge/` and `diverge_backtracking/` runs remain preserved. The latter
are measurements of the same solver but historical matching logic. Do not update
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
`execute` selects 145 training runs per benchmark: all 29 settings on five seeds.
Completed pilot runs are reused only when source/data/config hashes match.
S2/T7 and inference S3 reuse those weights; they are not additional training runs.
The rank and utility arms are genuine retrainings. Three extra backbone/regime
settings are also genuine retrainings. No elapsed-time guarantee is inferred from
old GPU logs or another model's epoch speed.

The repair pilot is **3 independent curricula**, each with base/evidence/joint
caps 4/2/6 and patience 3; it is not 145 runs or five seeds. Full runs first to
provide same-source, same-seed validation displacement evidence. Existing source
guards deliberately require a fresh Full reference; old measured CSVs remain
historical. No new dataset extraction or dependency install is needed if the
existing prepared files/environment pass their normal reuse checks.

After running, inspect `validation_matching_audit.csv` in the report revision
named by `outputs/experiments/diverge_reports/latest.yaml`. For both controls,
check status, scale, target, achieved values and reference checkpoint. A failed
match is retained as measured but does not establish geometry-specific utility.
The receipt remains inside `evaluation/evaluation_manifest.yaml` even after the
control checkpoint is retired.

To re-export the historical backtracking pilot with the new matching audit,
without loading weights, training, evaluating or altering old receipts:

```bash
python scripts/generate_paper_tables.py config/archive/diverge_mirage_news_backtracking.yaml
```

It writes a new immutable report revision. Keep the entire revision directory;
copying individual CSVs from different revisions prevents a valid joint analysis.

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
