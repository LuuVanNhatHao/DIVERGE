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

The default action is a seven-run, seed-42 pilot. Original quality-gate failures
are recorded and do not suppress prespecified comparisons. Data/provenance/
numeric failures still stop execution. Failed runs retain artifacts for diagnosis.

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
The seven completed pilot runs are reused when source/data/config hashes match.
S2/T7 and inference S3 reuse those weights; they are not additional training runs.
The rank and utility arms are genuine retrainings. Three extra backbone/regime
settings are also genuine retrainings. No elapsed-time guarantee is inferred from
old GPU logs or another model's epoch speed.

**Storage:** this completion protocol deliberately retains best and last plus
stage handoff checkpoints. Reserve sufficient disk before a full cohort. The
former CSV-only cleanup policy cannot support new inference diagnostics once
weights are retired. Keep actual data, pretrained cache and historical results;
do not delete them to satisfy a smoke test. A failed or partial run is never
counted as completed merely because a directory exists.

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
