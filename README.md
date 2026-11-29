# BMRGA-Net

Bidirectional Margin-Regularized Geometry Adaptation for image-text classification.
The canonical pipeline now implements **discriminative utility-driven adaptation**:
held-out correctness-aware reliability (CAR), supervised joint class evidence
(JDE), and coupled, constrained correction of modality-specific PSD metrics.
Final Full predictions use exact adapted prototype geometry. The finite unrolled
PGD solver optimizes a strongly convex **CE surrogate**, not an exact QP.

DeBERTa-v3 and SigLIP 2 adapters are retained, with 256-dimensional projections and
rank-16 geometry. Encoders use supported mixed precision; geometry is FP32.
Both benchmarks share the same code. Select only the dataset YAML. No virtual
server, new virtual environment, graph/GNN or generative LLM is required.

This is a research implementation. No v2.0 benchmark improvement, 92% target,
novelty or publication-readiness claim has been measured by this integration.
MiRAGeNews is development-exposed; independent replication remains necessary.

## First server run

From the repository root, install declared dependencies **once** in the existing
Vast Python environment. Training never installs packages automatically.

```bash
pip install -r requirements.txt
```

Check installed packages and the actual CUDA wheel/device (including Blackwell
architecture support) before a full GPU deployment:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

If the downloaded raw archive still needs extraction:

```bash
python data_unzip.py config/mirage_news.yaml
```

Prepare the official manifests, or reuse the complete preparation when its data
configuration matches. This update preserves both canonical `data` sections.

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

Run the current YAML-selected phase:

```bash
python scripts/run.py config/mirage_news.yaml
```

For MM-Health, the same commands use `config/mm_health.yaml`.
All benchmark entrypoints accept exactly one YAML argument. The separately
configured zero-argument raw acquisition helper remains available as documented
in `data_unzip.py`; it does not run implicitly during training.

## Phases and training count

The shipped `experiments.roadmap.phase` is **all**. The same command reuses
completed Base/oracle work, then continues through evidence/reliability, frozen
utility, joint training and the registered comparisons as validation gates pass.
Fresh runs begin with base learning and oracle diagnosis automatically.

A failed validation gate writes STOP and its measured reason. Tests never control
progression, tuning or seed selection. For an intentional diagnostic endpoint,
set `phase` to `oracle`, `reliability` or `utility`. Switching only the phase
preserves the registered scientific protocol, checkpoints and completed analyses.

A complete comparison plan has **28 final runs**: Full, static, independent,
conditional gating and mandatory JDE-only each use seeds `[7,13,42,44,46]`;
no-CAR, no-preservation and displacement-matched gating use seed 42. Optional
utility loss defaults to zero; enabling it adds one without-utility control.
Each run has base/evidence/joint budgets of 4/2/6 epochs, with early stopping per
stage. Frozen adaptation is a diagnostic with zero training epochs. Pilot stages
are reused by seed-42 Full. All paths, budgets and gates are configured in YAML.

The calibration role is **inside official train**. Exact image-byte groups stay
in one role. Base/JDE fit approximately 80%; CAR learns correctness on the held-out
20% with frozen base predictions and is refit after base updates. Official
validation/test manifests and all five MiRAGeNews tests remain unchanged. These
role restrictions and existing dataset-protocol caveats must be reported.

## Results and disk retention

New results use `outputs/experiments/<dataset>/discriminative/`. Old alignment
results, including `outputs/BMRGA_total_results`, are neither edited nor relabeled.

- `runs/<variant>__seed_<seed>/evaluation/summary.csv`: test results only, one row
  per official test split, with probabilities/IDs/confusions in companion files.
- `summary.csv`, `aggregate.csv`, `paired_seed_statistics.csv`: verified test
  comparisons and seed uncertainty, with no training log rows.
- `validation_diagnostics/`: checkpoint-bound correctness/utility/reference
  evidence, explicitly separate from test performance.
- Stage JSON histories, source/config identities and handoff/retirement receipts
  preserve training provenance. Thresholds are selected only on validation.

Default cleanup retires completed best/last and handed-off stage weights **after
verified test CSVs and validation references exist**. Incomplete runs retain their
checkpoints. Matching consumes Full's retained validation evidence rather than
requiring its large weights. Set `cleanup_checkpoints: false` before running if
weights are needed later. CSVs cannot recreate retired checkpoints. Datasets,
pretrained caches and historical research outputs are never deleted.

To refresh measured reports without training, set `phase: summarize` and run the
same command, or export the existing evidence directly:

```bash
python scripts/generate_paper_tables.py config/mirage_news.yaml
```

This produces attributable CSV, DOCX and LaTeX revisions. Missing experiments stay
unmeasured; their targets are not inserted into metric tables. Interventions and
solver diagnostics are already integrated into each evaluation. Their dedicated
entrypoints export existing evidence for the discriminative objective.

For explicit component execution, `scripts/train.py` runs the three supervised
stages without the roadmap gates or test evaluation, in the separate YAML
`project.output_dir` manual namespace; `scripts/evaluate.py` then evaluates that
manual validation-selected checkpoint. Use `scripts/run.py` for the gated suite.
Generated exact per-run YAMLs are saved under the roadmap's `configs/` directory.

## Mathematical and scientific contract

The proposal's squared-hinge V followed by squared norm is implemented literally
as a **quartic hinge penalty** (`preservation_power: 4`). YAML value 2 selects
ordinary squared hinge. Both have correct analytic gradients and box-dependent
curvature bounds. Positivity/trust constraints are hard; margin preservation is a
soft penalty. JDE logits are never added to Full's final classifier.

CAR can fail under shift. Binary coupling can resemble conditional score
modulation. Strong convexity of a local surrogate guarantees neither lower exact
classification loss nor accuracy gains. JDE-only, independent and matched gating
controls are mandatory; unsuccessful displacement matching is reported as such.
The 92% OOD MF1 and +1.5 pp gain figures are research targets, not results.

Read [CORE_SPEC](docs/CORE_SPEC.md),
[the staged protocol](docs/DISCRIMINATIVE_PROTOCOL.md),
[DATA_CONTRACT](docs/DATA_CONTRACT.md),
[STATUS](docs/STATUS.md), and
[encoder compatibility](docs/ENCODER_COMPATIBILITY.md).
Archived alignment configurations are in `config/archive/*_alignment.yaml`.
Historical source recovery permissions do not authorize substituting the new
mathematical mechanism into an old experiment identity.
