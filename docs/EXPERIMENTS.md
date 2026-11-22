# Current scientific families, 2026-11-22

The canonical dataset YAMLs now dispatch through `experiments.scientific`.
The generic controller guide below remains relevant to historical suites; its
checkpoint-retirement and older seed-allocation examples do not override the
new scientific retention policy. See [SCIENTIFIC_FRAMEWORK.md](SCIENTIFIC_FRAMEWORK.md).

Run each command separately in the existing Vast container, from the repo root:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mirage_news.yaml
```

Use `config/mm_health.yaml` in the same three commands for the second benchmark.
Skip explicit preparation when matching preparation already exists; no official
split is changed for local smoke testing.

Edit the **existing** `experiments.scientific.action` value in the dataset YAML:

| Value | Behavior |
|---|---|
| `validate` | Validate declared protocol/design without training or scanning datasets |
| `plan` | Materialize immutable configurations and preregistration; no training |
| `dry_run` | Plan and show available/missing checkpoint-dependent work; no training |
| `execute` | Run enabled families and verify completed evidence before reuse |
| `resume` | Resume training; preserve incomplete post-evaluation outputs before retry |
| `summarize` | Derive reports from recorded evidence; no training |

Select work with the existing `experiments.scientific.families.<name>.enabled`
values. Generic family names are shared across benchmarks; `mirage_main` means
the `main` family in the MiRAGeNews YAML, and `health_main` means `main` in the
MM-Health YAML. The same convention names `mirage_mechanism`, `mirage_frozen`,
`mirage_alternative`, `mirage_interventions`, `mirage_solver`,
`mirage_sensitivity`, `mirage_robustness` and `mirage_statistics`.

Main and mechanism share the same catalog and never duplicate an independently
trained configuration. Default main has 125 runs. Confirmatory adds only the
registered Full/eight-primary-contrast seed pairs (45 new runs); the original
125 configurations and plan bytes stay intact. Frozen and alternative each have
their own independently trained catalog. Sensitivity retrains only non-default
seed-42 configurations. Its conceptual mappings are declared in
`scientific.sensitivity_mapping`: preservation/proximal strengths change their
base coefficient and reliability coefficients together; a zero preservation
setting therefore removes all its penalties. `margin_tolerance` maps to the
active `drift_budget_fraction`, in relative margin units.

To run only an already-trained checkpoint family, disable the other families
or use its dedicated single-YAML entrypoint:

```bash
python scripts/evaluate_interventions.py config/mirage_news.yaml
```

```bash
python scripts/evaluate_solver.py config/mirage_news.yaml
```

These never silently train a missing checkpoint. Both accept the MM-Health YAML
unchanged. All families have explicit completion/missing/failure records and
checksum-validated artifacts. Changing the scientific model/protocol or source
requires a fresh `scientific.root_dir` and corresponding registration/lock paths;
completed old-code seeds are not mixed with newly trained seeds.

Scientific suites retain best/last checkpoints and selected-validation evidence.
Provision disk before the 125-run workload; historical automatic deletion is
disabled. Additional seeds do not create an independent test set. Alternative,
frozen, sensitivity and confirmatory are registered but disabled by default.

# Historical experiment controller guide

# Reproducible experiments

The two current benchmarks use one implementation and one public invocation
pattern. All settings reside in their canonical YAMLs:

```bash
python scripts/run.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

Run each command separately from the repository root in the existing Vast
Python/CUDA container. Startup validates dependencies and hardware, reuses matching
preparation, and processes experiments sequentially. No VM is created, no package
is installed during training, and raw datasets are not downloaded automatically.
The shared control flow is `scripts/run.py` -> `experiments/benchmark.py` ->
controller/suite -> common preparation/training/evaluation -> research capture ->
verified checkpoint retirement -> prediction-only analysis.

## Main study: 42 trainings per benchmark

| Variant | Scientific role | Seeds |
|---|---|---|
| `full` | Confidence-conditioned coupled adaptation with anchor-drift preservation | 7, 13, 42, 44, 46 |
| `static` | Learned fixed geometry | 7, 13, 42, 44, 46 |
| `independent` | Bidirectional modulation without reciprocal joint optimization | 7, 13, 42, 44, 46 |
| `conditional_gating` | Matched-head conditional metric control | 7, 13, 42, 44, 46 |
| `text_only`, `image_only` | Modality controls and fixed-reference predictions | 42 |
| `concat_mlp`, `late_fusion`, `cross_attention` | Conventional supervised fusion | 42 |
| `capacity_mlp` | Approximately matched MLP head, hidden dimension 160 | 42 |
| `text_to_vision`, `image_to_text` | One adaptation direction at a time | 42 |
| `no_preservation`, `no_relation` | Component removal with retraining | 42 |
| `full_metric_regularizer` | Current coupled solver with displacement-space outer regularization | 42 |

Additional single-seed controls are `legacy_symmetric`, `no_reliability`,
`symmetric_trust`, `fixed_proximal`, `fixed_preservation`, `unweighted_alignment`,
`legacy_margin`, `no_alignment`, `aux_base`, `aux_modality`, and `aux_combined`.
The legacy control also restores the original requested step cap 0.012; the new
full model requests 1.0 while retaining its rigorous safety/L cap. No alignment
is distinct from identity relation, and has the base as its unique optimum under
positive proximal coefficients. Auxiliary controls use YAML eta values; full
keeps both eta coefficients zero.

There are 26 configurations: four use five seeds and twenty-two use seed 42 once.
Single-seed controls have no estimated across-seed SD or paired-seed significance.
The full reference is ordered before controls on a fresh plan. Each training uses
the configured maximum of 12 epochs with validation early stopping, not 12
guaranteed epochs. No local full-data execution was performed for this update.

The canonical `experiments` section declares `seeds`, `single_seed`,
`multiseed_variants`, named `variants`, suite paths, restart and retention policy,
research protocol, statistical analysis and optional studies. Generated per-run
YAMLs contain the resolved scientific configuration and no nested experiment
dispatcher. Changes to data membership, paths or training budget cannot be
smuggled into model/geometry variant overrides.

## Preparation and dataset protocols

On a server with raw data, these optional explicit preparation stages run before
the corresponding public research command:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/check_env.py config/mm_health.yaml
```

```bash
python scripts/prepare_data.py config/mm_health.yaml
```

Skip explicit preparation if a matching completed preparation exists. The workflow
verifies its configuration before reuse; the preparation script protects existing
manifests instead of overwriting them.

MiRAGeNews keeps official train/validation and the five named tests. It reports ID
separately and averages the four OOD split metrics equally within each seed.
MM-Health uses the authorized cleaned original-text/first-original-image Task 1
protocol, with test priority over validation over train for exact-pair exclusions.
The canonical data roots remain `data/Mirage-news/` and `data/MM-Health/`.
Prepared data and raw splits are never rewritten to accommodate a smoke test.
Protocol caveats and known overlap remain in [DATA_CONTRACT.md](DATA_CONTRACT.md).

## Research capture before deleting weights

Each run loads its best validation-selected checkpoint and restores its selected
binary threshold. Test labels never enter threshold or checkpoint selection.
Normal test output includes direct sklearn reports before `summary.csv`,
predictions/probabilities, IDs, confusion matrices and provenance.

`experiments.research` is copied into the generated run's `evaluation.research`.
The evaluator captures these checkpoint-dependent files under
`runs/<variant>__seed_<seed>/evaluation/research/`:

| File | Contents |
|---|---|
| `per_sample_predictions.csv` | Fixed-checkpoint logits, probabilities, saved threshold, IDs and measured transitions |
| `adaptation_effectiveness.csv` | Base/adapted utility and same-checkpoint intervention effects |
| `modality_diagnostics.csv` | Geometric base text/vision scores where applicable |
| `geometry_diagnostics.csv` | Per-sample objective, residual, feasibility and displacement diagnostics |
| `solver_sweep.csv` | Fixed-checkpoint iteration sweeps and numerical-reference diagnostics |
| `profiling.csv` | Synchronized geometry-only timing and CUDA allocation where available |
| `robustness_summary.csv` | Clean/corrupted metrics and normalized severity areas |
| `research_manifest.yaml` | Settings, checkpoint/data identities, reference information and file hashes |

Stages that do not apply to a conventional or unimodal head are explicitly marked
unavailable, not populated with fake zero measurements. Solver and mechanism
capture default to geometric mode `bmrga`; robustness runs on all declared methods.
The ordinary evaluator also captures separately scoped end-to-end profiling when
enabled by the suite's declared profiling policy.

Geometric capture also includes metric spectrum/rank diagnostics, prototype
within/between-class separation and sufficient logit-stability certificates.
For rank below embedding dimension, the minimum eigenvalue includes the structural
epsilon complement; FP32 Gram roundoff is recorded separately. Prototype separation
is measured within the checkpoint, not claimed to be cross-seed prototype alignment.

With `cleanup_checkpoints: true`, `best.pt` and `last.pt` are deleted only after
normal evaluation and the complete research inventory are verified. A durable
`checkpoint_retention.json` binds the identities and preserved evidence hashes.
An interrupted deletion can finish using that receipt; changed evidence stops
cleanup. Dataset files, pretrained caches, arbitrary checkpoints and incomplete
runs are outside completed-run deletion.

CSV-only aggregation, shared-reference groups, statistics and diagnostic curves
need predictions rather than weights and can finish after retirement. This bounds
disk use to incomplete/active training weights plus retained evidence. It does not
erase the pretrained cache or promise that prediction artifacts occupy no space.
After retirement, new checkpoint-dependent interventions require retraining.

No `train_history.csv` is produced by the shipped YAMLs. Checkpoint history is
retained until retirement for resume and early stopping. Validation reports,
console progress and separate diagnostic text logs remain available. Historical
history CSVs already covered by older retention receipts are preserved.

## Fixed interventions and degradation

Mechanism interventions use the same checkpoint, encoded clean inputs and saved
validation threshold: base metric, original full adaptation, no preservation,
identity relation, each adaptation direction, validation-mean relation and
shuffled relation. They do not mutate the trained module. The mean relation is
sample-weighted over the declared train/validation reference with no label fitting.
The shuffled relation is a seed-fixed whole-split derangement, independent of
batch order and labels. These are sensitivity interventions, not retrained
ablation scores or evidence of semantic causality.

The solver sweep uses 0/5/10/20/30/50/100 steps on a fixed checkpoint. Its independent
float64 L-BFGS-B reference minimizes the same box-constrained objective outside
autograd. It records its own convergence, stationarity and optimizer status; an
objective gap is available only when the reference meets the declared convergence
criterion. It is not an exact QP backend or a differentiable training layer.

Controlled image perturbations operate on decoded RGB before the image processor;
token perturbations operate before the text encoder. A deterministic seed derives
from the configured seed, split, sample ID and condition, giving every method the
same perturbation. Masking/truncation preserves special tokens and nonempty
attention. Here truncation removes trailing eligible content tokens through the
attention mask; it does not regenerate raw text. JPEG quality and every severity
are explicit in YAML. Zero severity reuses exact clean predictions. Original
images, text and manifests remain unchanged.

Natural correctness subsets use the same fixed seed-42 text-only and image-only
reference predictions for every method and seed. Labels define retrospective
both-correct/text-dominant/image-dominant/both-wrong groups, with support and class
balance reported; they do not choose inference reliability. Shared-reference and
within-checkpoint operating regions have distinct baselines. The shipped bin
edges are prespecified YAML values, not fitted test cutoffs. Normalized
Macro-F1-versus-severity area is distinct from ROC-AUC, and the combined score uses
fixed YAML weights across corruption kinds. Label validity of corruption levels
still requires scientific review.

## Aggregate tables and uncertainty

The main suites write to `outputs/experiments/<dataset>/reliability/main/`.
`summary.csv` contains one test row per completed active run and split;
`aggregate.csv` contains measured seed aggregates. `research_tables/` collects
effectiveness, geometry, solver, profiling, robustness, dataset, sensitivity,
shared-reference subgroup and operating-region tables. A partial collection is
marked partial while required runs or fixed references are missing.
Additional `*_seed_statistics.csv` files summarize subgroup, shared/own operating
region and robustness values with across-training-seed t intervals. Empty groups
and single-seed cases remain explicitly unavailable; these are not per-bin sample
bootstrap intervals.

After complete main execution, `outputs/analysis/<dataset>/reliability/main/` receives paired
seed statistics, per-seed paired group-bootstrap reports, reliability curves and
diagnostic threshold-sensitivity curves. The primary family is full versus
static/gating/independent on OOD mean Macro-F1 for MiRAGeNews and test Macro-F1 for
MM-Health. Holm correction applies to that prespecified family when complete.
Seed intervals use paired per-seed differences, not five test splits as five
independent seeds. Fewer than two matched seeds gives an unavailable interval.

The sample bootstrap preserves exact-pair groups across splits and estimates an
equal-weight mean of split metrics, not Macro-F1 after pooling all observations.
It is separate from seed uncertainty. Exact-pair hashes do not recover every
article family or near-duplicate photo; group validity remains a scientific limit.
Threshold curves are diagnostic only and never replace saved validation thresholds.

The standalone prediction-only entrypoint also accepts the canonical YAML:

```bash
python scripts/analyze_research.py config/mirage_news.yaml
```

```bash
python scripts/analyze_research.py config/mm_health.yaml
```

The main command already runs this analysis automatically. The standalone command
reserves a fresh analysis destination; use a new YAML `experiments.analysis.output_dir`
for a deliberate reanalysis rather than overwriting completed evidence.

## Optional studies in the same YAML

All three entries under `experiments.studies` ship with `enabled: false`:

| Study | What changes | Declared default budget when enabled |
|---|---|---:|
| `frozen` | Both encoder towers frozen; projections and heads remain trainable | 18 runs |
| `alternative` | Pinned DeBERTa-v3-small + SigLIP-base-patch16-224 | 17 runs |
| `sensitivity` | One-at-a-time grids and three Cartesian interactions | Materialized from YAML |

Frozen and alternative studies retain five paired seeds for full/static/gating;
their additional conventional controls use seed 42. Sensitivity includes rank, prototype count, softmin temperature, effective
rho_max/beta_min/preservation_gamma/lambda_min/proximal_alpha, drift-budget
fraction, stability threshold, relation scale/regularizer and both confidence
temperatures. Interactions use rho_max by beta_min, rank by prototype count,
and relation scale by lambda_min. Legacy scalar knobs bypassed by enabled
confidence rules are not presented as effective revised-mechanism sweeps.
Training-dependent settings are retrained, not changed on an already trained
checkpoint. Every declared configuration has its own result identity. Optional
study bootstrap/curve analysis is separately disabled by default.

Enable only the intended study, review its YAML paths and budget, then run the
same benchmark command. Main completed results are verified and reused first.
No additional versioned YAML or entrypoint is needed.

## Resume, locks and historical compatibility

Same-source incomplete runs use strict epoch-boundary resume, restoring optimizer,
scheduler, scaler, RNG, selection threshold, history and early-stopping state.
With the explicit `restart_incomplete_after_code_update` policy, a selected
incomplete attempt with changed source is archived under `interrupted_runs/`
before a fresh attempt. This is not an exact continuation across changed code.
Those archived attempts remain on disk and are not silently deleted.

The suite uses an exclusive execution lock. Stop an active process with Ctrl+C
before updating source. A stale lock after forced termination must be investigated;
the controller does not assume a lock means its owner is dead. Completed evidence
is immutable and reused only after identity and artifact validation.

The older `config/mirage_experiments.yaml` controller now points to the exact
`config/archive/mirage_news_symmetric.yaml` base. That controller and historical
`outputs/experiments/mirage_main_v1/` remain for attributable old runs. They are not
the current 42-run protocol. Historical seed extensions, inactive runs, retained
CSVs and receipts are not rewritten. New suites deliberately use fresh `reliability/main` canonical
paths; missing historical checkpoints cannot provide the new mechanism evidence.
SNLI-VE support remains separate and outside the current research claim.

The document's ten tables describe intended evidence, not proof that the full model
will win. Read [RESEARCH_UPDATE.md](RESEARCH_UPDATE.md) and
[STATUS.md](STATUS.md) before interpreting measurements as scientific conclusions.
