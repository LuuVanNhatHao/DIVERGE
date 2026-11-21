# BMRGA-Net

Bidirectional Margin-Regularized Geometry Adaptation for image-text classification.
DeBERTa-v3 and SigLIP 2 encode each modality; a confidence-conditioned coupled constrained optimization
layer adapts their low-rank metrics with classifier-consistent anchor-drift preservation. Its solver is a finite unrolled projected
gradient approximation, not an exact QP layer. Geometry runs in FP32. No graph,
GNN or generative LLM is part of the classifier.

The same research pipeline runs both benchmarks. Select the dataset through its
canonical YAML; there are no separate implementation versions or benchmark-specific
training engines.

```bash
python scripts/run.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

These commands run a **42-run research suite per benchmark**, rather than one
training run. Each run prepares or verifies the common manifests, trains, selects
its checkpoint and threshold on validation, evaluates, captures research
diagnostics, verifies artifacts, and then releases completed checkpoint disk space.
The suite then performs prediction-only statistical analysis.

## First run on Vast

Use the existing Python/CUDA container. No extra VM or virtual environment is
created. Run each command separately from the repository root. Check the installed
environment first:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

If required packages are missing or incompatible, install requirements once before
execution using the instance's existing Python. A CUDA PyTorch wheel appropriate
for the instance must already be installed; training does not replace it.

```bash
python -m pip install -r requirements.txt
```

Prepare missing MiRAGeNews manifests explicitly on the server:

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

Then launch its research pipeline:

```bash
python scripts/run.py config/mirage_news.yaml
```

For MM-Health, use the same stages with its YAML:

```bash
python scripts/check_env.py config/mm_health.yaml
```

```bash
python scripts/prepare_data.py config/mm_health.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

Skip the explicit preparation command when matching completed preparation already
exists. `run.py` checks its saved protocol and reuses it; preparation refuses to
overwrite existing manifests. Raw benchmarks are not downloaded implicitly.

## Experiment allocation

Both canonical YAMLs declare the same allocation under `experiments`:

| Methods | Seeds | Trainings |
|---|---|---:|
| Full BMRGA, static geometry, independent adaptation, conditional gating | 7, 13, 42, 44, 46 | 20 |
| Text only, image only, concat MLP, late fusion, cross-attention | 42 | 5 |
| Capacity-matched MLP, text-to-vision, image-to-text, no preservation, no relation, matched metric-regularization control | 42 | 6 |
| Legacy symmetric, no reliability, symmetric trust, fixed proximal/preservation, unweighted alignment, legacy margin, no alignment and three auxiliary-supervision controls | 42 | 11 |
| **Total: 26 method configurations** | | **42** |

The five full-model runs execute before the controls in a fresh plan. Methods use
the same prepared examples, encoder revisions, optimizer budgets and validation
protocol unless a declared control changes the relevant model component.
Cross-attention consumes real encoder token sequences. Unimodal controls load
only their active tower. The capacity MLP has an approximately matched head size;
head counts are measured and exported rather than padded with unused parameters.

`experiments.studies` contains optional frozen-encoder, smaller-backbone and
hyperparameter-sensitivity studies. All are **disabled by default**. Enable the
desired study in the same dataset YAML and rerun the same command; its separately
declared suite directory prevents mixing regimes. The smaller pair is pinned
DeBERTa-v3-small plus SigLIP-base-patch16-224. Metadata was checked; actual
pretrained forward/backward and full GPU results remain to be verified.

The PSD/affine foundation and archived symmetric computation remain available.
Current full BMRGA uses confidence-dependent trust/proximal/preservation/alignment
coefficients and a convex anchor-drift surrogate tied to the base softmin margin.
The default outer loss still uses adapted CE plus relation regularization;
auxiliary CEs are disabled unless selected by an explicit control. See
[the revised mathematical specification](docs/RELIABILITY_GEOMETRY.md).

`config/archive/*_symmetric.yaml` preserves the exact old base configurations.
The historical controller uses that archive; current canonical suites use fresh
`reliability/main` namespaces. State dictionaries remain loadable, while exact
optimizer resume still requires the recorded source/runtime identity.

## Outputs and disk use

| Evidence | MiRAGeNews | MM-Health |
|---|---|---|
| Main suite | `outputs/experiments/mirage_news/reliability/main/` | `outputs/experiments/mm_health/reliability/main/` |
| Per-run test outputs | `runs/<method>__seed_<seed>/evaluation/` | Same layout |
| Per-run checkpoint-bound diagnostics | `evaluation/research/` | Same layout |
| Combined research tables | `research_tables/` inside the suite | Same layout |
| Prediction-only analysis | `outputs/analysis/mirage_news/reliability/main/` | `outputs/analysis/mm_health/reliability/main/` |

`summary.csv` contains one measured test row per method/seed/split. `aggregate.csv`
contains the corresponding seed aggregates. Predictions retain IDs, labels,
probabilities, selected thresholds, exact-pair grouping keys and checkpoint
identities. No epoch-wise training CSV is exported; console progress, direct
sklearn validation reports and text logs remain available.

Before deleting a completed run's `best.pt` and `last.pt`, the controller verifies
normal evaluation artifacts and the full research inventory, including per-sample
interventions, corruption results and solver sweeps. A hash-bound retention
receipt preserves their provenance. Only those owned completed checkpoints are
removed. Incomplete runs retain optimizer/scheduler/RNG/history state for resume.
Deleted weights cannot later support new inference; add all required
checkpoint-dependent analyses to the declared protocol before executing.

Re-running the command verifies completed evidence and skips completed training.
Different scientific configurations require fresh output destinations. Old
29-run results remain historical artifacts; deleted historical weights cannot be
reconstructed from result CSVs or retroactively acquire new diagnostics.

## Protocol and scientific limits

MiRAGeNews preserves official train, validation and all five named tests. The
primary OOD estimate is the mean of the four OOD split metrics per seed, followed
by aggregation across seeds. Some real pairs recur across OOD tests; paired
bootstrap analysis groups exact pairs and does not treat all rows as independent.
The earlier raw audit also found four train-validation photo-reuse pairs. This
precludes a blanket claim of complete leakage absence; official membership is
unchanged. See [DATA_CONTRACT.md](docs/DATA_CONTRACT.md).

MM-Health uses Task 1 binary reliability under the separately authorized
`clean_exact_pairs_v1` protocol: original text, first original image, with
cross-split exact pairs excluded from lower-priority splits under
`test > validation > train`. Raw membership and files remain intact. This is a
restricted supervised application, not reproduction of the complete official
expanded-variant or prompted-VLM setting.

Thresholds and checkpoints are selected on validation only. Every validation
epoch and every test split prints sklearn's `classification_report`; test reports
precede summary serialization. Research interventions use the saved validation
threshold without retuning. Retrospective correctness groups use labels only for
measurement. Diagnostic test threshold curves never select a deployed threshold.

The ten-table evidence framework is implemented, but new full-data measurements
are pending. Historical symmetric results do not establish that full BMRGA outperforms static
geometry or conditional gating on OOD, nor prove the proposed novelty. Numerical
feasibility and a decreasing objective do not imply convergence or improved
accuracy. The float64 reference is a numerical optimizer, not an exact QP oracle.

## Runtime and repository structure

Automatic CUDA/BF16 selection, batch calibration, effective optimizer batch 32,
DataLoader workers, pinned transfers, early stopping and resume remain controlled
by YAML. A supported CUDA image is needed for shipped production defaults; tiny
CPU tests use explicit fixture settings. Memory calibration seeks a fitting batch
with optimizer headroom, not guaranteed maximum throughput or full VRAM use.

```text
config/                 Canonical dataset YAMLs and retained historical controls
src/bmrga/data/         Preparation, contracts, loading and controlled degradation
src/bmrga/models/       Encoders, projections and geometric optimization
src/bmrga/engine/       Training, evaluation and checkpoint-bound research capture
src/bmrga/experiments/  Declarative suites, retention and prediction-only analysis
scripts/run.py         Shared public research entrypoint
data/Mirage-news/       Supplied raw data and prepared manifests
data/MM-Health/         Supplied raw data and cleaned prepared manifests
```

`scripts/train.py` and `scripts/evaluate.py` retain their single-run YAML interface
for explicit individual work; they do not replace the suite's research workflow.
With `experiments.enabled: false`, `run.py` retains the single-run workflow.
Existing legacy suite controls and SNLI-VE adapters remain available for historical
compatibility; SNLI-VE is outside the current two-benchmark paper scope.

Read [EXPERIMENTS.md](docs/EXPERIMENTS.md) for configuration and retention,
[RESEARCH_UPDATE.md](docs/RESEARCH_UPDATE.md) for the ten-table implementation map,
[CORE_SPEC.md](docs/CORE_SPEC.md) for the mathematics, and
[STATUS.md](docs/STATUS.md) for actual verification and unresolved scientific gates.
