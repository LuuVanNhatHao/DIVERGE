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

The default is **41 trainings per benchmark**: Full BMRGA, static, independent
and conditional gating use seeds 7, 13, 42, 44 and 46; the other 21 methods use
seed 42 only. `experiments.multiseed_variants` controls that allocation.
Selected checkpoints are reused for interventions, solver sweeps and robustness.
An optional `experiments.scientific.phase: pilot` executes just the 25 seed-42
runs first; the default `matched` phase reuses them and adds 16 runs. The old
125-entry catalog stays immutable; inactive entries are not executed.
Only checkpoints needed by configured follow-up studies are retained, as best
weights only; validation evidence remains available. Single-seed controls receive
no training-seed SD or paired five-seed significance claim.
No numerical examples from the reporting specification are used as results.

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
To download and extract the supplied raw-data bundle explicitly, run:

```bash
python3 data_unzip.py
```

This restores the original zero-argument helper. Its source and paths come from
`config/data_download.yaml`, resolved relative to the repository even when the
shell is elsewhere. Existing archives work offline; identical extracted files
are reused and conflicting files are preserved with an explicit error. Importing
the helper never downloads data. A dataset YAML argument retains the preparation
alias; benchmark scripts keep their existing one-YAML interface.

## Experiment allocation

Both canonical YAMLs declare the same allocation under `experiments`:

| Methods | Seeds | Trainings |
|---|---|---:|
| Full BMRGA | 7, 13, 42, 44, 46 | 5 |
| Static, independent, conditional gating | Same five matched seeds | 15 |
| Remaining 21 methods | 42 | 21 |
| **Total: 25 architectures** | | **41** |

This table describes the default matched execution policy. Full is ordered
before its controls; an optional pilot executes only seed 42. Methods use
the same prepared examples, encoder revisions, optimizer budgets and validation
protocol unless a declared control changes the relevant model component.
Cross-attention consumes real encoder token sequences. Unimodal controls load
only their active tower. The capacity MLP has an approximately matched head size;
head counts are measured and exported rather than padded with unused parameters.

`experiments.scientific.families` registers main, mechanism, frozen, alternative,
interventions, solver, sensitivity, robustness, statistics and confirmatory.
Frozen, alternative, sensitivity and confirmatory are **disabled by default**.
Enable a desired family in the same YAML and rerun the command. Each encoder
regime uses a separate namespace. The smaller pair is pinned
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
`scientific/<regime>/main` namespaces. State dictionaries remain loadable, while exact
optimizer resume still requires the recorded source/runtime identity.

## Outputs and disk use

| Evidence | MiRAGeNews | MM-Health |
|---|---|---|
| Scientific root | `outputs/experiments/mirage_news/scientific/` | `outputs/experiments/mm_health/scientific/` |
| Main suite | `fine_tuned/main/` inside root | Same layout |
| Per-run test outputs | `runs/<method>__seed_<seed>/evaluation/` | Same layout |
| Per-run checkpoint-bound diagnostics | `evaluation/research/` | Same layout |
| Normalized paper export | `outputs/paper_tables/Table_01.csv` … `Table_S4.csv`, `tables.tex`, `tables.docx` | Both datasets in one verified export |
| Execution evidence | `scientific_family_manifest.yaml` inside root | Same layout |

`summary.csv` contains one measured test row per method/seed/split. `aggregate.csv`
contains the corresponding seed aggregates. Predictions retain IDs, labels,
probabilities, selected thresholds, exact-pair grouping keys and checkpoint
identities. No epoch-wise training CSV is exported; console progress, direct
sklearn validation reports and text logs remain available.

Scientific suites enable `experiments.cleanup_checkpoints: true` with
`experiments.retention.mode: dependency_aware`. After a completed run's CSVs,
validation evidence and identities are verified, `last.pt` is removed. `best.pt`
is kept only for enabled checkpoint-based studies or displacement-calibration
references; otherwise it is removed too. The current policy keeps 12 best files:
Full's five seeds and seven other seed-42 robustness methods. At the earlier
observed 3.3 GB per checkpoint this is about 40 GB of retained weights; active
training temporarily needs its own best/last pair, and datasets/caches/results
require additional space. Partial training keeps both checkpoints for resume.
Cleanup also audits previously completed runs at startup. Sealed retirement
receipts allow result reuse and paper reporting after weights are removed;
predictions, probabilities, thresholds, histories and provenance stay intact.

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

The twelve-table evidence framework is implemented, but new full-data measurements
are pending. Historical symmetric results do not establish that full BMRGA outperforms static
geometry or conditional gating on OOD, nor prove the proposed novelty. Numerical
feasibility and a decreasing objective do not imply convergence or improved
accuracy. The float64 reference is a numerical optimizer, not an exact QP oracle.

## Verification and paper tables

Run the complete bounded regression suite without downloading pretrained weights:

```bash
python -B -m unittest discover -s tests -v
```

The final `statistics` family generates the combined normalized paper export.
Refresh it separately after the desired experimental stages with:

```bash
python scripts/generate_paper_tables.py config/mirage_news.yaml
```

Either canonical YAML selects the same `paper_reporting.source_configs`. The
export verifies checkpoint and artifact hashes, recomputes metrics from saved
probabilities, and checks cross-table identities only for matching experimental
scopes. Missing studies receive explicit incomplete statuses. CSV calculations
retain full precision; LaTeX and Word render academic three-line tables with
Mean ± sample SD. Published references keep their original protocol and are
separate from measured runs. `consistency_report.json` records checks and skipped
comparisons; `provenance.json` records experiment identities and source hashes.
Archived framework YAMLs without `paper_reporting` retain their original
`scientific_tables/table_T1.csv` … `table_S4.csv` schema for reproducibility.

Best-checkpoint selection uses the strict validation optimum; `min_delta` controls
the separate patience state. Training rejects nonfinite checkpoints on resume,
and fixed-checkpoint interventions guard against persistent parameter or buffer
mutation. `config/research_objectives.yaml` is a development reference only and
is not consumed by training, evaluation, statistics or paper-table generation.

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
src/bmrga/reporting/    Normalized evidence, statistics, consistency and paper export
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
[SCIENTIFIC_FRAMEWORK.md](docs/SCIENTIFIC_FRAMEWORK.md) for the current twelve-table protocol,
[TASK2_VERIFICATION.md](docs/TASK2_VERIFICATION.md) for bounded test evidence,
[RESEARCH_UPDATE_V2.md](docs/RESEARCH_UPDATE_V2.md) for the Task 3 acceptance report and commands,
[CORE_SPEC.md](docs/CORE_SPEC.md) for the mathematics, and
[STATUS.md](docs/STATUS.md) for actual verification and unresolved scientific gates.
