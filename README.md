# BMRGA-Net · research starter repository (v0.1)

**Working paper title:** *BMRGA: Bidirectional Margin-Regularized Geometry Adaptation for Multimodal Classification*.

BMRGA-Net is a **research starter implementation**, not a confirmed SOTA system or a verified exact QP solver. The BMRGA core includes trainable cross-modal relational geometry, low-rank positive semi-definite metrics, learnable sub-prototypes, selective margin penalties, and a coupled **unrolled projected-gradient optimizer**. It builds **no graph/GNN** and uses **no generative LLM**. The neural encoders are discriminative Transformers.

**Final integration audit, Task 6:** local engineering **PASS**; current environment **FAIL**; target pretrained/GPU execution **UNVERIFIED**; scientific benchmark readiness **BLOCKED**. One connected raw-Parquet-to-summary smoke passed with two examples per split, one training epoch and one evaluation pass. Final selected regressions: **103 passed, two skipped**; seven focused deployment-integrity checks also passed. Logs are collision-safe and auto workers account for simultaneous train/validation pools. MM label/protocol auditing, real GPU execution and measured scientific comparisons remain open. See [docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md) and the exact conditional GPU commands/full-data procedures in [docs/STATUS.md](docs/STATUS.md#gpu-deployment-commands-conditional-not-executed-locally).

**2026-11-16 completion audit:** the data stage rejects malformed manifests, corrupt images, conflicting splits, unaudited numeric MM-Health labels, article overlaps and overwrites of existing preparations. D1 still requires real-data protocol/integrity verification. Read [docs/VERIFICATION.md](docs/VERIFICATION.md) and [docs/STATUS.md](docs/STATUS.md). The initial fixed-step defect is corrected in Task 3 below; unresolved training/evaluation and scientific gates still prevent benchmark-readiness claims.

**Task 2, 2026-11-17:** encoder/runtime engineering and the permitted tiny-model isolation smoke are complete: explicit Auto API/output adapters, pinned revisions, 256-dimensional projections, freeze/unfreeze/checkpointing, YAML device/transfers, FP32 geometry boundary and strict environment checks. Final regression run: 40 passed, 2 skipped. Target pretrained weights, supported-release execution and CUDA/Blackwell remain unverified; local Transformers 4.48.3 is below the declared floor. See [docs/ENCODER_COMPATIBILITY.md](docs/ENCODER_COMPATIBILITY.md) for commands, configuration, historical-checkpoint limits and actual evidence.

**Task 3, 2026-11-17:** the coupled geometric objective now has a safe differentiable step bound, explicit objective/gradient, exact nonnegative trust projection and stationarity/rank diagnostics. Synthetic PSD, full-unroll derivatives, reciprocal conditioning and independent active-set QP checks passed. Full suite: **62 passed, 2 skipped**. Ten iterations remain approximate; binary gating and relational classifier control are not ruled out. See [docs/CORE_SPEC.md](docs/CORE_SPEC.md) for the derivation, actual residuals, changed settings and scientific limits.

**Task 4, 2026-11-17:** training now handles weighted/partial accumulation correctly, reports validation directly with sklearn, selects thresholds from validation only, and commits complete checkpoints with strict epoch-boundary resume and history recovery. Final suite: **89 tests, 87 passed, 2 skipped**. One fixture epoch used four train/four validation examples with batch size 2 and tiny test-only encoders feeding real BMRGA geometry. Real pretrained/CUDA training remains unverified. See [docs/TRAINING_PROTOCOL.md](docs/TRAINING_PROTOCOL.md) for changed files, commands, exact resume restrictions and remaining evaluation risks.

**Task 5, 2026-11-17:** evaluation locks geometry/preprocessing/protocol to the checkpoint, restores its validation threshold, prints direct sklearn reports before CSV publication, and reserves an exclusive result directory with checkpoint/data/source attribution. All nine YAML modes are implemented, including both one-way controls and an exact parameter-count conditional gate. Full regression: **102 tests, 100 passed, 2 skipped**; final collision checks also passed the five-test evaluation suite. All five MiRAGeNews tests and the MM test used two fixture examples each. No trained scientific ablation comparison was measured. See [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) and [docs/ABLATIONS.md](docs/ABLATIONS.md).

## Commands — only `python file.py config.yaml` (after one-time installation)

```bash
pip install -r requirements.txt
python scripts/check_env.py config/mirage_news.yaml
python scripts/prepare_data.py config/mirage_news.yaml
python scripts/train.py config/mirage_news.yaml
python scripts/evaluate.py config/mirage_news.yaml

python scripts/check_env.py config/mm_health.yaml
python scripts/prepare_data.py config/mm_health.yaml
python scripts/train.py config/mm_health.yaml
python scripts/evaluate.py config/mm_health.yaml
```

Each script takes **exactly one positional YAML path**, and all hyperparameters and paths reside in that YAML. Run from project root. Pretrained models are downloaded by Transformers when training unless already cached; the datasets are NOT bundled or downloaded automatically.

Use a fresh isolated environment and stop on any failed dependency/environment preflight; training/evaluation do not invoke that preflight automatically. GPU deployment needs the explicit CUDA wheel and device validation described in STATUS. The installed local Transformers 4.48.3 and CPU-only Torch are not a GPU-ready environment.

The supplied datasets now live beside the repository: `../data/Mirage-news/` and `../data/MM-Health/`. Both YAMLs use `data.storage_root: ../data`, raw files directly in each dataset root, and generated files under its `prepared/` child. MM images are already extracted, so no ZIP extraction is enabled. Paths are resolved relative to this repository, not the shell's working directory.

Use fresh preparation/image directories in YAML: preprocessing refuses to overwrite an existing preparation. For MM-Health, configure `data.raw_label_mapping` only after checking actual source label polarity; its `null` default refuses numeric labels. `single_variant` plus `image_index: 0` is a restricted protocol, not reproduction of the full official Task 1 pairing protocol.

Run the permanent, download-free regression suite with `python -B -m unittest discover -s tests -v`. Data fixtures use two records per split; the training smoke uses four train/four validation examples for one epoch. Fixtures are removed automatically.

## Directory contract

```text
BMRGA-Net/
├── config/
│   ├── mirage_news.yaml
│   └── mm_health.yaml
├── data/
│   ├── mirage_news/  # isolated regression fixtures/legacy skeleton
│   └── mm_health/    # active benchmark inputs are in sibling ../data/
├── src/bmrga/
│   ├── data/      # source adapters, normalized manifests, loader, integrity checks
│   ├── models/    # transformer adapters, geometric optimization, BMRGA network
│   ├── engine/    # train/eval loop, threshold tuning, sklearn reports
│   └── utils/     # YAML, runtime, atomic result serialization
├── scripts/       # thin executable entrypoints
├── docs/          # explicit completion tasks for coding agents
├── outputs/       # generated after train/eval, no tracked checkpoints
├── requirements.txt
└── README.md
```

## Dataset sources and preparation

**MiRAGeNews** official Parquet files: https://huggingface.co/datasets/anson-huang/mirage-news/tree/main/data . The supplied split-specific shards are in `../data/Mirage-news/`. Use the `train`, `validation`, and five explicit `test1_...` to `test5_...` OOD/in-domain splits (not duplicate generic `test-*` shards). Parquet image bytes are extracted to JPEG and records saved as strict normalized JSONL. Each split has real binary labels, not inferred test labels.

**MM-Health** official raw archives/metadata: https://huggingface.co/datasets/zzha6204/MM-Health/tree/main . The supplied `../data/MM-Health/` contains `train_test_splited_data.json` and already extracted `human_data/`, `machine_data/`, `text_data/`. YAML uses this exact image-search root, `archives: []` and `auto_extract_archives: false`. Four source records/image references were inspected within a 128 KiB prefix; numeric reliability polarity is still unaudited, so `raw_label_mapping` remains null. See `docs/DATA_CONTRACT.md` for bounded evidence and the required real-data audit. MM-Health uses one text+one image per record here; the official full-data composition and alternative human/AI pairing protocols are not automatically reproduced.

**Important:** Public MM-Health description has inconsistent total counts (34,746 stated vs 34,656 by some split arithmetic). Never claim official protocol reproduction until counts, label mapping, image pairing and split IDs are audited.

## Core methods — implemented versus unverified

- **Implemented:** normalized embeddings; class/subclass prototypes; low-rank PSD modality-specific metrics; independent base metric vectors; learned bounded cross-modal relational operator; coupled joint objective; selective soft pairwise-margin preservation; hard positive/box projection; finite unrolled updates; end-to-end gradients through the iterations; joint class-distance scoring.
- **Not proved:** optimization convergence to a particular QP optimum, class-label correctness of stability selection, a unique globally novel method, superior empirical accuracy, robust handling of arbitrary noisy modalities, or compatibility with every historical Transformers release.
- **Binary classification warning:** 3 sub-prototypes per class supply anchor geometry beyond the single class margin; explicit ablations must verify that performance gains do not reduce to conditional score modulation.

## Outputs

At `outputs/<dataset>/main/` (configurable):
- `resolved_config.yaml`, `data_fingerprints.yaml`, `environment_versions.yaml`, `training.log`, `train_history.csv`; `resume_config.yaml` after resume.
- `best.pt` and `last.pt` (model/optimizer/scheduler/scaler, own validation threshold, history, stopping and RNG state; best chosen on validation).
- After `evaluate.py`, under the configured `evaluation.output_subdir` (default `evaluation/`): `evaluation_config.yaml`, `evaluation_manifest.yaml`, evaluation log, `predictions_<split>.csv`, `confusion_matrix_<split>.csv`, **`summary.csv`** (one row per official test split). All sklearn test reports print before any CSV is written. Existing evaluation destinations are refused.

Each epoch prints **`sklearn.metrics.classification_report` directly** for validation. Binary threshold tuned on validation only; the checkpoint persists the chosen threshold, and the evaluation does not optimize using test labels. Early stopping and the tuning grid are controlled in YAML. TQDM covers preprocessing, integrity checks, loaders, threshold search, test and saving progress. Major short operations emit log messages.

To resume, set `training.checkpoint.resume: true` in the run YAML and preserve the original planned epochs and semantic settings. Resume verifies train/validation bytes, source/package/build identity and complete format-2 state; completed or early-stopped runs load without another epoch. Old incomplete checkpoints require explicit migration or a new run. Fresh runs refuse existing experiment artifacts. See the training protocol for crash recovery and reproducibility limits.

For ablations, change `model.geometry_mode` and give each mode/seed a distinct `project.run_name`; retain encoder revisions, splits, preprocessing and training settings. Supported controls are `static`, `no_joint`, `text_to_vision`, `image_to_text`, `no_preservation`, `no_relation`, `independent`, `conditional_gating`, alongside `bmrga`. Train each from a fresh run using the same commands. `no_joint` is mathematically equivalent to static here. Matched parameter count does not establish equal compute or scientific superiority; exact definitions and comparison IDs are documented in ABLATIONS.

## Hardware

Targets Linux with one NVIDIA GPU server with 48–96 GB VRAM, subject to actual validation and profiling. CPU workers are configurable from YAML; auto mode reserves main Torch threads and shares remaining affinity capacity across `worker_pool_budget: 2` persistent train/validation pools. BF16 applies to encoders and FP32 to geometric optimization. Local smoke must use separate tiny manifests; `max_samples_per_split` limits preparation and does not cap an existing full DataLoader manifest. Actual GPU fit, throughput, precision and peak VRAM remain unverified; follow the bounded server probe in STATUS before scaling.

Read `docs/STATUS.md`, `docs/CORE_SPEC.md`, `docs/DATA_CONTRACT.md`, `docs/AGENT_PROMPTS.md` **before changing code**. Every PR should have a narrow responsibility and checks; no stub/pass code or unverified scientific claims.
