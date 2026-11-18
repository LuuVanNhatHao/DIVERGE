# BMRGA-Net

Bidirectional Margin-Regularized Geometry Adaptation for image?text classification.
The network uses DeBERTa-v3 and SigLIP 2 FixRes encoders, shared projections and a
coupled constrained geometric adaptation layer. The inner solver is finite
unrolled projected gradient, not an exact QP layer. No graph/GNN or generative
LLM is used by the classifier.

Run directly on the Python/CUDA container supplied by Vast. No extra VM or
virtual environment is required.

## Run on Vast

If the image is missing project dependencies, install them once using its
existing Python. This command does not force-reinstall an already compatible
CUDA PyTorch wheel:

```bash
python -m pip install -r requirements.txt
```

With the raw dataset folders in place, run either benchmark with one YAML:

```bash
python scripts/run.py config/mirage_news.yaml
python scripts/run.py config/mm_health.yaml
```

The command automatically checks dependencies/CUDA, prepares missing data,
resumes an existing compatible checkpoint, trains, and evaluates the selected
checkpoint. A completed preparation is reused only when its protocol snapshot
matches. A completed evaluation is reused only when checkpoint, seed, mode,
test bytes and result provenance match. Existing research artifacts are never
silently overwritten.

A CUDA-enabled Vast image is required by the shipped defaults. If its PyTorch
cannot access the GPU or a required package is incompatible, startup stops
before dataset/model loading with the actual errors. Code does not install
packages, create environments or replace PyTorch during training.

## Automatic hardware settings

- `device: auto`: select the visible CUDA GPU.
- `precision: auto`: native BF16 when supported, otherwise FP16 on CUDA; explicit
  CPU smoke runs use FP32. Geometry always stays FP32.
- `batch_size: auto`: probe real model forward/backward memory at startup,
  selecting the largest fitting YAML candidate with room for Adam states,
  accumulated gradients and configured VRAM headroom.
- `eval_batch_size: auto`: independently calibrate inference memory.
- Auto accumulation preserves the configured effective optimizer batch of 32.
  It does not silently change learning rate or the experiment's global batch.
- Auto workers share CPU affinity capacity after reserving Torch threads across
  persistent train and validation pools. Pinning, prefetching, non-blocking
  transfers and CUDA fused AdamW are already enabled where applicable.

The selected device, precision, microbatches, accumulation and measured CUDA
memory are logged and serialized. Resume restores the saved plan without
reprofiling. Memory fit is not a promise of maximal throughput, 100% VRAM use or
immunity to other processes consuming GPU memory. Advanced YAML controls remain
available; ordinary Vast runs need no manual device/precision switches.

## Data layout

Paths are repository-relative and come from YAML:

```text
workspace/
??? BMRGA-Net/
??? data/
    ??? Mirage-news/    # official named Parquet shards
    ??? MM-Health/      # train_test_splited_data.json + extracted image folders
```

The separately supplied `data_unzip.py` is an optional full-archive download
utility, not an automatic training dependency download. Its extraction location
must match this layout. The workflow does not download datasets or move raw
files implicitly.

MiRAGeNews preserves train, validation and all five named tests. Generic
unlabeled `test-*` shards are not used. Verified real-pair reuse between
BBC DALL-E/SDXL and CNN DALL-E/SDXL tests is explicitly logged and preserved;
training/validation leakage and other overlaps still fail.

MM-Health raw labels are mapped explicitly: raw0?unreliable, raw1?reliable.
Normalized classes remain `[reliable, unreliable]`. Source-local article IDs use
collision-safe `(source,id)` identities while retaining the exact original ID.
The current original/original, first-image protocol is a restricted experiment,
not the complete official multiple-image/variant protocol.

See [DATA_CONTRACT](docs/DATA_CONTRACT.md) for evidence and remaining data risks.
A tiny smoke preparation must use its own paths: setting a sample limit does not
truncate an existing full manifest.

## Individual stages

These retain exactly one YAML argument:

```bash
python scripts/check_env.py config/mirage_news.yaml  # optional separate diagnosis
python scripts/prepare_data.py config/mirage_news.yaml
python scripts/train.py config/mirage_news.yaml
python scripts/evaluate.py config/mirage_news.yaml
```

Training/evaluation perform startup checks themselves; check_env is optional.
No extra CLI flags are needed. Use a different run_name for a new seed or mode.
The unified workflow automatically requests verified resume when last.pt exists.

## Results and scientific scope

Each epoch prints sklearn's classification_report after validation. Thresholds
and best checkpoints use validation only. Test reports print before summary.csv.
All meaningful long stages show tqdm or explicit status logging.

Outputs are under the YAML run directory: best.pt/last.pt, train_history.csv,
requested and resolved runtime settings, and evaluation/summary.csv with
prediction/probability/ID/confusion/provenance artifacts. Checkpoints contain
optimizer, scheduler, scaler, RNG, threshold, history, data/source/version and
resolved batch-plan state.

Modes are selected by model.geometry_mode: bmrga, static, no_joint,
text_to_vision, image_to_text, no_preservation, no_relation, independent,
conditional_gating. All use the same encoders and evaluation interface.
No-joint is mathematically equivalent to static here; parameter matching does
not establish equal capacity or compute. No benchmark superiority is claimed.

Current verification and exact commands: [VAST_RUNTIME](docs/VAST_RUNTIME.md).
Mathematics: [CORE_SPEC](docs/CORE_SPEC.md). Ablations: [ABLATIONS](docs/ABLATIONS.md).
Training: [TRAINING_PROTOCOL](docs/TRAINING_PROTOCOL.md).
Evaluation: [EVALUATION_PROTOCOL](docs/EVALUATION_PROTOCOL.md).
Historical audits and remaining scientific gates: [STATUS](docs/STATUS.md).
