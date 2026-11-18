# Direct Vast execution, 2026-11-18

Use the existing Vast Python/CUDA container. No additional VM or virtualenv is
required, and no training function installs dependencies or replaces PyTorch.

Run the first execution as separate stages from the repository root. Install
requirements once only if packages are missing or incompatible:

```bash
python -m pip install -r requirements.txt
```

Check the environment:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

Prepare the dataset:

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

Train and validate:

```bash
python scripts/train.py config/mirage_news.yaml
```

Evaluate the best validation-selected checkpoint:

```bash
python scripts/evaluate.py config/mirage_news.yaml
```

Wait for each command to finish before starting the next. For MM-Health,
substitute `config/mm_health.yaml` in the four stage commands. A compatible
preinstalled CUDA PyTorch satisfies requirements; there is no forced wheel
pin/upgrade. Training never installs packages. An unsupported Python/CUDA stack
fails before dataset/model loading with concrete diagnostics.

The combined workflow is optional:

```bash
python scripts/run.py config/mirage_news.yaml
```

## Repository-local raw data

Both shipped YAMLs use `data.storage_root: data`, relative to the repository:

```text
/workspace/BMRGA/data/Mirage-news/  # train-*.parquet and the other official shards
/workspace/BMRGA/data/MM-Health/    # JSON and extracted image directories
```

The user's server listing confirms these two folders inside the repository.
Their full contents and integrity remain to be checked by preparation. Lowercase
`data/mirage_news` and `data/mm_health` folders also present in that listing are
not selected implicitly. All source/search/prepared/log paths in YAML remain
inside the two explicitly selected dataset roots.

MM preparation now targets `data/MM-Health/prepared_original_v2/`, preserving the
previous incomplete `prepared/` attempt. Its explicit article-preservation policy
logs and audits same-source/same-label content collisions at distinct article
IDs within a split; it does not allow conflicting labels or cross-split leakage.
The audit is saved as `integrity_report.yaml` after all integrity checks pass.
Retry with `python scripts/prepare_data.py config/mm_health.yaml`; the raw data
and earlier outputs do not need to be moved or deleted. See DATA_CONTRACT.md for
the verified two-article example and the article-unit protocol interpretation.

The previously shipped `../data` paths resolved to `/workspace/data`; the failed
server preparation created only its log under that other directory, then stopped
because no `train-*.parquet` was found there. Current defaults correct this path
mismatch without moving/deleting either raw datasets or earlier artifacts.
`data_unzip.py` extracts relative to the shell's current directory; when using
the current defaults, run that optional helper from the repository root.

## Supplied Vast hardware evidence, 2026-11-18

The user's actual `check_env.py` log reports all 16 requirement version checks,
package imports and the AutoModel/AutoTokenizer/AutoImageProcessor API imports
passing. It identifies an NVIDIA GeForce RTX 5090 with 31.36 GiB VRAM,
capability `(12,0)` and compiled `sm_120` support. Tiny FP32 and BF16 CUDA
forward/backward kernels returned finite values; auto precision selected BF16.
The log reports PyTorch 2.15.0, CUDA 13.2 and Transformers 4.57.6.

This is supplied server-log evidence, not direct remote inspection. It does not
verify real pretrained encoder loading/backward, automatic model batch sizing,
full training, image integrity or benchmark performance. Preparation stopped at
the path mismatch before processing a training shard; the folder listing alone
does not certify a complete dataset.

## What the single command does

1. Configure logging, seed/CPU policy and automatic CUDA/precision selection.
2. Validate required packages and run tiny actual device kernels. Successful
   checks are cached within this process across prepare/train/evaluate stages.
3. Prepare missing official splits, or reuse complete manifests only with a
   matching preparation_config.yaml. A partial/different preparation fails
   rather than becoming a silent experiment change.
4. Load configured pretrained encoders; calibrate startup microbatches on CUDA
   when requested; train or restore a compatible last.pt automatically.
5. Evaluate the selected checkpoint with its saved validation threshold, or
   verify and reuse complete results for the same checkpoint/test bytes.

All individual stage scripts accept exactly one YAML argument. There are no
extra flags or user-written environment switches.

## Automatic hardware policy

Shipped defaults are device:auto, precision:auto and train/evaluation batches:auto.
require_cuda:true prevents an accidentally paid Vast job training on CPU. An
explicit CPU smoke configuration can opt out of that requirement. No synthetic
backbone is selected by production YAML.

Auto precision prefers native BF16; otherwise CUDA uses FP16 with GradScaler.
Explicit precision choices remain supported. CPU smoke uses FP32, and geometric
parameters/objective/solver remain FP32 with TF32 disabled.

Training candidates are 2/4/8/16/32, evaluation candidates additionally64/128.
The default effective optimizer batch remains32, matching the previous16×2
budget. Accumulation is derived exactly from selected microbatch size; learning
rates and loss normalization are not silently changed. Numeric batch/accumulation
values remain explicit overrides. Change the effective batch/candidate list only
when intentionally changing the research budget, not just to occupy idle VRAM.

CUDA calibration tries the largest requested candidate first and stops at the
first measured fit. It repeats already processed input tensors at full configured
shape with every probe token active, uses synthetic cyclic labels only for memory probing, and never reads
dataset labels to select a batch. A train probe performs actual forward/backward,
but no optimizer/scheduler step; evaluation probes use inference mode. Future
Adam moment memory and persistent accumulated-gradient buffers are accounted for.
Validation calibration reserves optimizer memory; standalone testing does not.

The budget is bounded by both90% of total memory and free memory minus2GiB
headroom. These are YAML controls, not a claim that every GPU should use exactly
that amount. Only torch.cuda.OutOfMemoryError is recovered during startup probing;
other errors propagate. Model weights, registered buffers, per-module modes,
Python/NumPy/Torch/CUDA RNG and empty-gradient state are restored. Probes do not
produce scientific metrics. Actual training OOM is not silently retried with a
different optimizer trajectory.

Selected sizes/precision and actual CUDA peak allocation/reservation are logged.
runtime_config.yaml separates requested configuration from resolved training
settings. Complete checkpoints persist resolved_batching; resume restores it
without recalibrating and validates effective-batch/precision/scheduler identity.
Evaluation records its independently resolved inference plan in the manifest.

Auto workers reserve the main Torch thread budget and share remaining affinity
capacity across two persistent pools. Pinning, prefetching, nonblocking transfers,
gradient checkpointing and fused CUDA AdamW remain enabled as configured.

This chooses a measured memory fit within the scientific batch budget. It does
not promise100% VRAM, maximum examples/sec or immunity to another process taking
memory later. Real 48–96GB GPU throughput/VRAM must be measured on that instance.

## Release-specific data repairs

MM raw label0 is unreliable and1 reliable, verified against local records and
five explicit official few-shot examples. YAML now records that mapping.
Normalized labels remain reliable0/unreliable1. Composite source/article IDs
retain original_id and source_group; source-local numeric collisions no longer
become false article leakage. The first-image original/original restriction is
still explicit and does not reproduce the full official variant/multi-image
protocol. Exact-text overlap and image-content risks remain separate audits.

MiRAGeNews real-pair reuse is allowed only for the explicit same-publisher
test2/test4 and test3/test5 pairs, with equal real labels and visible warnings/
counts. Train/validation leakage, fake-pair reuse and other test overlaps still
fail. No official sample is dropped, relabeled or moved to another split.

## Verification boundary

Local development remains CPU-only and below the declared Transformers floor.
Test-only isolation configurations explicitly disable startup compatibility checks
and inject tiny local backbone/processor factories; they are not pretrained/GPU
certification. Production defaults keep both startup checks and CUDA requirement
enabled. No packages, model weights or full benchmarks were downloaded or trained
locally for this change.

Executed suites:

```text
python -B -m unittest discover -s tests -p test_auto_batching.py -v
8 tests in0.884s: OK (includes full-token-mask guard)
python -B -m unittest discover -s tests -p test_runtime_auto.py -v
9 tests in0.039s: OK
python -B -m unittest discover -s tests -p test_data_contract.py -v
33 tests in25.904s: OK(skipped1 Windows symlink privilege)
python -B -m unittest discover -s tests -p test_pipeline_integration.py -v
1 connected test in6.607s: OK
python -B -m unittest discover -s tests -p test_workflow.py -v
10 orchestration tests in1.283s: OK
```

The connected case used two raw records per official split, actual preparation/
loader/DualEncoders/projections/BMRGANet/geometry, CPU auto batches, one epoch/
update, saved plan/no-op resume and one five-split evaluation. Factory injection
alone replaces pretrained loading. The CUDA selection/memory/OOM tests are
mocked; tiny CPU forward/backward verifies probe-state restoration.

A selected regression run excluded the already executed connected case and three
older separate train/evaluation integration cases to preserve the one-epoch/
one-evaluation local budget:127 tests in15.051s,125passed/two skips (CUDA and
Windows symlink privilege). It covers unchanged geometric gradients/QP reference,
sklearn metrics, thresholds, finite serialization, stopping, optimizer continuity,
new mapping/identity/overlap policies and all five one-YAML entrypoints.

The ten orchestration units verify stage ordering, preparation provenance,
automatic resume, successful result reuse and rejection of changed test images,
missing artifacts, threshold corruption and foreign checkpoint/seed/mode.
Full data, real pretrained execution, model-level CUDA performance and scientific
comparisons remain unverified. The supplied real RTX 5090 log verifies only the
package/import and tiny-device checks described above.
