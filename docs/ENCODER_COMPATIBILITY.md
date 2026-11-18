# Task 2: encoder and runtime compatibility

## SentencePiece generated-protobuf repair, 2026-11-18

The supplied Vast training traceback exposes an incompatible dependency pair:
SentencePiece 0.2.3 loads `sentencepiece_model.proto` generated with Protobuf
7.36.1, while the runtime is 6.33.6. The [upstream v0.2.3 generated source](https://raw.githubusercontent.com/google/sentencepiece/v0.2.3/python/src/sentencepiece/sentencepiece_model_pb2.py) confirms that version check. Earlier checks imported `sentencepiece`
and `google.protobuf`, but the generated submodule was first imported during
DeBERTa's slow-to-fast tokenizer conversion. Passing top-level package imports
therefore did not establish tokenizer conversion compatibility.

The requirements now limit SentencePiece to `>=0.2.0,<0.2.3`, retaining
`protobuf>=4.25,<7`. The [official SentencePiece v0.2.2 generated module](https://raw.githubusercontent.com/google/sentencepiece/v0.2.2/python/src/sentencepiece/sentencepiece_model_pb2.py)
uses the descriptor/builder wrapper without the newer runtime-7 version guard.
This repair follows the [Protobuf cross-version policy](https://protobuf.dev/support/cross-version-runtime-guarantee/):
generated code must not require a newer runtime than the installed one. The
narrow range is the repository's supported dependency choice, not evidence that
every package version, wheel build or full encoder combination was executed.

Startup import checks now exercise the actual SentencePiece generated-proto
path and the Transformers fast-conversion protobuf loader, including a tiny
ModelProto serialization/parse check. Concrete incompatibilities are reported
before dataset/model loading; no model or dataset is downloaded for this probe.
Disabling YAML import checks also disables this deeper compatibility probe.
The fast-tokenizer YAML setting and BMRGA model/geometry remain unchanged.

On the affected existing Vast Python stack, run each command separately after
pulling the fix:

```bash
git pull --ff-only
```

```bash
python -m pip install "sentencepiece>=0.2.0,<0.2.3"
```

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/train.py config/mirage_news.yaml
```

The installation command targets only the incompatible SentencePiece package;
compatible CUDA PyTorch and the current Protobuf runtime are retained. The
completed preprocessing need not be repeated. Fixed-server tokenizer loading,
actual pretrained encoder forward/backward and full GPU training remain pending
until their own successful logs are supplied.

Current local checks after this repair:

```text
python -B -m unittest discover -s tests -p test_runtime_auto.py -v
Ran 9 tests in 0.146s: OK
python -B -m unittest discover -s tests -p test_encoders_runtime.py -v
Ran 16 tests in 8.837s: OK (skipped=1, unavailable CUDA)
python -B -m unittest discover -s tests -p test_tokenizer_dependencies.py -v
Ran 9 tests in 19.101s: OK
```

The three suites contain 34 cases: 33 passed and one CUDA skip. The targeted
suite rejects the supplied gencode/runtime mismatch before model loading,
malformed/wrong generated schemas and converter failures; it verifies disabled
import checks, slow-tokenizer behavior and cache separation by fast-tokenizer
policy. A real two-text tiny SentencePiece-to-DebertaV2TokenizerFast conversion
also passed without any target checkpoint download.

The direct generated-proto and Transformers converter-loader probes pass with
installed SentencePiece 0.2.2 and Protobuf 6.33.6. Local Transformers 4.48.3 is
below the supported floor, so this verifies the concrete dependency path and
tiny architecture isolation, not supported-version target checkpoint execution.
No packages were installed locally, no checkpoint/dataset was downloaded and no
training epoch was run for this repair.

Task 6 follow-up: current integration evidence and conditional GPU procedures
are in [FINAL_AUDIT.md](FINAL_AUDIT.md) and STATUS. Auto workers now share remaining
CPU affinity capacity after reserving main Torch threads across
`training.worker_pool_budget: 2` concurrent persistent pools; explicit worker
settings remain overrides. Actual pretrained/GPU compatibility is still
unverified. The connected smoke retained DualEncoders/projections/network and
replaced only pretrained loading with explicit tiny local test backbones.

Completion record: 2026-11-17. Encoder/runtime engineering is implemented and locally checked with tiny randomly initialized Transformers models. **Target pretrained weights, a supported-version execution matrix, CUDA/BF16 GPU execution, peak VRAM and Blackwell deployment remain unverified.** The user-authorized lightweight isolation path was used because neither target checkpoint was cached and the active PyTorch build is CPU-only.

## Files and responsibilities

| Files | Change and reason |
|---|---|
| `src/bmrga/models/encoders.py` | Explicit AutoConfig/AutoModel tower selection, complete-weight checks, guarded output pooling, shared projection, freeze/unfreeze, checkpointing and explicit processor selection |
| `src/bmrga/models/network.py` | Apply configured encoder autocast and an explicit FP32 geometry boundary; the BMRGA objective is unchanged |
| `src/bmrga/data/loader.py` | Preserve published processor resizing, validate tensors, honor selected-device pinning and log worker/prefetch/persistence settings |
| `src/bmrga/utils/runtime.py` | YAML device/precision/transfers, deterministic setup, CPU fallback and actual tiny CUDA kernel probes |
| `scripts/check_env.py` | Enforce installed dependency versions/imports, aggregate failures, inspect runtime hardware without downloading models |
| `requirements.txt` | Torch 2.6 floor for current binary-weight loading, Transformers 4.x boundary, Hub <1 and explicit protobuf dependency |
| `config/mirage_news.yaml`, `config/mm_health.yaml`, `src/bmrga/utils/config.py` | Explicit loading revisions/cache/processors/checkpointing and validated runtime/environment settings |
| `src/bmrga/engine/runner.py` | Minimal integration of selected device and YAML transfers; fused AdamW depends on actual parameter devices. Losses, thresholds and epoch logic were unchanged |
| `tests/test_encoders_runtime.py` | Permanent two-example architecture, schema, processor, gradient, freeze, optimizer and runtime regressions |
| `docs/ENCODER_SOURCES.md`, this report and status/readme verification links | Primary-source evidence, exact outcomes and compatibility boundaries |

No mathematical objective, constraint, projection or iteration in `models/geometry.py` was changed. No synthetic production backend exists: module injection is an explicit test/dependency-injection interface, and normal construction always loads the configured pretrained sources.

## Target and version contracts

| Target | Published configuration and adapter |
|---|---|
| `microsoft/deberta-v3-base` | `model_type: deberta-v2`; AutoModel selects DebertaV2Model. The base output supplies hidden states without a required pooler; padding-aware mean pooling accumulates in FP32 |
| `google/siglip2-base-patch16-224` | SigLIP 2 **FixRes**, published `model_type: siglip`; select `vision_config` and load AutoModel's SiglipVisionModel. The unused text tower is excluded |
| FixRes image processor | AutoImageProcessor with slow Siglip preprocessing by default. Published resize/rescale/normalization executes directly; the loader no longer resizes with a different preliminary PIL interpolation |

The YAMLs pin the publicly inspected repository revisions:

- Text: `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`.
- Vision: `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`.

These pins identify repository versions; weight files were not downloaded or hashed locally. Tagged Transformers 4.49 source mappings support these Auto classes. Native `model_type: siglip2`/NaFlex is different, begins in ordinary Transformers 4.50, and is outside this fixed-resolution adapter. Transformers 5 is outside the declared contract. See [ENCODER_SOURCES.md](ENCODER_SOURCES.md) for primary URLs, pinned sources and exact tiny architecture commands.

The declared ranges are `torch>=2.6,<3`, `transformers>=4.49,<5`, `huggingface-hub>=0.27,<1`, plus `sentencepiece>=0.2.0,<0.2.3` and `protobuf>=4.25,<7`. The DeBERTa repository publishes a `.bin` checkpoint; recent Transformers requires Torch >=2.6 for that loading path. SentencePiece/protobuf are explicit because fast DeBERTa tokenizer conversion can require them. The real target SentencePiece assets/conversion were not exercised locally. A version range is a dependency contract, not a claim that every permitted release combination was tested.

## Explicit loading and fallback behavior

- `AutoConfig` supplies dimensions; no default width such as 768 is guessed. Both projections use YAML `embed_dim: 256`.
- AutoModel loading requests loading diagnostics and rejects missing/mismatched weights or loading errors. Vision-only extraction permits only the known unused full-checkpoint keys `text_model.*`, `logit_scale`, `logit_bias`; other unexpected vision keys raise.
- Compatible rank-2 pooled fields are preferred. Otherwise compatible rank-2/3 hidden states, mapping/ModelOutput, tensor and tuple forms are handled explicitly. Unsupported ranks/widths, empty text masks and nonfinite embeddings raise.
- `image_processor_backend: auto` uses AutoImageProcessor. `siglip` deliberately selects the slow SiglipImageProcessor fallback. It is a YAML choice, not a retry after an arbitrary download/configuration error. The local processor roundtrip tests compare both outputs exactly.
- `text_tokenizer_use_fast` explicitly selects fast or slow AutoTokenizer behavior. No missing tokenizer/model is replaced with a dummy or random production implementation.
- Network, missing-file and malformed configuration errors propagate. `local_files_only: true` provides cache/local-only operation; no fallback downloads a model behind a failed local-only request.

## Runtime behavior and configuration

| YAML key | Shipped setting / behavior |
|---|---|
| `model.text_revision`, `model.vision_revision` | Source revisions pinned above |
| `model.cache_dir` | `outputs/pretrained_cache`, resolved from project root |
| `model.local_files_only` | false; training may fetch pretrained assets when deliberately run. Tests use local files/injected tiny modules only |
| `model.text_tokenizer_use_fast` | true |
| `model.image_processor_backend`, `model.image_processor_use_fast` | auto, false |
| `model.freeze_text`, `model.freeze_vision` | false; frozen backbones stay in eval mode while projection heads remain trainable |
| `model.gradient_checkpointing`, `model.checkpoint_use_reentrant` | true, false; unsupported requested checkpointing raises explicitly |
| `training.device` | auto; cpu/cuda can be selected explicitly |
| `training.precision` | bf16 for supported CUDA encoder operations; CPU fallback runs FP32 |
| `training.non_blocking_transfer` | true, effective for CUDA transfers; IDs and host metadata are preserved |
| `training.num_workers`, `max_workers` | auto, 16; explicit zero workers is supported |
| `training.pin_memory`, `prefetch_factor`, `persistent_workers` | true, 2, true; pinning applies to selected CUDA, and prefetch/persistence are omitted when workers=0 |
| `training.cublas_workspace_config` | `:4096:8`, set before CUDA initialization when deterministic mode is requested |
| `environment.requirements_file`, `log_file`, `check_imports`, `cuda_probe_size` | requirements.txt, environment.log, true, 16 |

`set_encoder_trainable(text=..., vision=...)` supports unfreezing. Call it before optimizer construction or rebuild optimizer groups afterwards. It changes backbone gradients/modes while preserving normal whole-model eval behavior and trainable projection heads. Checkpointing uses the configured reentrant policy and was exercised with backward on both tiny real architecture classes.

The optimizer's backbone group contains exactly trainable `encoders.text.*` and `encoders.vision.*`. Projection and geometry parameters form the BMRGA-head group at the separate YAML learning rate. Tests check parameter identities, complete/disjoint coverage, learning rates and frozen cases. CPU selection does not accidentally request fused CUDA AdamW on a host where a GPU merely exists.

Geometry inputs/parameters/outputs retain FP32 under encoder autocast. CPU outer-BF16 tests check finite full-network backward and FP32 logits/regularizer. On GPU, the existing `training.tf32` setting still controls allowed FP32 matmul arithmetic; set it false for strict IEEE FP32 numerical reference comparisons. GPU mixed-precision execution has not been measured here.

Worker options were verified for workers 0/2 without spawning worker processes. Worker throughput, pinned host transfers and persistent-worker resume equivalence require the intended host. Task 4/6 completed bounded CPU checkpoint/RNG integration; actual multi-epoch GPU equivalence remains unverified.

Selecting only the SigLIP vision tower changes state/optimizer layout relative to starter checkpoints containing its unused text tower. Historical checkpoint migration is not implemented or claimed. Strict loading should expose such a mismatch; do not silently discard arbitrary checkpoint state. Experiment resume equivalence remains part of the separate engine gate.

## Hardware/deployment checks

`check_env.py` checks every declared requirement and optional imports, then reports hardware independently even when a version fails. It never downloads a model. CPU-only wheels are identified explicitly. CUDA checks report device capability, compiled architectures, BF16 support and actual finite tiny FP32/configured-precision forward/backward kernels followed by synchronization and process peak allocation.

For Blackwell, official PyTorch 2.7 introduced CUDA 12.8 wheels. Native architecture support or compatible PTX and driver support still matter. An absent architecture string alone is not treated as proof of failure, and a listed string alone is not proof of success. The runtime probe exercises actual kernels, with clear limits: successful tiny matmuls do not validate full encoder operations or deployment capacity. Primary guidance: [PyTorch 2.7](https://pytorch.org/blog/pytorch-2-7/) and [NVIDIA Blackwell compatibility](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/).

No Blackwell GPU was available locally. An NVIDIA RTX 3050 was visible to the host previously, but active PyTorch is `2.8.0+cpu`; CUDA is unavailable and no peak VRAM value is reported. No zero/fake VRAM measurement substitutes for an actual CUDA run.

## Commands, actual outcomes and limits

Local package metadata: Python 3.10.0, Torch 2.8.0+cpu, Transformers 4.48.3, protobuf 6.33.6, Hub 0.30.2. Transformers is below the declared supported floor. Tiny actual architecture/Auto API checks on this installation establish interface isolation only; neither target pretrained weights nor supported-release execution is certified.

The prior complete suite ran:

```powershell
python -B -m unittest discover -s tests -v
```

It initially reported **42 tests in 17.764s, 40 passed and 2 skipped**. After strengthening the raw text/PIL image -> AutoTokenizer/AutoImageProcessor -> tiny encoder -> backward test, the final completion run on 2026-11-17 reported:

```text
Ran 42 tests in 26.942s

OK (skipped=2)
```

**40 passed.** The two explicit skips are unavailable Windows symlink privilege (`WinError 1314`) and unavailable CUDA/VRAM. Both projected embeddings were `[2,256]`, finite, with finite gradients in both backbone and projection paths. This is random tiny architecture evidence, not target pretrained validation.

Coverage includes actual tiny random DebertaV2/SiglipVision models, actual local AutoModel weight roundtrips and full-to-vision-only exact weight equality, real local tokenizer/image processor roundtrips, explicit fallback equivalence, `[2,256]` projections, finite backbone/head gradients, freeze/unfreeze/checkpointing, FP32 geometry, optimizer groups, worker configuration, CPU precision/device behavior and complete dependency-error reporting. Each model case uses two examples and no training epoch.

One optional isolated version-install attempt was made:

```powershell
python -m pip install --target .task2-transformers --no-deps --no-cache-dir --disable-pip-version-check --no-input --retries 0 --timeout 10 transformers==4.49.0
```

It exited 1: the configured package source returned no matching distributions. No package was installed and the target directory did not exist afterwards. This is a local package-source limitation, not a claim that release 4.49.0 does not exist. No installation retry or global environment mutation was performed.

The supported production interface remains one YAML argument:

```powershell
python scripts/check_env.py config/mirage_news.yaml
python scripts/check_env.py config/mm_health.yaml
```

Actual final CLI command (Python `-B` prevents retained bytecode; script arguments remain one YAML):

```powershell
python -B scripts/check_env.py config/mirage_news.yaml
```

Actual result: **exit 1**, one declared requirement failure: `transformers: installed 4.48.3, requires <5,>=4.49`. All 15 declared packages were inspected; the other version checks passed, and all imports plus AutoModel/AutoTokenizer/AutoImageProcessor symbols succeeded. The independent hardware report was:

```text
device=cpu, cuda_available=False, torch_cuda=None,
cuda_probe=not_run, peak_allocated_bytes=None
```

This is an expected environment incompatibility being correctly detected, not a passing deployment check. The generated `environment.log` is summarized here and removed during cleanup. Temporary architecture/tokenizer/processor checkpoints, fixture data, attempted-install directory and bytecode/IDE artifacts are not retained.

Final completion checks also imported all **16 package modules**, compiled all source/script/test files in memory, validated both YAMLs with shared dimension 256 and unchanged official data splits/sample limits, and checked local documentation links: **PASS**. Cleanup verified the original `data/` and `outputs/` skeletons contain only their original `.gitkeep` files.

Resolve the reviewed requirements once on the intended host, run its CUDA probe, then perform a two-example **real pretrained** forward/backward before claiming D2 GPU/pretrained completion. No full-dataset training/evaluation or benchmark download is needed for that check. Local Task 2 engineering and the explicitly permitted isolation smoke are complete; real pretrained/GPU verification remains pending.
