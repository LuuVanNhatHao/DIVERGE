# Task 4: training and validation protocol

## Reliability-aware core follow-up

The canonical full model uses the mechanism in
[RELIABILITY_GEOMETRY.md](RELIABILITY_GEOMETRY.md). Optional
`training.auxiliary_losses.eta_base` and `eta_modality` add genuine base joint and
base unimodal CE branches; both default to zero. All enabled classification sums
use the same class-weight denominator within an accumulation window, while the
relation regularizer retains its sample-mean scaling. Memory calibration includes
the enabled branches. Validation/test report classification-only loss, including
enabled auxiliary CEs, preserving the historical separation from regularization.
Direct sklearn reports, threshold selection and early stopping remain unchanged.
Exact resume still binds configuration/source/runtime; archived weight
compatibility is not permission to resume under revised geometry. Current tiny
training/resume evidence is in [CORE_VERIFICATION.md](CORE_VERIFICATION.md).

2026-11-18 update: [VAST_RUNTIME.md](VAST_RUNTIME.md) documents automatic startup
checks and hardware microbatches, with requested/effective settings separated.
Checkpoints now also save resolved_batching and restore it without profiling;
effective optimizer batch and scientific objectives are preserved. Direct Vast
execution does not require a separate environment or manual device/AMP switches.

Task 6 follow-up: [FINAL_AUDIT.md](FINAL_AUDIT.md) records the connected pipeline
and current evidence. Train/environment/preparation log destinations now reject
artifact collisions, auto workers share a two-pool CPU budget and checkpoint
identity includes resolved Torch threads/CPU affinity. The historical Task 4
results below do not claim actual pretrained/GPU equivalence.

Task 5 follow-up: [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) supersedes the
earlier partial evaluation-configuration risk listed below. All inference
semantics are now checked and test results use an exclusive attributed output
directory. Source identity now covers all executable scripts. Historical Task 4
commands/results below remain unchanged; full Task 5 regression passed 100 tests
with two hardware/OS skips.

Verified locally on 2026-11-17. Training-engine implementation and the permitted
one-epoch CPU fixture verification are complete. This is software verification,
not a benchmark result, real-pretrained validation, or a full GPU resume trial.
The BMRGA objective and model architecture were not changed in this stage.

## Files and responsibilities

| File | Change and reason |
|---|---|
| `src/bmrga/engine/runner.py` | Correct weighted gradient accumulation, finite checks, clipping/AMP update accounting, AdamW groups and fixed-horizon scheduling; per-epoch progress/reporting; validation-only selection; checkpoint commit/recovery and resume orchestration. |
| `src/bmrga/engine/checkpoint.py` | Separate checkpoint identity/state validation from training: configuration, source/package/build identity, train/validation content fingerprints, RNG, history, horizon and early-stopping invariants. |
| `src/bmrga/engine/metrics.py` | Validated probability/label inputs, configurable threshold objectives/ties, direct sklearn reports, fixed-class macro-F1 and explicit undefined AUC. |
| `src/bmrga/utils/io.py` | Finite, atomic YAML/JSONL/CSV/Torch writes with unique sibling temporary files, flush/fsync/replace and cleanup on failure. |
| `src/bmrga/utils/config.py` | Validate optimization, threshold, stopping, accumulation, persistence and logging settings before model construction. |
| `scripts/train.py` | Expose a callable `main(config_path)` for the same one-YAML executable interface. |
| Both production YAMLs | Document existing class-weight options, threshold tie rules and resume horizon. Production values were preserved. |
| `tests/test_metrics_io.py`, `tests/test_training_engine.py` | Permanent download-free regressions for serialization, metrics, optimization and the actual training entrypoint with temporary fixtures. |
| README, STATUS, VERIFICATION, ENGINE_AUDIT and this document | Record executed evidence and distinguish local implementation from unresolved deployment/protocol checks. |

No dependency was added or installed for Task 4. The data loader, encoders and
geometric mathematical objective were left unchanged.

## Optimization and loss accounting

AdamW separates trainable Transformer backbone parameters from projection and
geometry parameters using the two YAML learning rates. Frozen parameters are
excluded; fused AdamW is selected only for actual CUDA parameters. Scheduling is
linear warmup followed by cosine decay over the original planned number of
optimizer updates, not the number of minibatches. The horizon is
`ceil(len(train_loader) / accumulation_steps) * epochs` and cannot change on
resume.

For an effective accumulation window W with minibatches b, n_b samples, N_W
total samples and positive class weights a_y, the accumulated loss is

```text
L_W = sum_b sum_i a[y_i] * CE(logits_i, y_i) / Z_W
      + sum_b (n_b / N_W) * R_b
Z_W = sum_b sum_i a[y_i]             # Z_W = N_W without class weights
```

`R_b` is the model's scalar relation regularizer. CPU minibatches are buffered to
determine the actual window denominator; only one GPU graph is retained at a
time. The last partial window and unequal weighted minibatches therefore receive
the correct normalization. Reported epoch training loss aggregates weighted CE
numerators/denominators and sample-weighted regularizers. Validation loss is
unweighted summed CE divided by the total number of samples, including a short
last batch. Automatic class weights use training labels only; an absent training
class fails explicitly instead of creating an infinite weight.

Encoder autocast follows YAML precision; the existing network keeps geometric
optimization in FP32. CUDA FP16 uses native GradScaler. Gradients are unscaled
before clipping. Nonfinite logits, loss, probabilities or geometry diagnostics
fail explicitly. Native FP16 overflow may visibly skip an optimizer update and
back off its scale; the scheduler then stays unchanged. Non-AMP invalid gradients
fail, and an epoch with no successful update fails. Serialized floating tensors,
optimizer state and result scalars are checked for NaN/Inf before publication.

Each train/validation epoch displays tqdm with loss, learning rate and actual
geometry diagnostics (`dT`, `dV`, projected residual and box violation when
present). Short stages log their status. This includes identity checking,
threshold search, checkpoint saving and history restoration.

## Validation, threshold and stopping

Training opens only the train and validation loaders. Tests deliberately make
the validation label order differ from training and assert that the threshold
tuner receives the actual validation labels/probabilities. It never opens test
manifests or predictions.

After every completed validation epoch, `runner.train` directly calls and prints
`sklearn.metrics.classification_report`. Both text and dictionary reports in
the metrics helper also come directly from sklearn. The configured class
universe is always supplied, including absent classes; macro-F1 consequently
has the same meaning for selection and reporting. Undefined AUC is `None`
(blank in CSV), not a fabricated numeric result.

Binary prediction is `probability[:, 1] >= threshold`, with positive index 1
validated. YAML controls the inclusive `linspace(min, max, num_steps)` grid,
objective (`macro_f1`, positive-class `f1`, or `balanced_accuracy`) and tie rule
(`lowest`, `highest`, or `closest_to_0.5`). Scores within 1e-12 tie; equal
distances from 0.5 choose the lower threshold. Disabled tuning uses 0.5.
Multiclass uses argmax without threshold tuning.

Early stopping and best selection share YAML metric, mode and `min_delta`.
Improvement is strictly above `best_score + min_delta` in max mode or below
`best_score - min_delta` in min mode. Every other epoch increments `bad_epochs`;
stopping occurs at configured patience when enabled. Selection never uses test
labels. Final testing consumes the checkpoint threshold without tuning.

## Checkpoint and resume contract

The complete format-2 checkpoint contains model, optimizer, scheduler, scaler,
completed epoch, configuration, current validation threshold, best threshold,
best epoch/score, patience counter, early-stopped flag, successful update count,
planned horizon, complete history, data/environment identities, and Python,
NumPy, CPU Torch and applicable CUDA RNG states.

`last.pt.threshold` belongs to its current weights. `best_threshold` is separate
selection bookkeeping; `best.pt` contains the selected epoch's weights and that
epoch's own threshold. A serialization regression verifies different current
and best thresholds without running another epoch.

`last.pt` is atomically published first as the authoritative completed-epoch
commit, followed by an improved `best.pt` and `train_history.csv`. Resume
regenerates CSV from embedded history, preserving completed rows and consecutive
epoch numbers. If the newly selected best is the committed last epoch, a missing
or stale best artifact can be reconstructed from last. An unreconstructable
older best explicitly fails. Fresh runs refuse existing experiment artifacts.

Resume requires the same planned epochs, batch/accumulation policy, scientific
configuration, preprocessing and dataset protocol. Only logging, environment
check settings and the resume flag are ignored by semantic configuration
comparison. Actual package/build/device identity remains checked independently.
SHA256 covers normalized train/validation records plus their text/image bytes,
all `src/bmrga/*.py`, `scripts/train.py` and requirements. Recorded versions
include Python/platform/Torch/CUDA, Transformers, tokenizer/image processing,
serialization and all declared runtime packages. Modifying an image in place is
detected. No test split is fingerprinted by training.

Resume validates the horizon, identities, history, threshold association,
`bad_epochs == epoch - best_epoch`, stop flag and scheduler/update counters
before restoring training state or rewriting history/snapshots. The original
`resolved_config.yaml` is preserved; `resume_config.yaml` records the resumed
invocation. Old incomplete checkpoint formats require explicit migration or a
new run; silent legacy resume is unsupported.

Model/processor/loader reconstruction happens before restoring RNG **last**.
Sampler and worker generators are isolated from model RNG and derived from
seed/epoch/role. Loading an already completed or early-stopped run performs no
additional training or validation. Current preprocessing is deterministic;
equivalence for future random transforms in persistent workers is not claimed.
With `project.deterministic: false`, saved RNG does not promise bitwise CUDA
determinism. Mid-epoch resume is unsupported; resume begins after the last
committed epoch.

## Executed verification

Commands ran from the repository root in the existing Python environment:

```text
python -B -m unittest discover -s tests -p test_metrics_io.py -v
Ran 14 tests in 0.657s: OK

python -B -m unittest discover -s tests -v
Ran 89 tests in 28.625s: OK (skipped=2)
```

The final run contains **87 passed**, with skips for Windows symlink privilege
(WinError 1314) and unavailable CUDA. It includes 11 training-engine tests and
14 metrics/I/O tests, alongside all data, encoder and geometry regressions.
Actual final stdout included:

```text
One-epoch smoke: 4 train / 4 validation, batch2, real loader and BMRGA backward;
tqdm/report/validation-only threshold/checkpoints/no-op resume verified
(not benchmark results)
```

The integration case invokes the actual `scripts/train.py` through `runpy` with
one temporary fixture YAML. Only processor/network factories are replaced in the
test: local WordLevel tokenization and SiglipImageProcessor decode actual fixture
images, and tiny trainable modality encoders feed real BMRGA geometry (dimension
16, rank 8, two classes, two subprototypes). Four train and four validation
examples, batch size 2, accumulation 2 and **one epoch** yield one optimizer
update. Finite/nonzero gradients and changed parameters are asserted. Captured
tqdm reaches 2/2 with loss/LR/geometry; actual sklearn report output is checked.
No benchmark test split, real pretrained weight or download is involved.

The same fixture then loads the completed checkpoint with zero extra forwards
or updates, verifies model/optimizer/scheduler/scaler and exact subsequent RNG
draws, and checks unchanged history/checkpoint bytes. Deleting temporary best
and CSV tests recovery without another epoch; modifying a fixture image tests
resume rejection. Separate tiny tensor/metadata units check the next optimizer
and scheduler update after state roundtrip, weighted partial accumulation,
sample-mean validation loss, current/best threshold separation, history append,
stopping, NaN failure, configuration rejection and simulated AMP skip. They do
not constitute a second training epoch or real CUDA AMP validation.

An initial concurrent Torch import hit Windows paging-file WinError 1455;
serializing Torch test processes resolved it. An initial targeted training run
had a stale test error-message expectation and exposed missing direct-helper
validation of zero accumulation; both were corrected before the successful
final suite. No dependency installation or OS change was made.

Installed-distribution/specifier checks were rerun before the final suite:
all 15 requirements passed except Transformers 4.48.3 versus `>=4.49,<5`.
Task 4 fixture isolation uses locally available APIs and does not certify the
target pretrained stack. Torch is 2.8.0+cpu. Existing environment conflicts and
the earlier environment-check failure remain documented in ENGINE_AUDIT and
ENCODER_COMPATIBILITY.

An additional `python -B -` import/compile/configuration probe passed: **17
modules imported, 29 Python files compiled**, and both shipped YAMLs passed
strict validation and production-value assertions. It also asserted that neither
real dataset's configured `prepared/` directory exists. The probe imports every
module found by `Path('src/bmrga').rglob('*.py')`, compiles source/scripts/tests
with `compile`, and calls `read_config` for both YAML paths. No bytecode is kept.

Both production YAMLs retain epochs 12, train batch 16, evaluation batch 32,
accumulation 2, dimension 256, BF16, BMRGA mode, unrestricted split sizes and
resume false. Temporary fixture YAMLs never replaced them. All temporary smoke
images/manifests/checkpoints/output/log directories are removed after checks;
permanent regression test source remains. Official raw splits are untouched.
One orphan `.training-audit-*` fixture left by the interrupted test process was
removed after verifying its resolved parent is the repository's
`data/mirage_news/`. Final repository `data/` and `outputs/` inspection contains
only the original directory skeletons and `.gitkeep` files; no smoke artifacts
or downloaded model cache remains.

## Remaining verification and risks

- Real target pretrained end-to-end training on a supported Transformers build
  has not run locally. MM-Health label/protocol auditing and full real-data
  integrity remain open in DATA_CONTRACT.
- Actual CUDA BF16/FP16 overflow/scaler behavior, clipping, fused AdamW, pinned
  transfers, worker throughput, peak VRAM and Blackwell compatibility require
  GPU validation. The AMP skip regression simulates the scaler policy.
- Multi-epoch uninterrupted versus resumed real-pretrained CUDA trajectories
  and persistent multiprocessing workers remain unverified. Local evidence is
  one epoch, a no-op full-state reload and a next-update unit comparison.
- The historical partial inference-configuration comparison was repaired in
  Task 5 and checked in the connected Task 6 pipeline. Actual pretrained/GPU
  evaluation and full real-data protocol verification remain separate gates.
- Finite unrolled BMRGA optimization and its scientific gating/bypass risks
  remain as documented in CORE_SPEC; training smoke scores are not scientific
  evidence.
