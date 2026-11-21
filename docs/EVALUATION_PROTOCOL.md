# Task 5: validation-locked evaluation

The current reliability-aware core records confidence/budget values, actual
classifier-margin changes and explicit solver stopping metadata. Full and
same-checkpoint mechanism interventions share the configured adaptive policy;
the base is explicitly zero-step, and fixed-step sweeps/numerical references are
separately labeled. Adaptive inference remains disabled by default and cannot
replace the inference rule used for validation selection after viewing test
results. See [CORE_VERIFICATION.md](CORE_VERIFICATION.md) for bounded checks.

2026-11-21 research extension: the common suite injects its YAML-declared
`evaluation.research` protocol into each generated run. Evaluation seals
per-sample interventions, geometry/solver diagnostics and raw-input corruption
results before the controller may retire weights. Test thresholds stay fixed
at the checkpoint's validation choice. The research inventory and original test
outputs must both pass independent hash/coverage validation before reuse or
deletion. Shared-reference groups and seed/group statistics use retained CSVs;
they need no retired weights. Their distinct estimands and numerical-reference
limitations are in [RESEARCH_UPDATE.md](RESEARCH_UPDATE.md). Historical Task 5
evidence below does not establish that these new studies have been measured.

2026-11-19: evaluation exports fusion mode, actual head parameters, full-test
solver diagnostics, ECE/Brier, and conditional within-split Wilson intervals.
SNLI-VE uses argmax with no binary threshold fitting; its repeated image
premises suppress binomial intervals. Predictions contain `group_pair_sha256`
and available `group_image_id` for cluster bootstrap. Optional profiling writes
warmup/repeated synchronized model-forward timings in `inference_profile.yaml`;
preprocessing/transfer/training are outside that timing scope. See
[RESEARCH_UPDATE.md](RESEARCH_UPDATE.md) and
[PREDICTION_COMPARISON.md](PREDICTION_COMPARISON.md).

2026-11-18 update: standalone evaluation now runs shared startup checks, resolves
auto AMP and calibrates inference microbatch memory without using test labels or
tuning thresholds. The runtime plan and actual CUDA memory are recorded. The
unified workflow verifies current test fingerprints before reusing completed
results. See [VAST_RUNTIME.md](VAST_RUNTIME.md); old manual runtime setup is no
longer required.

Task 6 follow-up: [FINAL_AUDIT.md](FINAL_AUDIT.md) verifies actual preparation,
one-epoch training, full-state no-op resume and this evaluation path together.
Runtime .log containment now also protects direct callers; resolved CPU resource
identity and a two-pool auto-worker budget are documented in STATUS. Historical
Task 5 results below remain valid within their stated fixture scope.

Implementation and bounded CPU verification on 2026-11-17. This stage completes
the local evaluation/ablation software contract; benchmark comparisons have not
been measured. See ABLATIONS for exact control definitions and scientific limits.

## Changed files and integration

| Files | Responsibility and reason |
|---|---|
| `engine/evaluation.py` (new) | Strict inference configuration/selection checks, checkpoint hash, saved validation threshold, exclusive attributed outputs, direct sklearn test reports, progress and provenance. |
| `engine/runner.py` | Preserve public `evaluate(cfg)` and shared batch validation; delegate output protocol to the evaluation module instead of growing the training loop. |
| `engine/metrics.py` | Add explicit macro/weighted/positive precision and recall directly from sklearn; stable common keys for binary/multiclass and undefined AUC as None. |
| `engine/checkpoint.py` | Include all executable scripts, alongside source and requirements, in recorded source identity. |
| `models/geometry.py` | Controlled YAML-selected ablations; preserve default coupled objective; exact parameter-count gate and honest non-solver diagnostics. |
| `utils/config.py`, both YAMLs | Validate all nine modes, confined exclusive evaluation subdirectory, collision-safe log filename and checkpoint hash buffer size. |
| `scripts/evaluate.py` | Callable main for testing; retain exactly one positional YAML argument. |
| `tests/test_evaluation.py`, `tests/test_ablations.py` | Permanent tiny fixtures and mathematical tests; no new production mode for synthetic encoders. |
| `tests/test_metrics_io.py`, `tests/test_training_engine.py` | Sklearn precision/recall/schema checks and explicit handling of an inapplicable AUC CSV blank. |
| README, STATUS, CORE_SPEC, ENGINE_AUDIT, VERIFICATION, ABLATIONS and this document | Current behavior, changed files, actual commands and evidence limits. |

The existing `utils/io.py` was audited and retained: finite scalar/tensor checks,
unique sibling temporary files, fsync/atomic replace, strict CSV field handling
and failure cleanup already support the protocol. Data adapters, official split
membership, encoders, requirements and the BMRGA default objective were unchanged.

## Selection and inference contract

`python scripts/evaluate.py config/<dataset>.yaml` loads `best.pt` by default.
Explicit YAML `test_only_best_checkpoint: false` selects `last.pt`; it does not
search checkpoints. Format-2 internal history, stopping, scheduler counters and
threshold association are checked before processors/model creation. A best file
must represent its validation-selected best epoch. Binary prediction uses its
saved validation threshold; evaluation never calls the threshold tuner, opens
validation predictions to retune, or uses tests to select a model.

Configuration comparison covers the complete project identity, data protocol
and paths, inference-affecting model settings including pinned revisions and
preprocessing, every geometry setting/mode, and precision/TF32. Only model
cache/offline loading and training-only freeze/checkpoint switches are excluded
from model comparison. Device, workers and transfer settings may differ for CPU
evaluation and are recorded. This closes the earlier unchecked geometry,
text-length, image-size and pairing-protocol mismatch. Full state-dict loading is
strict. Historical static checkpoints with unused relation keys need explicit
migration/retraining; no silent key removal is performed.

Test manifests retain the official YAML list/order: MiRAGeNews evaluates
`test1_nyt_mj`, `test2_bbc_dalle`, `test3_cnn_dalle`, `test4_bbc_sdxl`,
`test5_cnn_sdxl`; MM-Health evaluates `test`. The generic duplicate MiRAGeNews
test files are not included. Loaders validate normalized IDs/labels/images as
before. Test record/image-byte fingerprints are saved for attribution, not
selection. Real-data preparation integrity and MM label/pairing semantics remain
open in DATA_CONTRACT.

Every test split directly calls and prints
`sklearn.metrics.classification_report`. **All reports finish before any result
CSV, including summary.csv, is written.** Tqdm covers checkpoint byte hashing,
test image/record checking, fingerprinting, batches, metrics/report split
computation, and file/row serialization. Batch loss/probability finite checks
are shared with validation; test CE is summed over samples and divided by split
sample count.

## Outputs and collision protection

New YAML keys/defaults under `evaluation`:

```yaml
output_subdir: evaluation
log_file: evaluation.log
hash_chunk_bytes: 1048576
```

Results live at `outputs/<dataset>/<run_name>/<output_subdir>/`. The subdirectory
must resolve inside its run, with no absolute, parent, drive or backslash escape.
It is reserved with exclusive mkdir; **any existing destination is refused**, even
for the same checkpoint. Change only output_subdir for an intentional new
evaluation. Log filenames must be confined `.log` files and cannot collide with
CSV/YAML artifacts. Fresh training already refuses existing run checkpoints;
use a unique run_name for each mode/seed and train that model separately.

Each run writes evaluation_config.yaml, evaluation_manifest.yaml and its own log.
The manifest begins as `running` and becomes `complete` only after all CSVs have
been published. A failed run remains incomplete and cannot be silently resumed
or mixed; inspect it and select a fresh output directory. Individual writes are
atomic, but the whole directory is not a transactional snapshot. Consumers must
require `status: complete`. This also avoids two concurrent writers sharing the
same destination.

The selected checkpoint SHA256, epoch, best epoch, source validation score,
threshold source, seed, geometry mode, project/run, label mapping and evaluation
ID are included in summary/prediction/confusion artifacts. Current checkpoint's
validation score and best selection score are separate. Ordinary checkpoint
replacement during hashing/loading/evaluation is detected using file identity,
size and nanosecond mtime; it fails rather than committing attributed results for
changed weights. Checkpoints are trusted project artifacts loaded with full
Torch state, not safe untrusted input files.

The manifest retains training source/package/build versions and records current
evaluation versions, all source/scripts/requirements identity, exact test
record/image hashes and training data identity from the checkpoint. Historical
training source may differ after these software repairs; evaluation records both
identities instead of pretending bitwise cross-version equivalence.

## Tables and metric definitions

`summary.csv` has one row per official test split in the declared order. Common
column order is fixed by the protocol, not by which classes were predicted. The
two binary datasets have identical column names. Class-specific summary columns
use `class_0_*`, `class_1_*`, etc.; a JSON `label_mapping` identifies their names.

- Accuracy is correct predictions / split samples.
- Macro precision, recall and F1 are sklearn's unweighted means over **all
  configured classes**, including absent classes with zero_division=0.
- Weighted precision/recall/F1 use true-class support weights.
- Positive precision/recall/F1 use binary class index1; multiclass cells are blank.
- Balanced accuracy is sklearn balanced_accuracy_score. Binary ROC AUC uses
  class1 probabilities; multiclass ROC AUC uses sklearn one-vs-rest. Undefined or
  inapplicable AUC is blank/None, not zero or NaN in the serialized source data.
- Per-class precision/recall/F1/support and unweighted sample-mean test CE are
  explicit. Metrics are stored at full float precision, independent of printed
  report digits. Evaluation never averages the five test splits into a selection
  score.

Prediction CSVs preserve sample ID, split, target/prediction index and label,
all `prob_<class_index>` columns, threshold and checkpoint identity. Confusion
CSVs use true-class rows (`target`/`target_label`) and predicted-class columns
(`pred_0`, `pred_1`, ...), with the same identity metadata. Optional prediction
and confusion switches remain YAML controlled. Parameter counts and a paired-seed
`comparison_id` help keep budgets/protocols attributable across ablations;
ABLATIONS explains what this ID does and does not establish.

## Executed checks

Existing dependency metadata was verified before runtime tests: 14 of 15
requirements satisfied; installed Transformers 4.48.3 remains below `>=4.49,<5`.
No dependency installation was attempted. Torch is 2.8.0+cpu; no CUDA execution or
target-pretrained compatibility is claimed.

```text
python -B -m unittest discover -s tests -p test_ablations.py -v
Ran 5 tests in 2.224s: OK

python -B -m unittest discover -s tests -v
Ran 102 tests in 30.314s: OK (skipped=2)

python -B -m unittest discover -s tests -p test_evaluation.py -v
Ran 5 tests in 15.622s: OK
```

The full run includes six ablation tests, five evaluation tests, sixteen
metrics/I/O tests, and all earlier data, encoder, geometry, QP and training checks.
**100 passed**, two skips: Windows symlink creation privilege and unavailable
CUDA. The unchanged mathematical regression results confirm default BMRGA
gradient/finite-difference/independent-QP behavior.

Evaluation fixtures use two examples per split and both binary classes. Actual
entrypoint `runpy` execution preserves the one-YAML argv pattern. Real local
WordLevel tokenization, SiglipImageProcessor, image decoding and actual
ImageTextDataset/DataLoader feed tiny test-only encoders and real BMRGA geometry.
Class-symmetric fixture prototypes give exactly [.5,.5] probabilities; restoring
validation threshold .73 predicts class0 whereas .5 predicts class1. An invalid
last.pt proves default best loading. The checkpoint is a test fixture with
validation-derived synthetic metrics and initialized optimizer metadata, not a
trained benchmark model; evaluation tests run no training epoch.

Assertions verify all five MiRAGeNews splits, the single MM split, direct report
count/order before summary write, validation-only threshold restoration, standard
headers/finite defined values, IDs/labels/probabilities/confusion counts,
complete provenance, collision refusal with unchanged result bytes, and rejection
of seed/mode/geometry/text-length/data-preprocessing or threshold metadata
mismatches before encoder loading. Comparison IDs agree across modes/run names
with the same declaration and change with seed or epoch budget.

The first focused evaluation run exposed a missing source_id in the MM test
fixture and a stale test assumption that every binary history column has a
defined AUC value. Both tests were corrected without weakening production data
validation or substituting fake AUC. An imported unittest class also caused
duplicate discovery in that first run; the module import was corrected. The full
regression subsequently passed. The full suite's existing training regression
remains one epoch with at most four train/four validation examples; ablation
checks use two synthetic tensors and no pretrained data.

After the full run, a final review added `.log` suffix validation so a YAML log
filename cannot open summary.csv or a provenance YAML before reporting. The
focused five-test evaluation suite, including these collision cases, passed as
shown above; the full suite was not needlessly repeated for this isolated guard.

Final `python -B -` import/compile/configuration probe: **18 modules imported,
32 Python files compiled**, both production YAMLs valid with original planned
epochs/batches/precision/seed and unrestricted official split lists. Defaults
remain BMRGA, best checkpoint, dimension256 and resume false. Real dataset
prepared directories were asserted absent. A head-only constructor probe gave
82,378 parameters each for configured BMRGA and gating, 11,296 for static.

Final recursive inspection found no temporary fixture/checkpoint/CSV/log/cache,
bytecode or IDE directory. Repository data/output trees contain only their
original directory skeletons and `.gitkeep` files. Permanent regression source
is retained; official raw data, dataset splits and pretrained cache were not
modified or downloaded.

## Unmeasured comparisons

No full benchmark evaluation, pretrained training, multi-seed empirical ablation,
confidence interval, GPU speed/memory profile, Blackwell check, novelty or causal
claim was produced. Exact parameter-count matching does not establish equal
effective capacity or compute. Saved RNG and version attribution do not establish
bitwise results across CPU/CUDA or library versions. MM source-label polarity,
restricted original/original protocol and full dataset integrity still require
the separate real-data gate.
