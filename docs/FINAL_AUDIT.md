# Task 6: final integration audit

This is the historical 2026-11-17 audit. The current 2026-11-18 direct Vast
workflow, automatic startup checks/batching and verified data-contract repairs
are in [VAST_RUNTIME.md](VAST_RUNTIME.md). Its instructions supersede the earlier
isolated-environment/manual-device recipe; no extra VM or virtualenv is required.

Audit date: 2026-11-17. **Local engineering integration: PASS. Current deployment
environment: FAIL. Actual pretrained/GPU execution: UNVERIFIED. Scientific
benchmark readiness: BLOCKED.** These verdicts refer to different gates; passing
the fixture pipeline does not close the data-protocol or scientific gates.

## Pass/fail evidence

| Check | Verdict | Evidence and limits |
|---|---|---|
| Complete production implementations/imports | PASS | 22 production Python files (18 package modules plus four scripts) parsed/imported; all direct external import roots have declared requirements. Namespace initializers contain package documentation, not implementation placeholders. |
| Connected execution | PASS, fixture | Actual preprocessing, training and evaluation entrypoints connected in one permanent test, from raw Parquet bytes to five summary rows. |
| BMRGA contract | PASS, approximate | Original coupled objective, safe attached PG step, PSD/trust constraints, label-free preservation and unrolled gradients retain their mathematical regression checks. Ten steps are not an exact QP optimum guarantee. |
| Four one-YAML entrypoints | PASS | Actual runpy calls preserve one YAML argv; every script rejects zero or extra arguments. No ablation-specific entrypoint was introduced. |
| YAML/path integrity | PASS after fixes | Logs cannot append to checkpoints/manifests or escape run/data roots; preprocessing sizes/trust flags validate before encoder loading. Original full-run values and official split lists retained. |
| Progress and sklearn reports | PASS | Captured actual preprocessing/loader/threshold/serialization tqdm; one direct validation report and five direct test reports, all test reports before summary write. |
| Validation-only selection/threshold | PASS | Tuner used during validation; a forbidden-tuner assertion encloses final evaluation. Restored threshold governs saved probabilities/predictions. |
| Checkpoint/early stopping/resume | PASS, bounded | Complete state and exact RNG/history survive completed-epoch no-op resume. Tiny next-update, history append, mode/min_delta/patience and AMP skip-policy units pass. Multi-epoch GPU continuity remains unverified. |
| Metrics/output attribution | PASS | Correct fixed-class sklearn metrics, finite defined scalars, undefined AUC as blank, IDs/labels/probabilities/confusions, checkpoint hashes and exclusive output directories. |
| CPU allocation | PASS, policy | Auto capacity accounts for main Torch threads and two concurrent persistent pools; arithmetic tested at 1/2/4/8/16/32/64 logical CPUs. Actual worker/GPU throughput has not been profiled. |
| Declared production dependency coverage | PASS | PIL, numpy, packaging, pyarrow, sklearn, torch, tqdm, transformers and yaml roots are covered; no install command runs during training. |
| Installed environment | FAIL | Transformers 4.48.3 violates >=4.49,<5; pip check reports unrelated global mumin/pandas/Torch and typer/Click conflicts. No package was installed. |
| Real pretrained/CUDA/Blackwell/48–96 GB fit | UNVERIFIED | Current Torch is 2.8.0+cpu. Synthetic backbones and tiny random architecture tests are distinct from target weight validation. |
| Dataset/scientific readiness | BLOCKED | MM numeric polarity, selected original/original first-image protocol, full counts/article identity/overlaps and real-data integrity remain unresolved. Binary gating/relation bypass and trained ablation effects remain unmeasured. |
| Cleanup | PASS | Temporary fixture/config/checkpoint/output/log directories removed. Repository data/output trees retain original skeletons/.gitkeep; user datasets and research outputs were not deleted. |

## Execution trace and responsibilities

```text
scripts/prepare_data.py -> utils.config.read_config
  -> data.prepare.prepare_dataset -> source adapter
  -> schema.validate_records + cross_split_check -> normalized JSONL/images

scripts/train.py -> runner.train -> ImageTextDataset/DataLoader
  -> local/pretrained tokenizer + image processor
  -> DualEncoders -> shared projections -> BMRGANet -> FP32 BMRGAGeometry
  -> accumulated CE + regularizer -> clipping/AdamW/scheduler
  -> validation -> direct sklearn report -> validation threshold/early selection
  -> atomic best.pt/last.pt + history/config/data/source/RNG state

scripts/evaluate.py -> runner.evaluate -> engine.evaluation
  -> strict checkpoint/config/selection checks -> test loader/same network
  -> stored validation threshold -> direct sklearn reports for all named tests
  -> exclusive prediction/confusion files -> summary.csv -> complete manifest

scripts/check_env.py -> requirements/import checks + tiny device-kernel probe
```

All package modules participate in these paths or provide their configuration,
metrics, I/O, RNG and runtime utilities. No executable module is disconnected.
Dynamic factories select only the configured discriminative DeBERTa-v3 and
SigLIP FixRes adapters; no generative-model or graph/GNN architecture/dependency
is used. Parameter freezing, checkpointing, mixed precision and worker settings
remain YAML controlled. Internal artifact names are the documented serialization
contract, under YAML-selected roots.

## Repairs in this stage

| File | Reason |
|---|---|
| `src/bmrga/utils/config.py` | Confined .log validation for train/environment/evaluation and preparation; positive encoder sizes and boolean trust setting; shared CPU-thread/worker allocation. |
| `src/bmrga/utils/runtime.py` | Resolve and verify .log destination before opening a handler; use shared thread policy and log pool/capacity/explicit oversubscription. |
| `src/bmrga/engine/checkpoint.py` | Record resolved CPU thread count and affinity capacity, so unchanged auto YAML cannot silently resume under a changed CPU resource identity. |
| Both YAMLs | Add `training.worker_pool_budget: 2`; preserve existing numerical training/model/geometry/data values. |
| `tests/test_pipeline_integration.py` | Permanent, genuinely connected raw-data-to-summary smoke. Only weight/processor factories are replaced with explicit local test objects. |
| `tests/test_final_audit.py` | Log/sentinel safety, CPU budget, identity, early config validation, all CLI arities, dependency/architecture checks. |
| README, STATUS and relevant protocol documents | Current pass/fail scope, deployment commands, full-data procedures and explicit unresolved gates. |

The log defect was material: a custom logging filename could otherwise append
text to best.pt/last.pt or a manifest before the relevant stage's overwrite
checks. New tests retain a sentinel checkpoint byte-for-byte while rejecting
these paths. Runtime checking also protects direct callers and escaping symlinks
through resolved containment. Windows symlink creation itself remains skipped
for insufficient OS privilege.

Auto workers now use
`min(max_workers, max(0, affinity_capacity - main_threads) // worker_pool_budget)`.
The default pool budget is two because train and validation can both retain
persistent workers. Evaluation uses the same conservative policy. Explicit
num_workers/cpu_threads settings remain user overrides and emit an oversubscription
warning when appropriate. This is resource accounting, not a throughput result.
On this machine, actual preflight logged 20 logical CPUs, five main threads and
seven workers per configured pool. CPU resources are now included in strict
resume identity. Resume across modified code/configuration remains deliberately
unsupported without an explicit migration/new run.

## Actual commands and results

```text
python -B -m unittest discover -s tests -p test_pipeline_integration.py -v
Ran 1 test in 18.062s: OK
```

This case uses **two raw samples per all seven official MiRAGeNews splits**, one
train batch, one validation batch, one epoch and one successful optimizer update.
It verifies raw-byte image/text pairing, source rows/IDs, token/pixel shapes,
finite gradients, changed weights, sklearn reports, validation threshold,
best/last full state, RNG/history-preserving no-op resume, and exactly one
evaluation pass over the five two-sample test splits. Actual DualEncoders,
projections, BMRGANet and geometry are retained. Only backbone construction and
processor loading use test-only tiny towers and real local WordLevel/Siglip
processing. This is simulated pretrained loading, not actual target-encoder
validation. All generated artifacts are cleaned automatically.

The final regression command deliberately excludes the already-run connected
case and three older epoch/evaluation integration cases, preserving the final
one-epoch/one-evaluation budget:

```powershell
@'
import sys, unittest
excluded = {
 'test_training_engine.TrainingEngineTests.test_one_epoch_real_loader_report_threshold_checkpoint_and_noop_resume',
 'test_evaluation.EvaluationTests.test_official_five_splits_reports_threshold_and_exclusive_results',
 'test_evaluation.EvaluationTests.test_mm_health_single_test_split_and_same_metric_columns',
 'test_pipeline_integration.PipelineIntegrationTests.test_raw_preparation_training_resume_and_single_evaluation_are_connected',
}
def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite): yield from flatten(item)
        else: yield item
all_tests = list(flatten(unittest.defaultTestLoader.discover('tests')))
selected = unittest.TestSuite(test for test in all_tests if test.id() not in excluded)
print('Final regression cases:', selected.countTestCases(), flush=True)
result = unittest.TextTestRunner(verbosity=2).run(selected)
sys.exit(not result.wasSuccessful())
'@ | python -B -
```

Actual run: **105 tests in 34.673s, 103 passed, two skipped** (Windows symlink
privilege / unavailable CUDA). Synthetic accumulation and optimizer-state units
are tiny tensor checks, not extra dataset training epochs. The omitted older
cases passed in Task 5 and were superseded here by the connected pipeline test.
After that run, resolved CPU-resource identity was added; the focused audit
suite below, including this new metadata invariant, passed without another
training/evaluation pass. Re-running the command now includes that added unit.

```text
python -B -m unittest discover -s tests -p test_final_audit.py -v
Ran 7 tests in 7.610s: OK
```

Additional in-memory `python -B -` probe imported **18 package modules**, compiled
**34 Python files**, validated both production YAMLs and asserted that no real
dataset prepared directory was created. Production values remain seed42,
epochs12, batch16/eval32, accumulation2, BF16, dimension256, BMRGA, unrestricted
split sizes, best-checkpoint evaluation and resume false.
The final post-documentation check again compiled all 34 files, revalidated both
production configurations and checked **49 local documentation links**: PASS.

An actual `scripts/check_env.py <temporary environment.yaml>` subprocess exited
**1** as required. It checked all declared versions/imports and Auto API symbols,
reported CPU-only CUDA status, and refused deployment readiness for Transformers
4.48.3. The harness changed only its output destination and removed its YAML/logs
afterwards. `python -m pip check` also exited **1**:

```text
mumin 1.10.0 requires pandas<2 and torch<2; installed pandas2.3.3/torch2.8.0.
typer 0.24.2 requires click>=8.2.1; installed click8.1.8.
```

These global packages are not BMRGA requirements. A fresh isolated deployment
environment is required; no training-time installation or local package mutation
was performed. Current GPU commands and required full-data procedures are in
[STATUS.md](STATUS.md#gpu-deployment-commands-conditional-not-executed-locally).

## Remaining boundaries

Actual target pretrained weights, native CUDA BF16/FP16/scaler behavior, fused
AdamW, pinning/transfers, persistent worker throughput, peak encoder VRAM,
Blackwell kernels and uninterrupted/resumed GPU trajectories remain unverified.
Requirements describe an allowed stack, not a certified matrix of all releases.

The default solver remains a finite approximation. Default-iteration stationarity
and learned-relation/classifier/gating risks must be evaluated on trained models;
there is no exact-QP, causal-evidence or novelty guarantee. Static and no-joint
are equivalent controls; parameter-count equality does not establish equal
capacity or compute. No benchmark metric or multi-seed scientific comparison is
produced by these tests.

MM-Health preparation correctly fails with unaudited numeric labels because its
mapping remains null. Full dataset counts, article identity scope, original-image
selection and overlaps must be resolved without changing official membership.
The restricted single-variant protocol is not an official full-pairing
reproduction. The repository is organized for controlled deployment validation,
not certified for scientific benchmark release.
