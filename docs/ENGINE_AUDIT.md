# Engine, dependency and reproducibility audit

## Current engine changes (2026-11-28)

The generic trainer now supports three supervised stages and a separate CAR role
pass. Main scheduler updates and CAR optimizer updates have distinct checkpoint
counters; CAR has a constant positive LR group. Strict resume checks both counts.
A bounded synthetic epoch verified main=1, CAR=1, optimizer=2, direct validation
reporting and terminal resume. Real pretrained/mixed-precision/GPU curriculum
validation remains pending. See [STATUS.md](STATUS.md) for actual outcomes and
[DISCRIMINATIVE_PROTOCOL.md](DISCRIMINATIVE_PROTOCOL.md) for current semantics.
Older audit records below retain their original alignment context.

Task 5 follow-up (2026-11-17): the earlier partial `evaluate()` inference-configuration comparison is now repaired. The evaluator validates geometry, complete data protocol and model preprocessing, uses the checkpoint's own validation threshold, prints direct sklearn reports before CSV writes, and refuses existing result destinations. Source/checkpoint/data identities and stable class-indexed summaries are recorded. Five official MiRAGeNews splits and the MM test passed with two fixtures each; full suite **100 passed, 2 skipped** and final focused evaluation **5 passed**. Current contract: [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md). Real pretrained/GPU and full real-data scientific comparisons remain unverified; historical defect reproductions below do not describe current behavior.

Task 4 follow-up (2026-11-17): the historical training defects below are repaired and regression-tested: own-weight current/best thresholds, strict complete epoch resume, weighted/partial accumulation, sample-mean validation loss, fixed-class F1, native AMP skip/scheduler accounting and isolated sampler RNG. Full suite: **89 tests, 87 passed, 2 skipped**. One fixture epoch with four train/four validation examples and real BMRGA geometry passed; CUDA/real-pretrained and multi-epoch GPU continuity remain unverified. [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md) is the current implementation/evidence contract. The `evaluate()` partial inference-configuration check remains an unresolved separate audit item. Reproduction snippets and defect outcomes below describe the earlier implementation, not current behavior.

Task 2 follow-up (2026-11-17): explicit processor selection, dependency version/API enforcement, precision/device validation, selected-device pinning/transfers and parameter-device fused AdamW selection supersede those initial compatibility findings below. Encoder/runtime regressions passed; see [ENCODER_COMPATIBILITY.md](ENCODER_COMPATIBILITY.md). The later Task 4 follow-up above supersedes the initial training-engine findings.

Audit date: 2026-11-16. This is read-only audit evidence, not an implementation-completion claim. The required README, all existing `docs/*.md`, both YAML configurations, source modules and executable scripts were read before the audit. No model, engine, loader or runtime implementation was changed during this audit. The D1 real-data protocol gate remains open; `docs/AGENT_PROMPTS.md` explicitly requires D1 before model changes. The findings below identify follow-up repairs, rather than claiming later gates have passed.

## Environment observed

Commands were run from the repository root in PowerShell. No dependency installation, model download, dataset download or full training/evaluation was performed.

| Component | Observed version/status |
|---|---|
| Python | 3.10.0 |
| torch | 2.8.0; `torch.cuda.is_available() == False`; `torch.version.cuda is None` |
| transformers | 4.48.3; `transformers.models.siglip2` absent |
| numpy | 1.26.4 |
| scikit-learn | 1.6.1 |
| pandas | 2.3.3 |
| Pillow | 11.3.0 |
| pyarrow | 25.0.0 |
| PyYAML | 6.0.2 |
| tqdm | 4.67.1 |
| accelerate | 1.14.0 |
| huggingface-hub | 0.30.2 |
| packaging | 24.2 |
| sentencepiece | 0.2.2 |
| safetensors | 0.5.3 |

The installed Transformers version is below the repository's declared `>=4.49` requirement. The local inspection confirms that native `siglip2` classes are absent. This does not prove inability to load the configured SigLIP 2 **FixRes** checkpoint, which declares the earlier `siglip` architecture. Native `siglip2`/NaFlex starts in ordinary Transformers 4.50.0 and is outside the current adapter contract; see [SOURCE_AUDIT.md](SOURCE_AUDIT.md). No pretrained runtime compatibility was verified by this audit.

The active PyTorch build has no CUDA runtime. Physical NVIDIA hardware, if present in the host, does not make this CPU-only installation capable of GPU execution. No GPU encoder, BF16, FP16, peak-memory or GPU backward test was completed.

`python -m pip check` returned the following existing global-environment conflicts:

```text
mumin 1.10.0 has requirement pandas<2.0.0,>=1.4.3, but you have pandas 2.3.3.
mumin 1.10.0 has requirement torch<2.0.0,>=1.12.0, but you have torch 2.8.0.
typer 0.24.2 has requirement click>=8.2.1, but you have click 8.1.8.
```

All listed project distributions were present, but distribution presence is insufficient to establish compatibility. Before encoder-stage execution, resolve dependencies once in an isolated environment using reviewed requirements and an appropriate PyTorch wheel; do not repeatedly install dependencies during training.

## Findings and minimal repairs

Line numbers refer to the engine/metrics implementations inspected on the audit date. Function names remain the authoritative references if subsequent edits move lines.

| Severity | Location | Finding | Recommended minimal repair |
|---|---|---|---|
| High | `src/bmrga/engine/runner.py:182`, `train` | `last.pt` stores the latest weights with `best_threshold`, which belongs to the best validation epoch. Selecting last-checkpoint evaluation therefore uses a threshold calibrated for different weights. | Persist the current epoch's validation threshold for the saved weights and a separate best threshold for resume bookkeeping. |
| High | `src/bmrga/engine/runner.py:124`, `train` | Resume restores states without comparing the saved configuration. Changes to architecture-independent geometry, sampling, preprocessing or optimization settings can silently change the experiment. `resolved_config.yaml` is overwritten before resume validation. | Validate saved configuration and data identity before mutation; allow only explicitly documented nonsemantic changes such as the resume flag. Preserve original provenance. |
| High | `src/bmrga/engine/runner.py:199`, `evaluate` | Evaluation compares a subset of model dimensions/IDs and label mapping, but omits geometry settings, text length, image size and data protocol. These settings affect predictions without necessarily changing state-dict shapes. | Compare all inference-affecting configuration and audited data fingerprints with the checkpoint. |
| High | `src/bmrga/engine/runner.py:148`, `train` | Every minibatch loss is divided by configured accumulation count, including an incomplete final accumulation window. Short windows are underweighted. Unequal minibatch sizes and per-batch class-weight denominators also prevent equivalence to a combined effective batch. | Accumulate summed classification losses with the effective window's correct sample/weight denominator; scale the sample-independent regularizer consistently. Verify short-window and class-weight cases. |
| High | `src/bmrga/engine/runner.py:82`, `_batches` | Validation/test loss is the mean of batch means. A short final batch receives the same weight as a full batch, which can change loss-based model selection. | Sum per-sample CE over the split and divide by the number of samples. |
| High | `src/bmrga/engine/metrics.py:44`, `report_and_metrics` | Summary macro-F1 uses the observed label union, while the printed sklearn report includes every configured class. Missing classes produce conflicting metrics. | Use the configured label universe consistently for report and F1 metrics, including threshold objectives. |
| High | `src/bmrga/engine/runner.py:152`, `train` | The scheduler advances unconditionally after `GradScaler.step`, even if an FP16 nonfinite-gradient event skips the optimizer update. | Advance the scheduler only after an actual optimizer update and test the skipped-update path. |
| High | `src/bmrga/data/loader.py`, `make_loader`; `src/bmrga/engine/runner.py:88`, `_save_checkpoint` | No isolated sampler/worker generators are supplied or persisted; Python RNG is omitted. A resumed fresh persistent-worker iterator consumes a new global base-seed draw whereas an uninterrupted persistent iterator resets, potentially changing subsequent shuffle order. | Isolate/persist sampling and worker-generator state, or use deterministic epoch-specific sampling independent of worker lifecycle. Save Python RNG. Test uninterrupted versus resumed equivalence. |
| Medium | `src/bmrga/engine/metrics.py`, binary functions | `data.positive_label` is unused: binary thresholding, positive F1 and AUC hardcode class 1. Both current YAMLs specify 1, so the shipped mapping is consistent; changing the setting is misleading. | Either validate that the supported positive label is 1 or thread the configured positive label through predictions and metrics. |
| Medium | `src/bmrga/engine/runner.py:65`, `_class_weights` | Every setting other than `auto` silently disables weighting, including a supplied weight list or an invalid string. | Define and validate supported settings; implement explicit weights if exposed. |
| Medium | `src/bmrga/engine/metrics.py:27`, `tune_binary_threshold` | Unknown tie-break values silently select the minimum threshold. Grid size/range is insufficiently validated. | Reject unsupported tie-break rules and invalid grids during configuration loading. |
| Medium | `src/bmrga/models/encoders.py`, `load_processors` | Broad image-processor fallback includes `OSError`/`ValueError`, causing download or configuration failures to trigger a second loader. A warning exists, but the fallback can obscure the primary failure. | Restrict fallbacks to demonstrated API/model compatibility cases and retain the original actionable error. Test against actual supported model architectures. |
| Medium | `scripts/check_env.py` | Import success is treated as dependency verification without enforcing requirement versions or architecture support. The installed incompatible Transformers package demonstrates this gap. | Check distribution specifiers and the configured architecture before encoder creation/download. |
| Medium | `src/bmrga/utils/config.py`, `read_config` | Precision, split relationships, class-weight settings, threshold rules and several geometry positivity conditions are insufficiently validated. Negative preservation/proximal strength undermines convexity; nonpositive metric epsilon undermines the stated PSD floor. | Fail early for invalid scientific/runtime settings, preserving YAML as the source of values. |

The existing code does call sklearn's `classification_report` directly through `report_and_metrics` after each validation epoch and for each test split. Threshold search is called on validation outputs in `train`, and `evaluate` uses a saved threshold without test search. These call-site observations do not establish a complete leak-free experiment: split integrity, checkpoint consistency and real dataset protocols still require verification.

The data-stage changes subsequently validate split relationships and normalized manifests. The other engine/runtime findings above remain unresolved; the audit is not a claim that the entire pre-edit configuration validator remains unchanged.

## Commands executed and actual outcomes

The audit used stdin-only snippets with `-B` to avoid retained test scripts and bytecode. The following compact commands reproduce the executed checks; they are diagnostic commands, not additional production CLI interfaces. All synthetic checks use at most three samples and no training epochs.

Environment metadata inspection:

```powershell
python --version
python -m pip check
@'
import importlib.metadata as md
import importlib.util
for name in ['torch','transformers','numpy','scikit-learn','pandas','Pillow',
             'pyarrow','PyYAML','tqdm','accelerate','huggingface-hub',
             'packaging','sentencepiece','safetensors']:
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, 'MISSING')
import torch
print('CUDA', torch.cuda.is_available(), 'torchCUDA', torch.version.cuda)
print('transformers.siglip2 spec',
      importlib.util.find_spec('transformers.models.siglip2'))
'@ | python -B -
```

Observed metadata is recorded above. `pip check` failed on the three reported global conflicts. The metadata/architecture inspection completed successfully and printed `CUDA False torchCUDA None` and `transformers.siglip2 spec None`.

Syntax and fixed-class metric check:

```powershell
@'
import sys
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / 'src'))
for path in sorted([*root.glob('src/**/*.py'), *root.glob('scripts/*.py')]):
    compile(path.read_text(encoding='utf8'), str(path), 'exec')
print('SYNTAX all source and scripts passed', flush=True)
from bmrga.engine.metrics import report_and_metrics
import numpy as np
_, report, metrics, _ = report_and_metrics(
    np.array([0, 1]),
    np.array([[.9, .09, .01], [.09, .9, .01]]),
    ['a', 'b', 'c'], .5, 4)
print(report, flush=True)
print('summary macro_f1', metrics['macro_f1'],
      'fixed-label expected', 2/3, flush=True)
'@ | python -u -B -
```

Outcome: syntax compilation passed for all inspected source/scripts. The printed sklearn macro average was `0.6667`, while the summary metric was `1.0`; expected fixed-label macro-F1 was `0.6666666666666666`. The discrepancy was reproduced, not repaired.

Loss aggregation and final-window gradient check:

```powershell
@'
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'src'))
import torch
from bmrga.engine.runner import _batches
from torch.nn import functional as F

class LogitModel(torch.nn.Module):
    def forward(self, input_ids, attention_mask, pixel_values):
        return {'logits': input_ids}

logits = torch.tensor([[5., 0.], [5., 0.], [0., 5.]])
y = torch.tensor([0, 0, 0])
loader = []
for start, stop in [(0, 2), (2, 3)]:
    loader.append({
        'input_ids': logits[start:stop],
        'attention_mask': torch.ones(stop-start, 2),
        'pixel_values': torch.zeros(stop-start, 1),
        'labels': y[start:stop],
        'id': [str(i) for i in range(start, stop)]})
cfg = {'training': {'precision': 'fp32'},
       'logging': {'tqdm': False, 'tqdm_mininterval': .2}}
reported = _batches(LogitModel(), loader, cfg, torch.device('cpu'),
                    'tiny loss check')[-1]
expected = F.cross_entropy(logits, y).item()
print('VAL LOSS reported', reported, 'sample-mean expected', expected)
p = torch.nn.Parameter(torch.tensor(1.))
loss = p.square()
(loss/2).backward()
print('FINAL PARTIAL WINDOW current grad', p.grad.item(),
      'correct singleton grad', 2.)
'@ | python -u -B -
```

Actual output:

```text
VAL LOSS reported 2.5067153233103454 sample-mean expected 1.6733819246292114
FINAL PARTIAL WINDOW current grad 1.0 correct singleton grad 2.0
```

`LogitModel` is an in-memory mathematical fixture used only to exercise the real evaluation aggregation function. It is not a production encoder or substitute implementation. The singleton scalar derivative checks the exact scaling expression in the training loop; it does not constitute an end-to-end training test.

## Verification boundary and next gate

Verified: syntax, imports of the metrics/runner integration exercised above, installed distribution metadata, absence of local SigLIP2 support, and the three numerical defect reproductions. No synthetic output was serialized as research performance.

Not verified: real pretrained encoder loading/forward/backward, GPU execution or precision boundaries, uninterrupted/resumed numerical equivalence, independent sampling state, FP16 overflow handling, corrected engine behavior, real-data leakage controls, official benchmark metrics or full experiment reproducibility. These remain open work after the data gate and environment correction. No temporary datasets, output folders, smoke scripts or model caches were created by these checks.
