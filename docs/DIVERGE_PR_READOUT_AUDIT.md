# Compare evidence and geometric readouts on the same five PR checkpoints

This is a post-test exploratory diagnostic, not a new confirmatory experiment or
permission to change the locked recipe. It uses only the original five PR bundles
and the fixed held-out roles within official train. It never evaluates official
validation/test, trains a model, refits class calibration or fits a threshold.

The geometric readout is the unchanged native PR logits. The evidence readout is
the sum of its frozen per-modality calibrated class logits, taken from the very
same forward output, with the original presence mask. A base readout is retained
for context. The model variant, parameters, buffers, utility and ten-step native
solver remain fixed. This evidence endpoint is not the separately trained
EVIDENCE_ONLY control from the fifty-model cohort.

## Vast command

From `/workspace/DIVERGE`:

```bash
git pull origin main &&
python tools/diverge_pr_readout.py config/diverge_pr_readout.yaml
```

The 47 frozen execution-source files remain unchanged; this standalone tool and
its configuration are outside the original cohort inventories. It uses the
existing matching-continuation receipt, original data approval and bundle
bindings. No new native-cohort approval, training, extraction or model download
is needed. Keep the five PR inference bundles, pinned pretrained cache and
MM-Health prepared data available on Vast.

## Fixed panels, thresholds and parity

The default panels are development selection (190 IDs) and validation_audit
(189 different held-out train IDs), each with the original clean/stress views.
The second panel helps distinguish selection-panel optimism from a readout
difference outside the panel that selected the checkpoint. Neither is claimed
to be a new independent domain test. Their split and ordered inputs are unchanged.

All readouts use the original seed-specific PR development threshold as the
primary diagnostic. Fixed 0.5 is a declared secondary sensitivity. No threshold
is fitted for the evidence readout, and test outcomes cannot select a threshold.
AUROC/NLL/Brier/ECE help distinguish ranking and probability calibration from
the effect of a common numerical threshold.

Each batch has exactly one native model forward pass for all three readouts.
The geometric predictions must reproduce the stored original native predictions
with exact ID/view/input/target/threshold coverage and original parity tolerances.
Model state hashes must match before/after and the original bundle completion.
Incomplete or incompatible comparisons fail rather than silently changing input
panels, batch sizes, precision or accepting changed decisions.

The default run covers 5 × (190 + 189) × 2 = 3,790 sample-view observations.
It loads five models sequentially. Existing eval batch size 128, CUDA precision,
tokenizer/image preprocessing and CPU worker settings are reused. It does not
search a solver budget, refit matching or replay numerical-reference solves.
Timing measures the full paired forward; it is not a per-readout latency benchmark.

## Results and resume

The command prints per-class sklearn reports and ends with `paired_deltas`, the
results directory and ZIP path. Positive evidence-minus-geometric MF1 means the
evidence endpoint performed better on these exact frozen checkpoints/panels.
Inspect NLL/AUROC and both panels before attributing a cause. Different outcomes
on this diagnostic and the separately trained evidence control can reflect
representation/training co-adaptation; the diagnostic does not train or promote
a new architecture. No new confirmatory p-value or automatic recipe winner is
declared from these post-test comparisons.

Results directory:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/readout_audit/pr_same_checkpoint_readout_v1
```

Results-only archive to download:

```text
/workspace/DIVERGE/outputs/experiments/mm_health/diverge_v2/mm_health_pr_external_modality_clean_v2/exports/pr_same_checkpoint_readout_v1_results_only.zip
```

The archive includes summary JSON, mean/SD score tables, per-seed deltas,
development/audit prediction CSVs, sklearn classification reports, native parity
and unchanged-state receipts, and this diagnostic's source/configuration. No
checkpoint or training directory is included. Original experiment outputs and
their matching/numerical limitations remain intact.

The same command resumes completed seed receipts without rerunning their model
forward passes. A changed diagnostic source/configuration requires a new
analysis ID rather than overwriting previous provenance.

## Time estimate and local evidence

Plan roughly **5–10 minutes**, allowing up to about 15 minutes if checkpoint
reads or model initialization are slow. This estimate is based on five original
PR model loads and about 30 small evaluation batches; storage/initialization and
source/bundle checks dominate. Actual timing remains a Vast observation.

```bash
python tools/verify_pr_readout_local.py config/diverge_pr_readout_local.yaml
```

Local checks use synthetic two-sample batches, batch at most two, zero optimizer
updates and no pretrained weights/real data. Mocked five-checkpoint metadata is
not experimental evidence. Tests cover a single forward for all readouts,
native parity, unchanged state, common thresholds, forbidden test/validation
roles, all-five-seed aggregation, checkpoint-free export and resume. They do not
execute the full development panels locally.
