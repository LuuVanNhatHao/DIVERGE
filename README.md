# BMRGA-Net

Bidirectional Margin-Regularized Geometry Adaptation for image–text classification.
The network uses DeBERTa-v3 and SigLIP 2 FixRes encoders, shared projections and a
coupled constrained geometric adaptation layer. The inner solver is finite
unrolled projected gradient, not an exact QP layer. No graph/GNN or generative
LLM is used by the classifier.

Run directly on the Python/CUDA container supplied by Vast. No extra VM or
virtual environment is required.

## Research update — November 2026

The research report has been mapped to executable experiments. The update adds
five supervised controls using the same pinned backbones, official SNLI-VE
preparation, matched-seed experiment plans, solver profiling, calibration and
paired prediction statistics. The existing coupled geometry remains the full
model. See [research analysis and implementation map](docs/RESEARCH_UPDATE.md).

For the current MiRAGeNews ablation study, stop the running suite with **Ctrl+C**
before updating its code, then continue from the repository root with one YAML:

```bash
python scripts/experiments.py config/mirage_experiments.yaml
```

This configuration runs **29 active experiments**: full BMRGA, `static`,
`independent` and `conditional_gating` use seeds **7/13/42/44/46**; the other
nine controls use **seed 42 once**. A fresh suite creates 29 run configurations.
For an existing 21- or 39-run suite at
`outputs/experiments/mirage_main_v1`, a sealed `plan_extension.json` adds the
16 missing runs for seeds 7/13/44/46 without rewriting the original `plan.json`,
old generated YAMLs or result identities. Completed seed-42 runs are reused.
Old seed-123/2026 results remain preserved and appear separately in
`inactive_runs.csv` and `inactive_summary.csv`; they are outside the new active
allocation. An interrupted extension is recovered from its durable pending
journal before execution continues.

The controller verifies completed evaluations and reclaims their `best.pt` and
`last.pt`, including completed runs outside the new seed policy. Each completed
run keeps its prediction/confusion CSVs, summary, configuration, history,
checkpoint checksum and a `checkpoint_retention.json` receipt. Subsequent suite
execution verifies these archived results and skips their training. Incomplete
checkpoints, datasets, pretrained caches and other research outputs are retained.
Deleting the completed weights releases disk space; those runs can no longer
perform new inference or optimizer resume from the deleted checkpoints.

The suite-level `summary.csv` keeps one row per completed active run/test split;
`aggregate.csv` reports the measured seed statistics. Both are refreshed before
completed checkpoints are removed, while extra old seeds remain separately
available in `inactive_summary.csv`.

CSV exports contain test results: per-split predictions/confusions and summaries,
plus their suite aggregates. All dataset YAMLs set
`logging.save_history_csv: false`, so future runs do not create `train_history.csv`. Validation selection
metadata (checkpoint epoch, score and threshold) remains attached to test results.
Training progress and validation reports remain visible; diagnostic text logs
remain separate. Checkpoint history still supports early stopping and resume.
For an existing suite, a sealed reporting policy applies this flag to future
runs without rewriting old configs or results. Existing history CSVs bound into
retention receipts remain preserved.

All runs still use the same preparation, validation-selected checkpoint/threshold
and test evaluation protocol. The single-seed controls have no measured seed SD.
No extra VM, environment or dependency installation is needed for this change.
See [experiment continuation and retention](docs/EXPERIMENTS.md) for the restart
policy, locking and preserved partial attempts.

The optional legacy interface still supports a uniform **13 variants × 3 seeds
= 39 runs**, plus dedicated mechanism, solver and sensitivity plans:

```bash
python scripts/experiments.py plan config/mirage_news.yaml --output outputs/experiments/mirage_main --preset main
python scripts/experiments.py execute outputs/experiments/mirage_main
python scripts/experiments.py summarize outputs/experiments/mirage_main
```

`--preset mechanism`, `--preset solver` and `--preset sensitivity` select those
dedicated experiments. Planning needs no model downloads or GPU; execution needs
the actual data, pretrained weights and CUDA runtime. Missing results remain
`TBD`.

`model.fusion_mode` selects `bmrga`, `text_only`, `image_only`, `concat_mlp`,
`late_fusion` or `cross_attention`. Geometry ablations apply under `bmrga`.
Cross-attention attends to real encoder token sequences with text padding masks.
Unimodal controls load only their active backbone. All controls use the same
prepared examples and common training/evaluation interface. Their head sizes
are measured; only conditional metric gating is matched to BMRGA's head budget.

SNLI-VE uses `config/snli_ve.yaml` for the supplied 160 Parquet shards with
embedded images at `../data/SNLI-VE`. Author JSONL plus separate Flickr30k images
remain supported by `config/snli_ve_jsonl.yaml`. Both have three classes and
argmax prediction, with no binary threshold search. Only the text hypothesis
enters the model. See [the SNLI-VE runbook](docs/SNLI_VE_RUNBOOK.md),
[SNLI-VE format and integrity checks](docs/SNLI_VE.md),
[experiment commands](docs/EXPERIMENTS.md) and
[paired prediction comparisons](docs/PREDICTION_COMPARISON.md).

## Run on Vast

Run each command separately from the repository root. Wait for one stage to
finish before starting the next. If dependencies are missing, install them once
using the instance's existing Python:

```bash
python -m pip install -r requirements.txt
```

1. Check dependencies and tiny CUDA forward/backward kernels:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

2. Prepare the configured dataset splits:

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

3. Train and validate, selecting the checkpoint and binary threshold on validation:

```bash
python scripts/train.py config/mirage_news.yaml
```

4. Evaluate the selected checkpoint on the five named test splits:

```bash
python scripts/evaluate.py config/mirage_news.yaml
```

For MM-Health, replace `config/mirage_news.yaml` with `config/mm_health.yaml`
in each stage. Its current YAML selects the separately authorized
`clean_exact_pairs_v1` protocol and run `clean_original_v1`; see the data contract
below before comparing results with the official benchmark. Compatible
installed CUDA PyTorch is retained; these commands do
not create a virtual environment or replace PyTorch during training.

The optional combined workflow remains available:

```bash
python scripts/run.py config/mirage_news.yaml
```

It automatically checks dependencies/CUDA, prepares missing data, resumes an
existing compatible checkpoint, trains, and evaluates the selected checkpoint.
Completed preparation is reused only when its protocol snapshot matches;
completed evaluation is reused only when checkpoint, seed, mode, test bytes and
result provenance match. Existing research artifacts are never silently
overwritten. Each individual entrypoint also accepts exactly one YAML argument.

A CUDA-enabled Vast image is required by the shipped defaults. Startup stops
before dataset/model loading if its PyTorch cannot access the GPU or a required
package is incompatible. Training/evaluation perform startup checks themselves;
the separate check_env command makes the first-run diagnosis easier to inspect.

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

Paths are repository-relative and come from YAML. Current defaults use the
`data/` directory **inside the repository**, matching the supplied Vast layout:

```text
/workspace/BMRGA/
    config/
    scripts/
    data/
        Mirage-news/    # official named Parquet shards
        MM-Health/      # train_test_splited_data.json + extracted image folders
        SNLI-VE/        # optional author JSONL layout (snli_ve_jsonl.yaml)
```

Both YAMLs set `data.storage_root: data`; MiRAGeNews outputs use `prepared/`,
while MM clean outputs use `prepared_clean_original_v1/`. Earlier MM
`prepared/` and `prepared_original_v2/` attempts remain intact. The published folder spellings
`Mirage-news` and `MM-Health` are explicit. Other extracted directories such as
`mirage_news` and `mm_health` are not automatically selected or merged.

The separately supplied `data_unzip.py` is an optional full-archive download
utility. Its extraction is relative to the current shell directory; run it from
the repository root when using this layout. The workflow does not download
benchmarks or move raw files implicitly. The older sibling `../data` layout
recorded in historical audits requires explicit YAML overrides and is no longer
the shipped default.

The current SNLI-VE Parquet configuration is an explicit exception: it points
to the supplied sibling `../data/SNLI-VE` and writes `prepared_parquet_v1/` there.
It expects 149 train, 6 validation and 5 test source shards in this release.
Full image audit found one train/test content reuse under different filenames;
the YAML preserves source rows with a precise two-ID/hash exception and reports
that image-content disjointness is false. See the runbook for this benchmark's
layout, audit findings and commands.

MiRAGeNews preserves train, validation and all five named tests. Generic
unlabeled `test-*` shards are not used. Verified real-pair reuse between
BBC DALL-E/SDXL and CNN DALL-E/SDXL tests is explicitly logged and preserved;
prohibited exact train/validation/test duplicate pairs fail validation. The raw
audit also found four near-duplicate photos between train and validation that
the exact-pair guard does not detect. Official membership remains unchanged;
see [the data audit](docs/DATA_CONTRACT.md#full-raw-miragenews-leakage-audit-2026-11-20)
for evidence and the limits of a leak-free claim.

MM-Health raw labels are mapped explicitly: raw0?unreliable, raw1?reliable.
Normalized classes remain `[reliable, unreliable]`. Source-local article IDs use
collision-safe `(source,id)` identities while retaining the exact original ID.
The current original/original, first-image protocol is a restricted experiment,
not the complete official multiple-image/variant protocol.
After a confirmed train/validation content overlap, the user authorized a
separate MM clean protocol. Exact pairs are grouped by full original text and
processed JPEG bytes; the fixed priority is **test, validation, train**. All
articles in the highest-priority represented split remain; matching articles in
lower-priority splits are excluded from the new manifests, never moved. Raw
metadata/images and the official split lists are preserved. Test membership is
unchanged; cleaned train/validation counts are determined by the server audit.

`cleaning_report.yaml` records the input inventory, pair fingerprints,
cross-split groups, retained/excluded counts and classes, excluded IDs/reasons,
kept IDs/splits, and source metadata SHA256. Conflicting labels, reused article
IDs and empty retained splits fail explicitly. Same-split article multiplicity
is retained, including valid source-qualified cross-source IDs in clean mode.
Final leakage checks remain enabled. Clean loading requires a completed audit,
matching preparation snapshot and retained ID/order/label/content hashes; raw
or old manifests cannot be relabeled as clean. Evaluation CSVs/manifests identify
`data_protocol`, and the results go to
`outputs/mm_health/clean_original_v1/evaluation/summary.csv`.

This is an exact-cross-split-clean, original/original first-image experiment,
not the unchanged official benchmark or a near-duplicate audit. Report this
protocol explicitly and rerun comparison baselines under it. Explicit
`split_protocol: official` keeps the previous strict behavior and requires fresh
preparation/run destinations; it does not permit the confirmed overlap.

See [DATA_CONTRACT](docs/DATA_CONTRACT.md) for evidence and remaining data risks.
A tiny smoke preparation must use its own paths: setting a sample limit does not
truncate an existing full manifest.

## Results and scientific scope

Each epoch prints sklearn's classification_report after validation. Thresholds
and best checkpoints use validation only. Test reports print before summary.csv.
All meaningful long stages show tqdm or explicit status logging.

Outputs are under the YAML run directory: best.pt/last.pt, train_history.csv,
requested and resolved runtime settings, and evaluation/summary.csv with
prediction/probability/ID/confusion/provenance artifacts. Checkpoints contain
optimizer, scheduler, scaler, RNG, threshold, history, data/source/version and
resolved batch-plan state.

The experiment controller can retire completed-run `best.pt`/`last.pt` after
verified result serialization, as described above. Their recorded identities
and all result artifacts remain; standalone training retains its configured
checkpoint behavior.

Test summaries also contain actual solver diagnostics, head parameter counts,
raw-probability ECE/Brier scores and within-split Wilson accuracy intervals where
the observations permit a binomial interpretation. Repeated SNLI image premises
and exact same-split duplicate pairs suppress Wilson bounds. Prediction exports
include exact-pair and available image grouping keys. Optional
`evaluation.profile.enabled: true` writes synchronized fixed-batch forward
timings and actual CUDA peak memory to `inference_profile.yaml`.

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

Verification for this research update: [RESEARCH_VERIFICATION](docs/RESEARCH_VERIFICATION.md).
