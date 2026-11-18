# Dataset contract and Task 1 verification

## Confirmed MM train–validation content overlap, 2026-11-18

The next supplied server run passed within-split validation for all 5,776
articles, retaining three same-label content duplicates within train and two
within test. The cross-split check then stopped at validation article
`["MMCoVar","210"]`. A targeted read-only audit of the supplied local raw
copy identified its counterpart as `["ReCOVery","237"]` in train. Both raw
labels are 1 (reliable), the original texts have 8,798 identical characters, and
`human_data/ReCOVery/237.jpg` / `human_data/MMCoVar/210.jpg` are byte-identical.

Verified hashes:

- Text: `2ac4e998c1051974ae8b2c28602f056712d52d4ad442d90046a98aea9c07f3ba`.
- Raw image: `baa6f4e4b48a7dbc02cd110f1cc15c41cbf01b1578f04f7459441510c50bbede`.
- Quality-92 processed pair: `87a2a2b442d7be5cf709ee1d808d723b929ad84be98ea28fa2cadcc5609d456e`.

Only these two target articles/images were decoded locally, without writing raw
or processed data. This confirms leakage in the supplied local copy and agrees
with the server error; it is not a complete remote-file or overlap audit. The
server stopped before finishing validation integrity and before the test
cross-split audit, so the total number of cross-split overlaps remains unknown.

This is a **scientific protocol blocker**, not a reason to extend same-split
retention across splits. No complete manifests/success snapshot were published
by the failed run. Official memberships and strict rejection remain unchanged.
A separately named clean protocol would require an explicit protocol decision,
full server overlap inventory and excluded-ID audit; it must not be silently
substituted for the original benchmark.

## MM-Health article-content duplicates and versioned retry, 2026-11-18

The supplied full-server preprocessing parsed 5,776 article entries, then stopped
while validating train: distinct source-qualified IDs `["MM-COVID19","4415"]`
and `["MM-COVID19","3815"]` produced the same selected original-text/image pair.
This is a genuine selected-content collision, not an ID namespace collision.
No train/validation/test manifest was published by that failed attempt.

A bounded read-only check of the supplied raw data verified these two records:

| Source | Official split | Raw article ID | Raw label | Original text length | Selected original image |
|---|---|---:|---:|---:|---|
| MM-COVID19 | train | 4415 | 0 | 120 | `human_data/MM-COVID19/4415_2.jpg` |
| MM-COVID19 | train | 3815 | 0 | 120 | `human_data/MM-COVID19/3815_2.jpg` |

The exact original text matches (SHA256
`a1978039892f3ee0fe38e3d71dc19f8c59525152d1c0ee097f67bb886fd48911`).
The two selected raw image files also match byte-for-byte (SHA256
`096c4b1844cc25e6221259361effcd3dfe04bb84c4294ae9f230daeb64c6797c`),
and their decoded RGB/quality-92 JPEG pair content matches. Both article image
lists have two entries with different reference paths (`4415_2.jpg`, `4415_1.jpg`
versus `3815_2.jpg`, `3815_1.jpg`). Only the selected first images were decoded
and byte-compared; equality of the second-image contents was not checked.
The metadata search stopped after finding these two target records, scanning
42,857,778 bytes; only two selected images were decoded in memory. This is not
a full-dataset image or duplicate inventory, and wrote no raw/processed data.

The [paper's article-level split procedure](https://arxiv.org/html/2505.18685#S3.SS2)
and [official evaluator](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/main_experiments/main_experiment.py#L43-L49)
justify retaining the distinct official article entries: the evaluator processes
every test-list article, identified by source and array position, without a
paired-content deduplication step. The [dataset card](https://huggingface.co/datasets/zzha6204/MM-Health/raw/main/README.md)
defines article IDs and lists the published 4,154/463/1,159 human split counts.
Neither paper nor inspected official code/card states an explicit duplicate or
cross-split leakage exception. The handling below is this repository's documented
article-unit interpretation, not a claim of author-approved duplicate filtering.

MM YAML explicitly sets `within_split_duplicates: retain_same_label_articles`.
It retains a colliding pair only within one split, with equal labels, the same
source group and distinct valid source-qualified article identities/provenance.
Repeated IDs, conflicting labels and different-source collisions still fail.
The default when the key is absent is `error`; MiRAGeNews retains that default.
The retained groups are logged visibly and serialized in `integrity_report.yaml`;
each original article remains one manifest row, with its original split and label.
This changes neither sampling weights nor membership, although identical inputs
mean the number of independent content units is smaller than the article count.

All MM cross-split paired-content and source-ID checks remain strict. If another
collision crosses train/validation/test, preprocessing must fail; it is not
silently retained, dropped or reassigned. The complete server integrity audit
remains pending and can still expose a scientific protocol blocker.

The first-image original/original restriction remains explicit. The upstream
evaluator passes the selected full image list; retaining official article entries
does not establish equivalence to its multiple-image or human/AI variant suite.

The failed attempt left images in the old `prepared/` destination. MM YAML now
uses fresh `data/MM-Health/prepared_original_v2` for manifests, images, preparation
log and integrity report. The old incomplete output and raw data are preserved;
the overwrite guard remains active. After updating, run the same one-YAML command
`python scripts/prepare_data.py config/mm_health.yaml`. Successful complete MM
preparation/training/evaluation is not yet verified by the supplied log.

Local verification for this repair (no model training or full preprocessing):

```text
python -B -m unittest discover -s tests -p test_mm_duplicate_policy.py -v
Ran 7 tests in 30.065s: OK
python -B -m unittest discover -s tests -p test_data_contract.py -v
Ran 33 tests in 39.701s: OK (skipped=1, Windows symlink privilege)
```

The combined result is 39 passed and one platform skip. New checks retain four
train/two validation/two test fixture articles, serialize one three-member
duplicate group without double counting, construct a real local-processor batch
with both classes, reject conflicting IDs/labels/sources, and keep cross-split
content/source leakage strict even if generic rejection flags are disabled.
Interrupted-generation protection and successful retry into fresh YAML paths
passed while preserving the earlier fixture images. Existing MiRAGeNews overlap,
source-label/path/archive, actual preparation CLI and DataLoader checks passed.
All temporary fixtures were removed. Production sample limits remain null and
the MiRAGeNews YAML is unchanged, preserving its completed run configuration.
Imports, 44 Python files compiled in memory, 30 local documentation links and
Git whitespace checks passed. A separate two-example synthetic geometry
forward/backward produced finite `[2,2]` logits and input/parameter gradients;
no pretrained checkpoint or training epoch was used.

## Current Vast data paths, 2026-11-18

The shipped YAMLs now use `data.storage_root: data`, relative to the repository
root. The supplied server listing places the raw folders at:

| Dataset | Current input root | Current processed root |
|---|---|---|
| MiRAGeNews | `/workspace/BMRGA/data/Mirage-news` | `/workspace/BMRGA/data/Mirage-news/prepared` |
| MM-Health | `/workspace/BMRGA/data/MM-Health` | `/workspace/BMRGA/data/MM-Health/prepared_original_v2` |

Every associated raw, Parquet/JSON, image-search and preparation-log setting uses
these same confined dataset roots. The additional lowercase folders shown by
`ls` are not automatically selected or merged. No raw file has been moved,
renamed or deleted for this correction, and no official split membership or
label mapping changes.

Previously, `../data` resolved to `/workspace/data`; the user's failing run found
only a newly created `prepared/` directory there and no training Parquet shards.
The user's listing confirms the intended dataset directories inside the repo,
but does not verify their shard inventory, JSON schema or image contents.
Successful full preparation on Vast remains pending. Earlier Windows sibling
paths below describe the historical local audit, not the current defaults.

The user-supplied Vast check log passes dependency/import checks and finite tiny
CUDA FP32/BF16 forward/backward on RTX 5090 (`sm_120`). It does not establish
pretrained encoder execution or dataset integrity. For separate first-run stage
commands, see [VAST_RUNTIME.md](VAST_RUNTIME.md).

Verification for this path correction: both YAMLs passed `read_config` and
`validate_data_paths`; comparison against the previous commit confirmed only
`../data` to `data` path prefixes changed, with every other setting equal.
`python -B -m unittest discover -s tests -p test_data_contract.py -v` ran
33 tests in 50.746s: **32 passed, one Windows symlink-privilege skip**. These
checks used at most two temporary fixtures per split; no full dataset, pretrained
encoder, training epoch or research output was processed for this correction.

## Verified release corrections, 2026-11-18

Executed after these corrections:

```text
python -B -m unittest discover -s tests -p test_data_contract.py -v
Ran 33 tests in 25.904s
OK (skipped=1)
```

**32 passed**, including positive raw-numeric label normalization, exact raw-ID
retention, source-local ID reuse, same-source leakage rejection, logged real test
overlap and rejection of fake/train/validation/unlisted overlaps. The skip is the
existing Windows symlink-creation privilege limitation (WinError1314). Actual
preparation entrypoint, local processors and correctly paired image/text batches
passed with at most two fixture records per split. Python syntax and Git
whitespace checks for the owned files passed. No real full-dataset preparation,
model loading, training or evaluation was run for this data correction.

The subsequent read-only metadata audit establishes MM-Health's source-local
article identity and numeric label polarity, and a narrowly documented
MiRAGeNews test overlap. These findings supersede the earlier unresolved
metadata statements below. Full image existence/content audit and scientific
benchmark reproduction are still pending; no full dataset was preprocessed or
trained locally to implement these corrections.

- The actual MM JSON contains **5,776 source articles** (4,154 train, 463 val,
  1,159 test), not 34 thousand independent source records. Each has six text
  variants and six image-variant lists. The 34,656 text variants and 97,412 image
  reference strings must not be confused with independent article units.
- Raw reliability labels are **0=misinformation/unreliable,
  1=real_information/reliable**. Five local article/image references matched the
  official Task 1 examples and their explicit expected reliability classes. The
  YAML mapping is therefore `{"0": unreliable, "1": reliable}` against this
  repository's normalized `[reliable, unreliable]` order. Explicit class-name
  strings remain accepted; missing/unknown/boolean labels still fail.
- Raw MM IDs are local to Med-MMHL, MM-COVID19, ReCOVery or MMCoVar. Across the
  file there are 1,443 colliding raw-ID groups, whereas `(source,id)` has exactly
  5,776 unique values and no cross-split collision. Treating raw IDs as global
  creates false duplicate/leakage failures.

New MM preprocessing constructs both manifest `id` and `source_id` as the
canonical JSON string `[source_group,str(raw_id)]`, using compact separators and
unescaped Unicode. For example, source Med-MMHL and integer raw ID180 produce
`["Med-MMHL","180"]`. Tuple encoding avoids ambiguous separator concatenation.
`original_id` retains the original integer/string **without changing its type**;
`source_group`, original `source`, traversal path, source label, source image path
and selected variants remain explicit. The source field must agree with its
metadata ancestry. A conflicting or absent source namespace fails rather than
being guessed from text or filenames. Same-source repeated IDs within/across
splits remain errors. No article is dropped or reassigned.

For source-polarity evidence, the matched references include:

| Official image reference | Local source/article | Raw label / official class |
|---|---|---|
| `human_data/Med-MMHL-merge/1452_1.jpg` | Med-MMHL/train/180 | 0 / misinformation |
| `human_data/MM-COVID19/16_36.jpg` | MM-COVID19/train/16 | 1 / real_information |
| `machine_data/image/ReCOVery/news-data-sd15/sd15_1601.jpg` | ReCOVery/train/1601 | 1 / real_information |
| `machine_data/image/ReCOVery/news-data-flux/flux_1694.jpg` | ReCOVery/train/1694 | 0 / misinformation |
| `machine_data/image/Med-MMHL/news-data-sdxl/sdxl_517_32.jpg` | Med-MMHL/train/349 | 0 / misinformation |

The [official Task 1 examples](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/llms/prompts/task1_few_shots_articles.py)
and [evaluator ordering](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/main_experiments/base_experiment.py)
provide the class semantics. No label was inferred from article content.

MiRAGeNews's named test2/test4 and test3/test5 settings share real source pairs;
the [paper Table1](https://arxiv.org/html/2410.09045v1) describes shared textual
data across image generators. Local scalar checks found 418 common `(text,label)`
pairs in test2/test4 and 422 in test3/test5; two selected real image pairs per
combination were byte-identical. The generic `test-*` shards have no label column
and are not extra labeled test splits.

`data.allowed_test_pair_overlaps` lists only these two official test-pair
combinations in the MiRAGeNews YAML; it is empty for MM-Health. The integrity
checker permits an exact pair only when **both rows have integer real label0**
and their named test split pair is explicitly listed. It logs the first example
and total shared real-pair count per combination. It retains every original row
and split. Fake overlaps, all train/validation overlaps, unlisted test overlaps,
within-split duplicates outside the explicit MM article-preservation policy and
MM article leakage still fail with strict flags.
This exception is not a general deduplication opt-out. Every prior occurrence of
the fingerprint is checked, so an allowed pair cannot mask an unallowed third
split.

Successful preparation now atomically writes `preparation_config.yaml` with the
exact `data` settings after all manifests are published. The one-command pipeline
can reuse prepared data only when every required split manifest and that snapshot
match its current configuration. A smoke sample limit therefore cannot silently
be reused as a full dataset. Missing/mismatched snapshots require an explicit
fresh preparation; old user data and research outputs are not deleted.

Manually supplied legacy normalized fixtures with a nonempty `source_id` remain
readable; if new `source_group`/`original_id` provenance is present, identity must
match both fields. Existing preparations should be rebuilt into fresh YAML paths
for the source-local identity contract, rather than silently rewriting IDs in
place. The original/original **first-image** protocol is still restricted and
does not reproduce full multiple-image/variant evaluation. Exact original-text
overlaps and image-content leakage remain separate scientific audit questions.

Task 6 integration follow-up: the full raw-Parquet -> preparation -> training ->
checkpoint -> evaluation -> summary path passed with two fixtures per official
split, without touching supplied raw files. Preparation log paths must end in
.log and stay inside prepared outputs. `max_samples_per_split` limits preparation,
not an already existing loader manifest; use an isolated tiny prepared directory
for smoke. Generated manifests contain absolute image paths, so recreate them or
perform an audited path migration when moving Windows preparations to Linux.
Real-data semantics/integrity below remain pending; see FINAL_AUDIT and STATUS.

Task 1 engineering is implemented and tested with temporary fixtures. **Real-data protocol verification remains pending.** Raw datasets were unavailable at the original Task 1 handoff; the subsequent local sibling-directory audit is recorded below, while current Vast defaults follow the repository-local layout above. Fixture tests establish software behavior, not full-data integrity or benchmark reproduction.

## Historical supplied local data layout, 2026-11-17

At that audit, the YAMLs used `data.storage_root: ../data`, relative to the repository root. They resolved to the following Windows paths; the current Vast defaults above supersede them:

| Dataset | Root/raw inputs | Processed outputs |
|---|---|---|
| MiRAGeNews | `D:/task-November/data/Mirage-news` (Parquet shards directly inside) | `D:/task-November/data/Mirage-news/prepared` |
| MM-Health | `D:/task-November/data/MM-Health` (JSON plus extracted `human_data`, `machine_data`, `text_data`) | `D:/task-November/data/MM-Health/prepared` |

MM `raw_json` points directly to `train_test_splited_data.json`; `extracted_image_root` and the exact `image_search_roots` point to the MM dataset root. Archives are already extracted, so `archives: []` and `auto_extract_archives: false` are explicit. No files were moved, copied, extracted or preprocessed to adapt these paths.

Read-only local verification used Parquet **footers only** for the seven named MiRAGeNews splits: fields `image,label,text`, counts 10,000 train, 2,500 validation and 500 each named test. Tests 2/3 have two shards; other named splits have one. Five generic test shards remain excluded. No Parquet images/rows were decoded for this path audit.

The initial MM probe read only the first **128 KiB** and decoded four complete `Med-MMHL -> train` articles. Actual keys were `index,id,label,text,image,source,is_english`; IDs were 1044, 3272, 3403, 1354. That prefix alone did not establish polarity, so the mapping was initially null. The subsequent 2026-11-18 metadata/source checks above verify polarity and source-local identity; the prefix-only record is retained as historical evidence.

Both shipped YAMLs were loaded with `read_config`; every selected source root/file and named Parquet shard group was checked against the actual supplied locations. The follow-up `python -B -m unittest discover -s tests -v` passed **42 of 44 tests in 20.880s**, with the same two explicit symlink/CUDA skips. New regressions cover flat pre-extracted roots, empty archives only when extraction is disabled, prepared/source separation and published folder-name identity. Fixtures stayed inside repository-local test roots with `storage_root: data`; no supplied raw files or prepared outputs were written.

Task 1 modified files and reasons:

| Files | Responsibility |
|---|---|
| `src/bmrga/data/prepare.py` | Source provenance/IDs, strict pairing, bounded smoke I/O, archive integrity, progress and audited manifests |
| `src/bmrga/data/schema.py` | Confined images, same-split duplicates and cross-split integrity |
| `src/bmrga/data/loader.py` | Complete manifest/image path validation and finite, correctly shaped processor outputs |
| `scripts/prepare_data.py` | One-YAML entrypoint with data-local logging and visible class counts |
| `config/mirage_news.yaml`, `config/mm_health.yaml` | Explicit source/search/log paths and bounded preprocessing settings |
| `src/bmrga/utils/config.py` | Shared path confinement and exact official-split validation used at configuration and data entrypoints |
| `tests/test_data_contract.py` | Permanent tiny regressions, batch correspondence and cleanup |
| `docs/DATA_CONTRACT.md`, `docs/SOURCE_AUDIT.md`, `docs/STATUS.md`, `docs/VERIFICATION.md` | Current mappings, primary evidence, actual outcomes and verification limits |

The shared configuration change is necessary for the data-path contract. Model and training implementations were not modified.

## Published source evidence

| Dataset | Verified from primary public sources | Still pending actual files |
|---|---|---|
| MiRAGeNews | Parquet fields `image`, `label`, `text`; `0=real`, `1=fake`; seven official named splits and their published counts | Inspect local released Parquet/image bytes and audit real counts/overlaps |
| MM-Health | Actual JSON confirms source-group -> split -> article-list nesting, numeric labels and source-local IDs; five raw references match official Task 1 classes; original modality variants/image counts are inspected | Full image existence/content audit, selected-image/multiple-image protocol equivalence and near-duplicate/content leakage |

Primary sources: [MiRAGeNews card](https://huggingface.co/datasets/anson-huang/mirage-news/blob/main/README.md), [MM-Health card and files](https://huggingface.co/datasets/zzha6204/MM-Health/tree/main), and [official experiment code](https://github.com/grantzyr/MM-Health-Dataset/tree/35960d4a8ad9ca39c425c3f92476321d80d0a90b/src/main_experiments). Further retrieval evidence and source revisions are recorded in [SOURCE_AUDIT.md](SOURCE_AUDIT.md).

### MiRAGeNews

The supported split lists are locked to:

| Split | Published samples | Role |
|---|---:|---|
| `train` | 10,000 | Training |
| `validation` | 2,500 | Selection/calibration |
| `test1_nyt_mj` | 500 | In-domain test |
| `test2_bbc_dalle` | 500 | OOD test |
| `test3_cnn_dalle` | 500 | OOD test |
| `test4_bbc_sdxl` | 500 | OOD test |
| `test5_cnn_sdxl` | 500 | OOD test |

These source-card counts were also confirmed from the supplied local Parquet footer metadata; row/image integrity was not audited. Only the exact named shard prefixes are selected from YAML `parquet_dir`; generic duplicate `test-*` shards are ignored. No split may be removed, renamed, combined or repartitioned in configuration. Source labels must be integer 0/1 and the class order is `[real, fake]`. Missing fields/labels raise instead of guessing.

The published three-field schema has no sample ID. A deterministic normalized ID `split-row` therefore uses official split order and the zero-based row across sorted source shards. `source_shard` and zero-based per-shard `source_row` retain the exact source position. This ID is explicitly generated provenance, not a claimed publisher ID. Image bytes and text come from the same Parquet row; external image references must resolve inside the configured dataset root. Smoke mode reduces the iterator batch size to the remaining sample limit and never loads a whole Parquet table to obtain a batch.

### MM-Health Task 1 original/original

This repository implements binary reliability classification only, with normalized classes `[reliable, unreliable]` (0 and 1 respectively). It selects **one** `text.original` and the YAML-selected index from `image.original` (`image_index: 0` by default). Nested variant mappings are required; a scalar value cannot silently bypass the requested variant. Missing variants, empty/malformed lists or out-of-range indices raise. The adapter uses canonical `(source_group,raw_id)` identities for manifest `id`/`source_id` and retains the exact raw value/type in `original_id`. Safe generated image filenames avoid treating article IDs as paths.

Original/original targets original content. It does not reproduce the whole human/AI variant suite or the upstream evaluator's multiple-image input. Selecting the first image changes the evaluation unit relative to a multiple-image article protocol; this restriction is explicit, not an official full Task 1 reproduction claim.

**Numeric polarity is now verified for the inspected local release**, using the matched raw references and official examples listed above: raw0 is unreliable and raw1 reliable. The normalized class order is reversed. Therefore:

- `raw_label_mapping: null` accepts explicit configured class-name strings and rejects numeric or boolean MM labels.
- The shipped numeric source mapping uses **quoted source-label keys to class names**: `{"0": unreliable, "1": reliable}`. Clearing the mapping explicitly retains the strict rejection of numeric labels.
- Unknown/missing/unmapped labels always raise. Neither text nor image contents are used to infer labels.

The source parser accepts explicit split keys/fields and documented aliases such as `val -> validation`; it never creates split membership. Conflicting declarations, unknown record splits, missing fields/IDs, scalar/empty article entries and duplicate JSON keys raise. The complete source traversal location is stored as `source_metadata_path`, preserving outer source-group keys and original split keys without inventing a source dataset name. The verified namespace is the explicit source group; cross-source raw-ID reuse is allowed, while repeating the same composite article key still fails.

Published [few-shot code examples](https://github.com/grantzyr/MM-Health-Dataset/blob/35960d4a8ad9ca39c425c3f92476321d80d0a90b/src/llms/prompts/task1_few_shots_articles.py) use `human_data/Med-MMHL-merge/1452_1.jpg`, `human_data/MM-COVID19/16_36.jpg`, and `machine_data/image/ReCOVery/news-data-sd15/sd15_1601.jpg`. These examples establish reference shapes, **not** actual ZIP member roots or verified raw pairs. Exact references are resolved against YAML `image_search_roots`; different exact matches raise ambiguity. Basename fallback is disabled by default. If explicitly enabled, each fallback logs a warning and retains both the original reference and resolved path for audit; it cannot establish protocol verification.

The public total 34,746 conflicts with some published split arithmetic (34,656). Actual metadata must resolve this discrepancy; no total has been corrected by guessing.

## YAML path and preprocessing policy

Every raw/processed/log path derives from YAML. `data.root` must stay under `data.storage_root` and its first directory must match the dataset identity after case/hyphen normalization (`Mirage-news -> mirage_news`, `MM-Health -> mm_health`). Versioned subdirectories and isolated fixture subroots are allowed. Other paths must stay inside that root after resolving symlinks/junctions. Raw/prepared trees normally remain disjoint; the supplied flat layout explicitly permits `raw_dir == root` with a separate prepared child. Images/logs remain inside prepared; configured source paths cannot be inside prepared. Complete manifest filenames and every referenced image are checked as well. Cross-dataset paths and escapes are rejected before access.

| YAML key | Default/policy |
|---|---|
| `storage_root` | `data`, the repository-local storage directory |
| `root`, `raw_dir`, `prepared_dir`, `image_dir` | Dataset-specific paths in each YAML; raw files are directly under the supplied dataset root |
| `prepare_log` | Inside the YAML prepared directory; MiRAGeNews uses `prepared/`, MM retry uses `prepared_original_v2/` |
| `parquet_dir` | `data/Mirage-news`, no implicit directory search |
| `parquet_batch_size` | MiRAGeNews 32; reduced by smoke sample limit |
| `raw_json` | `data/MM-Health/train_test_splited_data.json` |
| `archives` | Empty for already extracted MM data; nonempty ZIP paths required only if extraction is enabled |
| `extracted_image_root` | `data/MM-Health`; optional future ZIP extraction uses archive stems |
| `image_search_roots` | Explicit extraction roots, including roots accommodating a publisher-supplied archive prefix |
| `allow_basename_fallback` | MM false; explicit warnings if enabled |
| `pairing_protocol`, `text_variant`, `image_variant`, `image_index` | MM `single_variant`, `original`, `original`, 0 |
| `raw_label_mapping` | MM `{"0": unreliable, "1": reliable}`, verified against raw records/official examples |
| `allowed_test_pair_overlaps` | MiRAGeNews's two documented real test-pair overlaps only; empty for MM |
| `within_split_duplicates` | Absent means `error`; MM explicitly retains same-source/same-label distinct official article identities, with an integrity audit |
| `metadata_read_chunk_bytes` | MM 65,536 bytes for visible metadata/archive I/O |
| `max_smoke_metadata_bytes` | MM 1,048,576; larger metadata is refused when a sample limit is set |
| `max_samples_per_split` | Null in both shipped YAMLs; temporary fixture YAMLs use 2 |
| `reject_cross_split_duplicates` | True in both YAMLs |
| `reject_cross_split_source_ids` | True for MM; false for MiRAGeNews because the released fields have no article ID |
| `image_format`, `image_quality` | JPEG, 92; decoded RGB copies preserve the selected pair, with EXIF transpose and explicit lossy re-encoding |

Preparation never downloads datasets/models or generates labels/splits. Full ZIP extraction is refused when a sample limit is set: local smoke must use tiny pre-extracted fixtures. This prevents a two-row smoke request from extracting gigabytes. Full metadata is parsed only without a smoke limit, or when the file is below the smoke budget; large official metadata is not parsed locally merely to get a few samples.

Extraction validates archive paths, rejects symlink/drive/traversal and duplicate normalized destinations, checks ZIP CRC while reading, and verifies CRC/size of existing extracted members before reuse. Corrupt existing files raise rather than being silently overwritten. New members are staged in temporary files and published only after successful reads; failed temporary writes are removed.

Tqdm covers archive path checks/extraction, metadata-byte reading, article parsing and selected image processing, row/image validation, paired-content integrity, split publication and per-record manifest serialization. Disabled progress bars remain a YAML runtime choice; the script also logs major phases and per-split class counts.

## Normalized manifest and DataLoader interface

Each UTF-8 JSONL record contains:

```json
{"id":"source-article-id","text":"selected original text","image_path":"data/mm_health/prepared/images/train/train-0000000.jpg","label":1,"split":"train"}
```

Required fields are a nonempty string `id`, nonempty text, an existing confined image path, integer class index and matching normalized split. Images must fully decode. New MM preparations additionally retain composite `source_id`, `source_group`, exact raw `original_id`, original `source`, `source_label`, `source_metadata_path`, `text_variant`, `image_variant`, `image_index`, `source_image_reference` and `source_image_path`. MiRAGeNews records retain `source_shard`, `source_row` and `source_label`.

The current DataLoader returns `input_ids [B,L]`, `attention_mask [B,L]`, finite floating `pixel_values [B,3,H,W]`, integer `labels [B]` and an ID list. Token/image dimensions use existing YAML model preprocessing settings. The loader validates manifests before iteration, rejects unknown splits and image/manifest path escapes, and preserves the ID/text/image/label association. No model or training interface was changed.

## Integrity and publication

The pipeline checks duplicate IDs, duplicate article IDs, invalid fields/labels, missing/unreadable images, exact paired-content duplicates within a split, and paired-content/article leakage across splits. Hashes use length-delimited exact UTF-8 text plus prepared image bytes, preserving text case/whitespace. This is exact-content checking, not semantic deduplication. Same-split exact pairs raise by default; only the explicit MM same-source/same-label distinct-article policy above retains them with visible serialized audit. No row is silently skipped or deduplicated to make a benchmark pass.

All required splits must be nonempty and validated before cross-split checks and JSONL publication. Existing manifests or nonempty image destinations cause an error before writes, protecting an earlier preparation. Each manifest is atomically replaced; publication across all files is not a single filesystem transaction. A failed fresh attempt can leave images without manifests. Inspect/remove only that failed attempt's artifacts or choose fresh versioned YAML paths before retrying. Official raw data and split files must remain intact.

A deliberately disabled cross-split audit switch is an explicit protocol deviation and must be justified in the experiment record. Shipped switches remain strict; only the explicitly listed real test-pair exception above is permitted and counted without altering membership.

## Local verification and pending real-data gate

The permanent suite runs with:

```powershell
python -B -m unittest discover -s tests -v
```

It creates auto-cleaned temporary roots inside the corresponding dataset directory, at most two schema-valid examples per split, and both binary classes. It exercises both adapters, the exact seven/three split lists, the actual `prepare_data.py <fixture.yaml>` entrypoint, full image decoding, real locally constructed tokenizer/image processor objects, and one batch per dataset. Assertions cover dimensions, dtypes, finite pixels, original IDs, labels, tokens and selected-image correspondence. No `from_pretrained`, downloads, model forward/backward or training is used.

Negative checks cover invalid/missing labels/fields, duplicate JSON keys, malformed/conflicting splits, wrong official split lists, same/cross-split duplicates, escaped/cross-dataset paths, conditional symlink escapes, corrupt/missing images, invalid image references, ZIP traversal/CRC/collisions, protected reruns and smoke extraction/metadata budgets. Tests are software evidence; they do not verify the real released samples.

Actual final result on 2026-11-16:

```text
Ran 26 tests in 19.825s

OK (skipped=1)
```

**25 passed; one conditional symlink test was skipped** because Windows denied symlink creation with `WinError 1314`. Directory and manifest symlink escape execution is therefore unverified locally; resolved containment is implemented and ordinary absolute/traversal/cross-dataset escapes passed. Both dataset batches had pixels `[2,3,224,224]` and tokens `[2,256]`; MM original IDs, `[0,1]` labels, tokenizer output and selected-image correspondence passed. Temporary fixtures/logs/outputs were cleaned, leaving only original data skeletons. The prior 14-test run is historical evidence in [VERIFICATION.md](VERIFICATION.md).

Dependency metadata was checked without installation. Local PyTorch is `2.8.0+cpu`, Transformers `4.48.3` (below the project's declared `>=4.49` floor), Pillow `11.3.0`, PyArrow `25.0.0`, and tqdm `4.67.1`. The local tokenizer/SiglipImageProcessor APIs used by fixture tests worked; this does not certify intended pretrained model compatibility. No dependency range change or additional package was needed for Task 1. No pretrained or GPU execution was attempted.

Final stdin-only `python -B -` checks imported all **16 package modules**, compiled every source/script/test in memory, reloaded both shipped YAMLs with their official splits and null sample limits, verified direct data API split rejection and original source traversal provenance, and checked documentation links/cleanup: **PASS**. No temporary scripts were retained.

Before claiming real-data D1 completion, finish image existence/content and
near-duplicate auditing on the intended server, confirm the selected-image
evaluation unit and report its restriction relative to multiple-image input.
Numeric polarity/source-local identity are now established above, and the local
metadata count is 5,776 article units; retain the documented discrepancy with
34,746 advertised expanded units. Exact original-text overlap across MM splits
remains a scientific concern even when composite IDs are unique. Keep local
image/sample inspections at 2–4 per split, preserve official membership, and
document every handling rule. **Full real-data/protocol validation remains
pending; the metadata corrections do not certify benchmark reproduction.**
