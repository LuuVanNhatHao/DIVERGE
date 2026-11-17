# Dataset contract and Task 1 verification

Task 6 integration follow-up: the full raw-Parquet -> preparation -> training ->
checkpoint -> evaluation -> summary path passed with two fixtures per official
split, without touching supplied raw files. Preparation log paths must end in
.log and stay inside prepared outputs. `max_samples_per_split` limits preparation,
not an already existing loader manifest; use an isolated tiny prepared directory
for smoke. Generated manifests contain absolute image paths, so recreate them or
perform an audited path migration when moving Windows preparations to Linux.
Real-data semantics/integrity below remain pending; see FINAL_AUDIT and STATUS.

Task 1 engineering is implemented and tested with temporary fixtures. **Real-data protocol verification remains pending.** Raw datasets were unavailable at the original Task 1 handoff; they have now been supplied in the sibling workspace data directory and checked only as bounded below. Fixture tests establish software behavior, not full-data integrity or benchmark reproduction.

## Supplied local data layout, 2026-11-17

The current YAMLs use `data.storage_root: ../data`, relative to the repository root. They resolve to:

| Dataset | Root/raw inputs | Processed outputs |
|---|---|---|
| MiRAGeNews | `D:/task-November/data/Mirage-news` (Parquet shards directly inside) | `D:/task-November/data/Mirage-news/prepared` |
| MM-Health | `D:/task-November/data/MM-Health` (JSON plus extracted `human_data`, `machine_data`, `text_data`) | `D:/task-November/data/MM-Health/prepared` |

MM `raw_json` points directly to `train_test_splited_data.json`; `extracted_image_root` and the exact `image_search_roots` point to the MM dataset root. Archives are already extracted, so `archives: []` and `auto_extract_archives: false` are explicit. No files were moved, copied, extracted or preprocessed to adapt these paths.

Read-only local verification used Parquet **footers only** for the seven named MiRAGeNews splits: fields `image,label,text`, counts 10,000 train, 2,500 validation and 500 each named test. Tests 2/3 have two shards; other named splits have one. Five generic test shards remain excluded. No Parquet images/rows were decoded for this path audit.

The MM probe read only the first **128 KiB** and decoded four complete `Med-MMHL -> train` articles. Actual keys were `index,id,label,text,image,source,is_english`; IDs were 1044, 3272, 3403, 1354. All four labels were integer 1; this does **not** establish numeric polarity. Four selected `human_data/Med-MMHL-merge/...` image references existed relative to the configured root. No image was decoded and no validation/test article, full count or overlap audit was performed. `raw_label_mapping` therefore remains null. A direct full preparation of numeric MM labels still requires the separately audited label mapping.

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
| MM-Health | Card illustrates `id`, `text`, `image`, `label`, `source`; official evaluator expects source-group -> split -> article-list nesting and reads integer labels; original modality variants and example relative image paths are published | Actual JSON nesting/types, numeric label polarity, article identity scope, archive member roots, image pairing, full counts and overlaps |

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

This repository implements binary reliability classification only, with normalized classes `[reliable, unreliable]` (0 and 1 respectively). It selects **one** `text.original` and the YAML-selected index from `image.original` (`image_index: 0` by default). Nested variant mappings are required; a scalar value cannot silently bypass the requested variant. Missing variants, empty/malformed lists or out-of-range indices raise. The adapter retains the original article ID as both manifest `id` and `source_id`; integer IDs are stringified without replacing their value. Safe generated image filenames avoid treating article IDs as paths.

Original/original targets original content. It does not reproduce the whole human/AI variant suite or the upstream evaluator's multiple-image input. Selecting the first image changes the evaluation unit relative to a multiple-image article protocol; this restriction is explicit, not an official full Task 1 reproduction claim.

**No numeric raw label mapping has been certified.** The card illustrates reliability strings, while the official evaluator casts `article['label']` to int and orders predictions as `misinformation`, then `real_information`. That suggests an ordering opposite to the normalized class order here, but it is evidence about evaluator expectations rather than inspection of the released JSON. Therefore:

- `raw_label_mapping: null` accepts explicit configured class-name strings and rejects numeric or boolean MM labels.
- A numeric source label requires a deliberately configured mapping from **quoted source-label keys to class names**. For example, the syntax is a mapping such as `"0": <audited class name>`; no polarity is prefilled.
- Unknown/missing/unmapped labels always raise. Neither text nor image contents are used to infer labels.

The source parser accepts explicit split keys/fields and documented aliases such as `val -> validation`; it never creates split membership. Conflicting declarations, unknown record splits, missing fields/IDs, scalar/empty article entries and duplicate JSON keys raise. The complete source traversal location is stored as `source_metadata_path`, preserving outer source-group keys and original split keys without inventing a source dataset name. ID collisions across source groups remain errors until their true identity scope is audited; no silent namespace assumption is made.

Published [few-shot code examples](https://github.com/grantzyr/MM-Health-Dataset/blob/35960d4a8ad9ca39c425c3f92476321d80d0a90b/src/llms/prompts/task1_few_shots_articles.py) use `human_data/Med-MMHL-merge/1452_1.jpg`, `human_data/MM-COVID19/16_36.jpg`, and `machine_data/image/ReCOVery/news-data-sd15/sd15_1601.jpg`. These examples establish reference shapes, **not** actual ZIP member roots or verified raw pairs. Exact references are resolved against YAML `image_search_roots`; different exact matches raise ambiguity. Basename fallback is disabled by default. If explicitly enabled, each fallback logs a warning and retains both the original reference and resolved path for audit; it cannot establish protocol verification.

The public total 34,746 conflicts with some published split arithmetic (34,656). Actual metadata must resolve this discrepancy; no total has been corrected by guessing.

## YAML path and preprocessing policy

Every raw/processed/log path derives from YAML. `data.root` must stay under `data.storage_root` and its first directory must match the dataset identity after case/hyphen normalization (`Mirage-news -> mirage_news`, `MM-Health -> mm_health`). Versioned subdirectories and isolated fixture subroots are allowed. Other paths must stay inside that root after resolving symlinks/junctions. Raw/prepared trees normally remain disjoint; the supplied flat layout explicitly permits `raw_dir == root` with a separate prepared child. Images/logs remain inside prepared; configured source paths cannot be inside prepared. Complete manifest filenames and every referenced image are checked as well. Cross-dataset paths and escapes are rejected before access.

| YAML key | Default/policy |
|---|---|
| `storage_root` | `../data`, the sibling workspace storage directory |
| `root`, `raw_dir`, `prepared_dir`, `image_dir` | Dataset-specific paths in each YAML; raw files are directly under the supplied dataset root |
| `prepare_log` | `../data/<dataset-folder>/prepared/preparation.log`; preprocessing does not write training output folders |
| `parquet_dir` | `../data/Mirage-news`, no implicit directory search |
| `parquet_batch_size` | MiRAGeNews 32; reduced by smoke sample limit |
| `raw_json` | `../data/MM-Health/train_test_splited_data.json` |
| `archives` | Empty for already extracted MM data; nonempty ZIP paths required only if extraction is enabled |
| `extracted_image_root` | `../data/MM-Health`; optional future ZIP extraction uses archive stems |
| `image_search_roots` | Explicit extraction roots, including roots accommodating a publisher-supplied archive prefix |
| `allow_basename_fallback` | MM false; explicit warnings if enabled |
| `pairing_protocol`, `text_variant`, `image_variant`, `image_index` | MM `single_variant`, `original`, `original`, 0 |
| `raw_label_mapping` | MM null until actual source polarity is audited |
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

Required fields are a nonempty string `id`, nonempty text, an existing confined image path, integer class index and matching normalized split. Images must fully decode. MM records additionally retain `source_id`, `source`, `source_label`, `source_metadata_path`, `text_variant`, `image_variant`, `image_index`, `source_image_reference` and `source_image_path`. MiRAGeNews records retain `source_shard`, `source_row` and `source_label`.

The current DataLoader returns `input_ids [B,L]`, `attention_mask [B,L]`, finite floating `pixel_values [B,3,H,W]`, integer `labels [B]` and an ID list. Token/image dimensions use existing YAML model preprocessing settings. The loader validates manifests before iteration, rejects unknown splits and image/manifest path escapes, and preserves the ID/text/image/label association. No model or training interface was changed.

## Integrity and publication

The pipeline checks duplicate IDs, duplicate article IDs, invalid fields/labels, missing/unreadable images, exact paired-content duplicates within a split, and paired-content/article leakage across splits. Hashes use length-delimited exact UTF-8 text plus prepared image bytes, preserving text case/whitespace. This is exact-content checking, not semantic deduplication. Any same-split exact pair raises even if its IDs differ. No row is silently skipped or deduplicated to make a benchmark pass.

All required splits must be nonempty and validated before cross-split checks and JSONL publication. Existing manifests or nonempty image destinations cause an error before writes, protecting an earlier preparation. Each manifest is atomically replaced; publication across all files is not a single filesystem transaction. A failed fresh attempt can leave images without manifests. Inspect/remove only that failed attempt's artifacts or choose fresh versioned YAML paths before retrying. Official raw data and split files must remain intact.

A deliberately disabled cross-split audit switch is an explicit protocol deviation and must be justified in the experiment record. Shipped switches remain strict. No benchmark overlap exception has been established by the fixture checks.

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

Before claiming real-data D1 completion, inspect actual source records and archive paths, verify numeric label polarity and original/original pairing, establish article identity scope and selected-image evaluation unit, and audit real split counts/overlaps on the intended server. Keep local image/sample inspections at 2?4 per split. Resolve the count discrepancy from metadata, preserve official membership, and document any overlap handling explicitly. **Real-data protocol verification remains pending.**
