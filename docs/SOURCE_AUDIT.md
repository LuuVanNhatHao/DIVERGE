# Primary-source dataset audit — 2026-11-16

This is a source inspection record, not a real-data validation report. No dataset
or model was downloaded. D1 is **not passed**: the local raw directories contain
only `.gitkeep`, and actual metadata records and archive members were unavailable.

## MiRAGeNews: facts observed in the official card

The [official README](https://huggingface.co/datasets/anson-huang/mirage-news/blob/main/README.md)
declares `image`, `label`, and `text`, with labels `0=real` and `1=fake`. Its split
metadata names `train` (10,000), `validation` (2,500), `test1_nyt_mj`,
`test2_bbc_dalle`, `test3_cnn_dalle`, `test4_bbc_sdxl`, and `test5_cnn_sdxl`
(500 each). These are published counts; local Parquet contents were not audited.
The card describes test 1 as sharing the training publisher/generator and tests
2–5 as the out-of-domain settings.

The Hugging Face page displayed README commit prefix `0db934a`. A full dataset
revision was not obtained, so this prefix must not be treated as a complete
experiment revision pin. The [public train viewer](https://huggingface.co/datasets/anson-huang/mirage-news/viewer/default/train)
also displayed the three columns and readable rows, but no image bytes were
fetched or decoded and no local pipeline verification used those rows.

## MM-Health: card and file-list observations

The [official card](https://huggingface.co/datasets/zzha6204/MM-Health/blob/main/README.md)
describes article IDs, text/image variant dictionaries, source dataset names and
reliability labels. Its total of 34,746 conflicts with the displayed human and AI
article counts, whose sum is 34,656. This inspection does not resolve the
discrepancy. The card's example is illustrative, not a retrieved raw record.

The [file listing](https://huggingface.co/datasets/zzha6204/MM-Health/tree/main)
shows a 135 MB `train_test_splited_data.json`, a 1.69 GB `human_data.zip`, and a
4.95 GB `machine_data.zip`. The
[metadata file page](https://huggingface.co/datasets/zzha6204/MM-Health/blob/main/train_test_splited_data.json)
does not preview its contents and publishes SHA-256
`d6fcd336057f9fefa90107dbe17cd9091d456472b0e90a718209c871e944536a`.
That is a remote published digest, not a locally computed checksum. The page
displayed file commit prefix `5652e4b`; the README page displayed `4e703fe`.
Neither prefix is a full dataset revision pin.

## MM-Health: observations in the official evaluator source

Files were fetched through the connected GitHub read tool:

| File | Fetched blob SHA | Observed behavior |
|---|---|---|
| [main_experiment.py](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/main_experiments/main_experiment.py) | `e4cd9e020d01a389ab84b17c6f85118565e992ef` | Iterates outer dataset/source keys, then reads `all_data.get('test', [])`. |
| [base_experiment.py](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/main_experiments/base_experiment.py) | `55ba2fef1c295096bcee4d2990bc53a3a6302786` | Converts article labels with `int`, maps Task 1 prediction names to indices, and traverses text/image variant combinations. |
| [run_experiment.py](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/run_experiment.py) | `5b102a882776a812707e2860d3659878e67ca8bb` | Points at the split metadata JSON and sets a prefix directory for image paths. |

These are Git **blob** SHAs returned by the file API, not repository commit SHAs.
Full commit SHAs were not fetched. The source read therefore identifies exact
file contents but does not freeze a complete upstream code revision.

### Label polarity: inference requiring raw-data verification

The evaluator converts `article['label']` to an integer and maps predictions
using an ordered Task 1 list of misinformation then real information. Together,
these code paths suggest `0=misinformation`, `1=real information`. They do not
verify that the released metadata follows that convention. The card describes
string reliability labels instead. Mapping raw numeric labels directly to this
repository's `[reliable, unreliable]` indices could reverse the classes.

The adapter must require an explicit, verified YAML mapping for numeric MM-Health
labels. Leaving that mapping unset should fail clearly rather than assume source
polarity. Neither thresholds nor test labels can establish the semantic mapping.

### Pairing protocol: observed difference

The official evaluator iterates available text and image variants, passing the
image list to its inference call. This repository uses one configured text and
one image. Its `original/original` and first-image rule is a restricted pairing
protocol; inspecting evaluator code does not establish equivalence to the
published full Task 1 experiments. Real source IDs, source dataset identity,
selected variants and selected image index must be retained for an article-level
overlap audit.

## Retrieval limits and actual bounded request outcome

The connected Hugging Face metadata tool supplied repository/card summaries but
no raw MM-Health records. Web attempts to inspect the MM-Health viewer and
datasets-server split/first-row endpoints were unsuccessful.

A read-only Python request used the metadata URL with HTTP header
`Range: bytes=0-65535`, a 20-second timeout, and a maximum `read(65536)` before
closing the response. It ran as a PowerShell here-string piped to `python -B -`.
The attempt returned:

```text
URLError <urlopen error [WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions>
```

No metadata bytes were read or saved. No archive was accessed, no model loaded,
no split changed, and no training or evaluation was run for this audit.

## Evidence still required for D1

Actual metadata and archive access must establish split keys and membership,
label polarity, article identity scope, image path resolution and decodes,
variant/image pairing, counts and cross-split overlaps. Keep local pipeline
smoke tests at 2–4 examples per split; perform full-data audits on the intended
server. This document supplies no D1 signoff and no benchmark reproduction claim.

## Encoder version addendum: SigLIP 2 FixRes versus native Siglip2

The [v4.49.0 AutoConfig source](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/configuration_auto.py)
contains `siglip` and no `siglip2` configuration registration. The
[v4.50.0 source](https://github.com/huggingface/transformers/blob/v4.50.0/src/transformers/models/auto/configuration_auto.py)
registers `Siglip2Config`. The
[v4.50.0 release notes](https://github.com/huggingface/transformers/releases/tag/v4.50.0)
list SigLIP-2 as a new model and distinguish FixRes, compatible with SigLIP v1,
from NaFlex, represented by native Siglip2 classes. A separate
[v4.49.0-SigLIP-2 model release tag](https://github.com/huggingface/transformers/releases/tag/v4.49.0-SigLIP-2)
existed, but the release notes explain these model-specific tags were not PyPI
releases. For ordinary released PyPI versions, native `model_type: siglip2`
therefore needs at least **4.50.0**, not plain 4.49.0.

The exact configured checkpoint is a different compatibility case:
[google/siglip2-base-patch16-224/config.json](https://huggingface.co/google/siglip2-base-patch16-224/raw/main/config.json)
declares `model_type: siglip`, `vision_config.model_type: siglip_vision_model`, and
`transformers_version: 4.49.0.dev0`. Its
[preprocessor configuration](https://huggingface.co/google/siglip2-base-patch16-224/blob/main/preprocessor_config.json)
uses `SiglipImageProcessor`, `SiglipProcessor`, and 224-by-224 images. The
[v4.49.0 AutoModel mapping](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/modeling_auto.py)
and [image processor mapping](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/image_processing_auto.py)
include those Siglip implementations.

Consequently, a `transformers>=4.49` dependency floor is consistent with the
configured **FixRes** checkpoint's published configuration; it is not evidence
that native Siglip2/NaFlex is supported in 4.49. Documentation must describe the
actual architecture rather than infer it from the checkpoint name. Source
inspection establishes the configuration/registration boundary only. No
pretrained loading, processor execution, GPU compatibility or forward/backward
operation was verified by this addendum; it does not complete D2.

## Task 1 source follow-up

The Task 1 dataset-only follow-up refreshed the official MiRAGeNews raw README,
MM-Health repository listing, metadata file page, source evaluator and public
few-shot examples. No large file, image or model was downloaded. The MM-Health
viewer and datasets-server `first-rows` endpoint remained inaccessible, and the
135 MB metadata page still explicitly reports that its contents are too large
to display. No actual released JSON record or ZIP member has been verified.

The [upstream Git reference](https://api.github.com/repos/grantzyr/MM-Health-Dataset/git/ref/heads/main)
now identifies commit `35960d4a8ad9ca39c425c3f92476321d80d0a90b`. A pinned
fetch of `base_experiment.py` at that commit returned blob
`55ba2fef1c295096bcee4d2990bc53a3a6302786`, matching the earlier audit.
This supplies a complete code revision for the follow-up; it does not pin a
Hugging Face dataset revision or validate its numeric labels.

The official
[Task 1 few-shot examples](https://github.com/grantzyr/MM-Health-Dataset/blob/35960d4a8ad9ca39c425c3f92476321d80d0a90b/src/llms/prompts/task1_few_shots_articles.py)
(blob `56ce1f19443697181e3aa999a0128daa2655dffd`) include paths shaped as:

```text
human_data/Med-MMHL-merge/1452_1.jpg
human_data/MM-COVID19/16_36.jpg
machine_data/image/ReCOVery/news-data-sd15/sd15_1601.jpg
```

These are published code examples, **not inspected archive members** and not
evidence that an extracted archive contains a particular prefix. The same
example file includes an image list of length four, supporting the need to
document the repo's single-selected-image rule. Actual ZIP roots, duplicated
directory prefixes and per-record image correspondence remain pending.

The official README describes Task 1 text-plus-image settings with human and AI
content separated as well as mixed settings. Selecting `original/original`
therefore targets the original-content subset; it does not reproduce the entire
Task 1 variant suite or the evaluator's multiple-image input. No numeric source
mapping should be filled merely from that protocol choice. The mismatch between
the card's illustrative string labels and the evaluator's integer labels remains
unresolved without the raw metadata.
