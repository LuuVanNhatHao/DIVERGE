# Data protocols

The public experiments use the original text and image for each released example. Download the source benchmarks from their publishers and place the data under the paths in the corresponding YAML. Generated manifests and images are stored under `data/`.

| Benchmark | Study role | Retained train | Retained validation | Test |
| --- | --- | ---: | ---: | ---: |
| MiRAGeNews | Primary | 10,000 | 2,500 | Five splits of 500 |
| MM-Health | Supplementary | 3,765 | 420 | 1,159 |
| MAMI Task A | Supplementary | 10,000 before membership review | Derived from train | 1,000 |

Counts describe the registered membership. The model-selection, policy-selection and validation-audit panels are partitions of the retained training data.

## MiRAGeNews

Place the release Parquet files under `data/Mirage-news/`. The dataset adapter extracts the images and writes split JSONL manifests under `data/Mirage-news/prepared/`. The NYT–Midjourney split is reported separately from the four OOD splits. The OOD aggregate weights BBC–DALL-E, CNN–DALL-E, BBC–SDXL and CNN–SDXL equally. [Dataset release](https://huggingface.co/datasets/anson-huang/mirage-news) · [Benchmark paper](https://aclanthology.org/2024.findings-emnlp.959/)

```bash
python -B tools/diverge.py config/mirage_news.yaml prepare-data
```

## MM-Health

Place `train_test_splited_data.json` and the extracted image directories under `data/MM-Health/`. The adapter resolves the original text-image pair and maps the release labels to `reliable` and `unreliable`. Preparation records exact-pair exclusions with priority test, validation, then train. The membership proposal records reviewed train/validation exclusions for shared content or source identities. Test membership and order follow the registered protocol. [Dataset release](https://huggingface.co/datasets/zzha6204/MM-Health) · [Benchmark paper](https://aclanthology.org/2025.findings-emnlp.1316/)

```bash
python -B tools/diverge.py config/mm_health.yaml prepare-data
```

## Membership and development panels

The membership audit records exact text/image overlap, supplied source IDs and bounded near-duplicate candidates. MiRAGeNews has partial source-ID coverage. The registration records the retained population and group assignments for each benchmark. Its three development roles support checkpoint selection, policy selection and held-out audit separately from training and auxiliary fitting.

Selective correction assigns groups from `policy_selection` to readout calibration, utility fitting and cutoff selection. Clean and stress `validation_audit` views reuse the mechanistic role identities. The mechanistic evaluation uses the original test splits under its per-seed approval and verification gates. [Study settings](../config/study.yaml)
## MAMI Task A

MAMI uses the original meme image and provided transcription for binary misogyny classification. The benchmark has 10,000 official training examples and 1,000 official test examples. Training, checkpoint selection and calibration use disjoint groups from official train. Numeric filenames identify samples within each split. The membership audit records cross-split filename reuse together with decoded image and normalized transcription equality. Its train exclusions cover exact image–transcription pairs shared with test. The training approval covers that reviewed manifest. [MAMI task paper](https://aclanthology.org/2022.semeval-1.74/)

The adapter preserves the original test order and records the checksum and source of its answers. Obtain `ref/truth.txt` through the organizers' dataset release and place it at `data/MAMI/test/test_labels.txt`. The approved access step joins all 1,000 binary answers by image ID and checks the published 500/500 class counts. The pinned community mirror contains placeholder test labels. Exports contain scores, predictions and provenance. [Organizer release and request form](https://github.com/MIND-Lab/SemEval2022-Task-5-Multimedia-Automatic-Misogyny-Identification-MAMI-#dataset)
