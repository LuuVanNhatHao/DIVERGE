# Data protocols

The public experiments use the original text and image for each released example. Download the source benchmarks from their publishers and place the data under the paths in the corresponding YAML. Generated manifests and images are stored under `data/`.

| Benchmark | Study role | Retained train | Retained validation | Test |
| --- | --- | ---: | ---: | ---: |
| MiRAGeNews | Primary | 10,000 | 2,500 | Five splits of 500 |
| MM-Health | Supplementary | 3,765 | 420 | 1,159 |

Counts describe the V2.5 registered membership. The internal model-selection, policy-selection and validation-audit panels are partitions of the retained training data.

## MiRAGeNews

Place the release Parquet files under `data/Mirage-news/`. The dataset adapter extracts the images and writes split JSONL manifests under `data/Mirage-news/prepared/`. The NYT–Midjourney split is reported separately from the four OOD splits. The OOD aggregate weights BBC–DALL-E, CNN–DALL-E, BBC–SDXL and CNN–SDXL equally. [Dataset release](https://huggingface.co/datasets/anson-huang/mirage-news) · [Benchmark paper](https://aclanthology.org/2024.findings-emnlp.959/)

```bash
python -B tools/diverge.py config/diverge_mirage_news.yaml prepare-data
```

## MM-Health

Place `train_test_splited_data.json` and the extracted image directories under `data/MM-Health/`. The adapter resolves the original text-image pair and maps the release labels to `reliable` and `unreliable`. Canonical preparation records exact-pair exclusions with priority test, validation, then train. The V2.5 membership proposal records further reviewed train/validation exclusions for shared content or source identities. Test membership and order follow the registered protocol. [Dataset release](https://huggingface.co/datasets/zzha6204/MM-Health) · [Benchmark paper](https://aclanthology.org/2025.findings-emnlp.1316/)

```bash
python -B tools/diverge.py config/diverge_mm_health.yaml prepare-data
```

## Membership and development panels

The membership audit records exact text/image overlap, supplied source IDs and bounded near-duplicate candidates. MiRAGeNews has partial source-ID coverage. The registration records the retained population and group assignments for each benchmark. Its three development roles support checkpoint selection, policy selection and held-out audit separately from training and auxiliary fitting.

Selective correction assigns groups from `policy_selection` to readout calibration, utility fitting and cutoff selection. Clean and stress `validation_audit` views reuse the mechanistic role identities. The mechanistic evaluation uses the original test splits under its per-seed approval and verification gates. [Study settings](../config/study.yaml)
