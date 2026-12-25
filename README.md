# DIVERGE

**Recipient-Constrained Discriminative Geometry Optimization for Multimodal Fusion**

This repository provides the implementation and experiment configurations for the DIVERGE paper.

DIVERGE classifies image-text pairs with learned prototypes. For each pair, cross-modal class evidence guides a bounded update to the metric of a designated recipient modality. The resulting distances determine the fused prediction.

The study uses **MiRAGeNews** as the primary benchmark and **MM-Health** as the supplementary benchmark. The mechanistic experiments compare prototype-resolved optimization with evidence-only, affine, scalar and metric-gate alternatives. The selective correction experiment fits a policy on the retained vision-recipient checkpoints.

The MAMI Task A profile adds a supplementary evaluation with three paired arms. The [reproduction guide](docs/REPRODUCTION.md#mami-task-a) lists the execution stages.

## Setup

Use Python 3.10–3.12 and a CUDA-enabled PyTorch build for model runs. DIVERGE uses pinned DeBERTa-v3-base and SigLIP2-base-patch16-224 encoders. The [reproduction guide](docs/REPRODUCTION.md) describes the runtime and encoder cache.

```bash
git clone https://github.com/LuuVanNhatHao/DIVERGE.git
cd DIVERGE
python -m pip install -r requirements.txt
python -B tools/diverge.py --help
```

## Data and study plans

The benchmark profiles share the DIVERGE implementation and inherit encoder and training defaults from [runtime.yaml](config/runtime.yaml).

```bash
python -B tools/diverge.py config/mirage_news.yaml prepare-data
python -B tools/diverge.py config/mm_health.yaml prepare-data
```

The mechanistic study, selective correction study, and E1 and E2 evaluations read [study.yaml](config/study.yaml). The plan actions list models, seeds and evaluation roles without initializing the encoders.

```bash
python -B tools/diverge.py config/study.yaml mechanistic plan
python -B tools/diverge.py config/study.yaml correction plan
```

The [reproduction guide](docs/REPRODUCTION.md) covers registration, execution, resume and export. The [experiment guide](docs/EXPERIMENTS.md) describes the controls, metrics and evaluation protocols. The [split protocol manifest](data/DIVERGE_split_protocol_sha256.json) records the split counts and checksums for each study cohort.

## Repository layout

| Location | Contents |
| --- | --- |
| [tools/diverge.py](tools/diverge.py) | Data and study commands |
| [config/](config/) | Dataset settings and study manifests |
| [src/diverge/](src/diverge/) | Model policies, evaluation, artifacts and study workflows |
| [src/diverge/core/](src/diverge/core/) | Prototype geometry, evidence, optimization and numerical references |
| [src/diverge/datasets/](src/diverge/datasets/) | Benchmark adapters and membership audits |
| [tests/](tests/) | Component and workflow tests |

Prepared data, model weights and run outputs are stored locally under the configured data and output directories. Study exports contain metrics, predictions and provenance.

## Documentation

- [Method](docs/METHOD.md)
- [Data protocols](docs/DATA.md)
- [Experimental protocols](docs/EXPERIMENTS.md)
- [Reproduction](docs/REPRODUCTION.md)
