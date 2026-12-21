# DIVERGE

**Recipient-Constrained Discriminative Geometry Optimization for Multimodal Fusion**

DIVERGE classifies image-text pairs with learned prototypes. For each pair, cross-modal class evidence guides a bounded update to the metric of a designated recipient modality. The resulting distances determine the fused prediction.

The main study uses **MiRAGeNews** as the primary benchmark and **MM-Health** as a supplementary benchmark. The mechanistic study compares prototype-resolved optimization with evidence-only, affine, scalar and metric-gate alternatives. Selective correction uses the retained PR checkpoints to learn when to apply geometric correction.

## Setup

Use Python 3.10–3.12 and a CUDA-enabled PyTorch build for model runs. The registered snapshots use pinned DeBERTa-v3-base and SigLIP2-base-patch16-224 encoders. The [runtime guide](docs/ENCODER_COMPATIBILITY.md) gives the tested environment and cache setup.

```bash
git clone https://github.com/LuuVanNhatHao/DIVERGE.git
cd DIVERGE
python -m pip install -r requirements-study.txt
python -B tools/diverge.py --help
```

## Data and study plans

Prepare each benchmark using its dataset profile. The profiles inherit model and runtime defaults from [benchmark_defaults.yaml](config/benchmark_defaults.yaml).

```bash
python -B tools/diverge.py config/diverge_mirage_news.yaml prepare-data
python -B tools/diverge.py config/diverge_mm_health.yaml prepare-data
```

Both phases read [study.yaml](config/study.yaml). The plan actions list models, seeds and evaluation roles without initializing the encoders.

```bash
python -B tools/diverge.py config/study.yaml mechanistic plan
python -B tools/diverge.py config/study.yaml correction plan
```

The [reproduction guide](docs/ENCODER_COMPATIBILITY.md) describes registration, approval, execution, resume and export. The [experiment guide](docs/EXPERIMENTS.md) lists the controls, metrics and recorded results.

## Repository layout

| Location | Contents |
| --- | --- |
| [tools/diverge.py](tools/diverge.py) | Data and study commands |
| [config/](config/) | Dataset settings and study manifests |
| [src/diverge_v2/](src/diverge_v2/) | Prototype geometry, evidence, training and numerical references |
| [src/diverge/](src/diverge/) | Shared model, data, evaluation, artifacts and study workflows |
| [src/bmrga/](src/bmrga/) | Shared encoders, dataset adapters and training utilities |
| [tests/](tests/) | Component and workflow tests |

Prepared data, model weights and run outputs are stored locally under the configured data and output directories. Study exports contain metrics, predictions and provenance.

## Documentation

- [Method](docs/METHOD.md)
- [Data protocols](docs/DATA.md)
- [Experiments and results](docs/EXPERIMENTS.md)
- [Environment and reproduction](docs/ENCODER_COMPATIBILITY.md)
