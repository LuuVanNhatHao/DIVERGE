# DIVERGE

**Recipient-Constrained Discriminative Geometry Optimization for Multimodal Fusion**

DIVERGE classifies image-text pairs with learned prototypes. For each pair, cross-modal class evidence guides a bounded update to the metric of a designated recipient modality. The resulting distances determine the fused prediction.

The main study uses **MiRAGeNews** as the primary benchmark and **MM-Health** as a supplementary benchmark. The paired V2.5 study compares prototype-resolved optimization with evidence-only, affine, scalar and metric-gate alternatives. The V3 pilot studies when to retain the evidence prediction and when to apply geometric correction.

## Setup

Use Python 3.10–3.12 and a CUDA-enabled PyTorch build for model runs. The registered snapshots use pinned DeBERTa-v3-base and SigLIP2-base-patch16-224 encoders. The [runtime guide](docs/ENCODER_COMPATIBILITY.md) gives the tested environment and cache setup.

```bash
git clone https://github.com/LuuVanNhatHao/DIVERGE.git
cd DIVERGE
python -m pip install -r requirements-v25.txt
python -B tools/diverge.py --help
```

## Data and study plans

Prepare each benchmark from its source release using the paths in the dataset configurations.

```bash
python -B tools/diverge.py prepare-data config/diverge_mirage_news.yaml
python -B tools/diverge.py prepare-data config/diverge_mm_health.yaml
```

The plan actions list models, seeds and evaluation roles without initializing the encoders.

```bash
python -B tools/diverge.py mechanistic config/v25_jobs/plan.yaml
python -B tools/diverge.py pilot config/v3_jobs/plan.yaml
```

The [reproduction guide](docs/ENCODER_COMPATIBILITY.md) describes registration, approval, execution, resume and export. The [experiment guide](docs/EXPERIMENTS.md) lists the controls, metrics and recorded results.

## Repository layout

| Location | Contents |
| --- | --- |
| [tools/diverge.py](tools/diverge.py) | Data and study commands |
| [config/](config/) | Dataset settings and study manifests |
| [src/diverge_v2/](src/diverge_v2/) | Prototype geometry, evidence, training and numerical references |
| [src/diverge_v25/](src/diverge_v25/) | Paired training, matched evaluation and reporting |
| [src/diverge_v3/](src/diverge_v3/) | Selective correction, validation and pilot reports |
| [src/bmrga/](src/bmrga/) | Shared encoders, dataset adapters and training utilities |
| [tests/](tests/) | Component and workflow tests |

Prepared data, model weights and run outputs are stored locally under the configured data and output directories. Study exports contain metrics, predictions and provenance.

## Documentation

- [Method](docs/METHOD.md)
- [Data protocols](docs/DATA.md)
- [Experiments and results](docs/EXPERIMENTS.md)
- [Environment and reproduction](docs/ENCODER_COMPATIBILITY.md)
