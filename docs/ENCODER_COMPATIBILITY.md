# Environment and reproduction

Run the commands from the repository root. The supported environment uses Python 3.10–3.12, the declared Transformers 4.x range and a CUDA-enabled PyTorch build appropriate for the device. The completed V2.5 Vast run used PyTorch 2.16.0 with CUDA 13.2 and Transformers 4.57.6. Use the registered numerical environment to resume an existing cohort.

```bash
python -m pip install -r requirements-study.txt
python -B tools/diverge.py --help
```

## Encoders

| Modality | Encoder | Pinned revision |
| --- | --- | --- |
| Text | [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) | `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` |
| Vision | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` |

The [shared benchmark settings](../config/benchmark_defaults.yaml) define the encoder revisions and preprocessing. Populate the pinned cache on the execution host when needed.

```bash
python -B tools/diverge.py config/diverge_mirage_news.yaml cache-encoders
```

Both workflows use the same DeBERTa runtime check. It binds the installed TorchScript compiler during import and validates position bucketing on a small tensor. [Runtime code](../src/diverge/runtime.py)

## Mechanistic study

Place the source files described in the [data guide](DATA.md) on the execution host. The optional [bundle configuration](../config/data_download_study.yaml) can acquire them in one step.

```bash
python -B tools/diverge.py config/data_download_study.yaml acquire-data
```

Use [study.yaml](../config/study.yaml) for every action. Prepare the dataset membership views for the mechanistic cohort.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py config/study.yaml mechanistic plan
python -B tools/diverge.py config/study.yaml mechanistic prepare_data
```

Review the membership request and set `accept: true` in the generated `approve_data.yaml`. Approve the registered views, populate the pinned cache if necessary, and create the execution registry.

```bash
mechanistic_run=outputs/DIVERGE/mechanistic_study_1
python -B tools/diverge.py "$mechanistic_run/approve_data.yaml" &&
python -B tools/diverge.py config/study.yaml mechanistic bootstrap &&
python -B tools/diverge.py config/study.yaml mechanistic prepare
```

Review `registration.json`, `access_request.json` and the perturbation previews. Set `accept: true` in the generated training and evaluation approval files for the scopes you approve.

```bash
mechanistic_run=outputs/DIVERGE/mechanistic_study_1
python -B tools/diverge.py "$mechanistic_run/approve_training.yaml" &&
python -B tools/diverge.py "$mechanistic_run/approve_access.yaml" &&
python -B tools/diverge.py config/study.yaml mechanistic preflight &&
python -B tools/diverge.py config/study.yaml mechanistic run_all
```

The controller runs MiRAGeNews before MM-Health. Each seed proceeds through a shared warm-up, six joint branches, policy selection, numerical verification and evaluation. The conditional evaluation approval is checked again against each seed's completion and policy records. The controller retains PR bundles for the pilot and retires eligible control weights after their dependents and export finish.

```bash
python -B tools/diverge.py config/study.yaml mechanistic status
python -B tools/diverge.py config/study.yaml mechanistic verify
```

The results archive is `outputs/DIVERGE/mechanistic_study_1/exports/mechanistic_results_only.zip`. The `report` and `export` actions rebuild the full-cohort report and export from verified receipts.

## Selective correction

Run this phase in the completed mechanistic study's execution directory. It uses the same benchmark roster, prepared data, encoders, PR bundles and common control heads.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py config/study.yaml correction plan
python -B tools/diverge.py config/study.yaml correction prepare
```

Review the generated pilot registry and set `accept: true` in its approval YAML.

```bash
correction_run=outputs/DIVERGE/selective_correction_1
python -B tools/diverge.py "$correction_run/approve_pilot.yaml" &&
python -B tools/diverge.py config/study.yaml correction run_all
```

The pilot evaluates the held-out development audit once the per-seed policy is locked. The controller measures results for both clean and stress inputs and exports policy locks, predictions, metrics and dose comparisons.

```bash
python -B tools/diverge.py config/study.yaml correction status
python -B tools/diverge.py config/study.yaml correction verify
```

The results archive is `outputs/DIVERGE/selective_correction_1/exports/selective_correction_results_only.zip`.

## Resume and provenance

Resume a study with its `run_all` action and registered source revision. The controller verifies completed seed receipts and reuses valid checkpoints and policy locks. The verification action checks the completed receipts and emitted artifacts.

For the earlier V2.5 and V3 cohorts, use the previous checkout in the existing Vast working directory. It resolves the original registrations, data paths and checkpoints. [Registered implementation](https://github.com/LuuVanNhatHao/DIVERGE/tree/dec8e233d852010ef2fc47217785e8cd53928693)

```bash
git fetch origin dec8e233d852010ef2fc47217785e8cd53928693
git switch --detach dec8e233d852010ef2fc47217785e8cd53928693
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge_v3.py config/v3_jobs/status.yaml
python -B tools/diverge_v3.py config/v3_jobs/run_all.yaml
```

Phase B source audits use the [original specification and code](https://github.com/LuuVanNhatHao/DIVERGE/tree/215ca91ba1210208fdd25d9994393d64d303b532).

## Local checks

```bash
python -B tools/verify_study_local.py config/study_local.yaml
```

The test runner uses synthetic pairs and limits optimizer updates to two. A passing check writes evidence to `docs/verification/study_local.json`. The remote verification actions validate results on the registered cohort.
