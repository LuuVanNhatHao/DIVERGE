# Reproduction

Run the commands from the repository root. The supported environment uses Python 3.10–3.12, the declared Transformers 4.x range and a CUDA-enabled PyTorch build appropriate for the device. The recorded mechanistic study used PyTorch 2.16.0 with CUDA 13.2 and Transformers 4.57.6. Resume a cohort in its registered numerical environment.

```bash
python -m pip install -r requirements.txt
python -B tools/diverge.py --help
```

## Encoders

| Modality | Encoder | Pinned revision |
| --- | --- | --- |
| Text | [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) | `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` |
| Vision | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` |

The [shared runtime settings](../config/runtime.yaml) define the encoder revisions and preprocessing. Populate the pinned cache on the execution host when needed.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py config/mirage_news.yaml cache-encoders
```

Both workflows use the same DeBERTa runtime check. It binds the installed TorchScript compiler during import and validates position bucketing on a small tensor. [Runtime code](../src/diverge/runtime.py)

## Mechanistic study

Place the source files described in the [data guide](DATA.md) on the execution host. The optional [bundle configuration](../config/download.yaml) can acquire them in one step.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B data_unzip.py
```

Use [study.yaml](../config/study.yaml) for every action. Prepare the dataset membership views for the mechanistic cohort.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py config/study.yaml mechanistic plan
python -B tools/diverge.py config/study.yaml mechanistic prepare_data
```

Review the membership request and set `accept: true` in the generated `approve_data.yaml`. Approve the registered views, populate the pinned cache if necessary, and create the execution registry.

```bash
mechanistic_run=outputs/DIVERGE/mechanistic
python -B tools/diverge.py "$mechanistic_run/approve_data.yaml" &&
python -B tools/diverge.py config/study.yaml mechanistic bootstrap &&
python -B tools/diverge.py config/study.yaml mechanistic prepare
```

Review `registration.json`, `access_request.json` and the perturbation previews. Set `accept: true` in the generated training and evaluation approval files for the scopes you approve.

```bash
mechanistic_run=outputs/DIVERGE/mechanistic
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

The results archive is `outputs/DIVERGE/mechanistic/exports/mechanistic_results_only.zip`. The `report` and `export` actions rebuild the full-cohort report and export from verified receipts.

## Selective correction

Run this phase in the completed mechanistic study's execution directory. It uses the same benchmark roster, prepared data, encoders, PR bundles and common control heads.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py config/study.yaml correction plan
python -B tools/diverge.py config/study.yaml correction prepare
```

Review the generated pilot registry and set `accept: true` in its approval YAML.

```bash
correction_run=outputs/DIVERGE/selective_correction
python -B tools/diverge.py "$correction_run/approve_pilot.yaml" &&
python -B tools/diverge.py config/study.yaml correction run_all
```

The pilot evaluates the held-out development audit once the per-seed policy is locked. The controller measures results for both clean and stress inputs and exports policy locks, predictions, metrics and dose comparisons.

```bash
python -B tools/diverge.py config/study.yaml correction status
python -B tools/diverge.py config/study.yaml correction verify
```

The results archive is `outputs/DIVERGE/selective_correction/exports/selective_correction_results_only.zip`.

## Resume and provenance

Resume a study with its `run_all` action and registered source revision. The controller verifies completed seed receipts and reuses valid checkpoints and policy locks. The verification action checks the completed receipts and emitted artifacts.

For an earlier cohort, check out its registered revision from the same working directory and use the corresponding commands. The implementation used to produce the reported cohorts is available by commit. [Recorded implementation and runbook](https://github.com/LuuVanNhatHao/DIVERGE/tree/dec8e233d852010ef2fc47217785e8cd53928693)

## Local checks

```bash
python -B tools/verify_study_local.py
```

The test runner uses synthetic pairs and limits optimizer updates to two. A passing check writes evidence to `docs/verification/study_local.json`. The remote verification actions validate results on the registered cohort.
