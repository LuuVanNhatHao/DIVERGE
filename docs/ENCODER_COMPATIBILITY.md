# Environment and reproduction

Run the commands from the repository root. The supported environment uses Python 3.10–3.12, the declared Transformers 4.x range and a CUDA-enabled PyTorch build appropriate for the device. The completed V2.5 Vast run used PyTorch 2.16.0 with CUDA 13.2 and Transformers 4.57.6. Use the registered numerical environment to resume an existing cohort.

```bash
python -m pip install -r requirements-v25.txt
python -B tools/diverge.py --help
```

## Encoders

| Modality | Encoder | Pinned revision |
| --- | --- | --- |
| Text | [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) | `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` |
| Vision | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` |

The [benchmark YAML](../config/diverge_mirage_news.yaml) is the source of truth for encoder revisions and preprocessing. Populate the pinned cache on the execution host when needed.

```bash
python -B tools/diverge.py cache-encoders config/diverge_mirage_news.yaml
```

The mechanistic and pilot workflows use the Vast launcher for the DeBERTa TorchScript import. Its compatibility routine binds the installed compiler during import and validates position bucketing on a small tensor. [Compatibility code](../tools/diverge_v25_vast.py)

## V2.5 mechanistic study

Place the source files described in the [data guide](DATA.md) on the execution host. The optional [bundle configuration](../config/data_download_v25.yaml) can acquire them in one step.

```bash
python -B tools/diverge.py acquire-data config/data_download_v25.yaml
```

Register the study and prepare its dataset membership views.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py mechanistic config/v25_jobs/plan.yaml
python -B tools/diverge.py mechanistic config/v25_jobs/prepare_data.yaml
```

Review the membership request and set `accept: true` in the generated `approve_data.yaml`. Approve the registered views, populate the pinned cache if necessary, and create the execution registry.

```bash
v25_run=outputs/DIVERGE_V25/mechanistic_final_v25_1
python -B tools/diverge.py mechanistic "$v25_run/approve_data.yaml" &&
python -B tools/diverge.py mechanistic config/v25_jobs/bootstrap.yaml &&
python -B tools/diverge.py mechanistic config/v25_jobs/prepare.yaml
```

Review `registration.json`, `access_request.json` and the perturbation previews. Set `accept: true` in the generated training and evaluation approval files for the scopes you approve.

```bash
v25_run=outputs/DIVERGE_V25/mechanistic_final_v25_1
python -B tools/diverge.py mechanistic "$v25_run/approve_training.yaml" &&
python -B tools/diverge.py mechanistic "$v25_run/approve_access.yaml" &&
python -B tools/diverge.py mechanistic config/v25_jobs/preflight.yaml &&
python -B tools/diverge.py mechanistic config/v25_jobs/run_all.yaml
```

The controller runs MiRAGeNews before MM-Health. Each seed proceeds through a shared warm-up, six joint branches, policy selection, numerical verification and evaluation. The conditional evaluation approval is checked again against each seed's completion and policy records. The controller retains PR bundles for the pilot and retires eligible control weights after their dependents and export finish.

```bash
python -B tools/diverge.py mechanistic config/v25_jobs/status.yaml
python -B tools/diverge.py mechanistic config/v25_jobs/verify.yaml
```

The completed export is `outputs/DIVERGE_V25/mechanistic_final_v25_1/exports/DIVERGE_V25_results_only.zip`.

## V3 selective correction pilot

Use the execution directory with the completed V2.5 study, its prepared data, pinned encoder cache, PR bundles and common control heads. The pilot reuses the parent artifact identities.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py pilot config/v3_jobs/plan.yaml
python -B tools/diverge.py pilot config/v3_jobs/prepare.yaml
```

Review the generated pilot registry and set `accept: true` in its approval YAML.

```bash
v3_run=outputs/DIVERGE_V3/evidence_correction_pilot_v3_1
python -B tools/diverge.py pilot "$v3_run/approve_pilot.yaml" &&
python -B tools/diverge.py pilot config/v3_jobs/run_all.yaml
```

The pilot evaluates the held-out development audit once the per-seed policy is locked. The controller measures results for both clean and stress inputs and exports policy locks, predictions, metrics and dose comparisons.

```bash
python -B tools/diverge.py pilot config/v3_jobs/status.yaml
python -B tools/diverge.py pilot config/v3_jobs/verify.yaml
```

The completed export is `outputs/DIVERGE_V3/evidence_correction_pilot_v3_1/exports/DIVERGE_V3_pilot_results_only.zip`.

## Resume and provenance

Re-enter a study with its `run_all.yaml` action. The controller verifies completed seed receipts and reuses valid checkpoints and policy locks. Run records bind source, configuration, data identities and emitted artifacts. The verification action checks the completed receipts. Metric computation happens in the evaluation stages.

Use the original registered revision for historical source audits that depend on earlier specifications or reports. The [pre-public revision](https://github.com/LuuVanNhatHao/DIVERGE/tree/215ca91ba1210208fdd25d9994393d64d303b532) retains the earlier interfaces and development records. Current V2.5 and V3 jobs retain their registered paths.
