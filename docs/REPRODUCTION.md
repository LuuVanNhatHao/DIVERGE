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

## MAMI Task A

The supplementary evaluation uses PR, AFFINE and EVIDENCE_ONLY over five paired seeds. Each seed shares a base/evidence warm-up and trains three joint branches. Checkpoint selection uses train-derived roles. The official test uses the original inputs and the locked thresholds. The report includes the PR checkpoint's base and evidence readouts.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/diverge.py config/mami.yaml external plan
python -B data_unzip.py config/mami.yaml
```

The acquisition command reuses existing MAMI files or selects `MAMI.zip` from the external bundle in `config/mami.yaml`. The bundle is cached under `outputs/downloads/meme_external/`. For a fresh cohort, place the organizers' `ref/truth.txt` at `data/MAMI/test/test_labels.txt` before preparing the cohort.

```bash
python -B tools/diverge.py config/mami.yaml external prepare
```

The preparation output identifies the training approval and the test answer source. Review `membership.json` and `registration.json` in `outputs/DIVERGE/mami_task_a`. Set `accept: true` in the generated `approve_training.yaml` to approve the cohort.

After a preflight code repair on an unstarted cohort, rerun `external prepare`. It validates the existing audit and training roles, archives the previous registration and approval, and issues a source-bound approval template for the repaired checkout.

```bash
mami_run=outputs/DIVERGE/mami_task_a
python -B tools/diverge.py "$mami_run/approve_training.yaml" &&
python -B tools/diverge.py config/mami.yaml cache-encoders &&
python -B tools/diverge.py config/mami.yaml external preflight &&
python -B tools/diverge.py config/mami.yaml external run_training
```

The training action verifies the geometry references and writes `access_request.json` with the trained checkpoints and thresholds. Review the request and set `accept: true` in the generated `approve_evaluation.yaml`.

```bash
mami_run=outputs/DIVERGE/mami_task_a
python -B tools/diverge.py "$mami_run/approve_evaluation.yaml" &&
python -B tools/diverge.py config/mami.yaml external run_evaluation &&
python -B tools/diverge.py config/mami.yaml external verify
```

Use `python -B tools/diverge.py config/mami.yaml external status` to check progress. The same training and evaluation actions resume from verified stage and seed receipts. The results archive is `outputs/DIVERGE/mami_task_a/exports/mami_task_a_results_only.zip`.

Open a second terminal for live validation reports.

```bash
python -B tools/watch_validation.py config/mami.yaml
```

The monitor displays the latest completed clean development epoch, followed by each newly recorded epoch. It reads the saved class metrics and the epoch's threshold. Use `--once` for a snapshot or `config/study.yaml` for the mechanistic cohort.

### Organizer answers for an existing MAMI cohort

The pinned community mirror has placeholder test labels. If training finished with that mirror registered and stopped at the answer-key check, obtain `ref/truth.txt` from the organizers and copy it to `data/MAMI/test/test_labels.txt`. Register the organizer key against the existing seed locks. [Organizer release](https://github.com/MIND-Lab/SemEval2022-Task-5-Multimedia-Automatic-Misogyny-Identification-MAMI-#dataset)

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python -B tools/mami_official_test.py config/mami.yaml prepare
```

Confirm the answer file comes from the organizers and review `official_test_request.json`. Set `accept: true` in the generated approval YAML, then run the official test.

```bash
python -B tools/mami_official_test.py outputs/DIVERGE/mami_task_a/approve_official_test.yaml &&
python -B tools/mami_official_test.py config/mami.yaml evaluate &&
python -B tools/mami_official_test.py config/mami.yaml verify
```

These commands use the existing checkpoints, thresholds and numerical receipts. The export includes the original registration and the new answer-key approval. Download `outputs/DIVERGE/mami_task_a/exports/mami_task_a_results_only.zip` after verification.

## Resume and provenance

Resume a study with its `run_all` action and registered source revision. The controller verifies completed seed receipts and reuses valid checkpoints and policy locks. The verification action checks the completed receipts and emitted artifacts.

For an earlier cohort, check out its registered revision from the same working directory and use the corresponding commands. The implementation used to produce the reported cohorts is available by commit. [Recorded implementation and runbook](https://github.com/LuuVanNhatHao/DIVERGE/tree/dec8e233d852010ef2fc47217785e8cd53928693)

## Local checks

```bash
python -B tools/verify_study_local.py
```

The test runner uses synthetic pairs and limits optimizer updates to two. A passing check writes evidence to `docs/verification/study_local.json`. The remote verification actions validate results on the registered cohort.
