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

## Final validation on MiRAGeNews and DGM4

E1 evaluates the geometry readout on PR checkpoints trained on MiRAGeNews with ten paired seeds. It compares PR, affine geometry, scalar-margin correction and a feed-forward metric gate on the same inputs, base scores and threshold. The operating points are selected on `policy_selection`, checked on `validation_audit` and measured on the four official OOD splits. The comparison uses positive output doses, a 98% preservation floor and the registered 10% mean and quantile matching tolerance. E1 uses the previously inspected MiRAGeNews test domains.

E2 evaluates PR, AFFINE and EVIDENCE_ONLY on the publisher's DGM4 binary detection test. It reuses the ten PR checkpoints and trains two source-only joint branches per seed from the retained MiRAGeNews warm-ups. Model selection, thresholds and auxiliary fits use MiRAGeNews. The DGM4 test approval binds the audited membership and attests that these test results did not inform the recipe.

### Vast.ai setup

Run this block in a new Vast.ai working directory. Use the existing repository root and `git pull --ff-only origin main` when updating a checkout before registration.

```bash
cd /workspace &&
git clone https://github.com/LuuVanNhatHao/DIVERGE.git &&
cd DIVERGE &&
python -m pip install -r requirements.txt

export DIVERGE_REMOTE_EXECUTION=vast
final_run=outputs/DIVERGE/final_validation

# Set this to the supplied DGM4 Drive ZIP file ID when using that source.
# The publisher's pinned release supplies the images when the variable is unset.
export DIVERGE_DGM4_DRIVE_FILE_ID='<drive-file-id>'

python tools/diverge.py config/study.yaml e1 plan &&
python tools/diverge.py config/study.yaml e2 plan &&
python data_unzip.py config/mirage_news.yaml &&
python data_unzip.py config/dgm4.yaml &&
python tools/diverge.py config/study.yaml e1 prepare_data
```

### Data review and registration

Review `data_request.json` and `mirage_news/membership/original_overlap.csv` under `$final_run`. Set `accept: true` in `approve_data.yaml` after reviewing the membership.

```bash
python tools/diverge.py "$final_run/approve_data.yaml" &&
python tools/diverge.py config/mirage_news.yaml cache-encoders &&
python tools/diverge.py config/study.yaml e1 prepare &&
python tools/diverge.py config/study.yaml e2 audit
```

The DGM4 membership audit measures image and text overlap from label-blind signatures and reports bounded near-duplicate coverage. Observed shared multimodal pairs block E2. E1 can proceed independently using its registered MiRAGeNews membership.

### E1 geometry comparison

Review `registration.json` and `mirage_news/perturbation_review.json`. Set `accept: true` in `approve_training.yaml` to authorize the roster. Preflight checks the pinned encoder cache, CUDA runtime and peak storage before training.

```bash
python tools/diverge.py "$final_run/approve_training.yaml" &&
python tools/diverge.py config/study.yaml e1 preflight &&
python tools/diverge.py config/study.yaml e1 run_training
```

Review `e1_request.json` and the printed development matching counts, then set `accept: true` in `approve_e1.yaml` to authorize the locked evaluation.

```bash
python tools/diverge.py "$final_run/approve_e1.yaml" &&
python tools/diverge.py config/study.yaml e1 run_evaluation &&
python tools/diverge.py config/study.yaml e1 verify
```

### E2 frozen transfer

```bash
python tools/diverge.py config/study.yaml e2 prepare_evaluation
```

Review `e2_request.json` and the independent benchmark attestation in `approve_e2.yaml`. Set `accept: true` after confirming the attestation. Each seed completes its source-only branches and locks their selected checkpoints before the DGM4 inference for that seed.

```bash
python tools/diverge.py "$final_run/approve_e2.yaml" &&
python tools/diverge.py config/study.yaml e2 run_evaluation &&
python tools/diverge.py config/study.yaml e2 verify
```

### Progress and results

```bash
python tools/diverge.py config/study.yaml e1 status
python tools/diverge.py config/study.yaml e2 status
```

The `verify` actions return the absolute archive paths and checksums. The results live in `$final_run/exports/e1_results_only.zip` and `$final_run/exports/e2_results_only.zip`. The archives contain per-seed scores, predictions and provenance. The E1 `matching.csv` identifies failed criteria by seed and control. Only the full ten-seed matched contrast enters the primary test. Both reports provide the outcome, paired statistics and verification status.

Resume an interrupted job with the same action and registered revision. Verified completions preserve the selected inference bundles and release their `best.pt` and `last.pt` resume states. Each E2 seed retires the control and warm-up bundles after its verified results export. PR bundles remain available for reproduction.

## E3 rank-conditioned geometry

E3 uses 20 assembled PR snapshots from the verified two-benchmark mechanistic cohort. It evaluates Base, Affine, PR Rank-1 and PR Full on each snapshot. The clean test panel comprises the four MiRAGeNews OOD splits and the registered MM-Health test split. E3 records these benchmarks as previously inspected.

### Check snapshots and register

Run from the updated repository on Vast.ai with the parent numerical environment and prepared data. The default source is `outputs/DIVERGE/mechanistic`. When the completed cohort is in another directory under `outputs`, set `DIVERGE_E3_CHECKPOINT_ROOT` to that directory. Use the live cohort root that contains the registration, verification, reports, per-seed receipts and `runs/PR__seed_*/evaluation_bundle.pt` files.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python tools/diverge.py config/study.yaml e3 plan &&
python tools/diverge.py config/study.yaml e3 prepare &&
python tools/diverge.py config/study.yaml e3 prepare_evaluation
```

`plan` enumerates every missing snapshot. Restore missing original bundles and their completion records when available. The results-only export supplies evidence and predictions. E3 uses the assembled state to evaluate the new one-dimensional subspace. If the pinned cache is missing, populate it on Vast with `python tools/diverge.py config/mirage_news.yaml cache-encoders`.

### Recover PR snapshots when the original bundles are gone

Recovery creates a separate cohort at `outputs/DIVERGE/rank_reference` using the same benchmark roles, paired seeds and PR training recipe. It runs 20 shared warm-ups and 20 PR joint branches. Completed recovery units resume from their original receipts. The recovery registry identifies the newly trained checkpoints.

```bash
# Acquire the two raw benchmarks if they are absent.
python data_unzip.py

python tools/diverge.py config/mirage_news.yaml cache-encoders &&
python tools/diverge.py config/study.yaml e3 prepare_recovery_data
```

Review the membership proposals, then set `accept: true` in `outputs/DIVERGE/rank_reference/approve_data.yaml`.

```bash
python tools/diverge.py outputs/DIVERGE/rank_reference/approve_data.yaml &&
python tools/diverge.py config/study.yaml e3 prepare_recovery
```

Review the PR-only roster, then set `accept: true` in `outputs/DIVERGE/rank_reference/approve_training.yaml`.

```bash
python tools/diverge.py outputs/DIVERGE/rank_reference/approve_training.yaml &&
python tools/diverge.py config/study.yaml e3 run_recovery
```

After `recovery_complete.json` is written, use the recovered cohort for the E3 plan, registration and evaluation commands.

```bash
export DIVERGE_E3_CHECKPOINT_ROOT=outputs/DIVERGE/rank_reference
```

### Review and evaluate

Review `evaluation_request.json` and the selection and audit matching counts printed by `prepare_evaluation`. Set `accept: true` in `outputs/DIVERGE/rank_validation/approve_evaluation.yaml` after review.

```bash
python tools/diverge.py outputs/DIVERGE/rank_validation/approve_evaluation.yaml &&
python tools/diverge.py config/study.yaml e3 run_evaluation &&
python tools/diverge.py config/study.yaml e3 verify
```

`prepare_evaluation` fits positive output doses on `policy_selection`, checks the frozen points on `validation_audit`, and verifies 16 label-blind cases per solver readout and seed. `run_evaluation` binds the approved selection receipts before loading any test panel. Resume with the same action and configuration. `python tools/diverge.py config/study.yaml e3 status` counts sealed selection and test receipts.

The amplitude-export repair records its exact source transition in `source_repair.json` for cohorts registered before the fix. Rerun `prepare_evaluation` after updating the checkout. Sealed seeds resume from their verified receipts, and strata without a fitted dose retain their native results and matching failure reason.

### Results

Download `outputs/DIVERGE/rank_validation/exports/e3_results_only.zip`. The archive contains E3A native summaries, E3B matched-dose summaries and per-seed decisions, E3C paired contrasts, frozen policy locks, numerical diagnostics and the SHA-256 inventory. The run retains the source checkpoints in their cohort directory. `REMOTE_EXECUTION_COMPLETE` records evaluated and exported coverage. `REMOTE_EXPERIMENT_VERIFIED` also requires qualified primary matching, numerical references and paired inference.

## E3 stress development follow-up

Use the completed clean development request and the same 20 PR checkpoints. Export a paper table from the locked clean audit if desired, then register the stress development protocol before its first inference.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python tools/e3_development.py config/study.yaml export_clean &&
python tools/e3_development.py config/study.yaml prepare_stress &&
python tools/e3_development.py config/study.yaml run_stress &&
python tools/e3_development.py config/study.yaml verify_stress
```

`export_clean` reads only the clean `validation_audit` predictions and writes `paper_clean_audit/native_summary.csv`, `native_by_seed.csv` and their manifest under `outputs/DIVERGE/rank_validation`. Sample and error counts are summed across seed–sample observations. For the retrospective clean OOD native E3A, use the separate clean E3 evaluation approval and commands above.

The stress registry binds the clean checkpoint and selection receipts, the fixed canonical brightness and blur transform, panel seed, epoch, rank tolerance and original dose settings. The evaluator checks that the image transform changes model inputs while retaining sample identity, label and group. It checks class support and base errors on the selection panel, locks its operating points, and then measures coverage, preservation and dose matching on the stress audit. The readiness flag requires both positive-rank strata on both development roles, all primary matched seed pairs, and numerical qualification. A previously unsuccessful clean FP64 case is replayed against its saved predictions. An unqualified reference can receive one FP64 restart on the same objective and original trust box. Reports retain the original case and apply the original residual, bound, derivative and gap criteria to the restart.

Run `run_stress` again to resume from verified seed receipts. Download `outputs/DIVERGE/rank_validation_stress/exports/e3_stress_development.zip` for the coverage, matching, native and FP64 tables. `eligible_to_register_test_evaluation` records development eligibility for a separately scoped evaluation. This workflow's test access flag remains false.

### Native rank table for the paper

Use the formatter on the aggregate files from a completed panel. It reads the sealed aggregate and writes Markdown, CSV and a source manifest to `outputs/DIVERGE/rank_validation/paper_tables/<scope>`.

```bash
python tools/e3_native_table.py config/study.yaml clean_audit
python tools/e3_native_table.py config/study.yaml stress_audit
python tools/e3_native_table.py config/study.yaml clean_test
```

Select `clean_audit` after `export_clean`, `stress_audit` after the stress export, or `clean_test` after the approved E3 evaluation and export. The formatter uses the same nonempty seed–rank cells for all four readouts. It computes Full minus Rank-1 within each seed and records the paired mean and sample standard deviation in percentage points. The table includes paired seed counts, seed–sample cases and base errors for each rank group. These are native results. The registered matching report carries the controlled comparison.

### E3 rank coverage and retrospective MiRAGeNews evaluation

Use the completed clean and stress development receipts and their source PR snapshots. Restore the original prepared files and pinned encoder cache when moving the cohort to another host. On a host that needs the data, acquire and prepare the benchmark files below, then verify them against the original E3 inputs. Use the registered Python and numerical package versions.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python data_unzip.py &&
python tools/diverge.py config/mirage_news.yaml prepare-data &&
python tools/diverge.py config/mm_health.yaml prepare-data
```

On the completed E3 workspace, start with the development report and OOD request. This reads the sealed predictions from both validation views and reuses the original matching decisions and numerical rechecks. For a workspace with a pending stress audit, finish the stress workflow above first.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python tools/e3_followup.py config/study.yaml prepare &&
python tools/e3_followup.py config/study.yaml verify_development
```

Review `outputs/DIVERGE/rank_validation_followup/ood_request.json` and its development export. The request fixes the four historical MiRAGeNews OOD domains, ten seed checkpoints, initial FP64 rank, original threshold and scope before inference. Set `accept: true` in the generated YAML after reviewing the request.

```bash
e3_followup=outputs/DIVERGE/rank_validation_followup
python tools/e3_followup.py "$e3_followup/approve_ood.yaml" &&
python tools/e3_followup.py config/study.yaml run_ood &&
python tools/e3_followup.py config/study.yaml verify_ood
```

`run_ood` resumes from verified seed and domain receipts. The OOD report includes the four individual domains and their pooled sample panel. The development report covers both benchmarks and includes the label counts for `policy_selection` and `validation_audit`. Each archive includes SHA-256 provenance for its aggregate tables. The OOD report also inventories the saved seed prediction partitions.

| Output | Quantity |
| --- | --- |
| `coverage_by_seed.csv`, `coverage_summary.csv` | Rank 0, 1 and > 1 counts, per-class support, Base errors and pooled Base accuracy. Counts refer to seed–sample observations. |
| `e3a_native_by_seed.csv`, `e3a_native_summary.csv` | Macro-F1 for all four native readouts in the same seed–rank cells. Macro-F1 averages the same two labels even in a one-class cell. |
| `e3b_matching.csv` | Selection and audit qualifications, frozen amplitudes, preservation and dose diagnostics. The preservation floor is 98% and the relative dose tolerance is 10%. |
| `e3c_paired_by_seed.csv`, `e3c_paired_summary.csv` | Within-seed difference of Full minus Rank-1 between ranks > 1 and = 1. The native estimates are descriptive. Matched inference requires all declared seeds, qualified FP64 references, both rank strata for the interaction, and the registered sign-flip, Holm and shared-group bootstrap checks. |

The OOD request includes matched Full–Rank-1 only when both rank strata qualify on clean selection and audit for every MiRAGeNews seed and the clean FP64 cases qualify under the registered tolerances. A native-only request evaluates all four readouts and exports descriptive interactions. `NATIVE_OOD_VERIFIED` records completed and verified OOD predictions and reports. `REMOTE_EXPERIMENT_VERIFIED` requires the matched scientific checks. The OOD scope is retrospective on previously inspected benchmarks.

Download `outputs/DIVERGE/rank_validation_followup/development/e3_development_results_only.zip` and `outputs/DIVERGE/rank_validation_followup/ood/e3_ood_results_only.zip`. Both contain the reports and protocol records.

### E3 training and readout attribution

Run this study in the Vast workspace that holds the E3 registration and its reviewed MiRAGeNews roles. Use the original numerical environment. Restore the registered data and encoder cache if they are absent.

```bash
export DIVERGE_REMOTE_EXECUTION=vast
python tools/e3_attribution.py config/study.yaml plan &&
python tools/e3_attribution.py config/study.yaml prepare
```

The registry fixes the ten MiRAGeNews E3 seeds and a paired block with one common base/evidence warm-up per seed. It reuses archived PR and Affine snapshots when their warm-up, configuration, recipe and original batch plan qualify. If the warm-up or PR snapshot is unavailable, it builds all branches from a fresh common warm-up for that seed. The plan lists the exact newly trained branches before approval.

| Joint training arm | Geometry during joint training | Readouts |
| --- | --- | --- |
| PR | Learned, with the prototype-resolved objective | Base, PR Full, PR Rank-1, Affine |
| AFFINE | Learned, with the affine-class objective | Base, PR Full, PR Rank-1, Affine |
| FROZEN_PR | Prototypes, bases and base metric weights fixed at the common warm-up | Base, PR Full, PR Rank-1, Affine |

The frozen branch keeps encoder/projector and evidence learning active. Hashes verify that its geometry remains identical to the warm-up. Each seed uses the warm-up development threshold for all comparisons. Rank strata come from the same warm-up vision-side task Hessian on the same decoded inputs. Each branch still computes its own Rank-1 direction for the restricted readout. Checkpoint selection follows the registered native development rule for each training recipe. The training contrasts therefore describe the selected checkpoints under those recipes.

Review `outputs/DIVERGE/training_readout_attribution/registration.json` and `ood_request.json`. Set `accept: true` in both generated approvals after reviewing training, retirement and the retrospective evaluation scope.

```bash
attribution_run=outputs/DIVERGE/training_readout_attribution
python tools/e3_attribution.py "$attribution_run/approve_training.yaml" &&
python tools/e3_attribution.py "$attribution_run/approve_ood.yaml" &&
python tools/e3_attribution.py config/study.yaml run_all &&
python tools/e3_attribution.py config/study.yaml verify
```

Each block completes training, locks its clean and stress development results, and verifies its FP64 reference cases before the approved historical OOD inference. Development dose matching uses the original preservation, support and tolerance criteria. The four-domain retrospective OOD analysis uses the native amplitudes. The predeclared pooled Macro-F1 family covers training effects at fixed readouts, the training-by-readout interaction, and learned-versus-frozen geometry with its Base-adjusted gain. Inference uses paired seeds, the registered sign-flip test, shared-group bootstrap and Holm adjustment. Rank-stratified effects and Full–Rank-1 interactions remain descriptive.

`run_all` resumes from sealed seed receipts and saved stage states. It retires completed resume states and the new study's assembled bundles after their verified dependencies. Parent E3 snapshots stay in their original cohort. Download `outputs/DIVERGE/training_readout_attribution/exports/training_readout_attribution_results_only.zip` for the crossed readout table, per-seed contrasts, geometry freeze proofs, development matching, FP64 references summary and provenance manifest. The report records native export verification separately from qualified retrospective inference.

## Unified native and rank-conditioned evaluation

The unified evaluator produces the overall geometry comparison and rank-conditioned tables from one canonical prediction export per checkpoint and domain. It uses the selected PR checkpoint's native threshold. The initial vision task-Hessian spectrum, rank tolerance, ten-step solver and restricted Rank-1 definition follow E3. The source PR snapshots, learned geometry and evidence-transfer mechanism come from the selected registered cohort.

Historical E1 registered its own `final_validation` cohort. E3 can refer to `rank_reference` after an explicitly approved recovery. Matching seeds and recipes across those cohorts does not establish identical checkpoint state. Attribution additionally fixes a warm-up threshold and warm-up rank strata. Record those as separate estimands when comparing historical results. The unified registry binds one checkpoint fingerprint, native threshold, prepared sample membership and numerical configuration per seed for both reports.

### Inspect and register the shared cohort

Use the existing Vast checkout, its pinned encoder cache, reviewed data-role files and original numerical package environment. Update it before creating the new registry.

```bash
cd /workspace/DIVERGE
git pull --ff-only origin main
export DIVERGE_REMOTE_EXECUTION=vast
python tools/unified_geometry.py config/study.yaml plan
```

The default cohort comes from the existing E3 `registration.json` and its recorded `parent_root`. When registering another verified original cohort, set `DIVERGE_UNIFIED_CHECKPOINT_ROOT` to that cohort's root before `plan`. Both the E1 `final_validation` registry and verified mechanistic/E3 recovery registries are supported. The plan lists missing PR bundles and metadata. Restore missing registered artifacts before proceeding. This workflow has zero PR training runs. Scalar-margin and metric-gate heads are small fits on the frozen PR representation, using the original control settings.

Required artifacts for each seed are `runs/PR__seed_*/evaluation_bundle.pt`, `evaluation_bundle.json`, `completion.json` and `prediction_parity.json`, together with the parent registration and original approval/verification records. Each benchmark also needs `membership/proposal.json`, `role_allocation.json`, `data_roles.json`, prepared manifests and their original images. If the data must be restored on Vast, use the existing acquisition and preparation entry points.

```bash
python data_unzip.py config/mirage_news.yaml &&
python tools/diverge.py config/mirage_news.yaml prepare-data
```

The unified registry verifies the original membership and text/image signatures before encoding. For MM-Health, use `--dataset mm_health` on each study action with its existing prepared benchmark and registered cohort. Its native test split and full paired seed roster come from that benchmark profile.

```bash
python tools/unified_geometry.py config/study.yaml prepare &&
UNIFIED_RUN="$(python tools/unified_geometry.py config/study.yaml output)"
```

The printed output directory is `outputs/DIVERGE/unified_geometry/<dataset>/<protocol-hash>`. The hash versions the selected cohort, benchmark, settings and implementation. Historical outputs remain in their original directories. `registration.json` is the authoritative checkpoint registry for both new reports.

### Review development and historical test access

Review `$UNIFIED_RUN/registration.json` and the generated development approval. This scope covers frozen-snapshot control-head fitting on `fit`, head selection on `development`, dose fitting on `policy_selection`, and validation on `validation_audit`. Set `accept: true` in `approve_development.yaml` after review.

```bash
python tools/unified_geometry.py "$UNIFIED_RUN/approve_development.yaml" &&
python tools/unified_geometry.py config/study.yaml prepare_evaluation
```

`prepare_evaluation` verifies the original 16 label-blind numerical cases per seed for Full, Rank-1, Affine, fixed transfer and no transfer. Derivative failures and negative objective gaps stop test access. Unqualified reference residuals remain recorded and prevent qualified primary inference. The numerical-rank audit also exports initial, intermediate and endpoint spectra, transverse gradients and projected steps, active box coordinates, solver residuals, and production-versus-FP64 differences. Frozen problems are included for replay under the original acceptance criteria.

Review `$UNIFIED_RUN/evaluation_request.json`, including its numerical qualification counts. Set `accept: true` in `approve_evaluation.yaml` after reviewing the retrospective test scope.

```bash
python tools/unified_geometry.py "$UNIFIED_RUN/approve_evaluation.yaml" &&
python tools/unified_geometry.py config/study.yaml run_evaluation &&
python tools/unified_geometry.py config/study.yaml verify
```

Resume with the same configuration and action. Checkpoint hashes, native thresholds and selection receipts are verified again. Saved seed/domain receipts reuse completed canonical exports.

### Output tables and consistency checks

Download `$UNIFIED_RUN/exports/unified_geometry_results_only.zip`. Its source manifest includes checkpoints by fingerprint, canonical prediction partitions, policy locks, controls metadata, numerical archives and reports.

| Artifact | Schema and interpretation |
| --- | --- |
| `registration.json` | One source cohort, seed/checkpoint fingerprints, native thresholds, split counts, policies, rank definition and predeclared statistical families. |
| `*/predictions.parquet` | Dataset, seed, sample ID, domain/view, target, input hash, checkpoint and bundle hashes, threshold, Base scores/decisions, readout scores/decisions, readout configuration, initial rank, solver budget, amplitude and centered-logit output dose. |
| `report/overall_by_seed.csv`, `overall_summary.csv` | Native Full, Affine, scalar-margin, metric gate, fixed transfer and no transfer. Per-domain metrics, equal-domain means and metrics computed directly on pooled observations are identified explicitly. |
| `report/native_metrics_by_seed.csv`, `rank_summary.csv`, `rank_coverage.csv` | Base, Affine, Rank-1 and Full in G0, G1 and G2, including sample/class counts and Base errors. |
| `report/matching_diagnostics.csv` | Selection, audit and test qualification, frozen amplitudes, output-dose support, ECR and preservation for each matched pair. |
| `report/paired_effects.csv` | Actual within-seed Full-minus-control differences and rank interactions, with the inclusion decision and qualification reasons for every registered seed. |
| `report/paired_statistics.csv`, `matched_effect_summary.csv` | Paired means, sample SD, shared-group and hierarchical seed/group bootstrap CIs, exact sign-flip p-values and Holm adjustment. Matched summaries use exactly the same qualified seed intersection as their statistical rows. |
| `*/rank_audit.csv`, `frozen_problems.npz` | Same-objective numerical spectrum, transverse-gradient, trust-box and solver-precision diagnostics for label-blind cases. |
| `report/manifest.json`, `summary.json` | SHA-256 inventory, aggregation definitions, seed receipts, evaluation scope and completion/qualification flags. |

Overall Macro-F1 is calculated from the sample predictions within each domain or their pooled panel. Rank partitions are disjoint and exhaustive, with numerical rank zero retained. The domain-averaged endpoint averages the complete domain metrics within each seed. Rank-conditioned Macro-F1 uses each seed's own subgroup. These endpoints remain separately named throughout the report.

Native rank contrasts cover Full minus Rank-1 and Full minus Affine within G0/G1/G2, plus G2 minus G1 and G2 minus G0 interactions. The registered statistical settings retain their confidence level, exact sign-flip procedure, Holm correction, bootstrap budget, SESOI and power sensitivity. The unified registry declares the complete native and matched families before test access. An incomplete seed intersection stays inconclusive. Matched G0 and interactions involving G0 are exported with their unavailable qualification because the existing dose protocol registers G1/G2.

Automated verification rejects changed checkpoint fingerprints, thresholds, membership, duplicate observations, incomplete shared readouts, inconsistent Base scores, mismatched rank partitions, probabilities or doses that disagree with logits, and statistical values that differ from their paired observations. The overall and rank reports share the Full/Affine records. A controlled synthetic exact-rank test checks equivalence with inactive constraints and the divergence produced by an asymmetric active box. Numerical rank at most one alone is insufficient to establish Full–Rank-1 equality.

Local tests use synthetic records and small tensors, with two control-head optimizer updates. Full checkpoint inference, head fitting on the complete roles, reference verification and bootstrap reporting run on Vast. `LOCAL_IMPLEMENTATION_READY` is recorded by the local verification receipt. `REMOTE_EXECUTION_COMPLETE` identifies exported remote coverage. `REMOTE_EXPERIMENT_VERIFIED` also requires the registered matched scientific checks. All official benchmark evaluations in this workflow retain their retrospective scope.

```bash
python -B tests/test_unified_geometry.py
```

## Resume and provenance

Resume a study with its `run_all` action and registered source revision. The controller verifies completed seed receipts and reuses valid checkpoints and policy locks. The verification action checks the completed receipts and emitted artifacts.

For an earlier cohort, check out its registered revision from the same working directory and use the corresponding commands. The implementation used to produce the reported cohorts is available by commit. [Recorded implementation and runbook](https://github.com/LuuVanNhatHao/DIVERGE/tree/dec8e233d852010ef2fc47217785e8cd53928693)

## Local checks

```bash
python -B tools/verify_study_local.py
```

The test runner uses synthetic pairs and limits optimizer updates to two. A passing check writes evidence to `docs/verification/study_local.json`. The remote verification actions validate results on the registered cohort.
