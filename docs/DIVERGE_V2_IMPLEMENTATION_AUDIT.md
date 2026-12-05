# DIVERGE v2 implementation audit

## Source audit before implementation (2026-12-04, Asia/Saigon)

Authority: DIVERGE_V2_MAJOR_UPDATE.md, all 445 lines read before implementation.
Base commit: ff5402473d76891e145ab6124883d74a1070c45c; branch diverge/v2-prototype-geometry. Existing unrelated
research-analysis edits, deleted outputs/.gitkeep and untracked user documents
are preserved. The verification receipts below record the pre-publication state;
the researcher subsequently requested publication to GitHub. Cloud execution
remains outside this assignment.

V1 numerical source uses a byte inventory of src/bmrga, scripts and requirements.
Adding a new file there would invalidate its compatibility guard. V2 therefore
lives in src/diverge_v2 with tools/diverge_v2.py. It reuses v1 encoder adapters,
metric primitives, data/schema decoding, runtime/AMP/batching, metrics and RNG
helpers without editing any v1 Python/config or injecting monkey patches.
This is an explicit architectural mapping from the suggested bmrga modules.
V2 has its own numerical/checkpoint/report schema, data-role locks, configurations
and experiment namespace. V1 pinned execution remains actual Git 636fe17363eaf6c33d98e5d037ef47314ed153f1
with hash bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb.

The completed v1 export revision is
39849d77382e067ee82b038afa5b4c32bff476ba3b5579fa665d6c47d36af7b7.
The preceding analysis verified 17 exported file hashes and independently
recomputed 87,500 saved prediction rows, all 175 split metrics, seed means/SD and
paired tests. All 35 runs are complete: Full 88.1605 +/- 3.2489%, Independent
89.2875 +/- 2.6420%, Static 83.3966 +/- 4.7821%. The same-checkpoint Full-minus-base
inference effect is -0.0548065 pp. These are inspected exploratory design inputs,
not v2 targets or held-out confirmation. Three matching and fifteen FP64 coverage
checks remain unqualified. Original 1,254 Vast inputs/checkpoint bytes are not
available from the report-only copy; its inventory reports five retained Full
and thirty retired control checkpoints. No unavailable weight is recreated.

Local packages: torch 2.8.0, transformers 4.48.3, numpy 1.26.4, scipy 1.15.2,
scikit-learn 1.6.1, PyYAML 6.0.2, Pillow 11.3.0, tqdm 4.67.1. Transformers is below
the declared production floor >=4.49. No install or pretrained download occurs.
Real encoders/CUDA/Blackwell deployment remain researcher-preflight checks.

The new mathematical objective is anchor cross-entropy plus positive proximal
cost and optional centered class-displacement coupling. It is distinct from
v1 class-affine CE/quartic preservation. Principal coupling is zero. New local
heads cannot inspect the donor; donor class information is gated by separately
fit correctness/utility estimates. Class and anchor targets remain recipient
resolved. All numerical parameters, role fractions, stage/refit budgets and
runtime policy are configured in new YAMLs; planning never initializes models.

## Implemented work packages (2026-12-05, Asia/Saigon)

The authoritative guide is implemented as a new mechanism, not a renamed v1
solver. Production modules contain no injected encoders or fabricated datasets;
those are exclusively test fixtures under `tests/`.

| Package | Added files | Implementation and reason |
|---|---|---|
| PR-DGO | `src/diverge_v2/geometry.py`, `reference.py` | Exact anchor distances/readout, anchor CE, analytic gradients/Hessians, feasible unrolling, safe/backtracking steps, independent FP64 reference; affine and explicitly nonconvex class-only controls |
| Evidence/utility | `evidence.py`, `calibration.py`, `model.py`, `loss.py` | Own-modality class/anchor evidence, detached clean teacher, recipient-specific targets, directed correctness/utility estimates, calibrated local CE, no free scores in principal path |
| Roles/data | `data.py` | Official-train grouped roles and disjoint A/B, immutable IDs/fingerprints, deterministic paired student/teacher/stress views; unchanged v1 schema/loaders reused |
| Fitting/resume | `auxiliary.py`, `training.py`, `batching.py`, `checkpoint.py` | Separate gradient ownership, R/A/B calibration sequence, assembled snapshot binding, accumulation/AMP/clipping/scheduler, exact weighted denominator, early-stopping state, strict resumable epoch-boundary checkpoints |
| Scientific controls | `diagnostics.py`, `activation.py`, `probes.py`, `matching.py`, `profiling.py` | Fixed-checkpoint causal controls, full development diagnostics before retirement, teacher/prototype usage, structural detach audit, confidence/probe baselines, actual proxy-vs-geometry gains, bounded native-head matching, counted operator FLOPs |
| Execution/lifecycle | `config.py`, `registry.py`, `provenance.py`, `controller.py`, `retention.py`, `evaluation.py`, `cli.py`, `tools/diverge_v2.py` | Strict separate configs/roots, plan/preflight/freeze, explicit locked test actions, per-run evaluate/retire, immutable plans and verified skip, confined deletions only after dependencies |
| Reporting | `metrics.py`, `statistics.py`, `reporting.py` | Actual sklearn reports, raw metric recomputation, 12 version-separated tables, paired seed uncertainty/fixed-family Holm, conditional group bootstrap, combined reports and portable raw ZIP |
| Configuration | `config/diverge_v2_mirage_news.yaml`, `config/diverge_v2_mm_health.yaml` | New declarative mechanism and runtime references; independent fixed-budget initial principal; external inherits the frozen recipe, not a newly tuned test protocol |
| Verification | `tests/*diverge_v2*.py`, `tests/verify_diverge_v2.py` | Small mathematical/model/protocol/report tests; both authentic dataset schemas with injected tiny encoders and hard smoke limits; optional cached real/GPU checks fail closed |

`docs/DIVERGE_V2_MATHEMATICS.md` is the full equation/shape/gradient/limitation
contract. `docs/DIVERGE_V2_RUNBOOK.md` gives executable commands and storage/data
handling. `docs/DIVERGE_V2_EXPERIMENT_PLAN.json` is generated by the real registry,
not a handwritten cohort count. No v1 YAML, source module, script, requirement or
measured artifact was changed by this implementation. Existing unrelated tracked
changes are still the user's original changes, not this work.

### Mathematical/source reconciliation

V1 fits an affine class-evidence CE surrogate with quartic preservation. V2
fits normalized recipient anchor targets with the exact affine anchor scores;
its task Hessian can have rank greater than one for a binary problem. Principal
gamma=0 is deliberate. Coupling, dynamic cost/radius, nonharm loss and clean/degraded
training are isolated extensions, not silently added to the main method.
The exact nonlinear class-only CE is correctly labeled nonconvex. Its Hessian
subtracts within-class covariance; the affine control has its own task Hessian,
not the anchor objective's spectrum. Gradients through the solver and local
evidence are active; CAR/utility outputs and clean teacher targets are detached
in the main fit pass. The geometry-only principal has no additive class head.

A numerical constructed SPD case with fixed q=[0.7,0.3], tau=0.5, lambda=1,
rho=0.8 changes conditional anchor targets while holding class evidence fixed.
Qualified FP64 solutions change the final class ranking from 1 to 0. The two
reference residuals observed were approximately 1.27e-12 and 4.70e-12. This is a
mathematical counterexample to pure scalar-rescaling behavior of the implemented
inner mechanism, not empirical evidence or a claim that binary outputs cannot
be represented by a scalar margin. Production starts at rho=0.45; this constructed
case is not an optimized benchmark hyperparameter.

### Registry, selection and actual workflow

Stage A declares 12 arms A0-A11 x seeds [7,42] = **24 runs**, only train-derived
development. Stage B initially declares 11 x [7,13,42,44,46] = **55 if distinct**;
external minimum is 7 x those seeds = **35 if distinct**. These are prospective
counts, not executed experiments. Exact aliases reduce counts; adopted extensions
add named isolated controls. The source/config/role/selection/threshold/statistics/
retention policy and dependencies are serialized before execution.

The frozen candidate requires an explicit researcher command. No candidate has
been frozen locally and no official test is opened during selection. Mean clean/
stress MF1 is averaged across development seeds; ties use the worst seed-averaged
view, lower solver steps and arm ID. Hyperparameter changes need prospectively
registered trials/new protocols. A simpler winning model is permitted and is
identified honestly; local-only selection explicitly declines the directed-transfer
hypothesis. Historical test inspection means both current benchmarks remain
exploratory, even after a new lock.

`run-evaluate` is explicit and post-freeze only. It trains one selected run,
matches controls on development, evaluates using the saved threshold, verifies
outputs and retires eligible checkpoints before the next run. This avoids the
disk cost of retaining all 55 resumable checkpoints simultaneously. Train-only
`run` remains available and preserves best weights pending explicit evaluation.
Retention records filenames, original bytes/hashes, completed dependencies and
pending reasons; no v1 path or unowned file is deleted. Extra future interventions
on already retired weights remain unavailable, rather than fabricated.

### Verified commands and evidence

The authoritative current receipt is `docs/verification/diverge_v2_tests.json`,
with full stdout/stderr in `diverge_v2_tests.txt`; the local baseline is
`diverge_v2_baseline.json/.txt`. Exact commands and elapsed times are serialized.
The final harness runs:

```text
python -B -m unittest discover -s tests -p test_diverge_v2_mathematics.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_model.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_protocol.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_reporting.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_hardware.py -v
python -B tools/diverge_v2.py smoke --config config/diverge_v2_mirage_news.yaml --device cpu --max-samples 32 --max-steps 10
python -B tools/diverge_v2.py smoke --config config/diverge_v2_mm_health.yaml --device cpu --max-samples 32 --max-steps 10
python -B tools/diverge_v2.py --help
python -B tools/diverge_v2.py audit --config config/diverge_v2_mirage_news.yaml
```

The report-only tests execute no encoders/dataset observations/training updates;
they verify repeated report identity, the provenance content address, actual
OOXML parse, both-root combined export and corruption rejection. Orchestration
unit stubs verify train->development match->explicit test->retire order and
development's early rejection of test dispatch. They are not a full-data controller
run. The pipeline smokes execute real data adapters, encoders/projection modules
with injected tiny towers, three real fitting stages, auxiliary fitting, snapshot
resume, real geometry, evaluation, sklearn reports, serialization and retirement.

Each pipeline invocation uses exactly **7 optimizer updates**, 2 fit items and 2
development items, one epoch per stage, with an intentional interruption after
the joint epoch checkpoint. MiRAGeNews has 22 total fixture items and 2 examples
in each of five tests; MM-Health has 14 total fixture items and 2 test examples.
Both classes appear in the fixture train/calibration/development roles. Smoke
metrics never enter scientific tables. All fixture data/weights/outputs are
removed at context exit; retained verification logs/examples are deliberate
audit artifacts. `docs/verification/diverge_v2_report_example` contains actual
generated pending tables with a conspicuous `SMOKE_ONLY.json`, not research data.

The actual numerical receipt includes analytic-vs-autograd and finite-difference
errors, qualified FP64 residual/gap/solution differences, FP32 hard violations,
and task-only rank. Do not generalize one tiny reference case's convergence to
all 10-step production solves. No local smoke accuracy is a scientific result.

### Development failures and corrections (not hidden)

1. First Windows pipeline smoke failed because NumPy permutation used int32.
   Donor indexing now explicitly constructs torch.long. The failed fixture was
   removed; both dataset pipelines subsequently passed.
2. A positive affine-utility calibration test found the nonlinear optimizer's
   loose gradient stopping: coefficient 1.999926733150118 instead of 2, outside
   the existing 5e-5 comparison. Tolerance was **not loosened**. The identical
   bounded squared-error criterion now uses SciPy BVLS and passes the original
   test. The actual failed command/log/receipt is retained in
   `diverge_v2_failed_calibration.{json,txt}`.
3. Static reporting review found shared mutable S1 rows could change the payload
   after its revision hash. Provenance is now frozen before presentation
   enrichment. A dedicated test independently recomputes the revision digest.

The first two are actual development test failures, not unresolved current test
failures. The third was an audit finding fixed before the new regression test.

### Verification matrix

| Requirement | Evidence |
|---|---|
| M01-M07 | `test_diverge_v2_mathematics.py`: explicit SPD identity, temperatures/CE identity, autograd/NumPy/finite differences, strong convexity/reference, rank/duplicate/K1 cases, active-boundary one-sided behavior, fixed-q ranking example |
| M08-M13 | `test_diverge_v2_model.py`: donor isolation, directional qualification, controlled active gates, missing masks/coupling, q-preserving h interventions, finite ownership gradients with estimators deliberately trainable, detached teacher and no forward labels |
| M14 | Model stage freezing, protocol optimizer/scheduler/RNG checkpoint roundtrip; actual interrupted three-stage pipeline, calibration snapshot binding and verified skip |
| M15 | Unchanged v1 baseline 30 tests; byte preservation inventory; exact wrapper-vs-v1 forward equality |
| M16-M17 | Controls bypass solver; explicit affine/nonconvex gradients/reference labels and constructed negative curvature |
| M18-M21 | Real schema fixtures, disjoint role/A-B IDs, deterministic paired views, native matching/zero/infeasible receipts, threshold rejection on test, transition directions, exact registry/alias counts, plan no-model proof, explicit dispatch order |
| M22-M23 | Raw prediction recomputation/tamper rejection, sample units/paired tests/fixed Holm, pending/smoke exclusion, report repeat/export/content-address tests, strict YAML/version/source rejection |
| M24 | Both CLI schema pipelines, 7 updates each, finite save/resume/evaluate/report/retire |
| M25 | Optional cached encoder / CUDA agreement tests **skipped locally**, not a pass |
| M26-M28 | Exact paired view/teacher repeat, role-owned calibration sequence and failure/success paths, active functional control gradients with no parameter padding |

### Remaining deployment and scientific limitations

- Local torch is CPU-only and Transformers 4.48.3 is below the declared production
  range. Real encoders, BF16/FP16, CUDA workers/pinning, fused Adam, Blackwell kernels,
  VRAM/throughput and full-data auto-batching require actual Vast preflight. No
  automatic installs, model/dataset downloads or cloud jobs were performed.
- Checkpoint/history/patience state serialization/resume is tested at bounded
  scale. Multi-epoch stopping behavior, long worker lifetime and full-size scheduler
  throughput are not empirical local validations; stages remain capped 4/2/6 with
  patience 3 in production.
- Measured supported-operator FLOPs use a bounded cached-head forward. It is a
  labeled lower bound, excludes encoders/backward and lists operators without
  formulas. It is not a fabricated total FLOP count or GPU utilization promise.
  Full-model efficiency and full cohort reporting still require measured GPU runs.
- Complete real-data source/near-duplicate leakage assurance is unavailable from
  report-only exports and missing authoritative MiRAGeNews article groups. Train
  grouping/audits report incomplete IDs and bounded candidate truncation. Official
  memberships are retained; inherited justified test-test overlap declarations
  remain visible. No claim of fully leak-free benchmarks is made.
- Calibration one-class/low-support/low-variance failures can disable transfer;
  a directed final candidate cannot be qualified merely because its pipeline
  runs. Utility proxy vs real directed geometry gain, learned anchor quality,
  degeneration, conditional coupling and dynamic-budget value remain empirical
  hypotheses. Failed matching/reference cases remain visible and cannot support
  the corresponding qualified claim.
- New 24/55/35 cohorts and their test metrics are **unexecuted**. Combined reporting
  is schema/fixture-tested, not full measured-cohort validated. The report is
  deliberately incomplete until the researcher executes it. There is no frozen
  v2 candidate, SOTA claim, novelty-success claim or confirmatory significance.
- V1's 18 historical qualification failures remain preserved. Missing original
  checkpoint/input bytes cannot be independently reconstructed locally and are
  not manufactured. Their absence does not prevent unrelated v2 development.
- Verification occurred before publication on the separate local branch
  `diverge/v2-prototype-geometry`. Git history records the subsequent publication
  commits; the test receipts retain their authentic pre-publication Git revision.
  Vast must use this branch's reviewed source. Numerical source hashes, not
  architecture names or publication metadata, bind resume.

Final gate outcomes, preservation hashes, source identity, cleanup and actual
test totals are recorded in `docs/verification/diverge_v2_final_audit.json`.

## Final actual outcomes

The final harness completed all nine commands with exit 0: **37 tests passed,
2 hardware/real-encoder tests skipped, 0 current failures**. The unchanged v1
baseline separately passed 30 tests before implementation. Both current v2
pipeline receipts record exactly seven updates, not estimated counts. A separate
actual standalone CLI planning invocation exited 0, generated 24 planned runs
and zero checkpoints; its disposable destination was removed. All 27 v2 modules
import, syntax parses, and the 251-file preservation inventory has zero mismatches.

| Numerical check (tiny synthetic problem only) | Actual value |
|---|---:|
| Analytic vs autograd maximum absolute gradient error | 2.220446049250313e-16 |
| Analytic vs central finite-difference maximum absolute error | 5.548011286493626e-10 |
| Qualified FP64 reference projected residual | 1.508354479257003e-08 |
| High-budget FP64 PGD residual (2,500 inner steps) | 8.436465184011936e-16 |
| High-budget signed objective gap | 8.881784197001252e-16 |
| Maximum solution difference from independent reference | 7.811676638880272e-09 |
| Native 10-step FP32 projected residual, this case | 9.920282900566235e-05 |
| Native FP32 signed objective gap, this case | 2.5969823091998023e-07 |
| Native FP32 hard violation | 0 |
| Binary task-only Hessian rank, this case | 4 |

Initial v2 release numerical hash (before the metadata correction below):
`c969bd57d6b3024030111adb4e1c11a7a4a7601bd5278197b65f999443926028`.
Reporter hash:
`108cf6f8cdbb2307a13de529ee0b8cb28fcd4b5405f7927d59326a37f611fea7`.
V1 inventory remains
`0602f968523ef0e8e7410e7c4cf5972f93c2e2f6a933212a63cac56b8a7b31ea`.

G1-G12 pass within their explicitly recorded **bounded engineering scope**.
This does not mark research readiness or real GPU validation passed. Local
production dependency inspection additionally finds missing `gdown>=5,<6`,
alongside Transformers below its floor. No dependency was installed to disguise
these blockers. All temporary smoke/plan datasets, checkpoints/output directories,
and generated bytecode/cache files are absent after verification. Production
YAML caps/settings remain unchanged; historical/user outputs remain intact.

## Post-release JSON role-lock correction (2026-12-05, Asia/Saigon)

The researcher reported a successful production preflight on Vast followed by
`Immutable cohort record differs: .../data_roles.json` before the development
training loop. Independent bounded reproduction found identical serialized
seals but unequal Python dictionaries: `Counter` label keys were integers before
serialization and strings after JSON loading. This is a metadata round-trip
defect, not evidence that the role assignment or source data changed.

Modified files and purpose:

- `src/diverge_v2/data.py`: explicitly stringifies only the label-count metadata
  keys. Grouping, membership, image/text pairing, labels and all mathematical
  code remain unchanged. The original serialized role seal is preserved.
- `src/diverge_v2/registry.py` and `cli.py`: add the explicit `repair-preflight`
  recovery, limited to the exact original source inventory and this one-line
  correction before any run exists. It archives original plan/preflight bytes,
  preserves the role file exactly, retains the old preflight pending an actual
  rerun and rejects existing research artifacts, other source edits and changed
  protocols. Journaled recovery is idempotent and handles an interruption after
  plan publication. Registry/CLI are outside the numerical inventory.
- `tests/test_diverge_v2_role_lock.py`: ten regression/recovery tests use one
  shared ten-record synthetic metadata fixture and zero optimizer steps or real
  encoders. The normal immutable writer is still used; it was not weakened.
- `tests/verify_diverge_v2.py`: includes the new regression group. The full
  harness was not repeated for this metadata-only patch.
- `docs/DIVERGE_V2_RUNBOOK.md` and focused verification receipts: exact recovery
  commands, test evidence, source transition and restrictions. Original c84acc6
  test receipts are copied byte-for-byte as `diverge_v2_release_c84acc6_tests.*`
  so subsequent test-harness runs cannot destroy their historical provenance.

Actual focused verification commands (CPU; no dataset/model downloads):

```bash
python -B -m unittest discover -s tests -p test_diverge_v2_role_lock.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_model.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_protocol.py -v
```

All three exited 0: **10 + 9 + 10 = 29 tests passed, zero skipped**. The model
tests exercise tiny synthetic forward/backward operations. The protocol group
uses one tiny optimizer update to check RNG/optimizer/scheduler resume and source
rejection. The role-lock group checks repeat parsing with/without processors,
unchanged original JSON seal and role-file bytes, archived plan/preflight bytes,
fresh-preflight enforcement, existing-run/checkpoint/config/source rejection,
corrupt inventory rejection, interrupted repair retry and explicit CLI dispatch.
Initial regression-fixture setup attempts failed because of invalid fixture
paths and Windows path length; corrected final tests pass. Those attempts remain
in the raw log and receipt history, rather than being reported as passing runs.

The one changed numerical file has byte hashes:

- Before: `af1aa9bea38b8508e95291c9b598f27c5c2efc74e624b6489279dfcbc094bc7c`.
- After: `344dd3a338ef5bcfa0f144d75999516af5fcc6ae2e995b5b977e0f2e1fc60cab`.

Metadata-corrected release numerical identity was
`3d7e653739b373332c7e84849af36d40adb2cb44fe748415d895acdd55a62a7c`.
The v1 inventory remains
`0602f968523ef0e8e7410e7c4cf5972f93c2e2f6a933212a63cac56b8a7b31ea`;
the reporter identity is unchanged. The prior 37-pass/two-skip full-harness
receipt applies to the original c969 source and is not relabeled as a full
reverification of the corrected source. No new benchmark results, pretrained
encoder/GPU pass, full training, evaluation or cohort execution is claimed.
The researcher must rerun the real preflight on Vast before development.

## Post-training confidence precision and explicit continuation (2026-12-05)

The subsequent Vast log completes `A0__seed_7` joint epoch 6, selects epoch 5,
and fails during correctness-baseline fitting, before a run completion receipt.
The float32 confidence reaches exactly 1; clipping to `1-1e-8` in float32 still
returns 1, producing an infinite logit and the calibrator's correct finite-input
rejection. A four-value independent NumPy test reproduces the original warning
as `FloatingPointError`; no large dataset or encoder is needed.

Changes and rationale:

- `src/diverge_v2/probes.py`: shared FP64-before-clipping logit conversion for
  fitting and evaluation, using the existing 1e-8 clipping convention. Raw
  confidence, training targets, CAR, utility, geometry, solver and thresholds
  are unchanged. Nonfinite/out-of-range inputs still fail; insufficient or
  one-class calibration remains explicitly unqualified.
- `provenance.py`, `registry.py`, `checkpoint.py`, `training.py`, `controller.py`
  and `cli.py`: explicit `repair-diagnostics` continuation. The original full
  source hash is not relabeled as the new source. Exact old/new byte inventories
  and the reviewed patch descriptor authorize this one known transition,
  preserving original protocol/checkpoint bindings and logging the actual
  execution source in subsequent checkpoints, completions and run manifests.
  Configuration, membership, roles, package versions, selected checkpoint bytes,
  assembled snapshot, optimizer/RNG and recipe checks remain in force. The
  repair refuses already completed/frozen/officially evaluated evidence instead
  of retroactively changing diagnostics. Portable phase exports include the
  self-contained original inventory, patch proof and archived failure contents.
- `training.py`: exclude the transient `failure.json` from a success manifest.
  The controller removes that marker after recovery; including it had made the
  newly successful manifest unverifiable. For this repair, its original bytes
  and hash are archived in the continuation receipt before retirement.
- `tests/test_diverge_v2_probe_precision.py`: bounded saturation, fit/evaluate,
  input rejection, explicit compatibility, byte preservation, source/config/role
  rejection, corruption rejection, dispatch, portable export and completed-stage
  continuation tests. All fixture code stays in `tests/`.
- `tests/test_diverge_v2_role_lock.py`: bind the earlier metadata-transition
  tests to their authentic fixed-release inventory, independently of subsequent
  diagnostic changes. The full optional harness includes the new group; it was
  not executed for this patch.

Actual commands on the corrected source:

```bash
python -B -m unittest discover -s tests -p test_diverge_v2_probe_precision.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_protocol.py -v
python -B -m unittest discover -s tests -p test_diverge_v2_role_lock.py -v
```

Final outcomes: **15 + 10 + 10 = 35 tests pass, zero skipped**. The new group
uses four cached synthetic calibration observations, small checkpoint fixtures
and zero optimizer steps. Actual probe fit/evaluate run under floating-point
exceptions without nonfinite output. The resume integration test uses the real
`train_run` and checkpoint loaders, forbids `_train_epoch`/batch construction,
preserves every tiny checkpoint byte and reaches its isolated diagnostic
callback with zero updates. That expensive callback is mocked in this specific
dispatch test; actual confidence fitting/evaluation is tested separately.
The existing protocol group additionally performs one tiny optimizer update to
verify optimizer/scheduler/RNG resume. No full training epoch, pretrained model,
official benchmark pass or GPU job was executed. Initial new-suite cleanup
failed because a Windows fixture log handler remained open; corrected cleanup
closes the fixture-owned handler. Adding the portable receipt then exposed a
production ancestor-lookup collision: the phase copy was mistaken for the
canonical protocol receipt. Lookup now requires the actual role inventory and
continues to the protocol root. Final verification passes, including this
previously failing checkpoint-resume path. Original failed attempts remain in
the test log/receipt history.

The actual new full numerical source hash is
`450eaabe3dde6e8993646ca1b89a9b1798b8be1868412bd0462d7062d2102751`.
The published patch descriptor supports only original c969 and metadata-fixed
3d7 inventories with exact before/after file hashes. Five byte-inventory files
change relative to 3d7: the probe plus the source/checkpoint/training/controller
guards and provenance. The original c969 transition also includes the already
verified string-label metadata correction. No DIVERGE model, mathematical
objective, numerical solver, auxiliary fitting objective, production YAML,
dependency or v1 source file changes. V1 inventory and reporter hashes remain
unchanged. Full historical test receipts retain their original source identity.

Real Vast checkpoint/role bytes are unavailable locally. The repair command
must verify them on Vast before allowing continuation. Real model/CUDA behavior,
all 24 development runs, runtime, numerical solver qualification on real inputs
and any scientific improvement remain unverified by these local tests. No
completion-time or research-readiness claim follows from this repair.
