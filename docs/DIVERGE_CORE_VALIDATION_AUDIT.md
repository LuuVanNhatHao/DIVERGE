# DIVERGE v1 core validation: implementation audit

## Source audit before implementation (2026-12-03)

Assignment: `DIVERGE_CORE_MECHANISM_VALIDATION.md`, read in full (379 lines).
Starting commit: `31f12084047c4b94d9f46aee7bbe09a6cadad660`, branch `main`.
Implementation branch: `diverge/v1-core-validation`. Pre-existing changes are
the research evidence report, the untracked authoritative specification and
analysis JSON, and the user's deleted `outputs/.gitkeep`. Preserve all of them.

`git cat-file -e 636fe17363eaf6c33d98e5d037ef47314ed153f1^{commit}` succeeds.
Hashing the actual 101 numerical files from that commit's Git archive, using
the repository's length-prefixed source inventory, yields
`bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb`.
The current numerical/controller/reporting inventory hashes to
`0602f968523ef0e8e7410e7c4cf5972f93c2e2f6a933212a63cac56b8a7b31ea`.
No numerical file may change during this assignment.

Both live benchmark declarations build 45 runs: 29 variants, four five-seed
variants and 25 seed-42 arms. The historical `docs/diverge_run_plan.json` records
an earlier registry and source; it is archival, not the live execution plan.
The existing validator requires all twelve-table variants; the pinned stock
executor has no arbitrary run selector. Extending its multi-seed list produces
57 catalog entries, not a 35-run core cohort. The new controller must select
exactly the seven prescribed variants and must never call stock `run_suite`.

The seven overrides are unchanged: Full `{}`; the other six set only
`model.geometry_mode` to their existing variant key. Direct-logit and matched
gating depend on same-seed Full. Existing `run_configuration`, staged trainer,
validation matching, evaluation/recovery, result commitment, verified loader,
metrics, paired statistics, and checkpoint-retirement primitives are reusable.
The current immutable-source bootstrap executes an entire suite, so a dedicated
scoped worker is required inside the actual pinned import tree.

The read-only report loader verifies completion inventories and predictions,
but assumes one suite's raw config hashes and protocol identity. Cross-protocol
reuse therefore needs an explicit unique origin map plus a narrowly enumerated
semantic comparison; original receipts and source locks must never be rewritten.
The existing statistics family spans two benchmarks and three controls each;
the requested six-control MiRAGeNews follow-up family requires a separate report.

Local `outputs/DIVERGE_results` is a report-only revision with six seed-42
measurements. The original `diverge_controlled` raw run store is absent locally:
candidate reuse is **unverified**, not six verified reuses. Production reuse
requires runtime inspection of the original complete run directories on Vast.

Available Python packages include torch 2.8.0, Transformers 4.48.3, NumPy 1.26.4,
scikit-learn 1.6.1, SciPy 1.15.2, PyYAML 6.0.2, Pillow 11.3.0, tqdm 4.67.1.
Transformers is below the production requirement >=4.49; local tests use bounded
test-only encoders and do not establish real pretrained/CUDA compatibility.
No dependency installation or full dataset processing is authorized locally.

Baseline: 33 tests passed, zero failures/errors/skips, 74.688 seconds. The
first implementation pass ran 16 additional tests successfully in 170.625
seconds. These are software checks, not benchmark measurements. Exact commands,
later regression runs, logs and environments are in
`DIVERGE_CORE_VALIDATION_TEST_RECEIPT.json`.

## Architecture and source/configuration invariance

All new executable code lives in `tools/`, outside the original numerical
inventory. No existing Python module, benchmark YAML, dependency requirement,
mathematical objective or numerical setting is edited. Both original 45-run
declarations, historical registrations, `docs/diverge_run_plan.json`, old
statistical families and the supplied report revision retain their bytes.
`verification/diverge_core_preservation.json` records the pre-change inventory;
the verification harness independently checks it after testing.

`tools/core_validation.py` requires an explicit action and one YAML. Its
`diverge_core/registry.py` derives effective settings from the existing
`run_configuration`. The underlying catalog can validate all 57 entries, while
the immutable core registry contains exactly 35 active keys and 22 inactive
catalog entries. The old stock `run_suite` is never called. The separate
cohort ID is `diverge_v1_core_validation`; scientific mechanism identity remains
`diverge_controlled`. Execution follows seed order 7,13,42,44,46, and Full first
within each seed; display order starts with Static as specified.

`source.py` uses the existing materializer, numerical-compatibility guard and
registration guard. A fresh process imports the actual pinned package and
checks every imported `bmrga` module's physical path. Its `describe` action
independently regenerates all 35 effective configuration hashes using the
pinned function. Production jobs call the existing curriculum, evaluation,
recovery, result commitment and retention primitives. The worker implements no
optimizer, new head, solver or objective. Scoped orchestration has its own byte
identity, checked before each child job. Selected old/new model provenance is
never relabeled with the current reporter hash.

## Evidence origin and matching decisions

`evidence.py` verifies original protocol seals, plan/config hashes, complete raw
inventories, probabilities, canonical recomputed metrics, confusion matrices,
stage handoffs, strict validation-best history, selected threshold, source,
train-role/test fingerprints and prepared sample ID/label/pair memberships.
Actual evaluation configuration is checked against the selected joint stage.
Retained selected checkpoint bytes are hashed; intentional retirement must
have valid surviving evidence. No model weights are loaded for reporting.

The only allowed effective-config differences are explicitly enumerated in
`REGISTRATION_FIELDS`: output/lock/partition/reference locations, protocol ID,
reporting-only seed-cohort tag and the non-numerical resume request. Every
other field remains compared, including data, runtime, diagnostics, optimizer,
losses, stage schedule, threshold and geometry. Original and target hashes and
all allowed differences remain attributable. Cross-registration comparison
does not replace either original `comparison_id`; it proves separate scientific
configuration and sample/role equality instead.

Origin selection is deterministic and provenance-only. A sealed map binds
every canonical key to one physical run, its original definition/config,
completion hash, protocol and checkpoint. Six historical candidates are checked
only at seed 42. Report CSVs cannot stand in for raw receipts. Missing/tampered
candidates get explicit reasons and new-run fallback, never selection by score.

The frozen calibrator requires equal physical protocol IDs. Therefore Full and
both matched controls are reused as a complete coherent group or all rerun in
the new namespace. This conservative rule avoids rewriting old Full reference
bindings. A complete retired group is reusable as reporting evidence; its
absent weights do not become available for future inference. Static,
Independent and Conditional gating may qualify individually. Reuse is six at
most and zero assumed: 29--35 new curricula, depending on actual verification
and dependency closure. JDE-only is an independent real training configuration.

Validation-only minimax matching is unchanged. Reports preserve initial and
selected/final measurements, scales used during training, search/tolerance,
target, achieved, component errors, RNG receipts, zero-budget states and Full
reference. Failed initial matching cannot be rescued into a strict training
claim by final success. A zero initial budget is explicitly unqualified.
Scores remain measured even when qualification fails. Validation success does
not establish equal OOD correction magnitudes.

## Runtime, recovery, data and retention

Production preflight uses the actual pinned code for environment checks,
official prepared-image validation, cross-split policy and grouped train roles.
It never loads encoders or preprocesses a full raw benchmark. It commits new
cohort locks, complete membership maps and immutable preflight revisions; all
historical locks are read-only. Production counts are fixed at 10,000/2,500/
five times 500; fixture budgets cannot qualify. Global exact-pair/image-group
checks are enforced under the original protocol; source-level isolation is
explicitly not certified. No role, split or threshold is fitted from test.

OS advisory writer locks release on crash; the nonempty lock file is retained
to avoid unlink/race hazards. Atomic sealed state distinguishes pending,
running, completed/reusable, failed and blocked-dependency work. Incomplete
training uses the original epoch-boundary resume checks. Incomplete evaluation
is archived by the existing non-overwriting recovery flow. Complete evidence
is verified before skip; a reporting failure never triggers retraining.
Incompatible checkpoints remain preserved and blocked for explicit recovery.

The new scope defaults to retaining every selected best checkpoint. Actual
evidence/numerical verification is committed before invoking the original
retirement manager on NEW run directories only. It sees the complete 35-key
active scope and never the old store or inactive catalog. Registered last and
consumed intermediate checkpoints/handoffs are deleted file by file with
sealed intent; interrupted cleanup is recoverable, including on re-entry with
no training left. Unknown files, logs, histories, raw evidence, prepared data,
model caches and old checkpoints remain. A YAML free-space floor is checked
before each curriculum; it is not a fabricated total-storage estimate.

## Reporting and statistical contract

The new reporter maps selected physical origins directly; it never concatenates
full suite roots, substitutes inference interventions for training variants or
calls an old all-suite exporter. Reports are hash-named immutable revisions with
input/output manifests and an atomic latest pointer. Inputs are rehashed before
publication. Ordinary corrupt evidence raises an error; missing or incomplete
work remains visible. Machine scores use proportions, named `_pp` fields use
percentage points, and undefined metrics include NA/reason.

Primary per-seed MF1 is the arithmetic mean of four OOD split MF1s. ID,
generator-pooled, OOD-pooled AUROC/F1, class recalls, ECE/Brier, displacement and
threshold diagnostics have distinct scopes. Metadata includes actual parameter
counts, source configs, per-stage selection/update records, runtime, batching,
losses and profile scope. Missing five-seed means/SD/median/extrema remain NA;
individual seed measurements survive. Same-checkpoint intervention/solver/CAR
diagnostics retain their checkpoint/role, and fixed .5 diagnostic thresholds
are distinguished from the selected validation threshold identity.

The new frozen plan declares six MiRAGeNews Full-minus-control contrasts.
Paired seed differences, sample SD, t intervals, dz, t p-values and exact sign
flips use the original verified routines. Holm is emitted only when all six
eligible p-values exist; missing/ineligible/degenerate arms never shrink the
family. Exact sign-flip attainable bounds account for zero paired differences;
the five-nonzero-pair reference floor is .0625. The existing conditional group
bootstrap for JDE/direct/matched is separate from training-seed variability.
CAR calibration support is retained without substituting a new estimator.
Mixed actual runtime signatures are flagged as a comparability limitation.

## Requirement-to-implementation traceability

| IDs | Production implementation | Bounded verification |
|---|---|---|
| P01/P02 | `registry.build_registry`, `controller.execute` | core cohort roster/dependencies; core controller 35-key boundary simulation |
| P03/P04 | `registry.configuration/register`, existing generator | common-setting and old-file invariance tests; protected-file hash inventory |
| P05 | `source.prepare_source/invoke`, pinned import bootstrap | actual 35-config child; missing Git/cache tamper; existing source-execution regressions |
| P06/P07/P08 | `evidence.physical_definition/verify_physical/select_origins` | deterministic origin boundary tests; semantic mismatch, duplicate and inventory rejection; real fixture loader/schema checks |
| P09 | read-only retirement verification; scoped worker retention | 35-key retention constructor; original dependency/retirement/tamper recovery tests |
| P10/P11 | original curriculum/resume/evaluation plus controller state | real tiny interrupted evidence-stage recovery; complete resume; failed Full and report-failure boundary tests |
| P12 | existing displacement lifecycle; evidence/report audits | actual tiny matched control; native matching/zero-target/RNG/failure regressions |
| P13 | unchanged metric/geometry/solver/reference | existing solver and discriminative-core PSD/Jacobian/gradient/reference tests |
| P14/P15 | unchanged trainer, heads and independent JDE mode | 10-update full/control lifecycle; seven-mode finite forward/backward and bounds |
| P16/P17 | original validation selection plus canonical metric reader | restored test threshold; known confusion/F1, unequal split-vs-pooled and undefined ROC cases |
| P18/P19 | `reporting.paired_effects/build_tables` | aligned seed/t/sign-flip/Holm/degenerate tests; complete/partial and ineligible-score pure tables |
| P20/P21 | read-only hashed export and production origin gate | deterministic pending report, tamper/read-only inputs; synthetic loader exclusion and fixture-budget rejection |
| P22 | explicit CLI, authorization, advisory writer locks | no-action rejection, blocked preflight, no execute defaults, concurrent-writer guard |
| P23 | preserved tqdm and direct sklearn trainer/evaluator | actual smoke assertions: six validation and ten test reports; existing integration |
| P24 | unchanged original source/requirements/configs and guarded reuse | baseline/regression suites and byte-for-byte protected inventory |

## Remaining production/scientific checks

The local raw Vast store and real prepared MiRAGeNews data are unavailable to
this cohort audit. Historical reuse and real-data preflight remain unverified.
Real target pretrained checkpoints, actual CUDA/driver/BF16/Blackwell behavior,
worker throughput, auto batch resolution and disk requirements must be verified
on the researcher's actual instance. Transformers 4.48.3 is below the declared
production floor locally; no dependency was installed to hide this limitation.

The 35 full curricula, empirical scores, multi-seed scientific interpretation
and confirmatory evidence are not produced locally. The seven-arm cohort does
not contain retrained no-CAR/no-preservation arms and cannot independently
attribute those contributions. It cannot make the inspected test benchmark
unseen or establish SOTA, source-level leakage absence, or exact numerical
convergence. The ten-step approximate solver is preserved; 50-step diagnostic
scores must not select new defaults using test labels.

## Final local verification (2026-12-04)

Consolidated latest group runs: **77 tests passed in 12 groups**. The receipt
retains actual commands, elapsed times, log hashes and earlier attempts.
Baseline 33/33 and initial implementation 16/16 are separate earlier runs, not
inflated final counts or empirical evidence. Latest groups: registry 14,
controller 3, pinned source/retirement/logging adapter 6, bounded smoke 2, pure tables 2, existing source
execution 5, existing integration 2, mathematics 8, matching 11, checkpoint
integrity 8, retirement 11 and original twelve-table reporting 5.

The first regression had seven subtest errors after a successful tiny lifecycle:
a test-only preflight logger was restored after its temporary directory was
removed. The fix captures logging before preflight and restores/closes handlers
in test cleanup. No numerical implementation changed. The failed log and
superseding passing run remain. Resumed regressions ran 54 tests in 210.5s;
final focused checks ran 21 in 78.141s.

Actual CLI plan/summarize were exercised in a temporary planning-only namespace:
35 unique keys, seven NA main rows, zero measured runs and no training. See
`verification/diverge_core_plan_example.json` and
`verification/diverge_core_cli_example.txt`. Temporary config/plan/report trees
were removed after copying these explicitly non-measured examples.

The harness checked 160 protected files without mismatch, compiled 116 files
without bytecode and independently rehashed the 101 pinned numerical files to
the required digest. No dependencies/models/datasets were downloaded or
installed. No actual production preflight was issued locally.

Storage uses actual verified selected-checkpoint sizes, when available, to
estimate pending retained best files plus the YAML working floor. It rechecks
that estimate before each curriculum; missing profiles remain unknown.

The final retention adapter uses the original `after_run` primitive after each
completion, with small sealed receipt checks to restore its completed registry.
Only the current run and its dependency weights are reverified for that cleanup;
startup/resume still performs the complete sweep. This avoids quadratic reads
of multi-GB selected weights. A real tiny retirement fixture verifies that no
global sweep occurs on this path and that other best checkpoints survive.
Its first test fixture incorrectly supplied an incomplete twelve-table catalog;
the unchanged validator rejected it. The fixture was corrected to retain the
complete catalog before scoped selection. The passing four-test source/adapter
run took 21.297s; the failed attempt remains preserved. No guard was relaxed.

The source bridge now tees raw numerical stdout/stderr to the per-invocation
`console.log` and terminal. The frozen trainer still produces its own tqdm and
direct sklearn reports. A small child-process test preserves both streams and
a nonzero exit code; the actual pinned-import test also exercises this bridge.
The final five-test source/retirement/logging run passed in 26.703s wall time
(20.852s unittest time), without model loading or training.

Readiness: `LOCAL_IMPLEMENTATION_VERIFIED`, `READY_FOR_VAST_PREFLIGHT`.
No known critical local implementation failure remains. Actual production
source/environment/data/old-artifact/storage checks and all scientific results
remain explicitly deferred to the researcher.

## Changed-file inventory

### Storage-capacity recovery (2026-12-04)

The researcher reported a capacity stop before Static seed 7, after Full seed 7
completed. The controller's measured-size forecast correctly blocked reserving
34 more best checkpoints plus the working floor. The original default retained
all seven variants, which was unsuitable for the reported constrained volume.

The YAML now retains best checkpoints only for Full (five seeds). Controls
retire best/last/consumed intermediates after committed raw test evidence and
core verification. The unchanged pinned retirement manager still verifies
dependencies and produces deletion receipts. Original historical directories
and unknown files remain outside managed cleanup. Future inference on a
retired control requires a rerun; saved scores/predictions remain available.

`registry._registered_plan` accepts only storage-field differences on re-entry,
verifies all other registered fields, and returns the original sealed plan
without rewriting it. All 35 effective config hashes and the scientific
protocol must still match. `storage_policy.json` and immutable policy revisions
record registered and active settings. Worker authorization binds the current
policy to a fresh preflight; reporter inputs hash the policy history. This
avoids telling the researcher to delete locks or restart completed training.
Capacity logs show actual free space, observed best size, future retained
count and reserve. Neither the working floor nor a true capacity failure is
bypassed. Numerical code and the frozen source remain unchanged.

The hotfix verification command was:

```bash
python -B tests/verify_core_validation.py --only-group test_diverge_core_cohort.py test_diverge_core_controller.py test_diverge_core_source.py
```

All 23 targeted tests passed in 84.75 seconds: legacy seven-variant storage
registration to Full-only retention preserved 38 original scientific files;
stale policy authorization was rejected; tiny real retirement receipts were
updated safely when reducing retention; actual pinned imports verified 35
effective hashes. The tests performed zero training or pretrained downloads.
The other regression groups were not rerun for this storage-only hotfix; their
latest earlier passing logs remain in the consolidated 77-test receipt. All
160 protected files and the 101-file frozen numerical digest still match.

- Added `config/diverge_core_validation.yaml`: declarative scope, source,
  roots, reuse policy, storage and official-count contract.
- Added `tools/core_validation.py` and `tools/diverge_core/`: common atomic/
  locking helpers, registry, source bridge, pinned worker, evidence reader,
  controller and reporter. Existing numerical implementations are called.
- Added five `tests/test_diverge_core_*.py` files and
  `tests/verify_core_validation.py`: scoped tests, hard-bounded integration,
  real pinned import checks, safe retirement and actual receipt collection.
- Added this audit, the core runbook/handoff/JSON receipt, explicitly
  non-measured planning example, protection/delivery manifests and actual logs.
- Updated README and STATUS to expose the dedicated interface and limitations.
- Pre-existing research-analysis edits, untracked user specification/analysis
  artifacts and deleted `outputs/.gitkeep` remain untouched by this assignment.
