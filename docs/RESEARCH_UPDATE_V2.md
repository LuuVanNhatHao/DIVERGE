# Task 3: integrated research repository acceptance report

Date: 2026-11-23. This document records implementation and bounded verification,
not new benchmark results. Its filename follows the requested documentation
contract; there is one implementation and one dataset-YAML interface.

This acceptance record describes commit 4962e9c. A subsequent compatibility fix
restores `python3 data_unzip.py` with no arguments for explicit raw acquisition,
using config/data_download.yaml, safe extraction and lazy gdown loading. Dataset
YAML preparation aliases remain supported. See the latest STATUS.md and
VAST_RUNTIME.md; the original audit results below are preserved as recorded.

## Acceptance boundary

The repository connects preparation, clean-protocol validation, manifests,
configuration validation, encoders, geometry, unrolled optimization, training,
validation selection, resume, locked-threshold testing, per-sample research
evidence, paired statistics and the twelve paper tables. Both benchmarks use the
same engine. Archived symmetric configurations retain their original loaders and
derived views; they are not relabeled as measurements of the revised mechanism.

| Area | Evidence and practical limit |
|---|---|
| Data engineering | Schema-valid fixtures, real image decoding, pairing, labels, duplicate/leakage policies and clean-report arithmetic are tested. No full dataset was processed during this audit. |
| Encoders | Tiny local adapters/configurations and injected test towers verify interfaces and backward flow. Target pretrained checkpoints were not downloaded or executed here. |
| Geometry | PSD/affine equivalence, analytical/autograd/finite-difference gradients, all unrolled states, constraints, directions and independent numerical reference tests are executable. Finite PGD is approximate. |
| Training | Bounded one-epoch fixtures verify weighted/partial accumulation, optimizer/scheduler, direct sklearn reports, validation-only thresholds, checkpoint/history and resume. |
| Experiments | Immutable catalogs, paired seeds, capacity controls, post-checkpoint families, optional regimes, sensitivity and additional-seed append are tested without benchmark training. |
| Reporting | Sealed fixture evaluations feed normalized evidence; probability metrics, scoped identities, paired statistics, all twelve exports, recovery and tamper checks are tested. |
| Local deployment environment | Production startup fails correctly: Transformers 4.48.3 is below the declared floor and Torch 2.8.0 is CPU-only. No dependencies were installed. |
| Scientific conclusions | New full-data comparisons, GPU performance, reliability calibration and empirical novelty remain unverified. Passing tests does not validate the hypothesis. |

Final executable test counts and skips are recorded in
[task3_full_suite.json](verification/task3_full_suite.json), with console evidence
in [task3_full_suite.txt](verification/task3_full_suite.txt).

## Final executed verification

The final complete discovery executed **566 distinct tests: 561 passed,
5 skipped, zero failures/errors**, in 360.53 seconds including discovery
(352.45 seconds reported by the test runner). Three skips require CUDA; two
require Windows privileges to create test symlinks. None were disabled to obtain
a pass. Python syntax passed for 142 files; all 61 package modules imported;
both canonical configurations validated. All twelve scripts plus the root
preparation alias enforce one YAML argument.

| Executed command/check | Actual outcome |
|---|---|
| `python -B -` full-discovery harness, `torch.set_num_threads(1)`, `unittest.defaultTestLoader.discover('tests')` | 566 tests, 561 pass / 5 skip; per-test JSON and full console log retained. The public equivalent is `python -B -m unittest discover -s tests -v`. |
| `python -B -m unittest discover -s tests -p test_reporting_loading.py -v` | 3 passed, including actual sealed two-example/five-split fixture evidence, logical-source stability and architecture attribution. |
| `python -B -m unittest discover -s tests -p test_dataset_integrity.py -v` | 7 passed, including unchanged-count ID/label tampering. |
| `python -B -m unittest discover -s tests -p test_yaml_entrypoints.py -v` | 4 passed, including import-safe root preparation alias. |
| `python -B scripts/generate_paper_tables.py <temporary schema-valid YAML>` | Successful initial export and reuse; extra argument rejected. All 16 artifacts produced; DOCX contains 12 valid OOXML tables. No measured runs were invented; missing-study consistency is `incomplete`. |
| Synthetic head forward/backward comparison against commit `6d1e17b` | All six class/rank cases exactly equal for logits and parameter gradients. |
| Requirements/import/explicit CPU probe | Imports/CPU probe passed. Production environment correctly reports the Transformers floor and unavailable CUDA; no installation attempted. |

The initial full audit exposed legacy fixtures inheriting new retention/selection
defaults. Those fixtures now reproduce the archived policy; production guards
remain tested. Additional attribution, reporting feedback and dataset-table
regressions were added before the final complete successful run. Tiny training
fixtures use at most one epoch and four examples per split. Test-only towers are
explicit pipeline isolation, not pretrained validation.

## Mathematical and implementation changes

The Task 1/2 objective is preserved. With fixed conditional coefficients, adapted
weights x solve the box-constrained problem

```text
F(x) = omega/2 ||A*x+c||^2
       + 1/2 (x-x0)^T Lambda (x-x0)
       + 1/2 sum_j gamma_j relu(h_j-G_j*x)^2,
lower <= x <= upper,
grad F = omega*A^T(A*x+c) + Lambda*(x-x0)
         - G^T(gamma*relu(h-G*x)).
```

Positive diagonal Lambda makes this fixed inner problem strongly convex. Neural
training remains nonconvex. The metric is `(d/r) U diag(w) U^T + epsilon I`;
the adaptive term has rank at most r and epsilon keeps the full metric positive
definite in exact arithmetic. Production uses affine anchor distances, without
materializing dense d-by-d metrics.

The solver differentiates finite FP32 projected-gradient iterations. Its
Lipschitz bound, step and projections remain attached to autograd. Optional
spectral diagnostics and complete traces are requested explicitly; ordinary
forwards omit them. Finite checks cover every intermediate objective, gradient
and weight, accumulating validity on device before checking the fixed-budget
loop result. This removes repeated host checks inside that loop without accepting
invalid intermediate states.

The implemented anchor-drift budget is `delta=phi*m0`. If every anchor obeys the
budget, the unimodal base-winner margin is at least `(1-2*phi)*m0` for phi<0.5.
This is conditional: preservation is a soft penalty, while positivity and the
trust box are hard constraints. Unimodal argmax preservation is different from
the fused decision under its saved binary threshold. Entropy and disagreement
are confidence proxies, not correctness probabilities. The FP64 SciPy reference
is a numerical solve, not an exact QP oracle. Full derivations and remaining
degeneracy/shortcut risks are in [CORE_SPEC.md](CORE_SPEC.md).

Against commit `6d1e17b`, six tiny cases (2/3/4 classes, rank 8/16, batch 2)
produced exactly equal forward logits and parameter gradients. The finite-
difference regression sums measurements in float64 to avoid cancellation;
the actual inner optimization still executes in FP32.

## Corrected integration defects

- Both production YAMLs now explicitly enable `strict_best`. Strict validation
  improvements select checkpoints; a separate min-delta anchor controls patience.
- Resume validates floating serialized state before pretrained initialization or
  a completed-epoch no-op return. Missing/nonfinite training state fails early.
- Selected-validation evidence stores the selected checkpoint configuration.
  Validation displacement matching accepts legitimate resumed configurations
  while retaining the original scientific budget and checkpoint binding.
- Clean MM-Health preparation reuse verifies input inventory, class/count
  conservation, exclusions, priority and overlap groups.
- Fixed-checkpoint geometric interventions restore and reject changed weights,
  buffers, parameter objects, dtype, trainability, module structure or configuration.
- Training and post-family records carry exact architecture overrides. Reporting
  checks the saved project/evaluation variant, registered overrides, actual model,
  geometry and auxiliary objective. Runtime cache fields are separate from the
  architecture; capacity-control widths use the controller's resolved scalar.
- A physical family-manifest seal is checked before normalization. Provenance
  retains an embedded logical snapshot and `logical_sha256`, excluding only the
  derived statistics family. Reporting does not invalidate its own input hash;
  genuine changes in measured families still change the evidence identity.
- Canonical statistics uses the same normalized backend as the standalone paper
  command. Planning/dry runs do not read result data or publish paper tables.
- Legacy retirement tests use the archived configuration. Production scientific
  checkpoint retention remains enforced and has its own regression.
- The root data helper is import-safe and delegates to the same explicit YAML
  preparation path. Its hard-coded Google Drive download/cwd extraction has
  been removed; the resulting unused gdown requirement is removed as well.

## Configuration and execution families

Canonical paths, epoch budgets and pretrained IDs are production settings; no
temporary smoke settings replace them. Central validation checks dimensions,
rank, prototypes, scalar/coefficient ranges, relation scales, encoder/regime
contracts, registered factors, families and reporting settings before execution.
Training requires strictly positive proximal strength. An explicit inference-only
configuration can use `qp_steps: 0`; training/eval-mode/gradient rules are checked.
Unknown geometry fields and ignored forward keywords fail explicitly.

Current defaults are a seed-42 pilot. `phase: matched` extends the same immutable
catalog to `[7,13,42,44,46]`, retaining completed seed-42 runs. The execution phase
does not alter registered base/configuration bytes. The full initial allocation
is 25 architectures times five seeds: 125 independently trained runs per benchmark.

| Family | Execution and measurement scope |
|---|---|
| Main | Full, six conventional controls and eighteen geometric/reliability controls. Pilot requests 25 seed-42 runs; matched requests all 125. |
| Mechanism | Selects retrained variants from that same catalog, without duplicating existing runs. |
| Frozen | Independently trains projections/heads with both towers frozen; same pilot/matched selection and audited frozen state. Disabled by default. |
| Alternative | Independently trains the pinned DeBERTa-v3-small/SigLIP-base pair with shared 256-dimensional projections. Disabled by default. |
| Interventions | Thirteen declared fixed-checkpoint conditions; no threshold fitting on test and no fallback training. |
| Solver | Fixed-checkpoint budgets `[0,5,10,20,30,50,100]` and a separately identified numerical reference. |
| Sensitivity | Seed-42 OFAT retraining, including beta=0; 27 non-default settings and the shared actual default. Disabled by default. |
| Robustness | Seed-42 input corruptions and matched unimodal-reference groups for selected models. |
| Statistics | Normalizes measured evidence, computes valid paired statistics and exports the combined paper report. |
| Confirmatory | Adds five preregistered training seeds for Full/eight primary contrasts: 45 additional runs, preserving the original 125. Disabled by default. |

Additional seeds are not independent test data. Prior test exposure is recorded;
an independent confirmatory test set is not currently available. No full-data
family was executed during this audit.

Fields with conditional meaning are documented rather than treated as universal
knobs: `margin_tolerance` affects legacy mean-margin preservation; the current
anchor-drift mode uses `drift_budget_fraction`. Scalar trust/proximal/preservation
values are disabled-rule/strength-zero references when confidence rules are used.
`prediction_comparison` belongs to its own comparison entrypoint. Archived
controller settings and suite-local derived CSV views retain their original
reproduction role; the publication target is `outputs/paper_tables/`.

## Normalized artifact contract and tables

Each measured record has

```text
ExperimentKey(dataset, method, encoder_regime, mechanism_version, seed, split,
              checkpoint_sha256, intervention, solver_budget, protocol_sha256)
```

The evidence record carries full-precision metrics, per-sample predictions,
diagnostics and configuration/source/checkpoint/threshold/data provenance.
Checkpoint SHA256 is streamed and reused across conditions; no model/pickle is
loaded by paper reporting. The loader verifies sealed research inventories and
recomputes metrics from saved probabilities. Historical symmetric measurements
are excluded from the canonical revised-study report by default.

| Table | Measured source and definition |
|---|---|
| T1 | Actual prepared manifests and integrity/cleaning reports; protocol input counts are separate from retained counts. Limited fixtures never acquire invented original counts. |
| T2 | MiRAGeNews split Accuracy/Fake-F1; measured seed aggregates and separately attributed published rows. |
| T3 | Independently trained MM-Health Accuracy/Macro-F1/AUC/class F1 and completed-seed count. |
| T4 | Actual FT/frozen/alternative outcomes and measured parameter counts. |
| T5 | Independently retrained factors, with effective enabled/disabled mechanisms. |
| T6 | Paired base/adapted Accuracy/Macro-F1, CC/CW/WC/WW and net gain; SD of actual paired differences. |
| T7 | Fixed-checkpoint intervention outcomes and measured changes in intended tensors/predictions. |
| T8 | Explicit seed-42 generator-specific Macro-F1/Fake Recall, worst generator and gap. |
| S1 | Matched training-seed differences, sample SD, t interval, dz, p, Holm adjustment and wins. Incomplete cohorts have no inferential statistics. |
| S2 | Actual objectives/reductions, residuals, hard feasibility, budgets, reference gaps and hardware measurements where present. |
| S3 | Actual seed-42 sensitivity configurations, beta=0 and the shared default reference. |
| S4 | Modality displacement, actual classifier margins, soft violations, hard feasibility, argmax changes and reliability strata. |

OOD aggregation first averages the four OOD domain metrics within each seed,
then computes mean and sample SD (ddof=1) across seeds. Domain rows are not extra
training replications. ROC-AUC and PR curves use probabilities; PR-AUC is
trapezoidal and average precision is separately named. Confusion-derived metrics
use the declared zero-division rule. Calculations retain full precision, with
rounding restricted to rendered tables.

Cross-table equalities require identical dataset, regime, mechanism, seed roster,
checkpoint identities, protocol and aggregation. Different scopes are skipped
explicitly. Missing experiments, insufficient seeds, missing class support or
undefined effects remain unavailable/incomplete rather than numerical zeros.

The output directory, source YAMLs, seed roster, tolerances, formatting and
completion policy come from `paper_reporting`. Exports are:

```text
outputs/paper_tables/
  Table_01.csv ... Table_08.csv
  Table_S1.csv ... Table_S4.csv
  tables.tex
  tables.docx
  consistency_report.json
  provenance.json
```

Word/LaTeX use academic three-line tables and Mean ± sample SD where defined.
CSV retains numerical/provenance columns. Publication uses an owned-file
transaction, checksum validation and preserved previous revisions. Unowned output
files are never overwritten. A forced process kill can leave an exclusive lock;
resolve that lock only after verifying no exporter is active. The transaction
then recovers or rejects changed artifacts.

Published rows in `config/published_references.yaml` are transcribed from the
[authors' MiRAGeNews paper, Table 1](https://www.cis.upenn.edu/~ccb/publications/miragenews.pdf).
Their reported OOD aggregate is preserved as published; rounded domain scores are
not used to invent a replacement mean or seed SD. The independent
`config/research_objectives.yaml` contains development references only and is not
imported by training, selection, evaluation, statistics or empirical table code.

## Measured local runtime and compatibility

The reproducible measurement scope is synthetic CPU geometry only: FP32, one CPU
thread, batch 4, dimension 256, rank 16, two classes, three prototypes, ten PGD
steps; five warmups and twenty measured batches. It excludes pretrained encoders,
DataLoader work, transfers and training.

| Measurement | Actual result |
|---|---:|
| Task 2 head latency | 5.391 ± 0.327 ms/batch |
| Task 3 head latency | 5.505 ± 0.518 ms/batch |
| Task 3 synthetic head throughput | 726.6 samples/s |
| SafeLoader parse | 57.999 ms mean over 20 repetitions |
| CSafeLoader parse | 9.278 ms mean over 20 repetitions |
| CUDA peak memory / GPU throughput | Unavailable: CPU-only local Torch |

These small CPU timings do not establish a geometry speedup or GPU performance.
See [task3_runtime_profile.json](verification/task3_runtime_profile.json) for
hardware, precision, dispersions and exact forward/gradient parity. See
[task3_environment.json](verification/task3_environment.json) for imports,
syntax/configuration checks and actual deployment blockers. Requirements drop
the unused gdown dependency; the new exports use standard-library OOXML rather
than adding a Word dependency. No installation, new environment or large download
occurred.

## End-to-end commands

Run commands separately from the repository root. The production scripts accept
one YAML argument. Commands that train full benchmarks below are server
instructions; they were not executed locally. Their dispatch/configuration is
covered by the regression suite. Use the existing Vast Python/CUDA container.

1. Inspect the existing environment, then prepare the desired dataset on Vast:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/check_env.py config/mm_health.yaml
```

```bash
python scripts/prepare_data.py config/mm_health.yaml
```

Preparation is not repeated when completed manifests already match the protocol.
Install/update requirements once only if the environment check identifies an
actual incompatibility; training never installs packages.

2. Validate both canonical configuration contracts without models/data scans:

```bash
python -c "import sys; sys.path.insert(0,'src'); from bmrga.utils.config import read_config; [read_config(p) for p in ('config/mirage_news.yaml','config/mm_health.yaml')]; print('Configuration validation: PASS')"
```

For a data-free experiment validation, set
`experiments.scientific.action: validate` in the desired YAML and run its normal
`scripts/run.py` command. Restore `action: execute` before launching the suite.

3. Run the complete tests, or the single connected local fixture smoke:

```bash
python -B -m unittest discover -s tests -v
```

```bash
python -B -m unittest discover -s tests -p test_pipeline_integration.py -v
```

The connected fixture performs raw preparation, one training epoch, a no-op resume
and five short test-split passes, with two examples per split and test-only
towers. It is not target pretrained validation or a scientific result.

4. With default `phase: pilot`, execute the seed-42 research suite:

```bash
python scripts/run.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

5. For fixed-checkpoint interventions or solver sweeps separately:

```bash
python scripts/evaluate_interventions.py config/mirage_news.yaml
```

```bash
python scripts/evaluate_solver.py config/mirage_news.yaml
```

Replace only the YAML with `config/mm_health.yaml` for its independent study.
Missing checkpoints are explicit blocked states; these scripts do not train.

6. To extend matched seeds, change `experiments.scientific.phase` to `matched`
in the same dataset YAML, retaining the registered seed list. Run the same
`scripts/run.py` command; verified pilot results are reused. For interrupted
training use `experiments.scientific.action: resume`, preserving scientific
settings and generated configurations.

7. For frozen, alternative or sensitivity studies, enable the corresponding
`experiments.scientific.families.<name>.enabled` field and rerun the same command.
Phase selects pilot/matched seeds for frozen and alternative; sensitivity remains
seed 42. Enable `confirmatory` only for the declared additional-seed replication.
Changing family enable flags or execution phase is different from changing a
registered architecture, source version or scientific budget.

8. The final statistics stage exports paper tables automatically. Refresh them
and validate cross-table consistency independently with:

```bash
python scripts/generate_paper_tables.py config/mirage_news.yaml
```

Both canonical YAMLs name the same two `paper_reporting.source_configs`. Inspect
`consistency_report.json`. A partial report is explicitly incomplete; set
`paper_reporting.require_complete: true` only when all required measurements are
available and a complete report is expected. The standalone consistency-test
logic can be checked without benchmark data:

```bash
python -B -m unittest discover -s tests -p test_table_consistency.py -v
```

Scientific runs retain best/last checkpoints and validation evidence. At the
previously observed roughly 3.3-GB checkpoint size, 25 pilot pairs would require
roughly 166 GB; 125 pairs roughly 830 GB, before optional studies. These are disk
planning estimates, not this audit's measured checkpoint sizes. Provision storage
before full execution. Exact source/runtime/data compatibility is required for
optimizer resume. New scientific code requires a fresh registered namespace;
do not mix old completed seeds with newly changed code.

## Files changed

Every Task 3 source/configuration/test/document change is listed below. Existing
user research outputs and the user-owned deletion of `outputs/.gitkeep` are
outside this change.

| Modified file | Purpose |
|---|---|
| `README.md` | Current pilot, shared workflow, retained evidence and normalized report entrypoint. |
| `data_unzip.py` | Import-safe one-YAML compatibility alias for existing preparation; remove implicit download/cwd extraction. |
| `requirements.txt` | Remove the downloader dependency after removing its only production consumer. |
| `config/mirage_news.yaml` | Explicit strict selection, pilot/matched execution, expected seed cohort and paper reporting. |
| `config/mm_health.yaml` | Same generic execution/report contract with the existing MM clean protocol. |
| `docs/CORE_SPEC.md` | Current objective, gradient, PSD/convexity assumptions, margin bound and numerical limits. |
| `docs/DATA_CONTRACT.md` | Clean-report reuse invariants and original/retained dataset-table attribution. |
| `docs/ABLATIONS.md` | Exact retrained controls, fixed-checkpoint interventions and historical boundary. |
| `docs/EXPERIMENTS.md` | Commands, families, phase transition, resume, retention and reporting. |
| `docs/EVALUATION_PROTOCOL.md` | Validation lock, evidence attribution, metrics and paired aggregation. |
| `docs/SCIENTIFIC_FRAMEWORK.md` | Current normalized backend and pilot semantics over the retained framework. |
| `docs/STATUS.md` | Final engineering verification and remaining deployment/scientific gates. |
| `docs/VAST_RUNTIME.md` | Correct pilot/matched/retention defaults and raw-data helper behavior. |
| `src/bmrga/data/cleaning.py` | Recheck clean preparation arithmetic, inventory and priority before reuse. |
| `src/bmrga/engine/calibration.py` | Bind a resumed Full reference to its selected configuration. |
| `src/bmrga/engine/checkpoint.py` | Reject nonfinite serialized state and retain selected configuration. |
| `src/bmrga/engine/evaluation.py` | Explicit study/mechanism attribution. |
| `src/bmrga/engine/interventions.py` | Guard and restore geometric head state. |
| `src/bmrga/engine/research.py` | Apply the state guard to actual condition execution. |
| `src/bmrga/engine/runner.py` | Central training validation and early checkpoint numerical checks. |
| `src/bmrga/experiments/scientific.py` | Pilot/matched execution, post-family overrides and normalized final export. |
| `src/bmrga/experiments/seed_statistics.py` | Suppress invalid inference for incomplete declared paired cohorts. |
| `src/bmrga/models/geometry.py` | Inference-only zero steps, on-demand spectra and device-accumulated finite checks. |
| `src/bmrga/models/network.py` | Validate before backbone construction and reject ignored forward options. |
| `src/bmrga/utils/config.py` | Central contracts, safe C YAML parsing, regimes and paper declarations. |
| `tests/test_checkpoint_retention.py` | Archived retirement fixtures and explicit scientific-retention protection. |
| `tests/test_displacement_calibration.py` | Selected-configuration resume reference regression. |
| `tests/test_scientific_orchestration.py` | Phase selection/byte invariance, report dispatch, planning and post metadata. |
| `tests/test_selective_retention_integration.py` | Preserve faithful historical controller/retirement tests. |
| `tests/test_test_only_csv.py` | Separate archived CSV policy from current research retention. |
| `tests/test_training_engine.py` | Single-run auxiliary objective and strict-history assertions. |
| `tests/test_yaml_entrypoints.py` | Include the root compatibility entrypoint and safe import/explicit dispatch. |

| New file | Purpose |
|---|---|
| `config/published_references.yaml` | Externally attributed author-reported MiRAGeNews reference rows. |
| `config/research_objectives.yaml` | Isolated development references; no empirical runtime consumer. |
| `scripts/generate_paper_tables.py` | One-YAML normalized report entrypoint. |
| `src/bmrga/reporting/__init__.py` | One experiment identity/evidence model and loader API. |
| `src/bmrga/reporting/loading.py` | Read, bind and normalize actual sealed study evidence. |
| `src/bmrga/reporting/statistics.py` | Probability/CM metrics, within-seed aggregation and valid paired inference. |
| `src/bmrga/reporting/tables.py` | Build all twelve tables from attributed evidence. |
| `src/bmrga/reporting/validation.py` | Source and scope-aware cross-table consistency checks. |
| `src/bmrga/reporting/export.py` | Full-precision CSV, academic Word/LaTeX, safe revisions and provenance. |
| `tests/test_capacity_matching.py` | Genuine matched-head forward/backward and measured capacity. |
| `tests/test_checkpoint_integrity.py` | Nonfinite/required-state and selected-evidence integrity. |
| `tests/test_dataset_integrity.py` | Cleaning count/class/inventory conservation. |
| `tests/test_experiment_resume.py` | History/state continuity without extra training epochs. |
| `tests/test_geometry_gradients.py` | Cross-modal finite differences through unrolled FP32 adaptation. |
| `tests/test_geometry_psd.py` | PSD/affine equivalence under degenerate bases. |
| `tests/test_interventions.py` | Restore/reject mutated head parameters, buffers and configuration. |
| `tests/test_margin_preservation.py` | Conditional margin certificate and soft-vs-hard counterexample. |
| `tests/test_reporting_exports.py` | All exports, valid OOXML, attribution, tamper and recovery. |
| `tests/test_reporting_loading.py` | Real fixture evidence, variant binding and logical-source stability. |
| `tests/test_solver.py` | Solver/configuration contracts, intermediate finite checks and optional diagnostics. |
| `tests/test_statistics.py` | Correct seed aggregation, probability metrics and incomplete inference. |
| `tests/test_table_consistency.py` | Required equalities, mismatched-scope skips and attribution checks. |
| `tests/test_threshold_lock.py` | Locked decisions and validation-only matching boundaries. |
| `docs/RESEARCH_UPDATE_V2.md` | This acceptance report. |
| `docs/verification/task3_full_suite.txt` | Actual final full-suite console evidence. |
| `docs/verification/task3_full_suite.json` | Per-test outcomes, timings and skip reasons. |
| `docs/verification/task3_environment.json` | Actual local dependency, import, syntax and CPU hardware checks. |
| `docs/verification/task3_runtime_profile.json` | Measured CPU timings and exact numerical parity. |
| `docs/verification/task3_paper_cli.json` | Actual public report command, 16 outputs and incomplete-study behavior. |

## Remaining research and deployment work

Use a compatible existing CUDA container, run `check_env.py`, then validate the
actual pinned encoders with a bounded batch before full studies. Measure real
CUDA/BF16 execution, FP32 solver behavior, peak VRAM, worker allocation and
throughput on the target server. CPU fixture success does not certify Blackwell
deployment or all Transformers releases within the declared range.

Execute the preregistered full-data pilot and matched seeds independently for
both benchmarks. Complete optional backbone/sensitivity studies for their tables;
inspect actual stationarity, preservation violations, confidence strata, harmful
transitions and same-checkpoint effects. A lower score than Static or conditional
gating is a research outcome, not a reason to alter evaluation.

MiRAGeNews retains official membership with documented reused photos/pairs;
MM-Health retains the explicitly separate restricted clean protocol. This audit
does not prove semantic/near-duplicate leakage absence or pretraining independence.
The historical MiRAGeNews forensic report directory is absent from this checkout;
recover its retained evidence or repeat that raw audit before publication claims.
Equal parameter counts do not imply equal effective capacity/compute, soft
preservation does not guarantee an unchanged decision, and a learned relational
operator may still encode a conditional classifier shortcut. These scientific
risks require the actual comparisons; software verification alone cannot settle
them.
