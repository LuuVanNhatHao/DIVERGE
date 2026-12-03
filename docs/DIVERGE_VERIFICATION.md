# DIVERGE implementation and verification record

## Registered numerical-source continuation, 2026-12-03

Modified production files: `experiments/source_execution.py` implements confined
local Git code snapshots, independent source hashing, immutable-cache checks,
scientific/source registration comparison, isolated numerical execution and a
mandatory report handoff consumed after child exit. `experiments/diverge.py`
routes explicitly configured plan/pilot/execute actions through that lifecycle;
summarize and cleanup retain their read-only historical paths.
`utils/diverge_config.py` validates the optional operational execution block.
Both main YAMLs pin numerical commit `636fe17` and configure cache/audit paths;
all seeds, data, model, loss, solver, thresholds, stages and retention settings
are unchanged. The actual loaded numerical source remains the pilot's source,
not a new implementation relabeled under an old hash.

`tests/test_source_execution.py` verifies Git/cache identity, tamper rejection,
source/config/seal guards, the actual pinned plan subprocess and source/data-root
separation. Its actual historical-controller loop test isolates only numerical,
data and retirement boundaries: it observes six reuse events and 39 new
train/evaluate/commit/retire events, then invokes the real current reporter.
No measured completion receipts or metrics are fabricated; its output correctly
contains zero measured runs and twelve pending tables. The existing cleanup
controller test disables delegation to keep its original unit scope. The real
production mixed-seed/capacity/retention-roster check also runs.

Actual final result: **7/7 passed**, zero failures/errors/skips, 97.971 seconds;
all 101 production Python files parse. Zero training epochs, pretrained downloads
or benchmark samples. Exact command, package versions, actual source/log hashes
and limits are in `verification/diverge_source_execution.json`; successful output
is in its `.txt`. The final source stayed unchanged during verification.

Development caught excessive memory from a nested reporter subprocess on local
Windows and an invalid raw-directory path in an MM-Health fixture. The lifecycle
now releases the numerical process first, and the fixture obeys existing source
path guards; no dependency was installed or data guard relaxed. Interrupted
verification attempts were not counted as completed tests. Their owned temporary
trees were verified and removed. Numerical CUDA/worker behavior and actual
remote-run replay require Vast verification; they are not implied by controller
fixtures or source equivalence. No objective/model/engine/checkpoint code changed.

## Completed-pilot report role repair, 2026-12-01

The supplied real log reaches six completed comparisons and checkpoint
retirement before failing inside `diagnostic_seed_records`. The ordinary
cross-store validator already recognized declared label-free budget diagnostics;
the per-seed builder still had a blanket diagnostic flag prohibition. Both now
use `validate_test_prediction_roles` in `reporting/diverge_validation.py`.
It distinguishes registered validation-fit post-geometry score controls from
oracles, binds raw condition/role/audit/reference, and rejects actual oracle
conditions regardless of their flag or presence in other splits. Independent
NumPy budget/score reconstruction remains separate and still runs first in the
exporter. `reporting/diverge_records.py` preserves explicit diagnostic roles in
supporting CSV rows instead of promoting them to ordinary model predictions.

Tests: `test_diverge_records.py` checks accepted declarations, input/native-metric
preservation, missing audit, changed role/raw source/reference and one-split
false-flag oracle rejection. `test_diverge_reporting.py` includes all three
budget conditions in the nonempty twelve-builder/renderer matrix, retaining
outside-tolerance cases without a matching-success claim. The independent
two-row reconstruction check in `test_evidence_controls.py` also exercises the
shared role classifier on actual budget-function output. The pending immutable
export check verifies the real serializer without loading models or training.
Actual result: **9/9 passed**, zero failures/errors/skips, 120.229 seconds;
all 100 production Python files parse. Exact command and source/log hashes are in
`verification/diverge_report_roles.{json,txt}`. All cases are explicitly synthetic
test fixtures, at most four records per split, and are removed after verification.

The remote six-run stores are not available locally for complete replay. No
production numerical code, data, YAML, training output or checkpoint is edited.
This patch changes the reporter's executable hash: original training provenance
remains intact, and historical stores can be re-exported without checkpoints.
The strict numerical source guards remain unchanged; report repair does not
authorize appending new-source training to an old-source registration.

## Pilot diagnostic source/identity repair

The supplied traceback reaches `roadmap._validation_diagnostic` through the Full
pilot gate, then fails in the new evidence-budget binding because its identity
lacks `source_sha256`. Ordinary evaluation used a complete identity and passed
the previous tests; the actual pilot boundary had not been exercised directly.

Production changes: `experiments/roadmap.py` propagates the selected-stage
source, configured mechanism and evidence status; compares checkpoint and stage
sources before constructing encoders; and rejects a missing selected-stage source.
`engine/diverge_diagnostics.py` centralizes the required evidence binding;
`engine/discriminative_diagnostics.py` invokes it before any data/model work.
No generated source, invented default, provenance bypass, objective or training
budget change is used.

`tests/test_evidence_controls.py` now executes all three real pilot diagnostics
(oracle/base, reliability/evidence, utility/evidence), with tiny saved model
states and two decoded/tokenized validation examples, real geometry and output
serialization. Only encoders/processors are injected. It verifies configured
identity/source, all three evidence references, cached reuse without model load,
source mismatch rejection and missing identity rejection before any artifacts.
The four existing independent evidence-control checks also ran.

Actual outcome: **6/6 passed**, no failures/errors/skips, 5.982 seconds;
zero training epochs, real-data processing or pretrained downloads. All 100
production Python files parse. Commands, actual source/log hashes, local package
versions and limits are in `verification/diverge_pilot_provenance.json`; the
successful unittest output is in its `.txt`. Pretrained GPU behavior and empirical
utility remain unverified. Preserve the interrupted real base checkpoint under
its original source as described in the runbook; it is not relabeled as a new
source's checkpoint.

## Mixed-seed retention startup fix, 2026-11-30

The user-supplied Vast trace fails in `CheckpointRetirement.__init__` before
training. The previous focused suite exercised mixed-seed planning and
single-seed cleanup separately, missing the production combination. This update
uses `seeds_for_variant` in retention and binds run IDs to their actual
variant/seed fields. Checkpoint eligibility, dependency protection, hash checks
and deletion order are unchanged.

Modified files: `experiments/diverge_retention.py` fixes the roster contract;
`tests/test_diverge_protocol.py` passes both real 45-run and archived 145-run
plans to the real cleanup constructor for both datasets;
`tests/test_diverge_retention.py` covers mixed/legacy inventories and rejects
missing/extra/duplicate pairs, inconsistent identities and unknown dependencies.
The existing two-record retirement tests also ran. Actual result: **12/12
passed**, 11.882 seconds, no failures/errors/skips, training epochs, datasets or
pretrained encoders. All 100 production Python files parse. Exact commands,
source/log hashes and local package limitations are recorded in
`verification/diverge_retention_seed_policy.json`; the successful test output is
in its `.txt`. A post-test wrapper used an invalid encoding alias initially;
the separate corrected syntax audit passed without repeating the tests.

The Vast invocation also wrote an old-source protocol before failing. The
runbook preserves that directory with a one-time rename; no provenance guard is
relaxed and no dataset/result/weight is deleted. Native GPU execution of this
fix and scientific utility remain unverified.

## Controlled protocol update, 2026-11-30

Final focused result: **33/33 checks passed**, no failures/errors/skips,
176.387 seconds. One separate final integration test passed in 20.346 seconds:
one CPU epoch, four train/two validation/two per named test split, injected
encoders/processors only. Resume performs no additional epoch. Exact engine
and model hashes are preserved in the machine-readable record. Report fields
changed afterwards and are covered by the 33-check run. Final cleanup changed
only inserted runner line endings, with identical compiled Python code objects;
current imports/syntax were checked again. Engine/model logic is unchanged.
No broad historical regression suite was
rerun, no packages were installed and no pretrained checkpoints were downloaded.

Final source: `e11c2037f4f22fccbb38cc60d8614f2de61f94c11db66f501871b4292a277590`.
Focused-check source: `81d554363dd9f993bf8baefa3e78afa3c6c51aee57b94f0c8f034b5c27ec5a49`.
Commands, actual outcomes, module hashes, limits and unverified dependencies:
`verification/diverge_controlled_protocol.json`,
`verification/diverge_controlled_protocol.txt`, and
`verification/diverge_controlled_integration.{json,txt}`.

Production changes and verification:

| Files | Purpose | Evidence |
|---|---|---|
| engine/displacement.py, runner.py, checkpoint.py | Pre-joint scalar fit; RNG/mode restoration; epoch scale/receipt lifecycle; committed resume | Actual tiny geometry forward/backward, RNG equality, checkpoint payload and resume/tamper tests |
| engine/curriculum.py, evaluation.py | Persist/reuse validation budget references; retain training lifecycle/runtime metadata after weight retirement | Tiny end-to-end evaluation on all five named test splits; cached reference binding |
| engine/diverge_diagnostics.py, discriminative_diagnostics.py | Three labeled post-geometry evidence magnitude controls, validation fitting and actual test displacement audits | Independent linear closed forms, label permutation invariance, source/seed/test-refit guards, pipeline |
| reporting/diverge_validation.py | Reconstruct score transforms/validation magnitudes using NumPy; reject oracle conditions in test | Numerical checks, modified-output rejection and forged-oracle rejection |
| engine/metrics.py | Mean correctness probability, signed bias, incorrect support, error AP | Independent bin/hand-calculated AP/one-class cases |
| experiments/diverge.py, utils/diverge_config.py | Explicit mixed seed plan and same-seed dependency closure | 45 runs/benchmark, six pilot runs, only four five-seed variants; archived 145-run behavior |
| reporting modules | Scope-aware metadata, budget audit, exploratory single-seed labels, no cross-cohort ranking emphasis | Twelve builders, missing-cohort checks, immutable export, per-seed and retention tests |
| config/diverge_*.yaml, config/archive/diverge_*_matching.yaml | New controlled namespace and preserved historical matching protocol | Strict config import/plan checks; production data/geometry/loss settings retained |

The integration test originally caught a missing budget reference in the
validation cache. A later check exposed the historical blanket interpretation of
all diagnostic flags as oracles. The corrected code preserves the budget
reference and admits only registered, verified label-free score diagnostics;
actual oracle names are rejected before other test-store processing. Local
development iterations each used at most one tiny CPU epoch; no real-data/GPU
training was performed. Failed iterations are described in the JSON record;
only final successful verification logs are retained.

Scientific limitations: validation-only matching does not certify equal OOD
displacement; a scalar cannot necessarily match two modality means. Initial
failures and zero budgets are not hidden. Native GPU behavior, pretrained
compatibility in the deployment environment, stable model selection and all
scientific advantages require actual experiments. CAR/JDE/objective/solver
coefficients are unchanged. Software success is not empirical acceptance.

## Numerical/observability update, 2026-11-30

Source SHA256: `7297c2d9bbf18e0da6580dde1dd0aa525f5d71d2e7e5953f3f3b048b86c3964d`.
The source stayed unchanged throughout the final focused run. Actual outcome:
**25 tests passed, zero failures/errors/skips**, 237.361 seconds (249.583 seconds
including startup). Only one training epoch was executed: four fixture train
samples, two validation and two per named test split. Tiny injected encoders are
test-only; no pretrained model/download or real-dataset training/evaluation ran.

Changed production files and purposes:

- `models/discriminative.py` and `utils/discriminative_config.py`: explicit
  per-sample sufficient-decrease steps and strict YAML policy validation. The
  conditional objective/analytic-gradient ASTs are identical to the parent.
- `engine/diverge_diagnostics.py`, `engine/discriminative_diagnostics.py` and
  `reporting/diverge_validation.py`: actual per-iteration step/reduction/curvature
  stores, version-2 roster, independent NumPy policy/update/Armijo verification;
  version-1 historical stores remain readable.
- `reporting/diverge_records.py`, `diverge_tables.py`, `diverge_loading.py` and
  `diverge.py`: per-seed interventions/solver records, optional continuous metrics,
  raw seed vectors, source/parent-bound stage validation selections and counters,
  populated role/checkpoint metadata, distinct pending counts and report index.
- Both main DIVERGE YAMLs: new policy, identity and fresh output namespaces.
  Archived Lipschitz YAMLs preserve original resolved scientific settings; only
  operational report-source paths change. Data/model, losses, budgets, seeds,
  validation threshold and patience are unchanged. Relevant docs/tests updated.

The exact executable command, package versions, source/log hashes, dependency
audit and user-report checksums are in `verification/diverge_numerical_update.json`;
full output is in its `.txt`. The command loads `test_diverge_solver`,
`test_diverge_records`, `test_discriminative_core`, `test_diverge_compatibility`,
the registry/capacity check, both integration checks, three retention checks
and the nonempty twelve-builder check. It was executed with offline HF settings,
bytecode disabled and PYTHONPATH including src/tests.

All updated solver gradients, traces, constraints, batch independence, zero-step/
zero-radius behavior and legacy bitwise outputs passed. Two development test
fixtures were corrected (differentiable initial leaf; tamper an update instead
of iteration zero); neither correction modified the objective. On the two-case
synthetic stiff-axis problem, maximum ten-step gap was 0.1621522136 for global
Lipschitz steps versus 1.11e-16 for backtracking; maximum residual was about .450
versus 9.57e-9. This illustrates a numerical failure mode, not benchmark utility.

The one-epoch check passed optimizer/scheduler/CAR updates, terminal resume,
validation threshold restore, direct sklearn reports for validation/five test
splits, diagnostic serialization, independent trajectory verification and oracle
test rejection. Required numerical references remain residual-qualified per case;
no tolerance was relaxed to force coverage. Seven of ten synthetic pipeline
references qualified; three remain explicitly pending. This is separate from
the original real pilot's 76/80 coverage. Retention still preserves pending
dependencies, retires only verified weights and cleans old-source completions
without loading models. Temporary fixture trees were removed by their owners.

No production dependency was added or installed. Local metadata satisfies 15 of
17 requirement ranges; Transformers 4.48.3 is below 4.49 and gdown is unavailable.
This environment validates CPU numerics and injected encoders, not the configured
pretrained encoders. Actual Vast backtracking latency/VRAM, real utility, CAR
calibration and full cohorts remain unverified. Old pilot negative results and
unqualified references remain in `research_evidence_report.md`. Neither passing
tests nor synthetic convergence establishes research readiness.

## Retention update, 2026-11-30

Changed files: `experiments/diverge_retention.py` implements output/stage/hash
verification, dependency protection, sealed deletion intent and recovery;
`experiments/diverge.py` commits before automatic cleanup and routes cleanup-only
actions; `engine/curriculum.py` recognizes verified retired results;
`utils/diverge_config.py` validates the explicit policy; both DIVERGE YAMLs enable
it; `reporting/diverge_loading.py` fully verifies unmeasured fixtures before
excluding them. Model objectives, encoders, training numerics and budgets are
unchanged. README, protocol, runbook and status describe the new behavior.

Executed command (Windows PYTHONPATH included src and tests):

```text
python -X utf8 -B -m unittest -v test_diverge_retention test_diverge_protocol test_checkpoint_retention test_diverge_reporting test_diverge_integration.DivergeIntegrationTests.test_twelve_pending_schemas_and_immutable_export
```

Actual outcome: 50 tests, 49 passed, one Windows symlink-privilege skip, zero
failures/errors; 129.107 seconds. Ten dedicated retention cases cover completed
and incomplete runs, last/stage/CAR cleanup, dependency release, immutable CSVs,
corrupt/missing diagnostics and receipts, escaped paths, interrupted unlink,
no-retraining reuse, old-source cleanup without weight loading, early schema
rejection and commit-before-cleanup controller ordering. Other focused cases
cover old retention safety, protocol/loss/adapter contracts and report reuse.
All use private tiny fixtures; no training epochs or real benchmark execution.

`verification/diverge_retention_final.json` records actual source/log hashes and
the unchanged numerical files/training-function ASTs. Platform verification was
local Windows, not a measured Linux/Vast disk-throughput experiment. Old-source
model resume remains strict; cleanup-only does not constitute model migration.

The following record preserves the original integration release and its hashes.

Date: 2026-11-29 (Asia/Saigon). This is software verification and provenance,
not benchmark performance. The authoritative guide is unchanged. Historical
checkpoints, configurations and measured CSVs are not migrated by changing
their labels or disabling executable-source checks.

## Work package A: reconcile and preserve

Files: `repository_audit.md`, `implementation_traceability.md`,
`migration_decisions.md`, `diverge_gap_matrix.json`, `diverge_run_plan.json`,
the new `config/diverge_*.yaml` declarations and the preserved guide.

The audited ZIP has SHA256
`87983aece497d6688653d4c5214a3f0dd688a9cddcaad2c3f5fc5123f2006898`.
Its 236 files equal Git baseline cc84716; the three extra Git entries are
existing `.gitkeep` markers. A separate Git archive preserves that checkout.
`verification/diverge_archive_reconciliation.json` contains the comparison.
The four historical top-level result CSVs and two canonical dataset YAMLs
retain their original hashes. The user's existing `outputs/.gitkeep` deletion
is left alone. There are no attributable current DGO checkpoints/receipts here.

Executed checks include `git diff --check`, Git/ZIP byte comparisons, complete
Python AST parsing and package imports. The static inventory is in
`verification/diverge_static_environment.json`. The acquisition helper's
existing optional YAML/default-download behavior is preserved separately from
the twelve benchmark entrypoints, each of which accepts one YAML.

## Work package B: mathematical core and independent controls

Files: `models/evidence.py`, `models/discriminative.py`, `models/network.py`,
`models/fusion.py`, `utils/discriminative_config.py`, `utils/config.py`,
`utils/optimization.py`, and their dedicated tests. Existing metric primitives,
CAR/JDE MLPs, finite PGD and exact Full output are extended, not reimplemented.

Verification command included:

```text
python -X utf8 -B -m unittest -v test_discriminative_core test_diverge_protocol
```

Targeted invocations used `PYTHONPATH=src;tests` on Windows; the portable full
discovery command below needs no such adjustment. Checks cover C=2/3/4,
r=8/16, p=2/4, dense PSD distances, analytic Jacobians and gradients, finite
differences through the unroll, conditional Hessian, feasibility, zero radius,
ties, large finite inputs, batch independence and both adaptation directions.
The fixed-representation ranking-change example uses oracle-guided synthetic
evidence and establishes capacity only, not learned empirical utility.

The independent FP64 reference is L-BFGS-B on frozen coefficients, qualified by
unit projected residual. It is not an exact-QP certificate. The two-case
mathematical fixture gave max objective gaps after 100 PGD steps of
3.14285218e-7 (p=2) and 0.102994741 (p=4), with reference residuals about
3.24e-10 and 4.12e-9. Conservative finite-budget convergence is a real limitation.
Reference failure remains explicit; tests do not require a false convergence
guarantee. Reporting independently checks saved objectives, residuals,
constraints, PGD updates and FP64 reference weights using NumPy.

The one-epoch synthetic pipeline independently qualified seven of ten sampled
test reference cases at unit-residual tolerance 1e-6. Three remain unqualified
and are reported pending, with all ten denominator cases retained. Software
tests verify that this incomplete coverage cannot become a blanket numerical
PASS. They do not force reference convergence or suppress the failed cases.

Compatibility verification compares eight original discriminative modes at
both powers against the archived baseline: 16 state/output cases are bitwise
equal. New direct-logit initialization also preserves shared Full parameters.
The functional direct readout adds four binary parameters (100,712 versus
100,708 JDE/CAR head parameters); there is no inert capacity padding.

Pending: real learned geometry utility, numerical distributions on real
checkpoints and binary gating/score-modulation identifiability.

## Work package C: roles, CAR selection, training and runtime

Files: `data/loader.py`, `data/degradation.py`, `models/encoders.py`,
`engine/curriculum.py`, `runner.py`, `checkpoint.py`, `correctness_selection.py`,
`correctness.py`, `discriminative_loss.py`, `displacement.py`, `evaluation.py`,
`workflow.py` and the new YAMLs. No production synthetic-encoder mode exists.

The single-epoch integration uses four train records (two fit/two CAR), two
validation and two in each of five tests. Only processors/encoders are injected.
Actual loading, labels/IDs, DGO, backward, optimizer, scheduler, separate CAR
pass, validation thresholding, checkpoint and terminal resume execute. It checks
two total optimizer updates, one scheduler update, one CAR update, one history
epoch, checkpoint threshold restoration, direct sklearn reports and the test
oracle guard. The entire multi-stage training schedule is not trained locally.

Independent CAR selection/handoff tests verify a model-only composition bound
to frozen-base/JDE/source hashes. Resumable optimizer checkpoints are kept
separate. Loss-path tests verify joint-base and unimodal coefficients and actual
direct-readout gradients. Frozen tiny RoBERTa/ViT modules from configuration
verify schema/pooling and projection gradients; these are random weights, not
pretrained validation. Inactive modalities do not load/preprocess their tower;
corrupting an absent modality is an explicitly logged identity.

The actual raw-data audit decoded four examples per split: 28 MiRAGeNews and
12 Health images. Named Parquet footers match official counts. Sampled Health
original paths resolve and decode. All first-four raw labels were 1, so this
audit does not independently cover both source classes. It did not parse the
whole Health JSON or change data. Full manifest/cleaning/role artifacts remain
unavailable here. See `verification/diverge_real_schema_audit.json`.

The local build is Torch 2.8.0+cpu, Transformers 4.48.3; `gdown` is absent.
Production preflight correctly rejects that environment: Transformers >=4.49
and the declared acquisition package are required, and production YAML requires
CUDA. No package was installed and no model downloaded. SentencePiece/protobuf
roundtrip probes passed. Real pretrained execution, CUDA/BF16, native Blackwell
kernel support and peak VRAM require the actual server checks. Mocked peak
bookkeeping tests are not GPU measurements.

## Work package D: complete experimental inventory

Files: `experiments/diverge.py`, `experiments/benchmark.py`,
`experiments/roadmap.py`, `utils/diverge_config.py`, both new benchmark YAMLs,
`engine/diverge_diagnostics.py`, `discriminative_diagnostics.py`, and tests.

The registry contains 29 independently trained settings x five seeds per
benchmark, 145 runs each. The default pilot selects seven at seed 42; no full
cohort is launched implicitly. T4 adds three backbone/regime settings and reuses
original FT. S3 has 13 unique inference settings plus four genuine rank/utility
retrainings (17 total settings). T7, PGD budgets and inference sweeps reuse fixed
representations/checkpoints. Direct-logit/gating matching uses validation only
and retains failed matching receipts, distributions and zero-target cases.

The registry, dependencies, actual loss/config overrides, capacity differences
and action dispatch are tested without training these cohorts. Source/data
errors remain hard failures. Original validation quality heuristics are
reported, including failures, without suppressing prespecified comparisons.
Checkpoints are retained; complete cohorts require appropriate disk capacity.

Pending: both real pilots, all matched cohorts, achieved displacement matching,
actual backbone runs and real sensitivity/profile results.

## Work package E: twelve tables and independent consistency

Files: `reporting/diverge.py`, `diverge_loading.py`, `diverge_metrics.py`,
`diverge_statistics.py`, `diverge_tables.py`, `diverge_validation.py`,
`reporting/export.py`, `engine/metrics.py`, `scripts/generate_paper_tables.py`,
`config/diverge_published_references.yaml`, and reporting tests.

Executed targeted command:

```text
python -X utf8 -B -m unittest -v test_diverge_reporting test_diverge_integration
```

Six tests passed (92.106 seconds inside unittest; 107.16 seconds including
process startup). The four reporting tests execute all twelve builders on
nonempty in-memory cases, check signed T5/S1 identity, transition conservation,
S4 absolute and paired Brier calculations, missing-seed NA, actual clean-audit
`official_split` fields, saturation-safe raw-logit matching and CUDA-counter
bookkeeping. They never persist fake measured receipts/results. A later
hardening adds explicit missing role rows and T1 role-lock/self-hash checks;
the final complete regression is the release check for that source.

Final presentation checks additionally cover compact baseline means, Full's
sample SD, default highlighting, numeric primary-source citations and valid
LaTeX infinity/double-dagger escapes. Twenty-one published rows link to four
primary documents; no metric was changed to add citation labels. DOCX/TeX
structure is checked. A TeX engine was not run to certify page layout/compilation.

The integration exports twelve pending CSV schemas plus DOCX/LaTeX and verifies
immutable revision reuse, no fabricated measured cohort and independent exact
logit/numerical reconstruction. Every temporary dataset, checkpoint and table
export belongs to the test and is removed. Export completeness requires real
parent/child integrity inventories as well as prediction/solver checks.

Metrics use integer counts plus sklearn cross-checks; seed SD uses ddof=1.
MiR split means and pooled/generator estimates are distinct. S1 aligns seeds,
checks covariance identity, retains negative/tied effects, uses a complete
six-contrast Holm family and conditional noncentral-t power planning. Numerical
examples of required 52/198 pairs were independently checked; they are not
sample-size evidence for this model. Actual CAR/probe/confidence scores and
correctness-label membership drive S4; undefined estimators remain unavailable.

Pending: populated measured stores and empirical cross-table agreement across
both full cohorts. Schema or software success cannot establish G7 scientific
completion.

## Work package F: scientific review and release boundary

Files: `research_evidence_report.md`, `DIVERGE_PROTOCOL.md`,
`DIVERGE_RUNBOOK.md`, `CORE_SPEC.md`, `DATA_CONTRACT.md`, `STATUS.md` and README.

Primary-source published values retain metric/estimand provenance and missing
F1 values. PCGR alternate splitting and Health group-level prompting MF1 are
not promoted to matched supervised/class-specific results. C3N/MGCA scores in
later PCGR experiments are marked as later reproductions. External official-
protocol reproductions remain pending. No graph/GNN or generative-model
dependency was added.

G0/G1 and bounded software integration have concrete local evidence. G2 is
only partially inspected. G4/G5/G6 require attributable real server experiments;
no current Full/competitor superiority or CAR benefit is claimed. Five matched
seeds are a pilot, not automatic statistical confirmation. Negative results,
slow convergence and unavailable artifacts are retained.

## Full regression and release provenance

Final outcome: **614 tests; 0 failures; 0 errors; 5 skips**. Unittest elapsed
337.413 seconds; total subprocess elapsed 349.19 seconds. The two Windows
symlink tests and three unavailable-CUDA tests were skipped, not passed.
Executable source SHA256:
`41a891220c796f12c73aabc44f51b3f0d0825812f37c03d3bbd5d67b755a5f94`.
The complete regression ran against that unchanged source. No full benchmark
was trained/evaluated and no package/model download was performed.

```text
python -X utf8 -B -m unittest discover -s tests -v
```

`verification/diverge_final_regressions.json` binds the final process outcome,
elapsed time, source hash and log checksum. Its companion `.txt` contains the
actual test outcomes. Earlier failing/interrupted logs are retained as audit
history and are not presented as passing runs. New deployment commands and
the exact pilot/full counts are in `DIVERGE_RUNBOOK.md`.

The first complete regression exposed stale alignment tests using the now-
discriminative canonical YAMLs, catalog-versus-active-plan assertions, a real
completed-workflow variable error and an absent-modality corruption error.
Legacy tests now use the preserved alignment configurations; the 125-run
historical catalog is distinguished from its 41 active runs. These changes
do not remove failing scientific cases or alter historical outputs. The
independent numerical checker deliberately retains incomplete reference
qualification rather than weakening its residual criterion.
