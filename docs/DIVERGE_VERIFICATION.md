# DIVERGE implementation and verification record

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
