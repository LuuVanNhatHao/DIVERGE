# DIVERGE

Evidence-Guided Discriminative Geometry Adaptation for multimodal classification.
The existing CAR/JDE/DGO implementation now has a versioned completion protocol,
independently trained controls and a twelve-table reporting pipeline. Its research
question remains open: does adapting exact prototype geometry help beyond direct
prediction, logit correction and gating under matched conditions?

Full uses held-out correctness estimation, supervised joint class evidence and
coupled constrained optimization of positive low-rank metrics. The unrolled PGD
solver minimizes a convex CE surrogate; final predictions recompute exact
prototype logits. Geometry runs in FP32, with supported encoder mixed precision.
No graph/GNN or generative model is part of this implementation.

## Small external meme studies

Hateful Memes and MAMI Task A use **PR, AFFINE, EVIDENCE_ONLY × five seeds**
per benchmark (30 fresh models total), with separate training/test approvals,
bounded local checks and results-only exports. The zero-argument
`python data_unzip.py` now acquires/extracts their shared Drive bundle;
`python data_unzip.py config/data_download.yaml` preserves the original bundle.
Follow [the Vast runbook](docs/DIVERGE_MEME_EXTERNAL_RUNBOOK.md) for cleanup,
preparation, exact YAML commands, retention and label-provenance limitations.
This external process does not reopen the Mirage core cohort or implement V3.
For an explicitly approved early diagnostic of completed PR seed 7, see the
[first-run test guide](docs/DIVERGE_MEME_FIRST_RUN_TEST.md). Its sidecar preserves
the frozen cohort source and the full-cohort evaluation gates.

## Core mechanism validation cohort

The dedicated v1 follow-up cohort uses **seven configurations x five seeds =
35 active training keys**. Its authority is
[DIVERGE_CORE_MECHANISM_VALIDATION.md](DIVERGE_CORE_MECHANISM_VALIDATION.md).
It preserves the numerical source and old benchmark registrations. Historical
seed-42 reuse requires complete verified raw evidence; a report ZIP cannot
establish reuse. Depending on verification, 29--35 new curricula remain.
Full experiments are run by the researcher on Vast.

The default retains five selected Full checkpoints and retires verified control
checkpoints after test results/audits commit. Storage-only policy changes are
audited separately so an existing 35-run cohort resumes with unchanged
scientific locks. See the core runbook for recovery from a capacity stop.

```bash
python tools/core_validation.py plan config/diverge_core_validation.yaml
python tools/core_validation.py preflight config/diverge_core_validation.yaml
python tools/core_validation.py execute config/diverge_core_validation.yaml
```

Re-entry uses the same execute command. For read-only recovery/export:

```bash
python tools/core_validation.py summarize config/diverge_core_validation.yaml
```

Core artifacts live in `outputs/experiments/mirage_news/diverge_core_validation_v1/`
and immutable `outputs/experiments/diverge_core_validation_reports/` revisions.
See the [core runbook](docs/DIVERGE_CORE_VALIDATION_RUNBOOK.md),
[implementation audit](docs/DIVERGE_CORE_VALIDATION_AUDIT.md),
[test receipt](docs/DIVERGE_CORE_VALIDATION_TEST_RECEIPT.json) and
[handoff](docs/DIVERGE_CORE_VALIDATION_HANDOFF.md). No production execute was
performed locally. The benchmark interface below remains available for its
separately registered broader suite.

## Run either benchmark

Use the existing Vast Python environment. Install declared dependencies once:

```bash
pip install -r requirements.txt
```

```bash
python scripts/check_env.py config/diverge_mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/diverge_mirage_news.yaml
```

```bash
python scripts/run.py config/diverge_mirage_news.yaml
```

For MM-Health, replace the YAML with `config/diverge_mm_health.yaml`. All benchmark
entrypoints accept exactly one YAML argument. No new virtual server or virtual
environment is required. Runtime verifies packages; it never installs them.

## Execution policy

MiRAGeNews currently selects `execute`; Health selects `pilot`. The pilot is
**six controlled runs**, seed 42: Full,
static, conditional gating, independent, displacement-matched gating and direct
logits. Each run has base/evidence/joint stages. `plan` materializes effective
configurations without training. `execute` selects **45 runs per benchmark**:
Full/static/independent/conditional gating on `[7,13,42,44,46]` (20 runs), and
the other 25 settings on seed 42. Historical protocols remain archived with
their original seed policies. Single-seed comparisons remain exploratory;
the six primary S1 contrasts require additional matched seed coverage.
Completed compatible pilot runs are reused. Fixed-checkpoint interventions and
inference sweeps reuse their weights; rank and utility changes are retrained.

Both YAMLs pin numerical execution to Git commit `636fe17`, the source that
created the controlled pilot. The controller verifies and imports a code-only
snapshot using the existing Python environment and original data/output paths.
This preserves strict checkpoint/protocol source checks while allowing the
current reporter to evolve separately. Six completed MiRAGeNews pilot runs are
reused before the remaining 39 execute. Numerical code changes or scientific
configuration differences are rejected. No lock or checkpoint identity is
rewritten. Source snapshots live in the configured `outputs/source_snapshots`;
execution receipts are stored under the suite's `execution/` directory.

Base/evidence/joint budgets are 4/2/6 epochs, with patience 3 per stage. CAR uses
grouped held-out observations inside official train. Thresholds and checkpoints
use validation only. All five MiRAGeNews test splits and Health's explicit clean
original-pair protocol are preserved. The new completion policy records the
original validation quality heuristics, including failures; it reports all
prespecified comparisons. Data, numerical and provenance failures still stop.

## Artifacts and evidence

New runs live in `outputs/experiments/<dataset>/diverge_controlled/`; previous
`diverge_matching/`, `diverge_backtracking/` and `diverge/` results retain their identities. The
objective is unchanged; the new explicit solver policy uses per-sample
sufficient-decrease checks. Completed runs use
dependency-aware checkpoint cleanup after verified test CSVs and diagnostics.
The default retains only `best.pt` for Full and the three additional backbone
settings, plus any best still needed by an unfinished registered dependent run.
Other best weights, `last.pt`, intermediate stage weights and consumed CAR handoffs
are retired with a sealed receipt. Incomplete runs retain their resume state.
Model-only CAR handoffs retain independent selection provenance and never replace
resumable optimizer state with a different epoch's weights.

```bash
python scripts/generate_paper_tables.py config/diverge_mirage_news.yaml
```

The same command with the Health YAML invokes the joint twelve-table exporter.
It creates attributable CSV, Markdown, LaTeX and DOCX revisions with independent
consistency checks. Test summary CSVs contain test results. Training histories
remain JSON; calibration, validation and numerical diagnostic stores have their
own scopes. Missing measurements stay NA/pending, including missing seeds and
unavailable correctness estimators. Historical, synthetic and engineering-budget
values cannot populate current measured DIVERGE rows.

Validation matching now searches positive scales down to the YAML lower bound,
using worst-component relative-plus-absolute error and a final native-head check.
Matched controls fit their initial scale before the first joint optimizer update,
preserve global/validation-loader RNG, then recalibrate at epoch boundaries.
Checkpoints/resume retain the initial fit and the actual scale used in each epoch.
Failed or missing matching remains visible in `validation_matching_audit.csv`,
seed metrics, comparative tables and the consistency report. Scores are retained;
they cannot substantiate a successful matched-control comparison. See
[DIVERGE_PROTOCOL.md](docs/DIVERGE_PROTOCOL.md) for the numerical contract.

Fixed-checkpoint evidence diagnostics additionally compare uniform, validation-mean
and shuffled evidence under validation-fit centered-logit magnitude budgets.
They are labeled post-geometry score interventions, never retrained models or
new geometric solutions. `evidence_budget_seed_metrics.csv` reports the actual
test displacement without test refitting. Run metadata records the training
environment, resolved batching and selection; correctness exports also include
mean probability, signed calibration bias and error-detection AP.

No current benchmark improvement, SOTA ranking or geometry-specific utility is
claimed by this migration. Small software tests do not establish those claims.
Real pretrained/GPU execution, both full-data pilots, matched cohorts, external
reproductions and a confirmatory statistical plan remain necessary.

## Specification and verification

- [Authoritative implementation guide](DIVERGE_IMPLEMENTATION_GUIDE.md)
- [Repository reconciliation](docs/repository_audit.md)
- [Equation/code/test traceability](docs/implementation_traceability.md)
- [Protocol decisions](docs/migration_decisions.md)
- [DIVERGE protocol](docs/DIVERGE_PROTOCOL.md)
- [Exact execution commands](docs/DIVERGE_RUNBOOK.md)
- [Research evidence and limitations](docs/research_evidence_report.md)
- [Work packages and actual verification](docs/DIVERGE_VERIFICATION.md)
- [Data contract](docs/DATA_CONTRACT.md) and [status](docs/STATUS.md)

```bash
python -m unittest discover -s tests -v
```

The package remains `src/bmrga`; `BMRGANet` and checkpoint parameter keys remain
compatible interfaces. Original canonical YAMLs, archived alignment protocols and
historical outputs are preserved. Commit `cc84716` and the compatibility archive
preserve the original executable source. Old locked runs require that source for
model execution; the configured source snapshot supplies it without changing
checkouts manually. Source-hash checks are not disabled to migrate a checkpoint.

The separately source-bound 45-run recipient-geometry study is documented in
[the Vast execution runbook](docs/DIVERGE_DIRECTION_45_RUNBOOK.md). Start with
`python tools/diverge_direction.py config/diverge_direction_jobs/plan.yaml`.
Its bounded local check is
`python tools/verify_direction_local.py config/diverge_direction_local.yaml`.
Historical Phase B source identities and result namespaces remain distinct.

After the completed geometric-value A/B study, the reviewed native PR recipe can
be locked and a prospective MM-Health protocol prepared using
[the external protocol runbook](docs/DIVERGE_MM_HEALTH_PROTOCOL_RUNBOOK.md).
Start with `python tools/diverge_confirmatory.py config/diverge_confirmatory_jobs/plan.yaml`.
This metadata-only tool does not train or authorize Phase C test inference.

The separate [MM-Health execution runbook](docs/DIVERGE_MM_HEALTH_EXECUTION_RUNBOOK.md)
implements the fixed 50-model cohort, development-only fitting, independent test
consent, verification and checkpoint-free reporting. Start with
`python tools/diverge_external.py config/diverge_external_jobs/plan.yaml`.
The bounded local check uses
`python tools/verify_external_local.py config/diverge_external_local.yaml`.

The final V2.5 mechanistic study uses a separate source/registry namespace and
fresh common-warmup training on Mirage and MM-Health: 10 paired seeds, six joint
policies, 120 final models and 20 shared warmups. Start with
`python tools/diverge_v25.py config/v25_jobs/plan.yaml` and follow the
[end-to-end Vast runbook](docs/DIVERGE_V25_RUNBOOK.md), including raw-data
restoration, explicit membership/training/access approvals and streaming
checkpoint retention. The [protocol](docs/DIVERGE_V25_PROTOCOL.md) separates
retrospective mechanism evidence from independent confirmation. Its bounded
local check is `python tools/verify_v25_local.py config/v25/local.yaml`.
