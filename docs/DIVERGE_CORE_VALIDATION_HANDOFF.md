# DIVERGE v1 core validation handoff

Date: 2026-12-04 (Asia/Saigon).

**LOCAL_IMPLEMENTATION_VERIFIED; READY_FOR_VAST_PREFLIGHT.** This is software
readiness, not production preflight, empirical success or publication readiness.

## Delivery and verification

- Branch `diverge/v1-core-validation`, based on
  `31f12084047c4b94d9f46aee7bbe09a6cadad660`. The branch was published following
  explicit researcher authorization; fetch its latest commit on Vast. No cloud
  action or full experiment was executed by the agent.
- Authority `DIVERGE_CORE_MECHANISM_VALIDATION.md` was read in full and unchanged.
- Exactly 35 active keys: Static, Full, Independent, JDE-only, Direct-logit,
  displacement-matched gating, Conditional gating, each on [7,13,42,44,46].
  Full precedes both same-seed matched controls. JDE-only is independently
  trained; an inference intervention cannot replace it.
- Actual numerical source: Git `636fe17363eaf6c33d98e5d037ef47314ed153f1`;
  actual 101-file digest
  `bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb`.
  Existing numerical code, benchmark YAMLs, requirements, protocols and result
  artifacts are unchanged. All 160 protected files match.
- Final latest group runs: 77 tests passed across 12 groups. Baseline, initial
  checks and a corrected test-logger failure remain in the actual receipt.
  Syntax: 116 files. Each core smoke has at most ten optimizer updates, one
  epoch per tiny stage, four train and two examples per evaluation split.
  No official full split, full training or cloud execution occurred.
- Actual CLI planning example: 35 keys, seven pending main rows, zero measured
  results and zero training; temporary outputs were removed.

Reuse is **zero assumed, at most six** historical seed-42 results. The complete
Vast raw store is absent locally. Six eligible origins imply 29 new curricula;
none imply 35. Other counts follow provenance and coherent Full/control
dependency closure. Report-only CSVs cannot qualify.

## Researcher execution

Use the existing Python environment and actual cloned project root on Vast.
Recover the complete original `diverge_controlled` store, if available, at its
configured path. Keep the original Git object, official prepared MiRAGeNews
data and existing pretrained cache. Check the actual packages and hardware:

```bash
python scripts/check_env.py config/diverge_mirage_news.yaml
```

Prepare/reuse official data only when needed on Vast:

```bash
python scripts/prepare_data.py config/diverge_mirage_news.yaml
```

```bash
python tools/core_validation.py plan config/diverge_core_validation.yaml
```

```bash
python tools/core_validation.py preflight config/diverge_core_validation.yaml
```

Inspect `preflight.json` and `evidence_origins.json`: exact counts, origin
reasons, matching references, source/data/role IDs, actual CUDA/environment
and retained-checkpoint storage estimate. Only successful real preflight
authorizes this full-scale command:

```bash
python tools/core_validation.py execute config/diverge_core_validation.yaml
```

Repeat the same execute command to resume. Complete evidence is verified and
skipped; incompatible checkpoints/data remain preserved and blocked. To recover
or refresh reports without model loading, inference or training:

```bash
python tools/core_validation.py summarize config/diverge_core_validation.yaml
```

See [the runbook](DIVERGE_CORE_VALIDATION_RUNBOOK.md) for source recovery,
storage planning, writer locks, interrupted evaluation and troubleshooting.

## What to download

Keep the entire hash-named directory selected by
`outputs/experiments/diverge_core_validation_reports/latest.yaml`, including
provenance/index. Start with `core_main_results.csv`, `core_paired_effects.csv`,
`core_matching_audit.csv`, `core_claim_status.csv`, `core_consistency_report.json`,
`core_run_inventory.csv` and `core_run_metadata.csv`. Keep raw predictions,
mechanism/calibration/group-bootstrap support and the frozen statistical plan.
Also retain the cohort plan, evidence-origin mapping, preflight revisions,
state, per-job source receipts, selected checkpoints and run evidence/logs.

Selected Full best checkpoints are retained by default. Verified control best,
last and consumed intermediates are retired with receipts after committed test
evidence and dependency verification. Storage-only revisions have their own
sealed history and do not rewrite the original cohort plan or scientific locks.
Retired control weights are unavailable for additional inference. Original historical weights,
unknown files, data and caches are never deletion targets. Expand storage when
the floor/observed-size estimate blocks work; do not delete locks or evidence.

The storage-capacity hotfix reran 23 targeted tests without training; all passed
in 84.75 seconds. Other groups retain their earlier actual passing logs. An old
keep-all registration can adopt the Full-only operational policy with its
original 38 scientific registration/config files unchanged. Run fresh preflight
after pulling the patch, then execute to resume verified pending work.

## Remaining limitations

Actual CUDA/driver/BF16/Blackwell, target pretrained forward/backward, worker
and auto-batch performance, production data and historical reuse are unverified
locally. Transformers 4.48.3 here is below the required >=4.49. No installation
concealed this gap; tiny encoders are not real pretrained validation. All 35
scientific runs remain the researcher's responsibility.

This is exploratory follow-up on inspected OOD data. Five seeds do not restore
an unseen test. The six-contrast family cannot drop missing/failed matching;
exact two-sided sign flips have a .0625 floor with five nonzero pairs.
Conditional sample bootstrap differs from seed uncertainty. Validation matching
does not ensure equal OOD displacement. CAR/preservation retraining and Health
are outside scope. Source-level leakage exclusion, scientific superiority and
exact ten-step convergence remain unproven. Preserve negative results and do
not select 50 solver steps using test F1.
