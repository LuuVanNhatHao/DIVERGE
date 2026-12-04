# DIVERGE core storage-capacity recovery (2026-12-04)

The default core policy now retains selected best checkpoints for Full only
(five seeds). Verified control best/last and consumed stage checkpoints retire
after raw test evidence, core audit and dependencies commit. The storage guard
continues checking actual free space and an observed-size reserve; its log now
shows the measured numbers. This addresses the reported stop before Static
seed 7 caused by reserving all 34 remaining best checkpoints.

Only the two operational storage fields may change after registration, with
separately sealed `storage_policy.json` / `storage_policy_revisions/` records.
The original cohort plan, protocol, 35 run-config hashes, data/role locks,
source and scientific parameters remain immutable. Fresh preflight binds the
active policy; verified completed runs are skipped on resume.

Actual hotfix command:
`python -B tests/verify_core_validation.py --only-group test_diverge_core_cohort.py test_diverge_core_controller.py test_diverge_core_source.py`
passed 23 tests in 84.75s, with zero training or downloads. Consolidated latest
groups contain 77 passing tests; other groups were not rerun for this hotfix.
All 160 protected files and the frozen 101-file numerical hash still match.
Vast disk capacity and artifact verification remain actual runtime checks.

Pull the branch, run core preflight, then repeat core execute. Preserve the
existing output and lock directories. See the core runbook for exact commands.

---

# DIVERGE v1 core validation handoff (2026-12-04)

Status: `LOCAL_IMPLEMENTATION_VERIFIED`, `READY_FOR_VAST_PREFLIGHT`.
The dedicated `tools/core_validation.py` and
`config/diverge_core_validation.yaml` define seven existing variants on
[7,13,42,44,46], exactly 35 active keys. Numerical execution remains actual Git
commit `636fe17363eaf6c33d98e5d037ef47314ed153f1`, independently hashed to
`bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb`.
Existing numerical Python, requirements, benchmark YAMLs, historical plans,
receipts and supplied result artifacts are unchanged.

The registry, dependency-complete pinned worker, verified origin mapping,
epoch-boundary recovery, selected-threshold evaluation, scoped retirement and
exploratory six-contrast reporter are integrated. Reuse is zero assumed/up to
six verified. Full and both matched controls use a coherent same-seed physical
reference group. No stock all-plan execute is called. Old 45-run registrations
and joint twelve-table reports remain separate and may remain incomplete.

Latest bounded group runs: **75 tests passed in 12 groups**. Earlier attempts,
including a corrected test-logger cleanup failure, remain in the receipt.
Core CPU smoke uses four train/two validation/two per test-split examples,
batch two, one epoch per tiny stage and at most ten optimizer updates across
Full and a matched control. Actual pinned imports and all 35 effective hashes
were verified with zero training. Actual CLI plan/summarize produced 35 keys,
seven pending main rows and zero measured runs; temporary outputs were removed.
160 protected files retain their hashes; syntax checks cover 116 files.
No official full split, full training or cloud resource was executed.

Real pretrained/CUDA/BF16/Blackwell, official-data preflight, Vast raw-store
reuse and all empirical runs remain unverified. Local Transformers 4.48.3 is
below the production requirement >=4.49; it was not reinstalled and test-only
encoders were not represented as pretrained validation. Source-level leakage
exclusion and scientific superiority are not certified. CAR/preservation
redesign, MM-Health and test-selected solver changes are outside this cohort.
See the core runbook, audit, handoff and actual JSON test receipt for evidence.

---

# Registered-source continuation (2026-12-03)

The reported `Locked dataset membership/content differs` failure followed a
reporter-only source update. The old guard combined scientific configuration
and whole-source identity, so the newer controller could not append to the
already registered pilot. No dataset corruption is inferred from that message.

Both main YAMLs now explicitly pin numerical execution to commit `636fe17`,
source SHA256 `bd1c345d2a60341c22238baeaaa3095680c0d1202a26757f34d3bac8215531cb`.
The controller caches/imports those actual local Git bytes while retaining the
original project data/output root and Python environment. All numerical code,
source hashes, protocol seals, scientific configuration and checkpoint resume
checks remain enforced. Controller/reporter identity is recorded separately.
The numerical process exits before the current reporter consumes its committed
handoff, avoiding simultaneous numerical/reporter model memory.

Actual focused verification: **7/7 passed**, zero failures/errors/skips,
97.971 seconds; all 101 production Python files parse. A real pinned plan
subprocess produced the same 45 run configurations as the current planner.
The actual historical execution loop, with explicitly mocked numerical/data/
retirement boundaries, skipped six completed-run fixtures and scheduled 39 new
tasks. The real current reporter then exported twelve honest pending tables
with zero measured runs. This is orchestration verification, not 39 trained
models. Zero training epochs, real-data samples or pretrained downloads.

Source cache/config/source tampering and unsafe settings were rejected; protocol
bytes stayed unchanged. The production seed registry and commit-before-cleanup
ordering passed. Exact commands, source IDs, actual log and corrected development
failures are in `verification/diverge_source_execution.{json,txt}`. Temporary
fixtures, including interrupted attempts, were removed within verified workspace
paths. No real dataset, research output or checkpoint was removed.

Deployment: after `git pull --ff-only`, use the unchanged command
`python scripts/run.py config/diverge_mirage_news.yaml`. Its action is execute:
six valid pilot completions are reused, 39 remaining registered runs execute,
and current reporting follows automatically. Health uses the same implementation
but still defaults to pilot. Native GPU/worker continuation and replay against
the actual remote six-run stores remain unverified locally; software tests do
not establish scientific utility or complete the twelve-table measurements.

# Completed-pilot report role correction (2026-12-01)

The supplied Vast log confirms all six pilot comparisons completed, result
serialization/retirement ran, and direct-logit cleanup reclaimed
15,531,614,041 bytes while Full retained its best checkpoint. The subsequent
failure is in per-seed table construction: it still treated every
`diagnostic_only=True` row as an oracle, including the three registered,
validation-fit evidence-budget conditions.

`reporting/diverge_validation.py` now supplies one test-role contract shared
with `reporting/diverge_records.py`. A budget row requires its declared
condition/raw source, explicit diagnostic flag, postprocessing definition,
validation-selected audit, no test refitting and the same nonempty reference
seal. Native metrics are unchanged. Post-geometry rows remain labeled
diagnostic-only and retain their score definition. Actual oracle names are
rejected even with false flags or when present in only one test split.
Independent NumPy validation of budgets/logits remains mandatory in the exporter.

Focused result: **9/9 checks passed**, zero failures/errors/skips, 120.229 s;
all 100 production Python files parse. Exact command/source/log hashes and limitations are recorded in
`verification/diverge_report_roles.{json,txt}`. No training, checkpoint loading,
pretrained downloads, real-data processing or original result editing is needed.
Only the two reporting modules change production code; all numerical/training,
configuration and checkpoint-retirement implementations remain unchanged.

Repair this completed pilot using the read-only table entrypoint in the runbook.
Do not rename its suite or retrain it to fix reporting. The original artifacts
remain bound to their original numerical source; a newer reporter is recorded
separately and does not migrate the locked remaining training plan. A remote
replay of the completed pilot remains pending until its raw stores are available.

# DIVERGE pilot diagnostic provenance correction

The supplied Vast trace fails after the base-stage pilot validation diagnostic,
inside `budget_matched_evidence`, because the shared roadmap caller omitted
`source_sha256`. It also hardcoded the historical mechanism name. The caller now
uses the selected stage's source and the configured mechanism, retains evidence
status, and checks checkpoint/stage source agreement before loading pretrained
components. Required evidence-budget provenance is checked before fingerprinting,
encoding, optimization or creating a diagnostic directory. No fallback source or
identity is invented. Mathematical objectives and training settings are unchanged.

Focused result: **6/6 tests passed**, zero failures/errors/skips, 5.982 seconds.
The actual roadmap oracle, reliability and utility entrypoints loaded tiny
checkpoints and ran image decode/tokenization, forward, solver diagnostics,
evidence-budget fitting/serialization and cache reuse on two temporary validation
examples. Missing provenance and checkpoint/stage source disagreement were
rejected. Existing independent magnitude, label-invariance and held-out binding
checks passed. Zero training epochs or pretrained downloads; all 100 production
Python files parse. Details and hashes are in
`verification/diverge_pilot_provenance.{json,txt}`. Native Vast execution and
scientific performance remain unverified for this patch.

This failure occurred after base training, unlike the earlier retirement startup
failure. Preserve its whole interrupted suite, including checkpoints, before a
new-source run. Source guards remain strict; no cross-source resume or rewriting
of historical metadata is introduced. Recovery commands are in DIVERGE_RUNBOOK.md.

# DIVERGE startup retention correction (2026-11-30)

The Vast startup failure at commit `7ee6082` was a software integration error:
the controller registered 45 mixed-seed runs, while checkpoint retirement still
required the historical Cartesian 145-run inventory. `diverge_retention.py` now
uses the same `seeds_for_variant` contract as the planner and verifies each run
ID against its variant/seed fields. Missing, extra or duplicate runs and unknown
dependencies remain errors. No training, model, geometry, threshold, seed or
cleanup eligibility settings changed.

Focused verification: **12/12 tests passed**, zero failures/errors/skips,
11.882 seconds, with no training epochs or pretrained downloads. Both actual
production 45-run plans and archived 145-run plans were passed to the real
retirement constructor. Existing two-record cleanup fixtures verified dependency
protection, result/weight tamper rejection, interrupted deletion recovery and
old-source cleanup. All 100 production Python files parse. See
`verification/diverge_retention_seed_policy.{json,txt}` for source/log hashes,
commands and limitations. Native Vast rerun remains unverified locally.

The failed invocation stopped before its training loop but created a sealed
registration under `diverge_controlled`. Preserve that startup directory by
renaming it once before executing the corrected source; do not remove its lock
or reuse it under a different source. Exact recovery commands are in
`DIVERGE_RUNBOOK.md`. Existing results, data and caches remain preserved.

# DIVERGE controlled training and mechanism audit (2026-11-30)

Current main YAMLs use `diverge_controlled` roots and a six-run seed-42 pilot:
Full, static, conditional gating, independent, matched gating and direct logits.
Full provides the same-source validation reference first. The executable full
plan has 45 runs/benchmark: Full/static/independent/conditional gating use seeds
[7,13,42,44,46], the other 25 settings use seed 42. Archived YAMLs preserve older
145-run registrations. Default execution does not launch the 45-run plan.

Implemented and verified:

- Initial matched-control calibration before the first joint update, RNG/model
  mode preservation, per-epoch scale provenance, checkpoint persistence and
  resume without startup refitting. Failed initial matching/zero budgets remain
  explicit claim limitations.
- Frozen uniform/mean/shuffled-evidence controls with validation-fit centered
  logit magnitude. They are labeled post-geometry score diagnostics; raw metric
  weights/native logits are retained. Test never fits their scale. NumPy checks
  independently reconstruct validation budgets and test score transforms.
- Runtime/environment/resolved-batch/selection metadata and explicit score scope;
  CAR mean probability, signed calibration bias and error-detection AP.
- Mixed seed planning, single-seed table labels/qualification, immutable reports
  and existing dependency-aware checkpoint retirement after verified results.

Final focused checks: **33/33 passed**, zero failures/errors/skips, 176.387 s;
100 production Python files parse. A separate successful integration check ran
one tiny CPU epoch (4 train, 2 validation, 2 per five test splits), resume/load,
classification reports, evaluation, budget diagnostics and independent checks:
**1/1 passed**, 20.346 s. Engine/model implementation stayed unchanged. The
subsequent reporting fields/labels are covered by the 33-check run. Final
Windows line-ending cleanup of inserted runner lines produced identical compiled
Python code objects; current imports and all 100 syntax checks passed afterwards.
See `verification/diverge_controlled_protocol.json` and both logs.
Final executable source: `e11c2037f4f22fccbb38cc60d8614f2de61f94c11db66f501871b4292a277590`.

No pretrained model download or real dataset training/evaluation ran locally.
Local Transformers 4.48.3 is below the SigLIP2 floor 4.49 and gdown is absent;
requirements were unchanged and nothing was installed. Real GPU/calibration
feasibility, full-data stability and research claims remain unverified for this
protocol. Development failures found reference-cache propagation and diagnostic
flag handling; these were corrected before final checks. Oracle test conditions
remain prohibited, including forged diagnostic flags.

Current empirical evidence is the historical e87 matching pilot, not measurements
of this new training protocol. CAR/probe quality, evidence utility, coupling
necessity and finite-solver classification utility remain research questions.
The six primary five-seed S1 contrasts remain incomplete under the user's mixed
seed budget; single-seed controls cannot supply their seed uncertainty.
Exact deployment commands, run counts and required inspection are in
DIVERGE_RUNBOOK.md. Scientific readiness is not certified by these software tests.

# Historical validation-matching repair (2026-11-30)

Current main YAMLs use fresh `diverge_matching` roots. The default repair pilot
is **3 seed-42 curricula**: Full, displacement-matched gating and direct-logit
correction. Existing seven-run backtracking and original Lipschitz YAMLs remain
archived. Neither old result folders nor checkpoint/source guards are changed.

The user-supplied backtracking receipts confirm `outside_tolerance`, scale zero,
positive targets for both matched controls. They cannot establish a successful
matched-control advantage. See `research_evidence_report.md` for provenance and
current scores; Full still trails the measured static control on OOD.

Implemented: optional YAML-bounded minimax calibration, tiny positive scales,
single validation encoding pass, cached direction search, native FP32 winner
verification, explicit infeasible/zero-target handling, and matching audit fields
through inventory/seed/cohort/bootstrap/table/consistency outputs. Historical
grid logic remains selected by archived YAMLs. Core parameters/state keys/logits
are unchanged; the only model interface addition is a research-only direction
tensor. Cleanup remains dependency-aware after verified CSV/diagnostic receipts.

Focused verification and limitations are recorded in
`verification/diverge_matching_repair.json` and its log: **24/24 passed**, zero
failures/errors/skips, 59.923 seconds, at most four fixture records per split,
zero training epochs or pretrained downloads. All 100 production Python files
parse. Verified executable source SHA256:
`228d593e9a82dcc533806c708b25c90cb286354ac420b3252aaabea7c7bcac8b`.
Local Transformers 4.48.3 is below the production SigLIP2 floor 4.49 and gdown
is absent; requirements were not changed and nothing was installed. These tensor
tests do not validate pretrained inference or production dependency readiness.
No full-data run,
pretrained-model validation, CUDA calibration or new benchmark result is claimed.
Final real-data requirements: verify both control receipts, exact same Full
reference/validation roles, nonzero correction where targets are positive,
native achieved/target tolerances, reported failure qualifications, independent
control training and held-out multi-seed uncertainty before making novelty claims.
Deployment commands and expected run counts are in DIVERGE_RUNBOOK.md.

# Historical numerical update (2026-11-30)

Main DIVERGE YAMLs select per-sample sufficient-decrease backtracking under a
fresh `diverge_backtracking` identity/root. Original Lipschitz protocols remain
in `config/archive/diverge_*_lipschitz.yaml`. Objective, constraints, CAR/JDE,
outer losses, splits, 4/2/6 epoch caps, patience 3, threshold selection, checkpoint
guards and managed retention are preserved.

Reporting adds per-seed intervention/solver records, raw seed vectors and stage
validation/update audits. Cohort means stay NA with missing seeds. Report index,
filled run metadata and separate pending/reference counts improve traceability.
Exporting archived protocols is read-only and does not load old models.

Focused verification: **25/25 passed, no skips/failures/errors**, 237.361 seconds;
one tiny CPU epoch only. Source SHA256:
`7297c2d9bbf18e0da6580dde1dd0aa525f5d71d2e7e5953f3f3b048b86c3964d`.
Evidence is in `verification/diverge_numerical_update.json` and its log. No new
real-data result or pretrained/GPU performance is claimed. The recovered original
pilot has weak adaptation utility and incomplete reference coverage; see
`research_evidence_report.md`. Full real-data/CUDA validation and confirmation
remain required. Exact commands are in DIVERGE_RUNBOOK.md.

# Prior migration/retention release record (2026-11-30)

## Dependency-aware checkpoint cleanup, 2026-11-30

Both DIVERGE YAMLs now enable managed cleanup. After complete test CSVs,
enabled diagnostics and consumed stage handoffs are verified, each finished
run deletes `last.pt`, intermediate base/evidence weights and the consumed CAR
handoff. Only `best.pt` for Full/the three extra backbone settings, or a pending
registered dependent, is retained. Incomplete runs keep their resume checkpoints.

`experiments/diverge_retention.py` supplies confined file-only deletion, hash
verification, sealed intent, interrupted-cleanup recovery and dependency receipts.
The controller commits outputs before cleanup and reuses retired results without
retraining. Action `cleanup` verifies the original sealed plan and can clean old
completed artifacts without loading a model or weakening source guards. See
[DIVERGE_RUNBOOK.md](DIVERGE_RUNBOOK.md) for old-source/incomplete-run handling.

Verification: **49 passed, 1 Windows symlink-privilege skip, 0 failures/errors**
across 50 focused checks, 129.107 seconds. No training epoch, pretrained download
or real-dataset processing was executed. Numerical/model sources, training
functions and both YAML data/model/geometry/training sections are unchanged.
Current executable SHA256:
`f2fea3c646e4a58d5e822673d18e93e4d9eab159ad0f8ba15cdb3d99440057c8`.
Evidence: `verification/diverge_retention_final.json` and its `.txt` log.

The complete integration regression below belongs to the preceding release.

The authority is `DIVERGE_IMPLEMENTATION_GUIDE.md`. The new entry configs are
`config/diverge_mirage_news.yaml` and `config/diverge_mm_health.yaml`. Original
canonical/archived YAMLs and measured historical outputs remain in place.

Final local regression: **614 tests, zero failures/errors, five skips** in
337.413 seconds (349.19 seconds including startup). Two skips require Windows
symlink privilege; three require CUDA. Release executable SHA256 is
`41a891220c796f12c73aabc44f51b3f0d0825812f37c03d3bbd5d67b755a5f94`.
All 12 table builders/exports and the bounded real-engine integration are
covered. This passes software verification, not full scientific acceptance.

Implemented extensions: independent direct-logit correction, conventional controls
under the common roles/lifecycle, entropy/unimodal/fixed/alignment ablations,
independent model-only CAR selection, explicit evidence temperature, actual CAR
probability stores and train-only correctness estimators, authorized auxiliary
unimodal evidence, numerical traces/reconstruction/reference roster, inference and
retraining sensitivity registry, six-contrast statistics/power planning and twelve
specific report schemas with provenance and pending statuses.

Dedicated component checks include bitwise comparison with cc84716 (eight
modes, both penalty powers), mathematical/gradient/calibration checks and all
twelve nonempty table builders. Targeted reporting/integration verification
passed six tests. Tiny integration completed one joint epoch, a CAR pass,
terminal resume and five two-example test splits. The final complete regression
is recorded in `docs/verification/diverge_final_regressions.json` and its log;
earlier failed/interrupted runs are retained separately. Work-package details
and exact commands are in [DIVERGE_VERIFICATION.md](DIVERGE_VERIFICATION.md).

The current static inventory parses 174 Python files and imports 86 modules.
Twelve benchmark entrypoints retain the single-YAML contract. A read-only
four-record/split raw-data check decoded 40 real images and confirmed MiR
footer totals plus sampled Health original paths, without certifying leakage
absence. Local production preflight correctly fails: Transformers 4.48.3 is
below the declared 4.49 floor, gdown is absent and Torch is CPU-only. No package
was installed and no pretrained model or full dataset was downloaded/executed.

Unverified: actual current DIVERGE benchmark results, real prepared manifest/role
inventories (especially Health train/validation), pretrained RoBERTa/ViT and CUDA
execution, real solver/profile distributions, full matched cohorts, external
competitor reproductions, and statistical confirmation. Conservative quartic
steps can leave substantial finite-budget objective gaps. Binary score-modulation
and correctness-shift risks remain scientific limitations.

Exact GPU commands and action/run accounting are in `docs/DIVERGE_RUNBOOK.md`.
The default pilot selects seven runs per benchmark; the complete registered plan
has 145 per benchmark. Selected best checkpoints follow the dependency policy.
No full benchmark was trained or
evaluated locally. Research readiness is not certified.

The sections below are the preserved predecessor integration/status history.

# Implementation status and scientific honesty

## Automatic gated continuation default - 2026-11-29

Both canonical YAMLs now use `experiments.roadmap.phase: all`. One command reuses
completed Base/oracle work and proceeds through CAR/JDE, frozen utility, joint
training and the selected comparison plan while validation gates pass. A failed
gate still stops execution with its measured reason. Retention policy, seeds,
epoch budgets, thresholds and official data settings are unchanged.

This update changes only YAML/documentation. Executable files and requirements
remain byte-identical to release `914f0fd`, preserving its source hash and allowing
existing stage receipts/checkpoints/oracle captures to be reused. Phase is already
excluded from immutable protocol registration and removed from effective training
configuration. No training, data preparation or pretrained download is needed to
verify this change. The preceding oracle-only default was an intentional diagnostic
endpoint; it is retained as an explicit optional phase.

Verified for both datasets: only the phase value differs, normalized registration
is identical, and actual base/evidence/joint configuration digests and resume
checks match the preceding release. Executable SHA256 remains
`06bbfe85d4a614146a61eacbe7635ff829a9a958b80436e5705687c19c3d9a40`.
No training, model loading or dataset processing was executed; temporary
configuration directories were removed.

## Discriminative utility integration ? 2026-11-28

Engineering integration is implemented and verified on bounded CPU examples.
Scientific superiority and full-GPU readiness remain unverified. Canonical YAMLs
select the new objective; the release records below are historical alignment
records. See [DISCRIMINATIVE_PROTOCOL.md](DISCRIMINATIVE_PROTOCOL.md).

### Implementation and responsibility

- `models/metric.py` shares six PSD/prototype primitives; `geometry.py` retains
  alignment behavior. The canonical geometry contains no unused R parameters.
- `models/evidence.py`, `discriminative.py`, `network.py` provide CAR/JDE,
  coupled CE optimization, exact final prototype logits and stage trainability.
- `data/partition.py`, YAMLs and `utils/discriminative_config.py` enforce grouped
  fit/CAR roles inside official train and shared train/validation/test locks.
  Both original YAML `data` sections, IDs, labels and official splits are unchanged.
- `engine/discriminative_loss.py`, `curriculum.py`, `runner.py`, `checkpoint.py`
  and `parameter_audit.py` implement role-specific losses, handoffs, complete
  resume and main/CAR parameter groups. Main LR advances on fit updates only;
  CAR has constant positive stage head LR. Counters are saved separately.
- `engine/discriminative_diagnostics.py`, `displacement.py`, `evaluation.py`
  and `utils/optimization.py` implement validation-only oracles, CAR quality,
  evidence interventions, fixed-threshold utility, matching and FP64 references.
- `experiments/roadmap.py`, `reporting/discriminative.py`, `reporting/export.py`
  and existing entrypoint adapters connect gated execution, measured reports,
  verified result reuse and dependency-aware checkpoint retirement.
- Existing alignment regression modules now read archived alignment configs.
  No smoke-test file, production dummy encoder or version-suffixed implementation
  was added. Current checks ran inline and left no temporary code/data/output.

The current default phase is all. Only after validation gates does the 28-run plan
execute: Full/static/independent/gating/JDE-only each have five seeds;
no-CAR/no-preservation/displacement-matched gating have one. Budgets are at most
4 base + 2 evidence + 6 joint epochs, patience 3 per stage. CAR adds calibration
forwards/head updates; identical total FLOPs/update counts are not claimed.
Full and gating have exactly **112,004 head/geometry parameters** each at the
canonical d=256/C=2/K=3/r=16 settings.

### Actual verification outcomes

Final import/configuration audit on 2026-11-29 passed: 75 package modules and
13 entrypoints imported; 70 regression modules parsed. Entry-point mains were
not executed. Official data settings, production 4/2/6 epoch budgets, patience 3
and automatic batching were verified for both canonical YAMLs. Four existing
research CSV hashes remain identical to their pre-update values. Whole-split JDE
shuffle reuses the ID-hashed cycle derangement: no self donors, invariant to
input order/batch boundaries, with no label input and a serialized donor proof.

All mathematical cases used two synthetic samples. Pipeline fixtures used four
train and two validation samples, with two samples per each of five test splits.
No full benchmark or actual pretrained encoder was run/downloaded locally.

| Check | Observed result |
|---|---|
| Shared primitive extraction | Historical initialization/state_dict/logits bitwise identical on a fixed two-example case |
| Analytic gradients, powers 2/4, C=2/3/4, rank 8/16 | Autograd discrepancy <=2.23e-16; finite-difference discrepancy <4.1e-11 |
| Three unrolled iterations | Finite nonzero gradients at all four weight states; every state stays in its box |
| Outer finite differences | Basis/Jacobian/step-bound path error 1.62e-11; evidence-target path error 1.29e-13 |
| Quartic numerical reference | 10-step gaps 0.00552964 and 2.40579e-6; 200-step gaps rounded to zero; FP64 reference residuals <4.32e-10 |
| Bidirectional perturbation | Text changed visual weights by 0.00791; image changed textual weights by 0.01102 |
| Controls | Eight modes passed forward/backward; Full equals exact text+vision logits; no additive JDE shortcut |
| Ranking capacity | Fixed representations/prototypes with explicit oracle evidence changed class rankings [0,1] to [1,0]; a mathematical capacity example, not learned-evidence performance |
| FP32 edge cases | Tiny-step stall correctly has residual 0.45; entropy comparator remains in [0,1] for 2/3/4 classes |
| PSD example | Dense 16-dimensional minimum eigenvalues approximately 0.0009997 with epsilon=0.001 |
| Initial pipeline isolation | Decode/tokenize/batch, reports before summary, threshold restoration and all five two-example tests passed |
| Schedule correction verification | One epoch, one fit batch + one CAR batch: optimizer=2, main scheduler=1, CAR=1; CAR LR positive and max weight change 0.000100315 |
| Terminal resume | Counters, optimizer/scheduler/scaler/RNG and single history epoch restored; no additional epoch executed |
| Validation references | Fingerprint algorithms agree; changed validation identity fails before capture; geometry summaries export |
| Protocol plan | Exactly 28 runs; five primary cohorts; render/retention changes allowed and scientific mutations rejected |
| Retirement contract | Missing splits preserve weights; complete synthetic five-split CSVs permit retirement; changed retained CSVs rejected |
| Academic serialization | DOCX ZIP/XML and LaTeX longtable checks passed on bounded contract fixtures |

Checks used inline `python -B -` commands, not committed smoke scripts. The first
integration's assertions passed but its temporary finalizer encountered an open
Windows log. A successful follow-up closed/released the handle and removed that
owned directory. The later bounded training check closed handlers before cleanup
and exited successfully. These results are software evidence, not scientific
classification metrics. Temporary fixtures/checkpoints/logs were removed and
production epoch/batch/worker settings were retained.

Local packages inspected: torch 2.8.0, NumPy 1.26.4, SciPy 1.15.2,
scikit-learn 1.6.1, Pillow 11.3.0 and PyYAML 6.0.2. Local Transformers 4.48.3 is
below the declared >=4.49 floor; gdown is missing. Synthetic configuration alone
explicitly disabled startup checks. Production checks remain enabled. No package
installation or real-pretrained compatibility certification occurred locally.

### Pending GPU/scientific validation

1. Run pinned DeBERTa/SigLIP forward/backward, BF16, gradient checkpointing and
   the actual Blackwell/native-or-PTX probe on Vast. Verify workers, batching,
   throughput/VRAM and large checkpoint I/O on the intended server.
2. Verify the full three-stage handoff and resume that continues into a later
   epoch. Local checks exercised a bounded joint epoch and terminal resume,
   not the entire curriculum. Optional raw-corruption experiments and successful
   displacement matching remain unmeasured; outside-tolerance fits are explicit.
3. Recheck real inventories/split audits on deployment. This update did not
   repeat a full-data/perceptual leakage audit. Both benchmarks have previous
   development exposure; MM-Health is not automatically a certified untouched
   holdout. Disclose the approximately 80/20 train roles and extra CAR supervision
   when comparing controls or historical full-train results.
4. Clean validation can have too few errors for CAR AUROC or correction utility.
   Progression requires strictly positive gains, rather than an arbitrary
   absolute gain above the validation ceiling. Perfect validation makes utility
   unidentifiable; a STOP needs a separately predeclared validation stress
   protocol/new namespace. Test labels must not resolve that gate.
5. Conservative quartic curvature can slow PGD or cause FP32 stalls. Unit-step
   stationarity and linearization diagnostics are necessary; surrogate convexity
   does not guarantee exact-loss or accuracy improvement.
6. CAR can fail under shift; JDE can dominate; binary correction can resemble
   gating. Paired JDE/gating/independent comparisons, Holm inference and positive
   within-checkpoint utility are still unmeasured. MiRAGeNews 92% MF1 and +1.5 pp
   are targets, never inserted as result values. Independent holdout replication
   and prior-art review remain required before research-readiness claims.

### Deployment commands

Use the existing Vast environment. Install requirements once only if missing or
incompatible; no new venv/server is required. Commands are separate:

```bash
pip install -r requirements.txt
```

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mirage_news.yaml
```

The default `phase: all` advances oracle -> reliability -> utility -> comparison
after measured validation gates. Substitute `config/mm_health.yaml`
for the secondary benchmark. Evaluation, selected thresholds, post-checkpoint
analyses and retirement are integrated. To export existing results without
training, set phase summarize or run:

```bash
python scripts/generate_paper_tables.py config/mirage_news.yaml
```

## Historical release records

## Full-reference source compatibility in validation calibration, 2026-11-25

The server trace failed in `engine/calibration.py::_reference` after the first
epoch of the displacement-matched gate. That guard combined dataset, seed,
source and selection checks in one error. It required byte-identical source
even though suite execution already accepted explicitly reviewed earlier-source
Full runs. This inconsistency is demonstrated in code; the remote artifacts
have not been inspected to establish which field failed in that specific run.

`calibration.py` now uses the same pinned-source compatibility verifier for the
Full validation reference, binding the proof to both recorded reference source
and current calibration source. Other dataset/seed/configuration/encoder/regime,
training/selection budget, validation pairing and byte-integrity checks remain
unchanged. Errors identify individual mismatched fields. New fit bindings retain
both source hashes and the reviewed compatibility proof without editing Full's
checkpoint, validation CSV/manifest, selected threshold or retirement receipt.
The scalar matching grid, objectives, optimizer and geometry are unchanged.

`evaluation_recovery.py` and its exact-hash YAML registry additionally pin the
reviewed calibration repair and recognize release `667211a`. Unknown/modified
source remains rejected; this does not loosen unfinished-training resume.
Tests add a two-example approved-reference fit, unchanged-reference byte checks,
and rejection of absent/mismatched source proofs and a wrong seed. Local
verification uses two synthetic validation pairs; no pretrained encoder,
benchmark data or training epoch is required. Actual calibration on the Vast
checkpoint/data remains pending after the update.

The bounded `python -B -` unittest harness selected six calibration cases
(exact-source RNG/state preservation, approved-reference reuse, invalid-proof
and wrong-seed rejection, source/encoder/regime rejection, budget rejection and
changed-reference-byte rejection) plus the two existing evaluation-recovery
cases. All eight passed in 6.316 seconds. Only the first two cases encoded the
two-example batch, once each; no training epoch was run. Direct calls through
the calibration source guard also accepted the actual pinned Git archives
`6ac4c36`, `00ffee0`, `8a62dbe`, `5c4f5eb` and `667211a`, with twelve registry
pins matching the production source-identity algorithm. No full suite was rerun.

## Dependency-aware checkpoint retirement, 2026-11-24

Both YAMLs now enable `experiments.cleanup_checkpoints` with retention mode
`dependency_aware`. Storage choices are sealed in execution-policy revisions;
the original training/model/data configurations and checkpoints are not rewritten.
The 41-run/four-method multi-seed schedule remains unchanged.

At startup and after each completed evaluation, the controller/suite verify
exported CSVs, probabilities, confusion matrices, validation/research evidence,
selected threshold/checkpoint identity and terminal training history. They then
remove `last.pt` and retain best weights only for configured post-training or
validation calibration dependencies. Current defaults retain 12 best files:
Full at five seeds and seven additional seed-42 robustness methods. At the
historically observed 3.3 GB each, retained weights are about 40 GB, with active
training, datasets, caches and research exports requiring additional space.
Unfinished runs keep both checkpoints. Unknown or corrupted evidence prevents
retirement. No recursive deletion or removal of user data/results occurs.

`experiments/retention.py` supports durable selective-retirement receipts and
interrupted cleanup, preserving the earlier all-or-none receipt reader.
`policy.py`, `controller.py`, `suite.py` and `scientific.py` carry and enforce
the dependency inventory. `reporting/loading.py` accepts absent selected weights
only with a verified receipt and records checkpoint availability in provenance.
The original blanket scientific guard still rejects legacy cleanup without the
new explicit policy. Plan/dry-run/validate/summarize actions cannot retire weights.

The first bounded verification ran six cases in 12.749 seconds, all passing:
canonical keep graphs/non-destructive planning; two-run controller/suite cleanup
and rerun without training; keep-best/full-retirement and CSV/report-loader reuse;
interrupted unlink recovery; partial/corrupt-result refusal; and the legacy
scientific guard. Fixtures contain only two synthetic CSV examples per test
split and tiny explicit bookkeeping checkpoint files. No dataset, pretrained
encoder or training epoch was executed. The actual Vast cleanup remains to be
verified after pulling the update. Existing result CSVs are not scientific
evidence for this storage verification.

Final bounded verification passed all eight tests in 17.869 seconds: those six
retirement cases and the two existing terminal-evaluation recovery cases. The
unittest harness loaded only `DependencyRetentionTests`, the legacy scientific
guard case and `EvaluationOnlyRecoveryTests`. Actual Git source proofs passed
for `6ac4c36`, `00ffee0`, `8a62dbe` and `5c4f5eb`, with all eleven reviewed-file
pins matching the production source-identity algorithm. No full suite was run.

Best weights needed for enabled studies remain after those studies complete.
Enabling a new study after unrelated weights were retired requires an original
checkpoint backup or explicit retraining; missing weights are never invented.
Changing source during unfinished training retains the existing preserve/restart
policy; this storage change does not loosen optimizer resume.

## Selected multi-seed execution budget, 2026-11-24

The user's selected budget supersedes earlier default-pilot/all-method seed
counts below. Both canonical YAMLs now default to `phase: matched`, using seeds
`[7,13,42,44,46]` only for Full, static, independent and conditional gating.
The other 21 methods run only seed 42: 41 active trainings per benchmark, or
16 additional trainings after a complete 25-run pilot. Epochs remain 12 with
early-stopping patience 3. Model objectives and training budgets are unchanged.

Scientific orchestration now honors `experiments.multiseed_variants`, checks
execution selection against the active policy and keeps the old 125-entry plan
and generated configuration bytes. Other catalog entries remain inactive.
Completed selected results are audited and reused. The execution-policy history
records changes separately from immutable architecture/data registration.
Partial training from an older source retains the existing preserve-and-restart
policy; it is not silently presented as exact optimizer resume across source.

Paper reporting expects five seeds only for those four methods. Single-seed
methods report their score with one seed and an unavailable training-seed SD;
paired S1 comparisons are limited to the selected three controls. This changes
the requested execution/reporting scope, not historical numerical results or
the original preregistration. Additional seeds on inspected test data still do
not provide an independent test set.

Verification is limited to metadata/configuration and synthetic report records;
no dataset, pretrained model or training epoch is needed for this change.
The final targeted unittest harness ran five tests in 9.654 seconds, all passing:
three selected cases in `test_scientific_orchestration.py` (both canonical YAML
budgets and one-seed reporting, 25/41-run phase selection, optional confirmatory
allocation) plus both `test_evaluation_only_recovery.py` cases. Direct checks
against all three real Git archives and all eight source pins also passed.
No full suite or benchmark execution was run.
The pinned recovery lineage additionally accepts completed runs from `8a62dbe`
after exact reviewed-source checks. Mid-training source changes still use the
documented restart policy. Full GPU execution remains unverified locally.

## Interrupted experiment-plan initialization repair, 2026-11-24

The reported server directory contained generated configurations through
`cross_attention__seed_7.yaml`, without a published `plan.json`. Previously,
configuration validation/publication happened incrementally and the controller
refused every existing incomplete suite. The exact original interruption is not
known. The controller now completes only empty suites or byte-identical partial
generated configurations, preserving existing files. Runs, checkpoints, ledgers,
extensions, changed YAMLs and unknown artifacts block recovery without mutation.
All configurations are validated before creating the destination. Complete YAML
bytes and the final plan are published atomically, with an initialization lock.

Three targeted metadata tests passed initially in 11.892 seconds: partial-plan
completion and repeat invocation, empty-directory recovery plus artifact/conflict
and lock refusal, and invalid-later-variant rejection before directory creation.
After the atomic-publication change, the final bounded harness selected only
`test_partial_plan_recovery.py` and `test_evaluation_only_recovery.py`: all five
tests passed in 12.270 seconds. Direct checks against both actual pinned Git
archives and the production source-digest algorithm also passed. The initial
command was `python -B -m unittest discover -s tests -p test_partial_plan_recovery.py -v`;
the final harness used `unittest.TestSuite` over those two files, not full discovery.
In-memory validation also passed for all 25 registered architectures in each
canonical benchmark, including cross-attention. These checks used no dataset
samples, model forwards or training epochs. Full GPU execution and the actual
remote directory recovery remain to be verified on Vast after pulling the fix.

The reviewed evaluation-recovery registry also covers controller initialization
and recognizes only the two pinned prior releases `6ac4c36` and `00ffee0`.
Protected training/model/data code and dependencies must still match exactly;
this does not loosen optimizer resume. Run the existing canonical command after
`git pull --ff-only`; do not delete prepared data, generated configs or results.

## Conventional-head evaluation repair, 2026-11-24

Research capture incorrectly applied softmax to unavailable (`None`) unimodal
logits. Text-only and image-only heads each lack one unimodal output;
Concat-MLP, capacity-matched MLP and cross-attention lack both. Capture now skips
only absent heads and retains unavailable values as `None`/NA (blank CSV fields).
It does not invent logits or change model mathematics, training or predictions.

One targeted `ConventionalResearchCaptureTests` case passed: six actual tiny
control heads, two examples per official test split, clean capture plus one
nonzero corruption, and zero training epochs. Unittest reported 10.963 seconds;
total command time was 18.42 seconds. No full suite was rerun for this repair.

The terminal-run recovery path in `engine/evaluation_recovery.py` and its
`config/evaluation_recovery.yaml` registry is restricted to the reviewed file
hashes against Git baseline `6ac4c36`. All other protected training/model/data
code, scripts and requirements must match that baseline. It verifies terminal
`last.pt`, validation-selected `best.pt` and their internal saved state before
reusing training, preserves only an incomplete evaluation directory, and keeps
the saved validation threshold. Checkpoints, history and the training environment
record are never rewritten. Unknown terminal source identities fail instead of
triggering fresh training; partial training retains strict resume checks. This is
an existing-run evaluation repair, not an exact optimizer resume across code.
The two bounded recovery metadata tests passed in 2.972 seconds (5.48 seconds
including the harness). They assert that training/restart is never called,
best/last/history/environment bytes and threshold remain unchanged, failed
evaluation artifacts are preserved, and unreviewed source changes are rejected.
An independent check against the actual Git archive also passed: baseline source
identity is `c2bf7e44c526a017a454bb316af150cc4b688152611d23d95f02af7cc4e52ea5`.
Only these targeted capture/recovery checks were run; no full regression suite,
large pretrained encoder or benchmark training/evaluation was executed locally.

After pulling the repair, rerun the same canonical command in the existing server
environment: `python scripts/run.py config/mirage_news.yaml` (or the MM-Health
YAML). No preparation, package installation or checkpoint deletion is required.
See [EXPERIMENTS.md](EXPERIMENTS.md) and
[EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) for the narrow recovery policy.
Earlier verification records below retain their original scopes and totals.

## Raw-download command compatibility, 2026-11-23

Restored `python3 data_unzip.py` without arguments. This explicit acquisition
command reads config/data_download.yaml, uses the original shared-bundle file ID,
downloads only when the archive is absent, and extracts under configured data
roots. Paths are anchored to the repository rather than cwd. Importing the
helper has no download/extraction side effects. Existing ZIPs work offline;
identical files are reused and differing user data is not overwritten. ZIP
traversal, symlinks, duplicate destinations and file/directory collisions fail
before extraction. Individual files are CRC-checked by ZIP reads and published
atomically without overwriting a concurrently created file.

The dataset-YAML preparation alias still works. All benchmark entrypoints in
scripts/ retain their one-YAML contract; the zero-argument root acquisition
helper is an intentional compatibility exception. Restored gdown>=5,<6 in
requirements.txt for explicit downloads, with lazy import. No package was
installed and no shared dataset/model was downloaded locally.

Verification: eight tiny-ZIP tests passed; the combined acquisition, entrypoint
and deployment-invariant group ran 19 tests in 6.18 seconds, all passed. It
checked zero-argument dispatch from another cwd, offline reuse, explicit download
arguments via a mocked downloader, collision preservation, invalid/unsafe ZIPs,
imports and benchmark CLI compatibility. Live Google Drive transfer/availability
was not exercised. The earlier full-suite evidence below remains its original
Task 3 snapshot; it is not presented as a new full-suite run for this follow-up.

## Task 3 integration audit, 2026-11-23

**Engineering verification: PASS within bounded CPU tests. Actual pretrained
execution, GPU deployment and full-data scientific results: NOT VERIFIED.**

The final complete discovery ran 566 tests: **561 passed, 5
skipped, zero failures/errors** in 360.53 seconds. Three skips require CUDA;
two require Windows symlink privileges. The suite includes the connected raw
fixture → preprocessing → one-epoch training → validation report/threshold →
checkpoint/no-op resume → short test evaluation flow. Each fixture has at most
four samples per split; no full benchmark or multi-epoch training was run locally.
Actual outcomes and individual skip reasons are retained in
[the machine-readable report](verification/task3_full_suite.json) and
[console evidence](verification/task3_full_suite.txt).

The source/configuration audit also parsed 142 Python files, imported 61 package
modules and validated both canonical YAMLs. All twelve scripts and the root
preparation compatibility alias reject extra arguments. No placeholder
production implementations or graph/GNN/generative-LLM dependencies were added.
[The final acceptance report](RESEARCH_UPDATE_V2.md) inventories every changed/new
file, the exact commands, mathematics, schemas, measurements and limitations.

Implemented and connected in Task 3:

- Central model/geometry/training/regime/registered-factor/report validation;
  explicit inference-only zero steps; descriptive ignored-option errors.
- Device-accumulated finite checks over every unrolled state and on-demand
  spectra/traces, preserving the Task 1/2 objective and gradients.
- Actual default strict-best checkpoint selection, separate patience state,
  nonfinite checkpoint rejection and selected-config calibration after resume.
- Clean preparation inventory/count/class/priority checks, including retained
  IDs and labels in T1; original and retained counts remain distinct.
- Guarded geometric head state during fixed-checkpoint interventions.
- One normalized experiment identity; saved architecture/override attribution;
  sealed evidence and selected-checkpoint hashes; logical family snapshots that
  exclude derived statistics bookkeeping without dropping measured progress.
- Paired seed inference with incomplete-cohort suppression, probability-derived
  ranking metrics and scope-aware cross-table consistency.
- Canonical final statistics and the standalone report command share one
  twelve-table CSV/LaTeX/Word backend, safe revisions and provenance.
- Import-safe YAML preparation alias in data_unzip.py; removed its implicit
  Google Drive download/cwd extraction and unused gdown requirement.

Both benchmark defaults now request the seed-42 pilot: 25 independent methods.
Setting experiments.scientific.phase to matched extends the same registered
catalog to [7,13,42,44,46], reusing verified pilot runs (125 total per benchmark).
Frozen/alternative/sensitivity/additional-seed families are registered and
disabled by default. Main/interventions/solver/robustness/statistics are enabled.
Scientific best/last checkpoints and validation evidence remain retained;
provision disk accordingly. Historical automatic retirement is a separate
archived policy.

Actual CPU-only geometry profiling measured 5.505 ± 0.518 ms per synthetic batch
of four (dimension 256/rank 16/two classes/ten steps), excluding encoders/data/
training. The baseline measured 5.391 ± 0.327 ms; no speedup is claimed. Six
2/3/4-class, rank-8/16 cases gave exact forward and gradient parity with commit
6d1e17b. [Profiling evidence](verification/task3_runtime_profile.json) records the
scope. GPU throughput/peak VRAM remain unavailable.

The production environment check correctly fails locally: Transformers 4.48.3 is
below requirements >=4.49,<5, and PyTorch 2.8.0 is CPU-only while the production
YAML requires CUDA. No package was installed, no new environment was created and
no pretrained weights were downloaded.
[Actual environment evidence](verification/task3_environment.json) records both
these blockers and the successful explicit CPU probe.

Dataset memberships/raw files were not changed. No fresh whole-data semantic or
near-duplicate audit was performed. MiRAGeNews keeps its official protocol and
documented historical caveats; its old forensic artifact directory is absent
from this checkout and must be recovered or audited again before publication
claims. MM-Health retains the authorized restricted clean protocol. Fingerprints
and unit tests do not prove universal leakage absence. Confidence proxies,
finite-PGD convergence quality, conditional gating/relational shortcuts, prior
test exposure and empirical superiority remain scientific risks.

Execute each command separately in the existing Vast container. The full server
procedures and optional-family YAML changes are in EXPERIMENTS.md and
RESEARCH_UPDATE_V2.md:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mirage_news.yaml
```

Use config/mm_health.yaml in those same commands for the independent health
benchmark. The final statistics stage writes the combined paper export;
refresh and validate it separately with:

```bash
python scripts/generate_paper_tables.py config/mirage_news.yaml
```

The two canonical YAMLs select the same paper_reporting.source_configs.
Unavailable measurements stay incomplete. The development objectives file is
not imported by any empirical computation. Temporary fixtures, checkpoints,
debug outputs, bytecode and IDE caches were removed; legitimate user result CSVs
were preserved.

## Historical verification records

The dated records below describe their original configurations, dependencies,
test totals and disk policies. Current Task 3 settings and evidence above
supersede earlier defaults; old scores are not revised-mechanism measurements.

## Complete experimental framework, 2026-11-22

**Task 2 implementation: PASS within bounded CPU verification. New benchmark
results, pretrained execution and GPU deployment: NOT VERIFIED.** See
[TASK2_VERIFICATION.md](TASK2_VERIFICATION.md) for commands, actual logs and limits,
and [SCIENTIFIC_FRAMEWORK.md](SCIENTIFIC_FRAMEWORK.md) for the twelve-table map.

The final regression group ran 168 tests: 166 passed, two CUDA checks skipped.
The actual immutable catalog test and one connected one-epoch fixture also passed,
giving 170 core/catalog/pipeline checks (168 pass/two skip). Twenty additional
CLI/comparison tests passed, bringing the distinct total to 190 (188 pass/two skip).
All eleven scripts now accept exactly one YAML argument. The fixture used two examples per
split, one update, a no-op resume and one five-split evaluation. Fifty-five package
modules imported; 119 Python files parsed. A 19-case solver/reporting follow-up
checks the final explicit objective-reduction fields. No full benchmark, large
pretrained model or additional training epoch was executed locally.

Implemented and connected: conventional/capacity controls, all required geometric
ablations, three encoder regimes, 13 fixed-checkpoint interventions, same-seed
validation-only displacement calibration, per-sample adaptation/stratum exports,
solver diagnostics/profiling, active OFAT sensitivity, paired seed statistics,
registered initial/additional seeds, strict selection/patience separation,
retained validation/history, frozen-state audits, data locks, artifact coverage,
failure/recovery records and T1–T8/S1–S4 export. Scientific suites keep best/last
checkpoints; the earlier automatic cleanup policy below does not apply to them.

Both canonical YAMLs use `outputs/experiments/<dataset>/scientific/`. Main is
25 independently trained architectures × five initial seeds (125 runs).
Interventions/solver reuse Full checkpoints; robustness reuses selected checkpoints.
Frozen, alternative, sensitivity and confirmatory are registered but disabled by
default. Confirmatory adds 45 preregistered contrast pairs while preserving the
original 125; sensitivity plans 27 non-default seed-42 settings plus a shared
actual Full reference. No new full-data family is completed locally. Missing
data/checkpoints and disabled experiments remain explicit unexecuted/blocked
statuses, not numerical zeros. Historical outputs remain historical.

Local deployment blockers remain: Transformers 4.48.3 is below requirements
`>=4.49,<5`, gdown is missing, and PyTorch is CPU-only. Requirements already cover
all framework dependencies; no package was installed. Server validation must
check the pinned real encoders, CUDA/BF16/FP32, workers/throughput/VRAM and retained
disk capacity before full execution. Dataset-protocol caveats and prior test-set
exposure remain; no blanket leakage-free or research-readiness claim is made.
Independent confirmatory test data is unavailable. Empirical novelty, calibration,
negative transfer, convergence, robustness and control superiority are unmeasured.

Execute each command separately from the repo root in the existing Vast container:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mirage_news.yaml
```

```bash
python scripts/check_env.py config/mm_health.yaml
```

```bash
python scripts/prepare_data.py config/mm_health.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

Matching completed preparation can be reused. Use the YAML `scientific.action`
and family flags for planning, validation, dry run, execution, resume or reports;
see [EXPERIMENTS.md](EXPERIMENTS.md). Full server validation must audit real split
fingerprints/labels/overlaps, execute matched budgets and retained checkpoint
families, inspect negative-transfer and solver diagnostics, and report paired
seed and repeated-group uncertainty. Do not tune the method from OOD test scores.

The records below describe earlier implementations and their original scopes.

## Reliability-aware core redesign, 2026-11-21

**Core implementation and bounded verification: PASS. Scientific benefit and
real GPU/pretrained deployment: NOT VERIFIED.** This supersedes the symmetric
canonical defaults described in the earlier integration record below. The new
mechanism is derived in [RELIABILITY_GEOMETRY.md](RELIABILITY_GEOMETRY.md).

The implementation adds fixed base-logit confidence proxies, separately enabled
modality trust/proximal/preservation budgets, weighted relational coupling and
convex anchor-drift preservation based on actual softmin margins. The revised
objective has positive coordinate proximal coefficients, a verified analytical
gradient and a valid smoothness bound. Training remains fixed-budget FP32
unrolling. Adaptive inference is explicit, disabled by default, and reports its
actual stopping policy/counts. Legacy mean-distance preservation and exact
symmetric base configurations remain available under `config/archive/`.

The default supervised objective remains adapted CE plus relation regularization.
Optional base/unimodal CE coefficients default to zero and have separate controls.
Conventional heads share the output contract with explicit unavailable fields;
no new fake classifier outputs or unused parameters were introduced. The
solver-free gate retains the parameter budget with a declared bounded-affine
parameterization and nonzero output initialization for revised experiments.

Current canonical suites declare **26 configurations / 42 runs per benchmark**.
Full/static/independent/gating retain seeds 7/13/42/44/46; the other 22 controls
use seed 42. New controls isolate each confidence rule, the legacy surrogate,
alignment removal and auxiliary supervision. Effective sensitivity parameters
replace legacy scalars bypassed by the new rules. Optional studies stay disabled.
Fresh suites use `outputs/experiments/<dataset>/reliability/main/` and matching
analysis namespaces, preserving all earlier research outputs.

Verification covered **127 distinct tests: 124 passed, three CUDA checks skipped**.
The final core group ran 88 tests in 32.892s; integration ran 45 tests in 66.005s,
with seven cases overlapping the core group. One selected one-epoch training case
passed in 11.882s with both auxiliary coefficients 0.1, four train/four validation
examples, batch 2, direct sklearn report, validation threshold, checkpoint and
no-op resume. A repeated compatibility check passed all nine geometry modes on
both archived configurations against the 429c0d6 implementation with exact logits
and strict state-dictionary loading. No full-data training/evaluation was run.

| Mathematical evidence | Actual local result |
|---|---|
| Revised analytic derivative vs independent autograd/finite differences | Maximum finite-difference error 1.755e-10 |
| Full FP32 unrolled input derivative, requested caps 0.012 and 1.0 | Errors 1.071e-5 and 1.289e-5 |
| Tiny 4-variable long PGD versus independent FP64 reference | Maximum objective gap 6.939e-18 |
| C2/3/4, ranks8/16, PSD/affine equivalence/nonorthogonal bases/backward | Passed on tiny synthetic tensors |
| Feasibility, descent, strong-convexity bound, frozen direction, zero step | Passed |
| Adaptive policy, actual reference iteration metadata, disabled controls | Passed |
| Source syntax / package imports | 99 Python files compiled; all package modules imported without model construction |

Executed commands and complete logs are linked in
[CORE_VERIFICATION.md](CORE_VERIFICATION.md). The initial zero-radius fixture
failure was corrected to set both confidence-conditioned radius endpoints to zero;
final regressions pass. No package installation or model download occurred.
Local Transformers remains below the declared production floor and gdown is
missing, so this CPU environment is not certified for full deployment.

Run the same canonical entrypoint on Vast after environment checks:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mirage_news.yaml
```

```bash
python scripts/check_env.py config/mm_health.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

Matching prepared data is reused; data/encoder configuration fields are unchanged.
The historical `mirage_experiments.yaml` controller now points to the exact archived
symmetric base, rather than silently applying new geometry to old plans. Strict
epoch-boundary resume still rejects source/runtime changes. Weight compatibility
does not authorize resuming old optimization under the new mechanism.

Remaining scientific gates: real CUDA/BF16/Blackwell execution, real pretrained
forward/backward, full-data protocol audits, empirical convergence/reference gaps,
confidence calibration validity, negative-transfer rates and matched-seed evidence.
Soft preservation can be violated; preserving unimodal argmaxes does not guarantee
the fused or thresholded prediction. High-confidence wrong evidence, basis/rank
collapse and classifier-like relation shortcuts remain possible. The hypothesis
must survive the controls; no new benchmark improvement or SOTA is claimed.

The following records concern earlier implementations and their original scopes.

## Shared benchmark research pipeline, 2026-11-21

**Engineering verification: PASS within the bounded CPU/fixture scope. GPU and
new scientific results: NOT VERIFIED.** The ten-table DOCX update is implemented
in the existing repository using two canonical YAMLs and one common execution
flow. There are no parallel implementation/configuration versions.

Both `config/mirage_news.yaml` and `config/mm_health.yaml` retain their original
data, model, geometry, optimizer, early-stopping and runtime settings. Their new
`experiments` sections declare the same 15 configurations / 31 training runs:
full/static/independent/conditional-gating use seeds 7/13/42/44/46; the other
11 controls use seed 42. Optional frozen, smaller-backbone and sensitivity
studies are disabled in the same YAMLs. No benchmark dataset or pretrained model
was downloaded or fully processed locally.

| Stage | Implementation and verified behavior |
|---|---|
| Common orchestration | `run.py`, `benchmark.py`, controller/design/suite materialize the same per-run protocol for both datasets; generated YAMLs omit recursive suite declarations. Enabled study paths/statistics are checked before training. |
| Controlled inputs | Loader RGB hook and `data/degradation.py` preserve original pairs/IDs; deterministic raw RGB and pre-encoder token perturbations pass identity, special-token and worker-order checks. |
| Geometry and mechanism | Network encoding/classification separation, nonmutating interventions, base/adapted margins/transitions, PSD spectrum/effective rank, prototype spread and stability bounds; default inner objective and ordinary logits preserved. |
| Solver reference | Independent NumPy float64/SciPy box optimization in `utils/optimization.py`, explicit convergence/residual/status; numerical reference, not an exact-QP training layer. |
| Evidence and statistics | Fixed shared modality references, per-stratum seed intervals, paired-seed t/Holm contrasts, split-mean group bootstrap, calibration/diagnostic curves and YAML sensitivity plans. Empty/single-seed metrics remain unavailable. |
| Disk integrity | Complete checkpoint-bound research inventory is sealed and independently verified before best/last retirement. Tampered evidence blocks deletion; CSV-only analysis remains possible after retirement. Analysis reuse binds prediction-source and output hashes. |
| Training compatibility | One epoch, four train/four validation fixtures, batch 2: backward/update, direct sklearn validation report, validation threshold selection, checkpoint and minimal resume passed; no training-history CSV. |

Final non-overlapping checks: **149 tests run, 148 passed, one skipped**.
Research/math/entrypoint integration: 64/64 in 141.716s; legacy protocol/retention/
metrics/dependencies: 83 passed + one Windows-symlink skip in 135.267s; selected
one-epoch training smoke: 1/1 in 18.566s. In-memory compilation covered 93 Python
files; all 46 package modules imported without model construction. See
[RESEARCH_VERIFICATION.md](RESEARCH_VERIFICATION.md) for commands, limits and
observed corrections. Temporary fixtures and verification outputs are removed.

The installed local Transformers 4.48.3 is below the declared >=4.49,<5 floor;
`gdown` is absent. Other declared installed package versions satisfy their ranges.
No package was installed. Local CPU tests therefore do not certify the production
environment. The approved smaller backbone pair was metadata/revision checked,
not loaded with pretrained weights. Existing requirements and model-architecture
version limitations remain in [ENCODER_COMPATIBILITY.md](ENCODER_COMPATIBILITY.md).

Run from the repository root in the existing Vast environment, one command at a
time. Update only after stopping any running suite:

```bash
git pull --ff-only
```

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/run.py config/mirage_news.yaml
```

```bash
python scripts/check_env.py config/mm_health.yaml
```

```bash
python scripts/run.py config/mm_health.yaml
```

Each `run.py` command checks/reuses matching preparation, trains full first and
then controls, evaluates all configured tests, captures diagnostics, releases
completed weights and runs prediction-only analysis. Explicit `prepare_data.py`
with the same YAML is needed only when preparing missing data separately; it
must not overwrite an existing preparation. No VM or extra environment is created.
New main suite destinations are `outputs/experiments/<dataset>/main/`, with
`research_tables/` inside each suite and offline evidence under
`outputs/analysis/<dataset>/main/`. Existing 29-run results remain historical and
cannot acquire weight-dependent diagnostics after their checkpoints were retired.

Before any paper/deployment claim, verify on Vast:

1. `check_env` passes actual CUDA/Blackwell kernels and declared packages; run
   bounded real-pretrained forward/backward checks before the full research suite.
2. Preparation snapshots and all real manifests match the declared protocol;
   inspect MM retained counts/cleaning audit and disclosed MiRAGeNews photo reuse.
3. All 31 runs, five paired seeds and every configured split complete with
   matching data identities, saved validation thresholds and valid retention receipts.
4. Research-table and offline-analysis manifests are complete; inspect reference
   convergence, objective gaps, harmful adaptations, certificates, corruption
   label validity, support/class balance and uncertainty before interpretation.
5. Enable optional studies deliberately to measure backbone/frozen/sensitivity
   evidence. Cross-seed prototype alignment is not implemented by the static
   checkpoint-spread diagnostics. Already-inspected OOD tuning is exploratory.

No new full-data experiment, SOTA result, complete leakage absence or geometric
superiority is claimed. Mathematical feasibility does not imply convergence or
discriminative benefit. Existing full BMRGA trails static/gating in the supplied
OOD means; the new framework measures that question rather than presuming a win.

Historical entries below retain their dates and verification scopes.

## Post-experiment code audit, 2026-11-21

Read-only production-code audit after inspecting the supplied MiRAGeNews
`summary.csv` / `aggregate.csv`: **53 tests passed; no implementation defect
was established**. Coverage includes analytic/autograd/finite-difference geometry,
an independent small QP reference, ablation/fusion routing and gradients,
weighted accumulation, optimizer/scheduler continuity, validation-only threshold
selection and rejection of reassigned evaluation checkpoint/threshold metadata.
No pretrained downloads, full-data processing or end-to-end training epoch ran.

The zero observed convergence fraction is consistent with a correct finite
ten-step solver and does not by itself identify a bug. An independently solved
two-example box-QP illustration has feasible descent at ten steps but residuals
0.42806/0.34216, reaching its analytic optimum under a long test-only unroll.
This does not establish a trained-model cause or justify changing production
iterations after examining test results.

The audit records the actual regularization difference between full and gating,
min-delta-qualified checkpoint selection, unavailable trained/runtime artifacts,
and the measured full-model deficit against static/gating. No claim that a code
fix will improve OOD performance follows. The stale ABLATIONS description of
batch16/accumulation2 was corrected to automatic batching/effective batch32.
Production code, both result CSVs and all YAML hyperparameters remain unchanged.
See [POST_EXPERIMENT_AUDIT.md](POST_EXPERIMENT_AUDIT.md) for exact commands,
outcomes, hashes and remaining scientific verification.

## Test-only result CSV exports, 2026-11-21

The user supplied a server log reporting `Active experiment results: 29/29
complete` and retirement of the final conditional-gating seed-46 checkpoints.
This is evidence of reported suite completion, not independent local inspection
of those benchmark CSVs. No server experiment was restarted or modified here.

All five dataset YAMLs now set `logging.save_history_csv: false`. Test summaries,
predictions, confusion matrices and suite aggregates remain enabled; epoch-wise
training CSVs are no longer exported. Checkpoint-selection metadata stays in test
tables. Console progress, direct sklearn validation reports and separate text
diagnostic logs remain enabled. Authoritative history remains in checkpoints
during training for early stopping, threshold state and exact resume.

`experiments/controller.py` sources the reporting flag from the base YAML and
seals it in the execution policy. It accepts an old base hash only when changing
this one boolean from true to false reproduces the entire original digest.
`policy.py` validates the optional boolean while retaining old policy support.
`suite.py` applies it to future training/evaluation configs, even for existing
plans, and accepts exactly that declared difference when reading their results.
Retention always uses the actual saved evaluation config: historical receipts,
generated YAMLs, history CSVs and results are left unchanged. New runs without a
history CSV still complete verification, serialize test tables and retire their
weights. Other configuration changes remain errors. No model, objective,
preprocessing, threshold-selection or optimizer code changed.

Actual verification: **50 cases, 49 passed and one Windows symlink-privilege
skip**. Only one local epoch was executed, using four train/four validation
examples, batch size two and two training batches. Test-only encoders fed the
real BMRGA geometry. Optimizer updates changed weights; checkpoint history,
direct validation classification_report, validation threshold selection and
no-op resume passed with no `train_history.csv`. This did not validate real
pretrained encoders or benchmark performance.

| Command/runner | Outcome |
|---|---|
| `python -B -m unittest discover -s tests -p test_test_only_csv.py -v` | 7 passed, 64.626s |
| Targeted `TrainingEngineTests.test_test_only_csv_one_epoch_keeps_checkpoint_history_and_resume` via `python -B -` and `unittest.TestSuite` | 1 passed, 39.657s; one epoch, no additional epoch on resume |
| `python -B -m unittest discover -s tests -p test_checkpoint_retention.py -v` | 18 cases, 17 passed/1 skip, 10.079s |
| `python -B -m unittest discover -s tests -p test_experiment_policy.py -v` | 8 passed, 0.236s |
| `python -B -m unittest discover -s tests -p test_experiment_suite.py -v` | 13 passed, 21.989s |
| Targeted controller cases: `test_old_39_configs_unchanged_completed_inactive_weights_reclaimed_and_reuse_skips`, `test_execute_yaml_connects_policy_execution_results_and_cleanup`, `test_fresh_one_yaml_plan_is_21_and_single_seed_has_no_sd` via `python -B -` | 3 passed, 50.413s |

The targeted runners construct explicit `unittest.TestSuite` instances and use
`unittest.TextTestRunner(verbosity=2)`. All 43 production Python and 31 test ASTs,
experiment imports and all five dataset configurations passed validation. Git
whitespace checks passed. New fixtures are automatically removed; no dependencies, large models or
datasets were downloaded. Existing raw/prepared data and scientific outputs
were not changed. README/EXPERIMENTS document CSV scope and historical evidence
preservation. Existing dataset-protocol and mathematical limitations still apply.

## Current five-seed continuation, 2026-11-20

`config/mirage_experiments.yaml` now selects **[7, 13, 42, 44, 46]** for
`full`, `static`, `independent` and `conditional_gating`. The other nine main
controls retain seed 42 once: **29 active runs total**, including completed
active runs. This supersedes the three-seed allocation in the historical
verification section below. The optional legacy uniform-plan CLI keeps its
original defaults for backward compatibility.

Deployment from the repository root in the existing Vast environment:

```bash
python scripts/experiments.py config/mirage_experiments.yaml
```

Stop an existing suite normally with Ctrl+C before updating. Fresh suites create
29 configurations. Existing 21- or 39-run suites append 16 missing configurations
through `experiments/extension.py`: a sealed `plan_extension.json` binds added
entries to the immutable base-plan checksum. Available catalogs become 37 or 55
entries, respectively, while the active count is 29. Original `plan.json`, old
configuration bytes, result identities, checkpoint-retention receipts and
execution-ledger binding remain unchanged. Existing seed-42 results are reused;
123/2026 become inactive and remain separately reportable.

`controller.py` completes pending append intents under the suite lock before
applying policy or starting training. The intent records exact new configuration
bytes; unrelated configuration/run-directory collisions are errors. New config
files and revision snapshots are published atomically, then the extension is
published. Recovery handles interruptions before and after that publication.
`policy.py` preserves old policies and binds version-2 policies to both base and
extension checksums, accepting verified ancestor policies during continuation.
`suite.py` validates the effective catalog and reports original, available and
active run counts separately. README and EXPERIMENTS document the allocation and
migration. Geometry, encoders, training mathematics, dataset YAMLs and production
dependencies are unchanged.

The existing completed-checkpoint policy remains enabled: validate result CSVs,
identities, thresholds and artifact hashes, serialize suite reports, then retire
only completed run-local `best.pt`/`last.pt`. This also applies to newly added
seed runs and completed inactive runs. Incomplete attempts and pretrained caches
remain intact. No automatic installation or additional environment is introduced.

Verification: **42 distinct tests passed**, with zero training epochs and no
pretrained downloads. Orchestration fixtures use two synthetic probability rows
per split; these are not benchmark measurements. Actual commands/outcomes:

| Command or targeted runner | Outcome |
|---|---|
| `python -B -m unittest discover -s tests -p test_experiment_seed_extension.py -v` before the last two tests were added | 10 passed, 89.326s |
| `python -B -m unittest discover -s tests -p test_experiment_suite.py -v` | 13 passed, 13.435s |
| `python -B -` runner: all `ExecutionPolicyTests` plus `SelectiveRetentionIntegrationTests`, excluding the previously verified connected CPU evaluation case | 17 passed, 52.624s |
| `python -B -` runner: all eight `ExecutionPolicyTests` plus `FiveSeedExtensionTests.test_new_seed_execution_serializes_results_then_reclaims_weights` and `.test_policy_revision_disk_error_after_extension_is_recoverable` | 10 passed, 23.351s; eight policy cases repeated, two new cases |

The targeted runners use `unittest.defaultTestLoader.loadTestsFromTestCase`,
`getTestCaseNames` for the exclusion above, and `unittest.TextTestRunner` over
explicit `TestCase(method_name)` instances. The resulting union covers all 12
seed-extension tests, 13 legacy suite tests, eight policy tests and nine
controller/retention integration tests. New cases cover fresh allocation,
21/39-plan continuation, archived seed-42 reuse, new seed-7 execution/retirement,
ledger continuity, inactive partial preservation, idempotence, interrupted
materialization/publication, snapshot disk errors, conflicting files and tamper
rejection. Review found two direct-to-final revision writes; both now use atomic
publication and the simulated disk-error recovery cases pass.

All 43 production Python syntax trees, experiment-module imports and Git
whitespace checks passed. Temporary fixtures were removed; no test caches or
temporary checkpoints remain. Actual five-seed model training,
full-data results and disk reclamation on the user's Vast server remain
unverified locally. Existing dataset-protocol and scientific caveats still apply.

## Historical three-seed suites and completed-checkpoint retirement, 2026-11-20

The user selected three multiseed controls: `static`, `independent` and
`conditional_gating`. Together with `full`, they use seeds 42/123/2026; the other
nine main variants use seed 42 once. `config/mirage_experiments.yaml` therefore
selects **21 total active runs**, including previously completed active runs.
Its one-YAML command applies the policy, reclaims completed-run checkpoints,
executes remaining active runs and refreshes reports after each completion:

```bash
python scripts/experiments.py config/mirage_experiments.yaml
```

`controller.py` owns YAML orchestration and explicit old-source restart handling;
`policy.py` seals a sidecar policy over existing plans; `retention.py` verifies
completed evidence and retires only run-local `best.pt`/`last.pt`. The suite and
CLI integrate these modules. Original 39-run plans and generated scientific
YAMLs are not rewritten; extra finished seeds remain in `inactive_runs.csv` and
`inactive_summary.csv`. Fresh suites materialize 21 configurations. Single-seed
controls have no measured seed SD, and paired deltas use matching seeds only.

Before deleting weights, the code verifies complete split coverage, prediction
IDs/labels/input hashes against prepared records, saved validation thresholds,
probabilities, recomputed metrics/confusions, selected epoch/score/threshold
against training history, checkpoint SHA256 and preserved artifact checksums.
Global CSVs are serialized before deletion. A durable `deleting` receipt permits
interrupted cleanup; `deleted` receipts allow verified reuse without retraining.
Missing or tampered archived evidence is an error, never permission to train over
it. Logs remain available but are excluded from immutable hashes because status
messages can still append. Pretrained caches, datasets, incomplete checkpoints
and arbitrary research files are not deleted.

Same-source partial runs retain strict optimizer/scheduler/RNG/early-stop resume.
The shipped `restart_incomplete_after_code_update: true` instead preserves a
selected old-source partial attempt under `interrupted_runs/` before a fresh
initialization. This is explicitly a restart; source-identity checks are not
relaxed. Inactive partial runs, including `concat_mlp__seed_123`, stay untouched.
Preserved partial attempts still occupy disk; only complete verified runs qualify
for weight deletion. Deleted weights cannot be used for new inference/resume.

Verification covers **49 distinct cases: 48 passed, one Windows symlink-privilege
skip**. Commands and observed outcomes:

| Verification | Actual outcome |
|---|---|
| `python -B -m unittest discover -s tests -p test_experiment_policy.py -v` | 8 passed, 0.182s |
| `python -B -m unittest discover -s tests -p test_checkpoint_retention.py -v` | 18 cases, 17 passed/1 skip, 5.853s |
| `python -B -m unittest discover -s tests -p test_selective_retention_integration.py -v` at the connected-verification revision | 9 passed, 57.116s; included the single real CPU evaluation pass |
| Final targeted `unittest.TestSuite` over the integration class, excluding the already-verified CPU evaluation case | 9 passed, 43.997s; includes the added one-YAML execution-chain case; union is 10 distinct integration cases |
| `python -B -m unittest discover -s tests -p test_experiment_suite.py -v` | 13 passed, 12.874s |

The targeted runner used `unittest.defaultTestLoader.getTestCaseNames`, excluded
`test_real_evaluation_csv_archival_and_live_reuse_without_weights`, and ran the
remaining cases with `unittest.TextTestRunner(verbosity=2)`. This avoided repeating
the connected evaluation. Early verification exposed an empty-suite CSV handling
issue and two fixture setup errors; those were corrected before the passing
outcomes above. Pending suite CSVs now contain only explicit column headers and
the report retains `TBD`; no measurements are fabricated.

The connected pass used two examples per split, local fixture encoders with the
real geometry, tokenizer/image processing, actual checkpoint loading and the
production evaluation writer. All five direct sklearn reports appeared; results
survived retirement, archived reuse succeeded without weights, and changed test
image bytes were rejected. There were **zero training epochs**, no pretrained
weight/dataset downloads and no dependency installation in this change.

All production Python ASTs/imported changed modules, YAML selection and Git
whitespace checks passed. The two production dataset YAMLs, geometry, generic
training engine and requirements remain byte-identical to the previous commit.
Private test fixtures were cleaned. Real Vast disk reclamation, server-path
identity and full-data continuation remain deployment checks, not locally
measured outcomes. Dataset-protocol and scientific limitations below still apply.

## Real MiRAGeNews leakage re-audit, 2026-11-20

**A blanket leak-free claim is not supported.** A read-only audit of all
15,000 rows in the nine named labeled shards under
`D:/task-November/data/Mirage-news` found four visually confirmed
train-validation photo-reuse pairs with changed encoding/crops and captions.
All four confirmed pairs have real labels. Their generated row IDs
are `train-008696` / `validation-002261`, `train-006828` /
`validation-001865`, `train-009589` / `validation-002151`, and
`train-009007` / `validation-002300`. These affect four validation rows (0.16%),
which does not quantify any metric inflation.

The completed near-duplicate passes each compared 58,750,000 cross-split pairs.
Extended thresholds were pHash64 distance at most 12 and word-bigram/trigram
TF-IDF cosine at least 0.70. All 174 held-out image candidates were visually
reviewed: 4/102 train-validation pairs reused a photograph; 49 train-test and
23 validation-test pairs were different photographs. No train-test or
validation-test caption pair reached the text threshold. These retrieval
methods can miss heavy transformations, paraphrases and article families;
absence of additional confirmed candidates is not a universal guarantee.

The exact audit found no crossings involving train/validation/test in exact
full/normalized/lexical text, encoded/RGB/JPEG92 image content or their paired
content. All 15,000 images decoded and all labels/counts passed validation.
All nine whole-file SHA256 checksums and sizes, totaling 2,082,145,220 bytes,
match the current official HF release. The near-image findings therefore
cannot be dismissed as a smoke-fixture result or as a different locally edited
release; server-file identity remains unverified.

Expected test-only reuse is separate: test2/test4 share 418 exact captions and
209 exact real pairs; test3/test5 share 422 captions and 211 real pairs. The
published protocol reuses text between DALL-E/SDXL conditions, so these are
dependent test observations rather than evidence of train-test contamination.
Same-split findings include three train/five validation repeated-text groups
(four validation groups have different labels and images), plus three repeated
decoded-image groups in train. Official rows were preserved.

No smoke directory was opened; raw files, split memberships, production
configuration and existing outputs were not changed. No production preparation,
pretrained-model loading, training or evaluation ran. Local evidence is in
`outputs/mirage_leakage_audit_20261120/` (historical local artifacts; absent in the current checkout),
including the exact/near reports, published checksum comparison, targeted
verification JSON, completed extended reports, individual visual-review
decisions and the four-pair contact sheet. Full scope and source links are recorded
in [DATA_CONTRACT.md](DATA_CONTRACT.md#full-raw-miragenews-leakage-audit-2026-11-20).

Execution reporting is deliberately qualified: PowerShell returned code 1
with `NativeCommandError` for native tqdm/Python stderr during the exact stage,
despite completed artifacts. Independent record/count/checksum/stat validation
passed; both derived near-screening subprocesses and selected-source evidence
verification returned 0. Small in-memory helper checks also passed. This is not an
all-commands-passed claim.

Current production exact-pair guards do not reject transformed-image reuse.
Remaining scientific limits include recall beyond the completed lexical/perceptual methods, actual
tokenizer/processor equivalence, parent/article/event relationships, pretrained
contamination, and correspondence to remote prepared data/checkpoints. No
automatic cleaning, new split protocol or retraining is authorized by this
audit finding alone, and no effect size on reported benchmark metrics is known.

## Actual SNLI-VE Parquet follow-up, 2026-11-19

The supplied SNLI directory now contains all 160 Parquet shards with embedded
images, rather than author JSONL. The main YAML and a streaming adapter target
this source at `../data/SNLI-VE`; the previous JSONL configuration remains as
`snli_ve_jsonl.yaml`. Full metadata and all image occurrences were audited:
one train/test image-content reuse exists under different IDs. Official rows
are preserved with a precise declared exception; integrity reports keep
`exact_image_content_disjoint: false`. See [local audit](SNLI_VE_LOCAL_AUDIT.md),
[research assessment](SNLI_VE_RESEARCH_REVIEW.md) and
[runbook](SNLI_VE_RUNBOOK.md). No trained SNLI benchmark score is claimed.

## Research implementation update, 2026-11-19

Added same-backbone fusion controls, official three-class SNLI-VE preparation,
matched-seed ablation/sensitivity suites, test solver diagnostics, calibration,
fixed-batch profiling and paired prediction analysis. See
[RESEARCH_UPDATE.md](RESEARCH_UPDATE.md) for the current implementation map and
limits; entries below preserve previous audits. There are no newly measured
benchmark scores in this change.

## User-authorized separate MM clean protocol, 2026-11-18

The user chose a separately named clean protocol after the confirmed overlap
between ReCOVery/237 in train and MMCoVar/210 in validation. The MM YAML now
selects `data.split_protocol: clean_exact_pairs_v1`, priority
`[test, validation, train]`, preparation root
`data/MM-Health/prepared_clean_original_v1` and run name `clean_original_v1`.
Raw files and both earlier incomplete preparations remain intact. MiRAGeNews
configuration and completed results are unaffected.

The cleaner inventories all selected input articles, groups exact full-text and
processed-JPEG pairs, retains every member in the highest-priority represented
split and excludes lower-priority members only from new manifests. No article
is moved, relabeled or removed from raw metadata; all test memberships remain.
Same-split article multiplicity is retained, including valid cross-source IDs
in clean mode. Contradictory labels and reused canonical source/article IDs fail
across the complete input before exclusion; an empty retained split also fails.
Final strict content/source-ID leakage checks remain enabled.

`cleaning_report.yaml` records inventory/fingerprints, group decisions, excluded
IDs/reasons and kept IDs/splits, original/retained/excluded counts and class
counts, and source metadata path/SHA256/byte count. Retained rows identify
`official_split`, `data_protocol` and `pair_sha256`. The loader requires a
matching configuration snapshot and completed cleaning report, then verifies
retained ID/order/count/label/content hash against input inventory minus
exclusions. The report becomes complete only after final integrity/manifest
publication; generated excluded images are removed only within this fresh
preparation image directory. Raw/older preparations stay protected. Saved
configurations and evaluation identity/CSV/manifest
provenance distinguish clean results. The scientific output location is
`outputs/mm_health/clean_original_v1/evaluation/summary.csv`.

Run separately from the repo root, waiting for each stage to finish:

```bash
python scripts/prepare_data.py config/mm_health.yaml
```

```bash
python scripts/train.py config/mm_health.yaml
```

```bash
python scripts/evaluate.py config/mm_health.yaml
```

No dependency installation or extra CLI arguments are needed. Full server
preparation and the resulting clean counts/exclusions remain unverified until
that command finishes; no full-data clean run or MM scientific metric is claimed
here. This mode removes exact cross-split paired-content overlap only and still
uses original/original first-image pairing. It does not certify near-duplicate
freedom or reproduce the complete official variant/multiple-image benchmark.
Compare baselines on the same clean manifests rather than calling these results
directly comparable to published unchanged-official scores. The official mode
still rejects the overlap below; its blocker is historical evidence motivating
the user's explicit choice, not permission to disable integrity checks.

Current implementation verification: **69 cases, 68 passed, one Windows symlink
privilege skip** across the five suites listed below. No dependency was
installed. Fixtures stayed at four or fewer records per split; the connected
CPU case ran the stage's only epoch/update and only test pass.

| Exact command | Actual outcome |
|---|---|
| `python -B -m unittest discover -s tests -p test_clean_protocol.py -v` | 16 tests, 20.779s, OK |
| `python -B -m unittest discover -s tests -p test_data_contract.py -v` | 33 tests, 26.558s, OK (one Windows symlink skip) |
| `python -B -m unittest discover -s tests -p test_mm_duplicate_policy.py -v` | 7 tests, 14.318s, OK |
| `python -B -m unittest discover -s tests -p test_workflow.py -v` | 12 tests, 3.422s, OK |
| `python -B -m unittest discover -s tests -p test_clean_training_integration.py -v` | 1 test, 16.848s, OK |

The connected clean flow reduced fixture counts 3/2/2 to 2/2/2, loaded real
local tokenizer/image processors, used tiny test encoders with actual BMRGA
geometry, trained one epoch, printed the validation report, saved protocol and
threshold in best/last checkpoints, preserved bytes/history on no-op resume,
and printed the test report before writing protocol-attributed CSVs/manifest.
Other checks cover exclusion priority and full inventory, conflicting labels
and IDs before filtering, test membership/order, completed-audit loading,
tampered provenance/content and foreign-protocol result reuse. This is CPU
fixture verification, not real pretrained/GPU or full-data validation.

Configuration equality checks found only the authorized MM data settings, run
name and three preparation destinations changed. MiRAGeNews configuration,
models, generic training runner and requirements are unchanged. All 47 Python
files compiled in memory and 32 local documentation links passed. Full server
clean preparation, retained counts, training/evaluation metrics and matched
baseline comparisons remain pending.

## Historical MM official-membership blocker, 2026-11-18

The supplied second MM run completed within-split validation on all 5,776
articles but failed cross-split validation: `["MMCoVar","210"]` in validation
matches training content. A bounded read-only audit of the supplied raw copy
identified `["ReCOVery","237"]` in train with the identical 8,798-character
original text and byte-identical selected image; both raw labels are 1/reliable.
Hashes and limits are recorded in DATA_CONTRACT.md. Only two selected articles
and images were decoded; no raw data, split or training code was changed.

**BLOCKED: leakage-free training with the supplied official membership.** The
same-split retention fix behaved as intended (three train/two test duplicate
article records retained), and the strict cross-split guard correctly stopped
the run. No successful MM preparation, training or evaluation is established.
The full cross-split inventory, including test, is still incomplete. Do not
disable the guard or silently filter/repartition official records. A clean
protocol needs an explicit separate research decision and auditable exclusions;
the current raw files and production configuration remain intact.

## MM-Health same-split article collision, 2026-11-18

The supplied Vast run parsed all 5,776 MM article entries, then failed train
validation on identical selected text/image content at distinct canonical IDs
`["MM-COVID19","4415"]` and `["MM-COVID19","3815"]`. No successful MM
preparation, training or evaluation is established by this log; the failed
attempt left processed images without published split manifests.

A bounded raw-data check verified only those two train records: both raw labels
are 0 (unreliable), both original texts have length 120 and identical SHA256,
and their separately named selected images `4415_2.jpg`/`3815_2.jpg` have identical
raw bytes and decoded/re-encoded content. Both original image lists contain two
entries with different reference paths; second-image contents were not checked.
The targeted metadata
search scanned 42,857,778 bytes, stopped after two matches and decoded only two
images in memory. It did not preprocess the dataset or inventory all duplicates.

The [paper's article-based split](https://arxiv.org/html/2505.18685#S3.SS2)
and [official evaluator's per-entry loop](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/main_experiments/main_experiment.py#L43-L49)
support preserving distinct article membership. Neither source explicitly
documents a duplicate-content exception. The MM-only YAML policy
`within_split_duplicates: retain_same_label_articles` is therefore a documented
interpretation of the official article unit, not an author-approved dedup rule.
It retains same-source/same-label colliding content with distinct valid canonical
IDs, visible warnings and `integrity_report.yaml`. Duplicate IDs, label conflicts,
different-source collisions and every MM cross-split content/source-ID leak remain
errors. MiRAGeNews/default same-split rejection is unchanged.

MM manifests/images/logs now target fresh
`data/MM-Health/prepared_original_v2`, preserving raw files and the previous
incomplete output while retaining overwrite protection. The supported retry is
`python scripts/prepare_data.py config/mm_health.yaml`; train/evaluate follow only
after preparation completes. See [DATA_CONTRACT.md](DATA_CONTRACT.md) for hashes,
source evidence, handling rules and the restricted first-image protocol.

Full server image/content integrity and cross-split audit remain pending. Any
cross-split collision is a scientific blocker rather than grounds to silently
drop, move or accept official samples. No full-data training, measured MM score,
or complete official multiple-image/variant reproduction is claimed.

Verification: `python -B -m unittest discover -s tests -p test_mm_duplicate_policy.py -v`
passed all seven cases in 30.065s; the existing `test_data_contract.py` suite ran
33 cases in 39.701s, 32 passed and one Windows symlink-privilege skip. Total:
39 passed/one skipped. Tests use at most four fixture records per split, preserve
article IDs/counts, audit duplicate groups, construct one correctly paired batch
with real local tokenizer/image processing, reject label/ID/source/cross-split
conflicts, and protect failed outputs while allowing fresh-path retry. No epoch,
pretrained weight loading or full-dataset preprocessing ran locally. No dependency
installation was needed. MiRAGeNews YAML/model/training logic remain unchanged.
Both production configurations passed path/schema validation; an exact
configuration comparison found only the intended MM policy/output-path edits.
Imports, 44-file syntax checks, 30 local documentation links, whitespace and
two-example synthetic geometry forward/backward passed. Temporary test outputs
and caches were absent after cleanup; the real MM preprocessing retry remains
the next server verification step.

## Supplied preprocessing success and tokenizer dependency failure, 2026-11-18

The user's Vast log reports successful complete MiRAGeNews preparation under
`/workspace/BMRGA/data/Mirage-news/prepared`, including the reusable
`preparation_config.yaml` and these official split counts:

| Split | Samples | Label 0 (real) | Label 1 (fake) |
|---|---:|---:|---:|
| train | 10,000 | 5,000 | 5,000 |
| validation | 2,500 | 1,250 | 1,250 |
| test1_nyt_mj | 500 | 250 | 250 |
| test2_bbc_dalle | 500 | 250 | 250 |
| test3_cnn_dalle | 500 | 250 | 250 |
| test4_bbc_sdxl | 500 | 250 | 250 |
| test5_cnn_sdxl | 500 | 250 | 250 |

This is supplied server-log evidence, not direct remote inspection or a claim
that additional independent content/protocol audits were performed locally.
It confirms that the repository-local path correction reached preprocessing
completion for that run. MM-Health preparation remains unverified on the server.

The subsequent training log passes tiny RTX 5090 CUDA FP32/BF16 probes but stops
while loading the fast DeBERTa tokenizer: installed SentencePiece 0.2.3 requests
gencode 7.36.1 with Protobuf runtime 6.33.6. No encoder forward, model-level
memory calibration or training epoch is verified by that failed run. The
previous top-level imports missed this lazy generated-submodule dependency.

The repair narrows SentencePiece to `>=0.2.0,<0.2.3` while retaining
`protobuf>=4.25,<7`, and extends startup checks to the generated ModelProto and
Transformers conversion-loader path before model loading. For the affected
server, use `git pull --ff-only`, then one targeted
`python -m pip install "sentencepiece>=0.2.0,<0.2.3"`, followed by separate
`check_env.py` and `train.py` commands with the same YAML. Existing CUDA PyTorch
and completed preparations remain usable. Exact commands, primary sources and
compatibility limits are in [ENCODER_COMPATIBILITY.md](ENCODER_COMPATIBILITY.md).
Actual success with the repaired server packages and pretrained models remains
pending; no scientific training/evaluation result is claimed.

Current post-repair local verification: the runtime policy suite passed all
9 tests in 0.146s; encoder/runtime regressions ran 16 tests in 8.837s with
15 passed and one unavailable-CUDA skip. The new targeted command
`python -B -m unittest discover -s tests -p test_tokenizer_dependencies.py -v`
passed all 9 tests in 19.101s, including rejection of the exact simulated
7.36.1/6.33.6 VersionError before model loading, malformed/wrong schemas,
converter failures, disabled imports, slow-tokenizer selection, cache policy and
an actual two-text tiny SentencePiece-to-DebertaV2TokenizerFast conversion.
Combined: 34 cases, 33 passed and one CUDA skip. Direct generated-proto and converter
probes pass on the installed SentencePiece 0.2.2/Protobuf 6.33.6 pair. Local
Transformers 4.48.3 remains below the declared floor; target pretrained execution
on a supported server is still pending. No packages were installed locally,
no models/datasets were downloaded and no training epoch was run for this fix.

## Vast data-path correction and supplied hardware evidence, 2026-11-18

Both YAMLs now use repository-local `data.storage_root: data`, matching the
user's `/workspace/BMRGA/data/{Mirage-news,MM-Health}` listing. All dataset
raw/Parquet/JSON/image-search/prepared/log paths were aligned; no dataset files,
split membership or research outputs were moved or removed. The former sibling
`../data` defaults incorrectly resolved to `/workspace/data` on this instance;
preparation stopped there before parsing train shards. The listing verifies
folder placement only. Full shard inventory, real-data preparation and image
integrity remain pending.

The supplied actual server log passes all requirement/import/API checks and
tiny finite CUDA FP32/BF16 forward/backward on an RTX 5090 (31.36 GiB,
capability12.0, compiled sm_120). Reported versions are PyTorch2.15.0,
CUDA13.2 and Transformers4.57.6; auto precision selects BF16. This closes only
the minimal hardware probe for that instance, not real pretrained encoder
execution, model memory calibration or full benchmark/scientific validation.
The local CPU-only limitations recorded below remain historical local evidence.

For the first run, execute each stage separately from the repository root:

```bash
python scripts/check_env.py config/mirage_news.yaml
```

```bash
python scripts/prepare_data.py config/mirage_news.yaml
```

```bash
python scripts/train.py config/mirage_news.yaml
```

```bash
python scripts/evaluate.py config/mirage_news.yaml
```

Use `config/mm_health.yaml` for MM-Health. The combined `scripts/run.py` workflow
remains optional. Dependency installation is unnecessary for the already-passing
server stack. See [VAST_RUNTIME.md](VAST_RUNTIME.md) for the current path contract
and remaining verification boundary. The older sibling-layout notes below are
historical and do not describe the shipped defaults.

Verification for this path correction: both YAMLs passed `read_config` and
`validate_data_paths`; comparison against the previous commit confirmed only
`../data` to `data` path prefixes changed, with every other setting equal.
`python -B -m unittest discover -s tests -p test_data_contract.py -v` ran
33 tests in 50.746s: **32 passed, one Windows symlink-privilege skip**. These
checks used at most two temporary fixtures per split; no full dataset, pretrained
encoder, training epoch or research output was processed for this correction.

## Direct Vast runtime update, 2026-11-18

Current operation uses the existing Vast Python/CUDA container; no extra VM or
virtualenv is required. Use `python scripts/run.py config/mirage_news.yaml` or
the MM-Health YAML. Dependency/CUDA checks now run automatically before data/model
loading, so a separate check_env invocation and manual device/precision edits are
unnecessary. Existing compatible CUDA PyTorch is retained; training never installs
or replaces packages. Full current contract: [VAST_RUNTIME.md](VAST_RUNTIME.md).

Both YAMLs default to automatic device, precision, train/eval microbatches and
accumulation. Real CUDA startup probes choose a fitting candidate with optimizer/
gradient/headroom accounting; native BF16 is preferred, otherwise FP16. Geometry
remains FP32/TF32false. Effective optimizer batch32 and original learning rates
remain unchanged. Selected runtime plans are saved/restored, and actual CUDA
memory is logged. Auto workers retain the shared CPU-pool policy. No maximal
throughput or100%VRAM guarantee is claimed without measuring the rented device.

The unified workflow prepares/reuses protocol-matching manifests, automatically
requests verified resume, and evaluates/reuses only attributable complete results.
Changed test image bytes invalidate cached evaluation. Original stage scripts
remain available, with one YAML argument each.

Verified data fixes are now active: MM raw0→unreliable/raw1→reliable mapping,
source-scoped article identities retaining raw IDs, and narrowly logged real-pair
reuse for MiRAGeNews test2/test4 and test3/test5. No rows are silently dropped or
repartitioned. Original/original first-image MM remains a restricted protocol;
full image integrity, text-overlap implications and scientific comparisons remain
separate from this operational improvement.

Local verification: auto-batching8passed, runtime policy9passed, data32passed/
oneWindows skip, one connected CPU-auto pipeline passed (one epoch/update and
one five-split evaluation), workflow10passed. Selected regressions:127cases in
15.051s,125passed/twoOS-CUDA skips. Imports22modules and42Pythonfilescompile.
Actual CUDA calibration/OOM accounting is covered by mocks, not a GPU run;
pretrained loading is isolated with tiny local test factories in the connected
case. A real one-command local startup rejects unsupported Transformers4.48.3,
missinggdown and required-but-unavailableCUDA before preparation/model loading.
No packages or large models/datasets were installed/downloaded locally.

The setup commands and manual-runtime instructions in historical audits below
are superseded by this direct Vast workflow. CUDA/real-pretrained performance is
still unverified locally; no scientific-readiness claim follows from convenience.

## Task 6 final integration verdict, 2026-11-17

**PASS: local engineering integration. FAIL: current deployment environment.
UNVERIFIED: actual pretrained/GPU execution. BLOCKED: scientific benchmark
readiness.** The organized repository connects every production stage; it is
ready for controlled GPU validation, not certified for a full research run.
The authoritative pass/fail matrix, changed files and exact test selection are
in [FINAL_AUDIT.md](FINAL_AUDIT.md).

Verified evidence:

- One connected raw-Parquet-to-summary test passed in **18.062s**, with two
  samples per all seven official MiRAGeNews splits, one epoch/train batch/update,
  one validation batch, completed-epoch state/RNG resume and one five-split test
  pass. All six sklearn reports precede summary publication. Actual DualEncoders,
  projections, BMRGANet and geometry were used; pretrained loading alone was
  replaced by tiny local test backbones/processors.
- Final selected regression: **105 cases in 34.673s, 103 passed, two skipped**
  (Windows symlink privilege / CUDA unavailable). The connected case and three
  older separate training/evaluation cases were excluded to preserve this
  stage's one-epoch/one-evaluation budget. Seven focused final-audit checks then
  passed in **7.610s**, including the added resolved-CPU identity invariant.
- **18 modules imported; 34 Python files compiled.** All four scripts accept
  exactly one YAML argument and reject missing/extra arguments. Direct external
  imports are covered by requirements; no graph/GNN/generative architecture,
  placeholder implementation or silent exception handler was found.
- Unsafe train/environment/preparation log paths are now rejected before opening
  files; resolved runtime containment prevents checkpoint/manifest corruption.
  Encoder sizes/trust flags validate early. Auto workers account for main Torch
  threads and `training.worker_pool_budget: 2` simultaneous persistent pools.
  Resolved CPU thread count/affinity are included in strict resume identity.
- Official splits and production seed42/epochs12/batch16/eval32/accumulation2,
  BF16/dimension256/BMRGA/best-checkpoint defaults remain intact. No real dataset
  was processed. Temporary datasets, YAMLs, checkpoints, outputs, logs, caches and
  IDE metadata were removed; actual user data/research outputs were preserved.

Current environment is **not deployment-ready**: actual one-YAML check_env
returned1 for Transformers4.48.3 versus >=4.49,<5, and Torch2.8.0+cpu cannot
execute CUDA. `pip check` returned1 for pre-existing global mumin versus
pandas/Torch and typer versus Click conflicts. No dependencies were installed.
Train/evaluate do not run dependency preflight automatically; the explicit
successful check_env step below is mandatory before deployment execution.

Remaining scientific assumptions/issues:

- MM-Health numeric polarity is unaudited (`raw_label_mapping: null` intentionally
  refuses numeric labels), article identity/count discrepancies and selected
  original/original first-image semantics remain unresolved. The single-variant
  protocol differs from full official pairing. MiRAGeNews still needs complete
  real image/label/overlap auditing. D1 is open.
- Real target pretrained weights and supported-version execution, CUDA
  BF16/FP16/backward/scaler/fused optimizer, worker/pinning throughput, peak VRAM,
  Blackwell kernels and multi-epoch GPU resume remain unverified.
- The default ten-step PG solver is approximate; stationarity and identification
  on trained models remain scientific risks. Binary gating/relation bypass,
  equal-compute controls, >=3 paired seeds, corruption/intervention effects and
  statistical performance comparisons remain unmeasured. Static/no-joint are
  equivalent; matching parameter counts does not prove equal compute/capacity.

### GPU deployment commands (conditional, not executed locally)

The earlier venv/pinned-wheel recipe is superseded by the direct Vast runtime.
Use the Python/CUDA stack already provided by the instance:

```bash
python -m pip install -r requirements.txt
python scripts/run.py config/mirage_news.yaml
python scripts/run.py config/mm_health.yaml
```

Install only missing/incompatible project dependencies once; no additional VM or
virtualenv is required. The shipped YAMLs automatically select CUDA/precision,
calibrate memory-safe microbatches, preserve the effective batch budget and
perform startup checks. check_env remains an optional separate diagnostic.
Full actual-GPU profiling is still unverified locally. See
[VAST_RUNTIME.md](VAST_RUNTIME.md) for current behavior and evidence.

### Required full-data validation before production runs

1. Record source release revisions/checksums, exact shard/archive inventory and
   expected official split counts. Preserve all seven MiRAGeNews splits; exclude
   duplicate generic test shards. Resolve MM's reported total discrepancy from
   actual metadata rather than choosing a convenient number.
2. Audit actual labels from both classes, IDs and text/image references in each
   official split. Verify MM numeric polarity from source/evaluator evidence and
   actual records before setting raw_label_mapping; explicitly establish article
   identity scope and the original/original/image-index evaluation unit. Record
   the restricted-protocol decision; do not claim full official reproduction.
3. On the server, run full preparation with max_samples_per_split:null and fresh
   YAML output paths. Inspect class counts, full image decoding, label/ID checks,
   within-split duplicates, source-article and paired-content leakage before
   manifest publication. Treat failures as audit findings; do not drop rows,
   disable checks or change official membership to force success.
4. Archive the preparation log, source provenance/manifests, checksums, resolved
   configuration and environment lock. Preserve exact train/validation/test
   identities. Confirm preprocessing dimensions, selected-image correspondence
   and class mapping before full optimization.
5. After the actual pretrained GPU smoke passes, profile worker counts from
   4/8/12/16 that fit the server CPU budget, and
   batch/accumulation/prefetch settings with at most four samples per split first.
   Auto workers share CPU capacity across two pools; explicit settings are
   intentional overrides. BF16/checkpointing/fused AdamW/pinning/nonblocking and
   strict FP32/TF32false remain candidate settings, not measured 48–96GB fit.
   Record peak VRAM, step/solver time and loader throughput before scaling.
6. Verify uninterrupted versus resumed GPU updates across a multi-epoch server
   trial with the same planned horizon/config/source/packages/data. Conduct
   paired-seed ablations with common encoders/splits/budgets and >=3 seeds only
   after these gates; retain thresholds from validation and test each selected
   model without test-based selection.

Conditional production commands after those validations, using fresh run names
and full prepared paths in the production YAMLs:

```bash
python scripts/check_env.py config/mirage_news.yaml
python scripts/prepare_data.py config/mirage_news.yaml
python scripts/train.py config/mirage_news.yaml
python scripts/evaluate.py config/mirage_news.yaml

python scripts/check_env.py config/mm_health.yaml
python scripts/prepare_data.py config/mm_health.yaml
python scripts/train.py config/mm_health.yaml
python scripts/evaluate.py config/mm_health.yaml
```

Preparation is once per audited destination and refuses a rerun over existing
manifests/images. Resume uses the original run YAML with only resume:true and
permitted reporting changes; do not extend epochs or alter the schedule horizon.
Evaluation writes under the run's exclusive evaluation subdirectory and refuses
existing outputs. None of these full-data/GPU commands was executed locally.

## Task 5 evaluation and ablation completion on 2026-11-17

Local evaluation/ablation implementation and fixture verification are complete. Best validation checkpoint and saved threshold are the defaults; all inference-affecting geometry/model/data settings are compared before encoder loading. Direct sklearn reports for every test split precede all CSV writes. Exclusive evaluation directories, checkpoint byte hashes, data/source/package attribution, stable numeric-class summary columns and paired-seed budget IDs prevent silent result mixing. Exact details and changed files: [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).

All nine YAML modes are implemented: default BMRGA, static, no joint, both single directions, no preservation, no learned relation, independent bidirectional optimization, and exact parameter-count conditional gating. The default coupled objective and gradients remain unchanged. No-joint is provably equivalent to static; controls do not constitute empirical evidence of novelty or superiority. See [ABLATIONS.md](ABLATIONS.md).

`python -B -m unittest discover -s tests -v`: **102 tests in 30.314s, 100 passed, 2 skipped** (CUDA unavailable / Windows symlink privilege). Six mathematical/integration ablation tests passed, including all modes/C2-4 backward, directional response, constraints and matched active parameter counts C2-4/r8,16. Evaluation checks used two examples per each of the five official MiRAGeNews tests and two MM test examples, local processors, tiny encoders and actual BMRGA. Reports-before-summary, threshold restoration, predictions/probabilities/IDs, config/metadata rejection and output collision checks passed. A final five-test evaluation rerun after adding collision-safe log validation passed in 15.622s. No full benchmark, target pretrained training or measured multi-seed ablation was run. Temporary fixtures and outputs were removed; production training values and official split lists were preserved.

The prior partial-inference-config audit blocker below is now fixed. Real-data semantics/integrity, supported pretrained/CUDA execution, multi-epoch GPU continuity, profiling and scientifically measured ablations remain open. The installed Transformers version remains below the declared supported floor.

## Task 4 training-engine completion on 2026-11-17

The local training/validation implementation is complete: correct weighted effective-window accumulation, AMP/clipping/update accounting, fixed-horizon scheduler, direct per-epoch sklearn report, validation-only threshold selection, early stopping, finite atomic serialization and complete format-2 epoch checkpoints. Resume checks semantic configuration, train/validation record+image hashes, source/package/build identity, scheduler horizon, history/threshold/early-state consistency and restores RNG last. Current and best thresholds are separate. Committed `last.pt` can recover the corresponding best/CSV artifacts. See [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md) for every changed file, equations, commands and verification limits.

Final command `python -B -m unittest discover -s tests -v`: **89 tests in 28.625s, 87 passed, 2 skipped** (Windows symlink privilege / unavailable CUDA). Eleven engine tests include one actual-entrypoint fixture epoch, four train/four validation examples, batch2, accumulation2, trainable tiny encoders and real BMRGA geometry; finite gradients, optimizer updates, tqdm, printed sklearn report, validation-only tuning, complete checkpoint load, RNG/history preservation and artifact recovery passed. Next-update optimizer/scheduler continuity and history append were checked with tiny units, without another training epoch. No real dataset, target pretrained weight or test split was trained/evaluated. Production YAML numerical settings were preserved and temporary smoke artifacts removed.

At the Task 4 handoff, real pretrained/CUDA execution, worker throughput and multi-epoch GPU resume remained unverified, and evaluation still compared only part of the inference configuration. Task 5 repaired that evaluation defect; Task 6 verifies the connected pipeline and strengthens runtime integrity. Actual GPU, real-data and scientific gates remain open as recorded in the current verdict above.

## Task 3 mathematical completion on 2026-11-17

Local mathematical implementation/verification is complete under the finite projected-gradient contract. The demonstrated fixed-step oscillation is corrected by a per-sample, autograd-attached Lipschitz step cap, preserving the joint objective. The exact nonnegative trust box, finite/convex configuration validation, optional attached trace, stationarity/rank/relation diagnostics and independent tiny active-set QP checks are implemented. Both YAMLs retain the 10-step budget and original initialization values, with explicit safe-step settings and TF32 disabled for FP32 numerical checks.

Commands: `python -B -m unittest discover -s tests -p test_geometry.py -v` (**16 passed**), reference suite (**4 passed**), then full `python -B -m unittest discover -s tests -v`: **64 tests in 28.730s, 62 passed, 2 skipped** (Windows symlink privilege / no CUDA). Math checks used two synthetic examples, C2/3/4, K2/3/4, ranks8/16, no pretrained encoders or datasets. All iterate constraints/gradients, PSD/affine distances, analytic/autograd/finite-difference derivatives, both directions and an actual nonproportional metric/class-rank change passed.

The default remains approximate: a four-variable example had unit projected residual 0.238 after 10 updates versus 9.10e-15 after 2500 double-precision updates against the independent reference. Binary conditional gating and relation-based classifier control remain possible; a bounded synthetic relation-bias intervention demonstrated local decision control. These are scientific limits, not claims of empirical shortcut frequency or novelty. See authoritative [CORE_SPEC.md](CORE_SPEC.md) and executed interventions in [GEOMETRY_RISKS.md](GEOMETRY_RISKS.md). GPU solver throughput/precision and matched empirical ablations remain unverified.

## Supplied data paths on 2026-11-17

The datasets are now available at sibling `D:/task-November/data/{Mirage-news,MM-Health}`. YAML paths were aligned with this flat, already extracted layout through `data.storage_root: ../data`; processing outputs stay in each dataset's `prepared/` child. Path validation now supports the declared storage root, preserves dataset identity and permits flat raw roots without permitting configured source paths inside prepared outputs. MM archive extraction is disabled and its archive list is empty.

Only bounded read-only inspection was performed: MiRAGeNews Parquet footer schemas/counts and four MM train articles from the first 128 KiB with existing image references. MM numeric label polarity and full real-data integrity remain pending. The follow-up regression command `python -B -m unittest discover -s tests -v` ran **44 tests in 20.880s: 42 passed, 2 skipped**. No real dataset was preprocessed or modified. See [DATA_CONTRACT.md](DATA_CONTRACT.md).

## Task 2 completion on 2026-11-17

Encoder/runtime implementation and the user-authorized lightweight isolation smoke are complete. Final command `python -B -m unittest discover -s tests -v`: **42 tests in 26.942s; 40 passed, 2 skipped** (Windows symlink privilege and unavailable CUDA). Two raw text/PIL image examples passed real local AutoTokenizer/AutoImageProcessor processing, tiny randomly initialized DebertaV2/SiglipVision forward, `[2,256]` projections and finite backward. Freeze/unfreeze, gradient checkpointing, schema fallback, exact vision-only weight extraction, optimizer parameter coverage, CPU fallback and worker configuration also passed.

`python -B scripts/check_env.py config/mirage_news.yaml` exited **1** as required: installed Transformers 4.48.3 does not satisfy `>=4.49,<5`. Other declared package checks/imports and all three Auto API imports succeeded. CPU-only hardware was correctly reported with no VRAM value. Requirements now declare Torch >=2.6 for current DeBERTa binary loading, Transformers 4.x and protobuf. A single isolated 4.49 installation attempt failed to obtain a distribution from the configured package source; no package was installed or retried.

The explicit Task 2 request authorized this encoder/runtime work while D1 real-data validation remains open. Mathematical objectives were unchanged. Minimal engine edits only connect configured device/transfers and choose fused AdamW from parameter devices. Real target pretrained weights, supported-version execution, GPU BF16/VRAM and Blackwell execution remain **unverified**, so D2's real-pretrained/GPU gate is still open. Historical starter checkpoint migration is not claimed after excluding the unused SigLIP text tower. See [ENCODER_COMPATIBILITY.md](ENCODER_COMPATIBILITY.md) and [ENCODER_SOURCES.md](ENCODER_SOURCES.md).

## Completion work on 2026-11-16

Task 1 follow-up completed dataset engineering within the declared source contract: confined YAML/manifest/image paths; locked official split lists; original MM IDs and source traversal/shard provenance; same-split duplicate detection; strict original/original selection and exact image search; bounded smoke metadata and refused full smoke extraction; CRC/collision-checked archives; and preprocessing-only logs/progress. Final fixture suite: **26 tests, 25 passed, 1 symlink-privilege skip**, including both real local-processor batches and actual preparation entrypoint. See [DATA_CONTRACT.md](DATA_CONTRACT.md) for current verified mappings, policies, outcomes and pending raw-data evidence. No model or training implementation changed. This completes the locally verifiable Task 1 work allowed by the fixture fallback; it does not close the real-data D1 gate.

**Repository completion is not achieved.** D1 still requires audited MM-Health label/pairing semantics and full real-data integrity. Official files were absent at the initial handoff but are now supplied in sibling storage as recorded above; the repository-local fixture skeletons retain their `.gitkeep` files. At the initial data-stage handoff, model and engine work was deferred under AGENT_PROMPTS Prompt 1; subsequent explicit Task 2 authorization and completed local work are recorded above.

Implemented in the data stage: strict normalized manifest/schema/image validation; explicit MM-Health variant/image-index selection metadata and source article IDs; numeric label mapping required in YAML; conflicting/malformed split declarations rejected; pair and article leakage checks before manifest publication; existing preparations protected from overwrite; preprocessing settings moved into YAML. Tests construct at most two records per split, use temporary auto-cleaned fixture directories, exercise the actual preparation entrypoint, and download nothing. Detailed files, commands and outcomes are in [VERIFICATION.md](VERIFICATION.md).

Historical audit findings and current follow-up:

- [SOURCE_AUDIT.md](SOURCE_AUDIT.md): official MM-Health numeric-label ordering may oppose the starter ordering; this is evaluator-based inference, not raw-label verification. Single-variant/one-image selection differs from the official full pairing protocol.
- [ENGINE_AUDIT.md](ENGINE_AUDIT.md): Task 4 repaired checkpoint thresholds, training resume/config validation, accumulation, loss/F1 aggregation, AMP scheduler accounting and RNG isolation. The final evaluation inference-config comparison remains open; current evidence is in TRAINING_PROTOCOL.
- [GEOMETRY_AUDIT.md](GEOMETRY_AUDIT.md) is the historical fixed-step audit. Task 3 corrected its numerical blocker and completed local mathematical checks; [CORE_SPEC.md](CORE_SPEC.md) records current guarantees and the still-open identification/bypass risks.

Current local environment: Python 3.10.0, PyTorch 2.8.0+cpu (CUDA unavailable), Transformers 4.48.3 (below declared floor), with existing global pip conflicts documented in ENGINE_AUDIT. NVIDIA RTX 3050 hardware was visible to `nvidia-smi`, but the Python build cannot use it. No package was installed, target model downloaded, full dataset processed or real dataset evaluated. Task 4 ran one fixture epoch per integration-test invocation. Task 2 dependency revisions and the single unsuccessful isolated install attempt are recorded above.

| Gate | Current evidence and status |
|---|---|
| D1 | Local adapter regressions pass; actual labels, pairings, image paths, counts and overlaps require official data; **open** |
| D2 | Encoder/runtime engineering and tiny real architecture isolation passed; target pretrained/GPU execution and supported-version matrix **unverified** |
| D3 | Local CPU mathematical verification completed for safe finite PG; output remains approximate, GPU profiling/empirical mechanism claims unverified |
| D4 | Training/validation/test protocol and bounded CPU checks complete; real-pretrained/GPU validation and multi-epoch GPU resume **unverified** |
| D5 | All required controlled modes implemented and synthetic gradients checked; paired-seed scientific comparisons **unmeasured** |
| D6 | No benchmark experiment or performance result produced; **open** |

## Done in first-stage project

1. Source tree grouped by responsibilities: configuration; source-specific normalization and strict data audit; two Transformer encoders; PSD low-rank geometric representation; fully implemented bidirectional unrolled solver; supervised train/eval; metrics and serialization.
2. Exactly one YAML positional argument in all four executable scripts; config validation and project-root paths; no internal manually typed dataset location.
3. TQDM progression: Parquet/image extraction or JSON processing; validation + exact cross-split duplicate audit; train/validation/test loader steps; validation binary threshold search; writing evaluation results. Also explicit INFO checkpoints and major phases.
4. `classification_report` is called **directly from sklearn** on each validation epoch and every test split; output dictionary for CSV class metrics also comes directly from sklearn.
5. Validation-based selection and threshold tuning (no test leakage); early stop, best/last resume checkpoints; FP32 geometric core under BF16/FP16 encoder AMP; gradient clipping, AdamW separate backbone/head learning rates, LR schedule, worker auto-config and strict image decode.
6. Per-split prediction CSV, confusion CSV, test `summary.csv`, training history CSV, log and resolved YAML.
7. Configured for the two selected benchmarks, MM-Health Task 1 and MiRAGeNews official split filenames.

## Verified during generation

- Python syntax compiled for all source files.
- Pure PyTorch geometry forward/backward tested with synthetic image/text vectors and 2/3 class configurations, including no graph/LLM dependencies.
- Synthetic-manifest preprocessing, split integrity and loader logic tested on a tiny test set without downloading full data (see testing note after generation).
- **Not** tested during initial generation: real pretrained backbone download or complete 7 GB MM-Health raw conversion; full GPU training; official benchmark metrics. The initial environment was reported as CPU-only without Transformers; the current environment audit above supersedes that historical environment description.

## Deliberate limitations / blockers

### Scientific

- The solver **is not an exact differentiable QP**. It performs finite projected gradient iterations on a jointly coupled convex piecewise-quadratic objective with hard trust-region constraints and squared-hinge preservation penalties. It is differentiable through unrolling, but global optimality/convergence is not established.
- The relational operator can absorb classification information. It is a small bounded class-anchor transform, NOT guaranteed to represent causal image-text evidence. Prior-work audit and matched-compute baselines are mandatory before novelty claim.
- Margin stability based on separation of baseline class decisions is a proxy; confidence and margin are not proof of correctness. Corruptions/counterfactual tests required.
- A low-rank PSD metric is represented by nonnegative basis weights plus epsilon identity; *feature embeddings* and prototypes are trained end-to-end.
- Multi-subprototypes give >1 geometry anchor even for binary task, but do NOT automatically solve the identifiability/degenerate gating problem.

### Dataset

- MM-Health's published schema and split table are not a substitute for inspecting the released JSON/ZIP. The adapter fails loudly if real schema/pairing does not conform; see DATA_CONTRACT.md for required audit and exact source code to adjust.
- Full original MM-Health publication considers human and AI-generated pair variations. Starter picks one variant of text+image per row, initially `original/original`. This is a **different experimental protocol** unless proven otherwise. Do not report it as official reproduction.
- MiRAGeNews source card has train, validation, five explicit tests; prep ignores duplicate generic test parquet files by selecting named splits.
- Exact text+image duplicate audit is strict; may flag overlaps in valid benchmark source. Don't disable or deduplicate silently—document and approve protocol.

### Software

- Transformers pretrained runtime compatibility is unverified. The configured SigLIP 2 FixRes checkpoint uses existing `siglip` classes, and the declared floor remains `>=4.49`. Native `siglip2`/NaFlex requires ordinary Transformers `>=4.50.0` and is outside the current adapter contract. See SOURCE_AUDIT for tagged upstream sources; older-version or all-release compatibility is not promised.
- No exact CUDA/runtime claim: test production wheel against `nvidia-smi`/Blackwell first, then profile worker count and QP iterations.
- Format-2 epoch resume now enforces saved semantic settings, planned horizon, train/validation byte hashes and source/package/build identity with complete RNG/history/stopping state. Full real-pretrained multi-epoch GPU equivalence and a deployment package lock remain unverified; see TRAINING_PROTOCOL.

## Completion gates

| Gate | Deliverable | Minimum objective check |
|---|---|---|
| D1 | MM-Health real-data adapter protocol validated | Count, sample ID + image/text pairs, true labels train/val/test, image decode + split overlaps |
| D2 | Encoder+GPU runtime validated | BF16 FP32 boundary, shapes, backward, 2-3 example batches, peak GPU memory |
| D3 | Solver validated | Finite residual, constraints, finite-difference gradients, comparison with independent small exact QP |
| D4 | Evaluation protocol locked | No test tuning, reproducible validation threshold, same real dataset splits |
| D5 | Mechanistic ablations | static / independent / no preservation / no relation / matched fusion |
| D6 | Performance | >=3 seeds, statistical analysis, real summary.csv, corruption interventions |

Do not label a gate complete without logs and evidence. Remove temporary smoke scripts and `.idea/` before release; no smoke files are included in the repository.
