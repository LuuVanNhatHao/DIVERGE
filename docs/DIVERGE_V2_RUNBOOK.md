# DIVERGE v2 deployment and execution runbook

Run from the repository root. Use the existing Vast.ai Python environment;
creating another virtual server or virtual environment is not required. V1
entry points/configs remain historical. **V2 uses `tools/diverge_v2.py`**, because
adding a script under `scripts/` would change the v1 numerical inventory.
`--help` lists the implemented interface; there is no implicit training action.

## Source and environment

The release branch is `diverge/v2-prototype-geometry`. Update the source on Vast
before executing these commands:

```bash
git fetch origin
git switch --track origin/diverge/v2-prototype-geometry
```

If that branch already exists locally, use `git switch diverge/v2-prototype-geometry`
followed by `git pull --ff-only`. Pin the actual reviewed commit on Vast, retain its numerical source inventory and
do not pull/change numerical code during a running experiment. Numerical or
protocol changes require a new protocol root, not deletion of an old lock.

```bash
git rev-parse HEAD
git status --short
python tools/diverge_v2.py audit --config config/diverge_v2_mirage_news.yaml
python scripts/check_env.py config/diverge_mirage_news.yaml
```

The environment checker inspects imports, versions and kernels without
downloading encoders. If dependencies are missing, install once in the current
environment, then rerun the check. Do not repeatedly install during training.

```bash
pip install -r requirements.txt
```

Keep the compatible CUDA PyTorch provided by the Vast image when it passes the
check. Requirements retain torch>=2.6,<3 and transformers>=4.49,<5; native
SigLIP2/NaFlex is outside the inherited FixRes adapter contract. The actual
configured encoders are pinned `microsoft/deberta-v3-base` and
`google/siglip2-base-patch16-224`. No new production dependencies are needed.
The local CPU environment has transformers 4.48.3, below this production floor;
its synthetic tests do not validate the real checkpoints or Blackwell kernels.
Local inspection also finds `gdown` missing; this inherited acquisition dependency
must satisfy the environment checker on Vast even when prepared data is reused.

## Data contract and bounded smoke

Reuse existing valid prepared data. Preparation is unnecessary when manifests,
images and their preparation/integrity reports already exist. For a fresh raw
bundle only, the unchanged adapters accept exactly one YAML argument:

```bash
python scripts/prepare_data.py config/diverge_mirage_news.yaml
python scripts/prepare_data.py config/diverge_mm_health.yaml
```

These are **researcher-only full preparation commands**, not local smoke tests.
V2 inherits paths/schema/runtime from its `reference_config`; changing paths
must be explicit in a versioned reference YAML and new protocol, without
rewriting historical YAMLs. MM-Health remains original text/image index 0,
`clean_exact_pairs_v1`, raw 0->unreliable/raw 1->reliable; internal labels are
0=reliable and 1=unreliable. MiRAGeNews retains train/validation/five named tests.

The following tested commands create and automatically remove bounded schema
fixtures. They do not touch the real prepared/raw dataset, use CUDA or download
weights. Each uses 10 train-role fixture items partitioned into five groups of
2, plus 2 official-validation and 2/test-split fixture items: 22 total for
MiRAGeNews, 14 for MM-Health. There are exactly 7 neural optimizer updates:
one base, one evidence, one joint, two CAR and two utility updates. Each stage
has one epoch. The smoke performs an intentional epoch-boundary interruption,
compatible resume, evaluation, report exclusion and checkpoint cleanup.

```bash
python tools/diverge_v2.py smoke --config config/diverge_v2_mirage_news.yaml --device cpu --max-samples 32 --max-steps 10
python tools/diverge_v2.py smoke --config config/diverge_v2_mm_health.yaml --device cpu --max-samples 32 --max-steps 10
```

The complete local verification harness, also tested, is:

```bash
python -B tests/verify_diverge_v2.py
```

It records commands, exits, tests/skips, numerical errors and source identities
under `docs/verification/diverge_v2_tests.*`. It never launches a cohort. Tests
and tiny encoders live under `tests/`; there is no synthetic production encoder.

For an optional researcher GPU check using **already cached** real weights:

```bash
DIVERGE_V2_REAL_ENCODER_PREFLIGHT=1 python -B -m unittest discover -s tests -p test_diverge_v2_hardware.py -v
```

This explicit opt-in uses local-files-only loading, two examples and no optimizer
updates. It checks real forward/backward and tiny CPU/GPU solver agreement,
records peak allocated VRAM, and fails if the cache/dependencies are incompatible.
It is unexecuted locally; no real-encoder compatibility pass is claimed.

## Stage A: development only (researcher execution)

```bash
python tools/diverge_v2.py plan --phase development --config config/diverge_v2_mirage_news.yaml
python tools/diverge_v2.py preflight --phase development --config config/diverge_v2_mirage_news.yaml
python tools/diverge_v2.py run --phase development --config config/diverge_v2_mirage_news.yaml --resume
python tools/diverge_v2.py summarize --config config/diverge_v2_mirage_news.yaml
python tools/diverge_v2.py report --phase development --config config/diverge_v2_mirage_news.yaml
```

The plan has A0-A11 x seeds [7,42] = **24 runs**. It is planning-only, with no
processor/model initialization. Preflight validates the current environment,
official train manifest and immutable group-disjoint roles; it does not open
official validation or test. Training stages have caps 4/2/6 and per-stage early
stopping (patience 3), not a fixed 12-epoch promise. Auxiliary refits and diagnostics
add work, so time is not simply epochs times a past v1 epoch duration.

Initial roles: 65% fit / 15% R / 10% calibration / 10% development by independent
groups; calibration splits into A/B. Actual counts and all exclusions/group
limitations are recorded. Official validation/test membership is unchanged.
Development is the mean of per-view clean/stress macro F1; stress is synthetic
photometric shift, not real generator OOD. Thresholds/checkpoints/temperatures/
Platt fits/utility fits/matching/selection never fit official test data.

### Recovering an unfinished published development protocol (2026-12-05)

The initial `c84acc6` release could complete preflight but fail before training
with `Immutable cohort record differs: .../data_roles.json`. Python integer
label-count keys became strings on JSON readback. Their serialized bytes/seal
and all sample assignments were the same, but the in-memory dictionaries were
unequal. The correction stores these metadata keys as strings from the start.
The SentencePiece byte-fallback warning is unrelated to this exception.

A later reported failure completed `A0__seed_7` joint training but stopped in
`probes.py` with a divide-by-zero warning followed by
`Calibration values/targets must be finite and paired`. FP32 can round
`1 - 1e-8` to 1, defeating the intended confidence clipping. Confidence-to-logit
conversion now casts to FP64 **before** clipping and uses `log(p)-log1p(-p)`
in both probe fitting and evaluation. Invalid probabilities and genuinely
nonfinite calibration inputs still fail explicitly. This changes post-training
correctness-baseline diagnostics, not the DIVERGE training objective/solver.

For either failure on an unfinished protocol from the original c969 source or
the metadata-corrected 3d7 source, update the release branch and run each command
separately, from the repository root:

```bash
git pull --ff-only origin diverge/v2-prototype-geometry
```

```bash
python tools/diverge_v2.py repair-diagnostics --phase development --config config/diverge_v2_mirage_news.yaml
```

```bash
python tools/diverge_v2.py run --phase development --config config/diverge_v2_mirage_news.yaml --resume
```

The repair verifies the exact installed patch against both published source
inventories, all original protocol/config/role bindings and retained selected
stage-checkpoint byte hashes. It refuses other numerical edits, corrupt weights,
changed configuration, completed diagnostic evidence or a frozen/officially
evaluated protocol. An existing successful production preflight is required;
its original receipt is preserved. No dataset, role lock, plan, optimizer, RNG,
checkpoint or threshold is rewritten and no encoder is initialized by repair.
There is no generic source-mismatch bypass.

The full actual execution source changes to
`450eaabe3dde6e8993646ca1b89a9b1798b8be1868412bd0462d7062d2102751`.
Original plan/checkpoint bindings remain attributable to their original source.
The explicit compatibility receipt records both different identities, the exact
reviewed patch, original source inventory, verified stage hashes and original
failure contents. It is retained under `source_continuations/` and copied into
`development/source_continuations/` for portable phase exports. Run completions
and newly saved checkpoints record their actual execution source separately.
Other source edits and package/config/data/role changes remain rejected.

If all three stage-completion markers and their selected checkpoints are valid,
`--resume` skips all completed training stages and retries diagnostics using the
selected joint `best.pt`. Otherwise it follows the normal compatible
epoch-boundary resume rules. The progress counter increases only after the
whole run completes. A transient `failure.json` is excluded from the immutable
success manifest before the controller retires it; this repair preserves its
original contents in the continuation receipt.

Keep all locks, checkpoints and prepared data. A repair refusal requires
inspection of the indicated evidence. Fresh installations use the normal Stage
A commands and do not need recovery. The older `repair-preflight` action remains
for pinned reproduction of the metadata-only 57a7347 transition; it is not the
recovery command for this updated source.

Read `development/selection_summary.{json,csv}` and diagnostic failures. The
candidate recommendation uses mean across both views/seeds, then worst
seed-averaged view, lower solver steps and arm ID, with YAML tie tolerance.
Freeze requires your **explicit candidate**, complete registered development
decisions (failures remain recorded) and qualified auxiliary estimates when a
directed candidate uses them. Example only, if the evidence supports A6:

```bash
python tools/diverge_v2.py freeze --candidate A6 --config config/diverge_v2_mirage_news.yaml
```

This command is not an instruction to choose A6 regardless of results. A local,
static or direct-score candidate may be preferable; the selection lock records
its actual family and whether the declared minimum development gain was met.
No new v2 scientific results exist locally, so no candidate is currently frozen.

## Stage B: locked core cohort and disk-safe evaluation

Only after the researcher freeze:

```bash
python tools/diverge_v2.py plan --phase core --config config/diverge_v2_mirage_news.yaml
python tools/diverge_v2.py preflight --phase core --config config/diverge_v2_mirage_news.yaml
python tools/diverge_v2.py run-evaluate --phase core --config config/diverge_v2_mirage_news.yaml --resume
python tools/diverge_v2.py report --phase core --config config/diverge_v2_mirage_news.yaml
python tools/diverge_v2.py export --phase core --config config/diverge_v2_mirage_news.yaml
```

`run-evaluate` is an **explicit post-freeze test action**: train one registered
run, fit control matching on development, test at its saved threshold, verify
raw results/diagnostics, then apply the YAML retention policy. Development rejects
this action. It prevents retaining checkpoints for the entire core cohort before
testing. `run` remains train-only; `evaluate` separately evaluates selected
completed runs. Train-only all-run use can require much more disk; the configured
free-space reserve stops before unsafe writes instead of deleting old artifacts.

The principal distinct cohort is **11 arms x 5 seeds = 55 runs**, seeds
[7,13,42,44,46]. Exact duplicate recipes are aliased, not trained twice; e.g.
selected local-only B8 aliases B6, yielding 50. Chosen extensions add explicitly
registered isolated removal/constant controls. The printed plan is authoritative.
This is a new matched-role cohort; historical v1 results are not substituted.

Selected execution and resumption are also supported:

```bash
python tools/diverge_v2.py run-evaluate --phase core --config config/diverge_v2_mirage_news.yaml --run-id B8__seed_42 --resume
python tools/diverge_v2.py status --phase core --config config/diverge_v2_mirage_news.yaml
python tools/diverge_v2.py evaluate --phase core --config config/diverge_v2_mirage_news.yaml --run-id B8__seed_42
python tools/diverge_v2.py prune --phase core --config config/diverge_v2_mirage_news.yaml
```

Resume is epoch-boundary, including optimizer, scheduler, AMP scaler, auxiliary
optimizers, RNG, history, patience and resolved batching. An interrupted partial
epoch restarts from its last completed epoch. Changing numerical files/package
versions/data/roles/recipe is rejected. A model-only load is not an optimizer
resume. Completion skips require verified source/config/data and artifact receipts.

## External MM-Health, same frozen recipe with new target training

```bash
python tools/diverge_v2.py plan --phase external --config config/diverge_v2_mm_health.yaml
python tools/diverge_v2.py preflight --phase external --config config/diverge_v2_mm_health.yaml
python tools/diverge_v2.py run-evaluate --phase external --config config/diverge_v2_mm_health.yaml --resume
python tools/diverge_v2.py report --phase external --config config/diverge_v2_mm_health.yaml
python tools/diverge_v2.py export --phase external --config config/diverge_v2_mm_health.yaml
```

Minimum B1/B2/B3/B4/B6/B8/B9 x five paired seeds = **35 if distinct**, with aliases
and selected-extension controls declared. This is external target retraining,
not zero-shot transfer. MM-Health uses the MiRAGeNews recipe lock before test;
its own held-out train roles fit its estimators/calibrators/thresholds. Previously
inspected benchmarks remain exploratory; this procedure does not manufacture
an untouched confirmatory benchmark.

For the combined twelve-table report and portable raw-artifact ZIP:

```bash
python tools/diverge_v2.py report --phase combined --config config/diverge_v2_mirage_news.yaml --with-external config/diverge_v2_mm_health.yaml
python tools/diverge_v2.py export --phase combined --config config/diverge_v2_mirage_news.yaml
```

## Outputs, retention and interpretation

Roots are `outputs/experiments/<dataset>/diverge_v2/prototype_resolved_initial/`.
Each phase has its immutable plan and per-run directories. `data_roles.json`,
`selection_lock.json`, source inventories, effective configs, calibration records,
training histories, checkpoint receipts, raw test predictions, confusion matrices
and diagnostics are attributable. Training history is JSON, not a training-log
CSV. Test CSVs are in each run's `evaluation/`; development CSVs are separately
labeled inputs required for scientific selection/reproducibility.

CSV reports are under `reports/<phase>/<content_hash>/`; `reports/<phase>/latest.json`
identifies the exact revision. Download the ZIP in `exports/` for portable CSV,
JSON, Markdown, LaTeX/DOCX and raw predictions/manifests; checkpoint weights and
training log files are excluded. Combined export includes both benchmark roots.

YAML retention is explicit and confined to owned v2 runs. After verified raw
CSVs and planned diagnostics, retire `last.pt` and stage parents. Preserve final
`best.pt` while test/matching dependencies remain; keep A6/B8 best checkpoints by
default. Other completed runs can retire their best after dependencies finish.
Receipts preserve original hashes/bytes and pending reasons. Planned development
interventions finish before retirement; unplanned future interventions on a
retired checkpoint require an explicit researcher rerun. No v1 artifact is deleted.
Changing the retention policy changes the immutable protocol; do not edit locks.

Every test classification_report is the actual sklearn report and precedes
summary.csv. Metrics use fractions; MiRAGeNews primary is mean MF1 of tests 2-5
per seed, then mean/sample SD over seeds. ID test1 and pooled OOD are separate.
Five-seed uncertainty is exploratory; exact two-sided sign-flip p cannot be below
0.0625 for five nonzero pairs. Fixed-family Holm preserves missing/ineligible
members. Group bootstrap is conditional on trained models and incomplete source
groups, not a substitute for seed uncertainty. `outside_tolerance`, unqualified
FP64 references, one-class calibration failures and pending rows remain visible.

The production dispatch commands above are implemented and unit/integration
checked with bounded fixtures/stubs. Their full-data/CUDA execution is **unrun**;
preflight on the actual Vast installation is required. No SOTA or research
readiness claim follows from local smoke success.
