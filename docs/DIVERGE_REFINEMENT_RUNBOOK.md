# DIVERGE: audit the completed 45 runs and investigate a development recipe

This workflow adds **zero training runs and zero optimizer steps**. It executes
only on the researcher's Vast/Linux machine, apart from the plan command and
bounded synthetic unit tests. Its results are development investigations, not
newly trained methods or independent OOD verification.

The historical `src/diverge_direction`, `src/diverge_v2`, shipped direction jobs,
45-run registry, approvals, report and model bundles remain unchanged. The new
code lives in `src/diverge_refinement`; all outputs use a separate namespace.

## Prerequisites

Run from the original Vast repository `/workspace/DIVERGE` containing:

```text
outputs/experiments/mirage_news/diverge_v2/recipient_geometry_45_v1/
```

The source report is pinned to
`31c6fbef42450a96d7fa9f6abb3018fac4071a3a13915aa55d5e6507f2fb6344`.
Keep all metadata, the original frozen NPZ/reference CSV archives, the five D8
inference bundles and D4/D5 control bundles, prepared Mirage-news data and the
existing encoder cache. Optimizer/best/last checkpoints are not required. A
reports-only download does not contain the required bundles or frozen tensors.
The launcher enforces offline encoder loading; it does not download weights.

Data preparation and dependency installation already completed for the 45-run
study need not be repeated. Use the same Python environment as that study;
strict inference bundle checks bind the numerical package versions.

```bash
git pull origin main
python tools/diverge_refine.py config/diverge_refinement_jobs/plan.yaml
```

## Execute everything up to a concrete recipe proposal

```bash
python tools/diverge_refine.py config/diverge_refinement_jobs/investigate.yaml
```

This is the recommended sequential launcher. It performs all steps below and
prints the report path, results-only ZIP and an unapproved recipe proposal.
It does not run `train_all`, `finish_all`, authorize a new test or train a model.

For separate execution, or to inspect an intermediate result:

```bash
# 1. Verify 45 completions, source/report integrity, selected epochs, thresholds,
#    stage histories, initialization pairing and inference bundle availability.
python tools/diverge_refine.py config/diverge_refinement_jobs/audit.yaml

# 2. Reconstruct task Hessians in FP64 from original inputs, replay reference
#    residuals and retry only unqualified references with unchanged settings.
python tools/diverge_refine.py config/diverge_refinement_jobs/numerics.yaml

# 3. Encode development clean/stress once per retained D8 bundle, then sweep
#    cached heads. Fit a separate development threshold for every policy.
python tools/diverge_refine.py config/diverge_refinement_jobs/development.yaml

# 4. Match retained D4/D5 controls to the development-selected policy, preserving
#    existing displacement criteria/tolerances and every failed match.
python tools/diverge_refine.py config/diverge_refinement_jobs/matching.yaml

# 5. Produce the exact proposal and an approval YAML with accept: false.
python tools/diverge_refine.py config/diverge_refinement_jobs/prepare_recipe.yaml

# 6. Readable report, CSVs and a results-only ZIP.
python tools/diverge_refine.py config/diverge_refinement_jobs/report.yaml
```

Completed sealed stages are reused. FP64 audit resumes per archive, development
resumes per seed, and matching resumes per control. A writer lock prevents two
processes mutating the new namespace concurrently. Run these commands sequentially.
The workflow neither deletes existing checkpoints nor creates new checkpoints.

## What is actually computed

Numerical audit covers **210 original archives**: 35 geometry runs multiplied
by development plus five official splits. It uses the original label-blind frozen
sample set (normally 16 cases per archive), not every historical spectrum row.
Official archived tensors are read for numerical auditing only; no official
dataset inference, threshold fitting or selection is performed. All original
reference residual thresholds and solver settings remain unchanged. Failed
retries remain unqualified. New diagnostic ranks use explicit absolute/relative
cutoffs, FP64 logits/probabilities/Hessians and analytic rank-bound checks, without
clipping reported ranks to make them pass.

Development uses the five selected D8 bundles for seeds 7/13/42/44/46. Each runs
21 head policies: **18 geometry policies plus base/bias/scalar controls**.

- Anchor objective, learned class targets: 3 transfer policies (none/fixed/utility)
  times 3 solver budgets (10/20/100) = 9.
- Anchor objective, uniform class targets: 3 solver budgets = 3. With coupling
  disabled and uniform class targets, the three transfer policies are exact
  aliases and are not counted as different experiments.
- Affine-class objective, local targets, no coupling: learned/uniform class
  targets times 3 solver budgets = 6. These are controls on the same D8 backbone,
  not retrained D6 runs.
- Base readout and existing train-fit bias/scalar coefficients = 3. Coefficients
  are reused without refitting on development or test; only thresholds are
  selected on development. These controls are visible in the ranking but do not
  automatically become a geometry training recipe.

This is **105 cached-head policy evaluations**, not 105 training runs. It checks
native cached-development parity against the original selected predictions
before investigating changes. No old OOD score enters recipe ranking. Selection
uses mean development clean/stress Macro-F1, worst-view mean, fewer solver steps
and policy ID for deterministic ties. The selected winner is exploratory and
conditioned on the retained D8 backbones; fresh retraining remains necessary.

Strict matching performs 10 fits: D4 and D5 at each of five seeds. Failures stay
visible and cannot establish superiority at matched displacement. The new
proposal cannot authorize official/independent test inference even if matching
passes. Original acceptance criteria are not relaxed.

## Read/download results

All new files are under:

```text
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/recipient_refinement_development_v1/
```

Important files:

- `audit/selections.csv`, `audit/epoch_history.csv`: selection review, including
  D8 seed 7 and D5 seed 46. Retired historical checkpoints are not reconstructed.
- `numerics/task_spectra_fp64.csv`, `numerics/reference_replay.csv`: revised
  diagnostics and explicit qualification outcomes.
- `development/ranking.csv`, `development/seed_metrics.csv`: development policy
  ranking, per-seed thresholds and stability.
- `matching/summary.csv`: strict matching status and development scores.
- `report/summary.html`, `report/summary.json`: reviewable results.
- `recipe_request.json`: exact proposed investigational recipe and evidence.
- `development_results_only.zip`: reports/audits/diagnostics only; no training
  histories from the full original cohort, weights or raw test predictions.
  The compact derived epoch-history audit table is included intentionally.

## Review and lock the investigational recipe

Review `report/summary.html` and `recipe_request.json` first. If the recipe is
accepted for the **next fresh-training design**, edit the generated
`recipe_approval.yaml`: change only `accept: false` to `accept: true`; verify
the researcher identity and rationale. The exact request SHA is prefilled.

```bash
python tools/diverge_refine.py outputs/experiments/mirage_news/diverge_v2/recipient_refinement_development_v1/recipe_approval.yaml
```

This writes `recipe_lock.json`. It locks an investigational recipe, including
any remaining numerical/matching limitations. It does not claim successful
fresh training or authorize independent OOD evaluation. Independent confirmation
needs a separately registered dataset/task, fresh training roster, development
calibration, fixed primary contrasts and explicit evaluation approval. Those
commands depend on the resulting recipe and are not invented before results.

## Local evidence and pending remote work

```bash
python tools/verify_refinement_local.py config/diverge_refinement_local.yaml
```

The local receipt in `docs/verification/diverge_refinement_local.json` records
two synthetic pairs, batch size two, no pretrained encoders, no real dataset and
zero optimizer updates. It tests FP64 Hessians against independent literal-CE
autograd, rank bounds/frozen coordinates, unchanged reference tolerances,
transfer aliases, development-only fitting/ranking, canonical parity, exact
approval binding and historical source closure preservation.

`LOCAL_IMPLEMENTATION_READY` is separate from remote validation. Authentic archive
coverage, real CUDA development sweeps, control matching, any fresh retraining
and independent confirmation remain researcher-executed on Vast. The report
deliberately leaves `REMOTE_EXPERIMENT_VERIFIED: false` for a newly selected recipe.
