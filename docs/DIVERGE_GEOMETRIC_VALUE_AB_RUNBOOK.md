# Final A/B work before native recipe lock

This additive protocol completes two bounded tasks. A audits retained PTS-1
snapshots without training. B tests exactly four contrasts using the reviewed J1
learning strategy. Historical V2, direction, MRV and PTS source/artifacts remain
unchanged. This protocol neither implements nor authorizes Phase C.

## A: geometric readout and probability calibration

Six authentic PTS-1 inference bundles are required on Vast: J0/J1/J2 with seeds
7 and 42. No optimizer-bearing best/last checkpoints are required. The source
registration and verification SHAs are pinned in `config/diverge_closure.yaml`.
Missing/corrupt bundles stop the audit; no automatic historical rerun occurs.

A uses the original fixed clean/stress input panels (seed 2026, epoch 0), checks
canonical logits/probabilities/decisions against saved outputs at the original
threshold, and checks cached/native parity. It exports:

- NLL, AUROC, binary Brier and top-label ECE with 15 fixed bins; reliability bins.
- MF1 at the common J0 threshold, fixed 0.5 and the saved snapshot threshold.
- Normalized prototype within/between-class Euclidean and metric distances,
  metric spectrum/trace, base weights and changes relative to J0.
- Per-observation prototype distances, signed class margins, metric-weight
  displacement, solver residual and embedding cosine to J0.
- Diagnostic base-readout component swaps: J0 geometry/current embeddings and
  current geometry/J0 embeddings. These are not deployable methods; coordinate
  mismatch can affect them and is not proof of information loss.
- Existing per-epoch history, including selection-fitted thresholds/NLL and the
  fixed-J0 diagnostics. No checkpoint is reselected using audit.

No probability calibrator is fitted in A. Threshold selection and probability
calibration are explicitly distinguished. All source model values are checked
unchanged. Source IDs/duplicate-coverage limitations remain inherited.

## B: one fixed four-contrast cohort

| Arm | Native training difference from PR |
| --- | --- |
| PR | D8 anchor objective, directed utility, vision recipient, 10 steps |
| AFFINE | Affine-class objective; same directed utility and 10-step budget |
| FIXED | Fixed transfer at the original configured gate; same anchor and 10 steps |
| SCALAR | Existing trained scalar-margin correction head; no iterative solve |
| GATE | Existing trained feed-forward metric gate; vision metric recipient, no iterative solve |

Anchor versus affine isolates the inner objective within the same prototype
architecture; it does not remove all prototypes. SCALAR is the existing trained
scalar MLP on fused margin and modality disagreement, not the posthoc linear
scalar coefficients in PTS-1. Both definitions are fixed before B training.

The roster is five arms × five seeds `[7,13,42,44,46]` = **25 registered models**.
Two authentic PTS-1 J1 references (7/42) are reused only after source, complete
bundle, role, numerical configuration and auxiliary-state qualification.
**23 models require fresh training**. Reuse is declared before results; a missing
source is not silently replaced by a new run. This is not an independent
confirmation: benchmark/audit and the two reused references were inspected.

All native models use the original base/evidence/joint caps 4/2/6, losses,
effective batch, role partition, threshold policy, per-epoch auxiliary refits,
initialization order and epoch RNG. Controls are trained at native scale 1, not
fitted as replacement readouts on PR weights. Joint microbatch/evaluation batch/
accumulation settings are inherited from each seed's PR reference. Earlier stages
retain the original GPU auto-batch policy; actual counts/plans are recorded.
Early stopping may give different epoch totals; report actual epochs and updates.

Geometry variants and the gate restrict metric displacement to vision. The scalar
control operates on the fused decision margin: it has no latent-space recipient.
It has the same observed modalities, but must not be labeled latent-recipient or
capacity matched. Parameter counts and actual solver/latency scope are reported.

After native training, matching fits **only label-blind global amplitudes on
selection**, using the unchanged relative tolerance 0.1, absolute floor 1e-8,
maximum scale 4 and 48 Powell iterations from the existing matching code. Geometry
controls must match weight, anchor and centered-logit mean magnitudes; the scalar
can match centered-logit mean magnitude only. Metric-gate scaling preserves its
original raw-delta-then-box-projection convention. Quantiles are also exported.

Matching failures remain visible, with native and attempted-matched outputs and
all four statistical contrasts retained. A failed match is ineligible as support
for matched superiority. No hidden retries, extra widths, test-specific scales or
reduced tolerances are used. Capacity matching is not claimed. Matching amplitudes
are diagnostics, not silently promoted into the final native recipe.

Selection fits and thresholds for all 25 models are sealed before exploratory
audit scoring. Three threshold modes are reported: common selected PR threshold
per seed, 0.5, and each condition's selection-refitted threshold. The audit is
already inspected development, not a new untouched test.

Native geometry models receive the original FP64 reference/derivative checks;
unqualified cases remain pending with original tolerances. Feed-forward controls
are marked not applicable for iterative-reference convergence. Verification
recomputes current B metrics from saved outputs on Vast. Local cannot execute
this full procedure.

Four paired seed contrasts use two-sided exact sign-flip and Holm summaries,
explicitly exploratory. With five seeds, minimum two-sided exact p is 0.0625:
conventional p<0.05 cannot be obtained by changing tails or pooling views/samples.
This limitation does not authorize a different statistical acceptance rule.
No significance, superiority or independent-confirmation claim is automatic.

## Exact Vast commands

From the existing repository root (`/workspace/DIVERGE`):

```bash
git pull origin main

# Read-only roster, zero training.
python tools/diverge_closure.py config/diverge_closure_jobs/plan.yaml

# A: replay existing bundles and export the readout/calibration audit. Zero fresh training.
python tools/diverge_closure.py config/diverge_closure_jobs/run_A.yaml

# B: check authentic reuse and write the concrete 25-model / 23-fresh-run registry.
python tools/diverge_closure.py config/diverge_closure_jobs/prepare_B.yaml
```

Review A and the generated registry. Explicit training consent is required for
the concrete B budget; it is separate from the later recipe decision:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mirage_news/diverge_v2/geometric_value_ab_v1/approve_training.yaml
python tools/diverge_closure.py outputs/experiments/mirage_news/diverge_v2/geometric_value_ab_v1/approve_training.yaml

# GPU/cache/disk preflight → native training/reuse → matching → audit → verification/report → results ZIP.
python tools/diverge_closure.py config/diverge_closure_jobs/run_B.yaml
```

GPU cache checks never download weights. If the existing cache is missing, populate
only the missing pinned files on Vast, then re-run the job:

```bash
python tools/cache_pretrained.py config/diverge_mirage_news.yaml
```

Separate B stages are available when needed; do not run them concurrently:

```bash
python tools/diverge_closure.py config/diverge_closure_jobs/preflight_B.yaml
python tools/diverge_closure.py config/diverge_closure_jobs/train_B.yaml
python tools/diverge_closure.py config/diverge_closure_jobs/evaluate_B.yaml
python tools/diverge_closure.py config/diverge_closure_jobs/verify_B.yaml
python tools/diverge_closure.py config/diverge_closure_jobs/report_B.yaml
python tools/diverge_closure.py config/diverge_closure_jobs/prepare_recipe.yaml
```

## Explicit native recipe lock and stop

The proposal uses native PR/AFFINE/FIXED selection results only. PR remains the
incumbent unless an alternative improves its mean by the existing minimum
meaningful delta, 0.002 (0.20 percentage points). The generated proposal reports
all matching/numerical qualifications and includes the exact variant, training
settings, role allocation and source identity. It does not claim scientific
superiority or waive future OOD gates.

After reviewing the concrete proposal, explicitly accept its recommendation:

```bash
sed -i 's/accept: false/accept: true/' outputs/experiments/mirage_news/diverge_v2/geometric_value_ab_v1/approve_recipe.yaml
python tools/diverge_closure.py outputs/experiments/mirage_news/diverge_v2/geometric_value_ab_v1/approve_recipe.yaml
python tools/diverge_closure.py config/diverge_closure_jobs/export_AB.yaml
```

No additional architecture/treatment grid or Phase C is launched after this lock.
Qualification failures remain binding for later official evaluation where required.
If the controlled results do not support superiority, retain that conclusion and
limit the claims rather than enlarging the cohort based on its outcomes.

## Storage, resume and results-only download

Completed full resume states are deleted only after the native inference bundle
is saved and reloaded with strict prediction parity. Native bundles remain for
matching, diagnostics and the final recipe. The two source PR bundles stay in the
historical namespace and are not copied. The disk estimate includes all remaining
native bundles, current base/evidence/joint states, atomic-write headroom and the
24-GiB minimum reserve. Historical artifacts are never cleaned automatically.

Re-run the same YAML after an interruption: completed verified models/receipts
are skipped; incomplete stages resume at the last saved epoch. A changed source,
configuration, numerical environment or role binding is rejected. Writer locking
prevents concurrent modification of the new namespace.

Results-only ZIPs, with no `.pt` model/optimizer checkpoints or training directories:

```text
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/geometric_value_ab_v1/exports/geometric_value_A_results_only.zip
/workspace/DIVERGE/outputs/experiments/mirage_news/diverge_v2/geometric_value_ab_v1/exports/geometric_value_AB_results_only.zip
```

These include raw audit outputs, matching/qualification records, CSV/HTML summaries,
small snapshot provenance, source and an export hash inventory. Matching failures
are included rather than omitted.

## Bounded local evidence

```bash
python tools/verify_closure_local.py config/diverge_closure_local.yaml
```

Only two synthetic tensor pairs, batches at most two, and three total torch
optimizer updates. No real dataset, pretrained weights, historical raw prediction
scoring, or full numerical replay. Local evidence is stored in
`docs/verification/diverge_closure_local.json` and its `.txt` log. Local readiness
does not certify any Vast execution, reuse qualification or scientific outcome.
