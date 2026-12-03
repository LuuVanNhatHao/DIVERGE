# DIVERGE migration decisions

2026-11-30 controlled training: initial validation fitting precedes the first
joint update of matched controls, with RNG-preserving epoch-boundary refits and
resume lineage. New YAMLs use `diverge_controlled`; `diverge_matching` YAMLs and
results are archived unchanged. Objective/CAR/JDE/solver hyperparameters remain
fixed. Evidence-magnitude comparisons are explicitly post-geometry diagnostics.
The user's mixed seed budget is now executable: four main settings times five
seeds, 25 auxiliary settings once; default pilot selects six seed-42 curricula.
Single-seed evidence cannot complete five-seed primary contrasts. Correctness
diagnostics expand without silently replacing CAR by the better measured probe.

2026-11-30 matching repair: preserve both earlier namespaces and YAML snapshots;
new `diverge_matching` runs keep the current CAR/JDE/DGO objective and solver.
An optional YAML-bounded minimax scalar search fixes the zero/coarse-grid defect
without reinterpreting old controls as successful matches. Native FP32 verification
determines status. Old score/CIs remain numerical evidence with failed matching
qualification. The default repair is Full plus the two affected controls, seed 42,
not an automatic 145-run launch. No empirical benefit of this repair is assumed.

1. Preserve `src/bmrga`, `BMRGANet`, checkpoint keys, canonical dataset YAMLs and
   archived alignment protocols. Add a compatible DIVERGE display identity.
   New experiments use a distinct `diverge` root and mechanism version. Old
   source hashes remain mandatory; there is no implicit checkpoint migration.
2. Keep the observed objective: CE on affine logits, constant lambda=1,
   radius=.45, beta=.3, p=4, ten conservative Lipschitz PGD steps. Exact softmin
   logits make Full decisions. p=2 remains an explicit alternative, not a fix
   selected using test results. CAR changes only preservation in Full.
3. Preserve grouped official-train fit/CAR roles (approximately 80/20; derive
   actual counts). Independent probability estimators use group-disjoint
   subdivision/cross-fitting of the held-out role. This is an explicit new S4
   fitting protocol. No validation/test labels fit these estimators.
4. Primary MiRAGeNews OOD estimand is equal mean of the four split scores
   (`ood_split_mean`, compatibility alias `ood_mean`). Also export pooled OOD.
   MM-Health uses its complete clean-pair test. Test1 is separate.
5. Thresholds and model selection use official validation only. Same-checkpoint
   interventions keep its selected threshold. Evidence temperature defaults to
   one and is an inference diagnostic. No test-dependent default changes.
6. The initial completion release retained all checkpoints. The user's
   2026-11-30 update authorizes dependency-aware retirement after verified test
   and diagnostic evidence: keep only required best checkpoints, preserve
   unfinished resume state and all scientific outputs. Historical cleanup remains
   unchanged. New diagnostics cannot be manufactured from retired weights.
7. Existing hard performance gates are archived unchanged. New exploratory
   completion policy records their PASS/FAIL/undefined outcomes and proceeds
   through prespecified comparisons; invalid data, numerical failures and
   provenance mismatches remain hard failures. This is not scientific acceptance.
8. Five seeds [7,13,42,44,46] are a pilot. Six primary paired contrasts are Full
   versus JDE-only, independent direct-logit and matched gating on both datasets.
   Confirmatory seeds require a separately locked plan, not optional stopping.
9. No target scores enter measured exports. Pending/failed runs remain visible.
   New experiments are not equivalent to historical alignment results. Current
   local artifacts cannot establish benchmark performance or research readiness.

10. The direct-logit control retains both actual CAR and JDE, including held-out
    correctness supervision. A functional CAR-to-class readout adds four binary
    parameters. This replaces the preliminary head-only capacity proposal before
    any benchmark run; it is not a result-driven model choice. Shared head/base
    initialization is preserved, and its final prediction is a learned centered
    residual on base logits. Full's objective and original defaults are untouched.
11. Evidence-stage CAR uses independent mean-modality validation Brier selection
    in the new protocol. JDE retains Macro-F1. Composition is a non-resumable,
    hash-bound model-only handoff; complete epoch optimizer checkpoints remain
    internally consistent. No joint-stage head is mixed across changing bases.
12. On 2026-11-30 the user authorized the numerical/observability update after
    inspecting the original real pilot. Main DIVERGE YAMLs now declare per-sample
    backtracking under fresh `diverge_backtracking` roots/identity. Original
    resolved Lipschitz protocols are archived (only operational report-source
    paths differ). Objective/gradient, coefficients, constraints, roles, losses,
    epochs, seeds and thresholds are unchanged. A new finite solver changes
    outputs/derivatives and requires new training provenance; old source guards
    are not waived. No benchmark gain is presumed from synthetic convergence.
13. Missing-seed manuscript means remain NA. Additional per-seed intervention,
    solver, calibration and stage-selection records support early diagnosis;
    they do not substitute for matched cohorts or seed-level uncertainty.
    Old-source reports can be regenerated from verified raw stores without
    loading weights. No new benchmark metrics are reconstructed from insufficient
    aggregate/transition counts.
# Registered-source continuation after reporting updates (2026-12-03)

Do not replace the original `source_sha256` in a checkpoint/protocol or treat
arbitrary new code as equivalent. The same numerical checkout is imported from
a byte-verified, code-only Git snapshot; original data/output paths and Python
environment stay in use. The controller and reporter have independent current
source provenance. Both dataset YAMLs explicitly pin commit `636fe17`; missing
execution policy preserves historical behavior. All numerical/data/engine bytes
outside controller/analysis infrastructure must match. Source/config/cache
mismatches still fail before training. This preserves the six measured pilot
runs while allowing the remaining 39 planned MiRAGeNews runs to execute.
