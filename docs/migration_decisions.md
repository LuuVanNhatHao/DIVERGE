# DIVERGE migration decisions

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
