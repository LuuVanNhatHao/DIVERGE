# Resume MM-Health after an invalid scale proposal

The original external evaluator passes SciPy Powell proposals directly to the
native cached head. It clips only the optimizer's returned point. The native
head correctly rejects negative or nonfinite scales. An invalid intermediate
probe or returned point can therefore abort matching before that final clipping
helps. The provided traceback does not identify which invalid numeric value was
encountered; it does establish that the failure occurred after native training.

The fix is confined to the external post-training matcher and exact source
continuation. The inherited V2 matcher, model, native stage training, cache,
numerical kernels, dataset, recipe and predeclared scientific criteria remain
unchanged. Finite proposals within floating-point roundoff of the original
`[0,4]` box are projected to its exact boundary before model evaluation. Other
out-of-domain/nonfinite probes receive an infinite objective without reaching
the model; invalid returned points are discarded. Valid finite starts remain.
Nonfinite model measurements at an otherwise valid scale are still real errors.

The optimizer remains Powell with the same starts, iteration cap and xtol/ftol.
The scientific matching tolerances remain 10% relative and `1e-8` absolute floor.
Final qualification is still the maximum normalized discrepancy at most one.
Infeasible controls remain `outside_tolerance`; they are not promoted to matched.
Guard counters and source provenance are retained in new matching records.

## Exact Vast command

From `/workspace/DIVERGE`, after the failed Python process has returned to the
shell prompt:

```bash
git pull origin main &&
python tools/diverge_external_matching_recover.py config/diverge_external_matching_recover.yaml
```

This job is pinned to existing registration
`6acfa4b437f124faeb1201f3a3ed94a0b03e11f1f192ad3ed5e075afcbfad442`.
It takes the cohort writer lock and creates an explicit continuation receipt
matching only the published old/current source byte inventories. The original
registration, data-view request/consent, training consent, model files, checkpoint
bindings and completed evaluation receipts are never rewritten.

Recovery verifies all 50 existing native bundles and qualifications (including
their file hashes), then resumes development matching, current FP64 qualification
and validation. Completed per-run evaluation receipts are reused. The incomplete
run reconstructs its bounded temporary cache through the normal parity checks.
The command never calls training and never opens official test inference. It
ends by preparing the separate official-test request/approval YAML as before.

Reading file hashes of the retained 50 bundles can take time; this is validation
of existing files, not retraining or inference replay. Do not delete the MM-Health
bundles or repeat data preparation, membership approval or training approval.

Every later normal job recognizes this exact continuation receipt. Results
exports include the original and repaired source inventories, patch descriptor,
receipt and new per-fit probe diagnostics. Existing valid matching results keep
their original provenance and values; failures/qualification limits remain.

The Bash `command not found` lines in the supplied message arose from pasting
training logs at a shell prompt. Only the actual Python/YAML command above should
be pasted for recovery.

## Local verification and remote requirements

```bash
python tools/verify_external_matching_local.py config/diverge_external_matching_local.yaml
```

The verifier reproduces the original rejection with synthetic invalid probes,
tests finite-boundary/NaN handling, compares all original result fields for valid
probes, checks a tiny real SciPy problem and preserves infeasible outcomes. Two
synthetic sample pairs exercise real cached scalar/gate heads and native reload
parity with no optimizer updates. Metadata fixtures test source scope, unchanged
data consent/test membership, no-training resume, test authorization guards and
results-only provenance export. Mocked 50-bundle metadata is not experimental
evidence. No real predictions, datasets or pretrained weights are replayed locally.

`LOCAL_MATCHING_REPAIR_READY` is separate from
`REMOTE_MATCHING_REPAIR_VERIFIED` and `REMOTE_EXPERIMENT_VERIFIED`. Actual
continuation, all fifty bundle checks, remaining matching, FP64/validation and
separate test/report execution remain the researcher's Vast work.
