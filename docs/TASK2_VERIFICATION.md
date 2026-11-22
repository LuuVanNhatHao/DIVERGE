# Task 2 verification — 2026-11-22

**Implementation audit: PASS in the bounded CPU/fixture scope. Full scientific
measurements and pretrained/GPU deployment: NOT VERIFIED.** The twelve-table
protocol is described in [SCIENTIFIC_FRAMEWORK.md](SCIENTIFIC_FRAMEWORK.md).

## Executed checks

| Check | Actual outcome | Evidence |
|---|---|---|
| Final regression group | 168 tests: 166 passed, 2 CUDA skips; 77.866 s | [Log](verification/task2_final_tests.txt) |
| Actual immutable catalogs and seed extension | PASS; 569.422 s; 125 → 170 available runs, then 125 active; frozen/alternative catalogs; 27 non-default sensitivity configurations | [Log](verification/task2_catalog_test.txt) |
| Connected public-entrypoint smoke | PASS; one epoch, one optimizer update, two train/two validation examples; two examples in each of five tests; 5.582 s | [Log](verification/task2_pipeline_test.txt) |
| Package imports | PASS, 55 modules, no pretrained construction | [Inventory](verification/task2_imports.json) |
| Python syntax | PASS, 119 source/script/test files | [Audit](verification/task2_static_audit.json) |
| Local dependencies/hardware | Two blockers: Transformers 4.48.3 below declared 4.49 floor; gdown absent. CPU only; CUDA probe not run | [Actual environment](verification/task2_environment.json) |

There are **190 distinct tests** across the final group, catalog, connected
smoke and 20 CLI/comparison checks: 188 passed, two skipped. The CLI/comparison
checks passed in 6.713 s ([log](verification/task2_entrypoint_tests.txt)); a final
three-case CLI recheck also verifies non-default audit settings. The final solver/reporting follow-up reruns 19
of those cases after adding explicit absolute objective-reduction aliases; its
actual output is [here](verification/task2_solver_reporting_tests.txt).
Skipped checks do not certify CUDA/BF16, Blackwell, VRAM capacity or pretrained
encoder execution. No dependency installation or model/dataset download occurred.

The regression group was executed with a Python unittest harness through
PowerShell `@' ... '@ | python -B -`, setting `torch.set_num_threads(1)` and loading:

```python
modules = [
    'test_selection_protocol', 'test_adaptation_metrics',
    'test_intervention_protocol', 'test_displacement_calibration',
    'test_scientific_protocol', 'test_scientific_retention',
    'test_scientific_research', 'test_research_integration',
    'test_scientific_core', 'test_reliability_geometry',
    'test_weighted_reference', 'test_reliability_config', 'test_reliability',
    'test_scientific_orchestration', 'test_scientific_tables',
    'test_fusion_controls', 'test_ablations',
    'test_robustness_degradation', 'test_metrics_io',
]
```

The real catalog case was excluded from that group and executed separately:
`test_scientific_orchestration.ScientificOrchestrationTests.test_real_catalog_appends_only_registered_contrasts_and_preserves_base_bytes`.
The connected smoke then loaded `test_pipeline_integration` once. All used
`unittest.TextTestRunner(verbosity=2)` with UTF-8 log capture. The follow-up loaded
`test_scientific_research`, `test_scientific_tables`, and `test_adaptation_metrics`.
Dependency verification called `inspect_environment(cfg, probe=True)` with an
in-memory CPU/FP32 configuration; production YAMLs were not changed for that check.

## Verified behavior

The smoke uses real preparation, image decoding, text tokenization, DataLoader,
DualEncoders adapters, BMRGANet, geometry, optimizer, scheduler, validation,
checkpoint serialization, no-op completed-epoch resume and five-split evaluation.
Only pretrained tower/processor loading is injected with explicitly test-only
objects. Direct sklearn reports appear once after validation and for each test
split before summary serialization. Validation threshold, strict best selection,
best/last states, optimizer/scheduler/scaler/RNG continuity, retained JSON history,
validation CSV and its checkpoint-bound manifest are asserted.

Separate fixed-checkpoint evaluation checks all 13 interventions, validation-only
mean/matching (including poisoned unused fit labels), split-level derangement,
same checkpoint/threshold, actual diagnostic deltas, CC/CW/WC/WW identities,
strata, independent numerical reference, objective-call counts, solver budgets,
artifact/sidecar checksums and table fields. Production solver budgets remain
0/5/10/20/30/50/100; the fixture uses 0/1/2 to bound computation. Gating matching
checks both global and loader-generator RNG restoration and rejects a reference
with a different optimizer/selection budget. Unmatched fits stay explicit.

Small tensor checks cover feasible controls, confidence-aware one-way direction,
strength-zero budgets, differentiability, affine PSD metrics, finite differences,
independent FP64 optimization, actual parameter counts and frozen weight/buffer
hashes. They do not establish model accuracy or scientific novelty.

The actual catalog test verifies immutable base-plan/config bytes while appending
only the preregistered additional contrast pairs. Frozen/alternative plans are
independent; sensitivity excludes duplicate default training. Mocked stage tests
check blocked checkpoints, live-data verification on result reuse and persisted
failure status. No catalog test executes training or opens a benchmark dataset.

Initial development failures exposed a table-output variable shadow, a report
that rejected a legitimate catalog extension, a fixture registration path outside
its temporary root, and legacy fixtures inheriting new retention settings. These
were corrected. Budget-contract hardening also required the matching fixture to
declare the full budget schema. The production guards were preserved.

## Changed files and purpose

| Files | Purpose |
|---|---|
| Both canonical YAMLs; `experiments/scientific.py`, `protocol.py` | Registered families, regimes, seeds, actual capacity matching, namespace/design/data locks and active sensitivity factors |
| `experiments/{suite,controller,extension,policy}.py`, `benchmark.py` | Reuse the existing immutable ledger; explicit per-variant seed allocation, append/resume/recovery and common YAML dispatch |
| `engine/{runner,checkpoint,parameter_audit}.py` | Separate strict best selection from patience; retained validation/history; resume and frozen-state checks |
| `engine/{evaluation,research,interventions,matching,calibration}.py` | Checkpoint-bound diagnostics, validation-only references/calibration, all interventions and solver fields |
| `engine/{adaptation_metrics,research_settings,research_artifacts}.py` | Standard sample/transition/stratum schema, versioned artifacts and checksum/coverage validation |
| `experiments/{research_results,scientific_tables,seed_statistics,retention}.py` | Twelve real-artifact tables, same-seed shared subsets, OOD mismatch, paired statistics and scientific retention |
| `models/{geometry,network}.py` | Route intended confidence/directional/intervention controls, rebuild curvature, and deploy persisted gate scale |
| `utils/{config,io,optimization}.py` | Validate declarations, lock actual fingerprints, and count independent reference objective/gradient evaluations |
| `scripts/evaluate_interventions.py`, `evaluate_solver.py` | Same single-YAML executable interface for checkpoint-only families |
| `scripts/{experiments,compare_predictions,audit_snli_ve}.py`; YAML comparison/audit sections | Remove legacy extra CLI arguments; all eleven script entrypoints now require one YAML; historical audit records remain identified as historical |
| Tests, README and relevant docs | Bounded evidence, commands, current policy and unverified scientific scope |

Production requirements already cover the added framework: NumPy, SciPy, sklearn,
PyYAML, tqdm and PyTorch are declared; no new package was needed. Historical
results are not imported as newly measured controls. All temporary fixture data,
checkpoints, plans and evaluation outputs are removed by their test contexts;
verification logs are deliberate retained engineering evidence.

## Deployment gates

Run the documented commands separately in the existing Vast environment. Use
`config/mirage_news.yaml` or `config/mm_health.yaml` with the same scripts. First
pass `check_env.py`; install compatible requirements once only if needed on that
server. Validate actual pinned pretrained forward/backward and BF16/FP32 behavior,
then execute the registered suites. Provision retained-checkpoint disk capacity.
Full-data integrity/protocol audits, all empirical comparisons, confidence proxy
validity, OOD displacement matching, full solver convergence and confirmatory
evidence remain server research work. An independent confirmatory test set is
unavailable; additional seeds must not be described as independent test data.
