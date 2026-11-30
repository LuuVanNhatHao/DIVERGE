# DIVERGE repository reconciliation

## Numerical/observability follow-up, 2026-11-30

The update starts from commit `c3c681d943f0ae4d04f6973994175ab5e3f98bb2` and
executable identity `f2fea3c646e4a58d5e822673d18e93e4d9eab159ad0f8ba15cdb3d99440057c8`.
The recovered original pilot report has seven measured MiRAGeNews runs at seed
42 and no Health run. Nine local report files match its provenance; the raw
prediction/numerical stores remain on Vast. Their absence does not authorize
inventing current-source metrics. The old aggregate remains historical.

Inspection links very small observed correction utility to slow finite-solver
progress; it does not prove an objective/gradient defect or justify changing
penalty/threshold defaults using test outcomes. The objective/gradient ASTs,
CAR/JDE, loss engine, stage trainer and data/model configuration are preserved.
New solver policy/diagnostics and per-seed reporting are verified separately;
source/log identities are in `verification/diverge_numerical_update.json`.
Historical result files and the user's pre-existing `.gitkeep` deletion remain
untouched. The preceding archive reconciliation is retained below.

Audit date: 2026-11-29. Specification: `DIVERGE_IMPLEMENTATION_GUIDE.md`, SHA-256
`6acc29abe20b7effbee34a69028a9e76be18037006b5cbe5609bf3c1604f8ccc`.
Checkout: `cc84716fc6f48b7ae2989794bcdb1f5b350de88b`. Executable source identity:
`06bbfe85d4a614146a61eacbe7635ff829a9a958b80436e5705687c19c3d9a40`.
The local `D:/task-November/BMRGA-Net.zip` is the audited archive from the guide,
despite its different filename: SHA-256
`87983aece497d6688653d4c5214a3f0dd688a9cddcaad2c3f5fc5123f2006898`.
All 236 source files match cc84716 byte-for-byte. The Git archive has three
additional existing `.gitkeep` markers, not implementation differences. Both
have the executable identity recorded above; see
`verification/diverge_archive_reconciliation.json`. The checkout additionally
has Git history, historical outputs and a new untracked guide. The existing
deletion of `outputs/.gitkeep` belongs to the user and is preserved.

Before implementation, a Git archive was written outside the repository to
`D:/task-November/diverge_compatibility_cc84716.zip` (259 members, SHA-256
`7c04e83d5fba5649ca8474707e14157599859410479ad1fe06f8026b0ef96988`).
This and Git commit cc84716 preserve the original code/configuration. Historical
output files are left in place. No local `.pt` checkpoint or prepared JSONL
manifest was found. Vast checkpoints and run receipts are unavailable locally;
their recovery remains `blocked_missing_artifact`. CSV cannot recover weights.

## Source-specific baseline

| Source | Inspection finding | Completion requirement |
|---|---|---|
| network.BMRGANet | Discriminative dispatch, FP32 heads, cached embeddings present | Compatible DIVERGE identity; conventional matched-role dispatch |
| metric.PrototypeMetric | Affine PSD distances, exact softmin, drift hinges present | Dedicated dense/gradient/tie tests |
| discriminative.DiscriminativeGeometry | Eight modes, p=2/4, analytic PGD present | Independent direct logits, missing ablations, temperature, traces |
| evidence.EvidenceHeads | Shared JDE and two-output detached CAR MLP | Modality-specific evidence and probability/feature lineage |
| geometry/reliability | Historical alignment implementation retained | Explicit matched alignment control, preserve old protocols |
| fusion.FusionBaseline | Conventional heads implemented | Route through official-train roles and common lifecycle |
| encoders.DualEncoders | DeBERTa/SigLIP FixRes adapters only | Explicit RoBERTa/ViT adapters, pooling tests |
| partition.training_roles | Grouped official-train 80/20 roles | Group-disjoint calibration fitting and actual role inventory |
| curriculum/runner/loss | Separate main/CAR passes, exact resume, reports | CAR checkpoint/selection audit; trainable-control integration |
| displacement | Validation scalar matching, failure receipts | Distribution statistics and centered-logit matching |
| discriminative_diagnostics | Existing fixed-input interventions and references | S4 raw probabilities; T7 missing conditions; S2/S3 traces |
| optimization.solve_discriminative_reference | Independent FP64 L-BFGS-B | Qualified reference roster and independent numerical tests |
| roadmap/discriminative_config | Strict 28 runs and hard quality gates | Separate versioned registry, full dependency matrix, report failures |
| seed_statistics | Four-control exploratory t/Holm | Six-contrast cross-benchmark family, power and group-aware analysis |
| reporting.discriminative | Generic measured export | Twelve specific schemas and independent consistency verification |
| checkpoint.source_identity | Strict executable hash guards | Keep guards; new roots, no old-checkpoint source substitution |
| canonical YAMLs | Shipped p=4, rho=.45, lambda=1, beta=.3, utility=0 | Byte-preserve compatibility configs; new DIVERGE suite YAMLs |
| scripts | One YAML argument | Retain interface for plan/execute/report |
| tests/verification | Historical suites and logs | New DGO tests and current full regression; historical logs are not reruns |

## Available evidence

`outputs/BMRGA_total_results` and the four top-level CSVs are historical alignment
evidence. They cannot populate new DIVERGE measured cells. No current DGO run
receipt, prediction-level store or calibration probability store exists locally.
Real-data integrity, current pretrained encoder execution and GPU profiling are
pending. Local verification uses at most four examples per split and one epoch;
synthetic checks have evidence status `synthetic_test`.

The initial gap matrix and dependency plan are in `diverge_gap_matrix.json` and
`diverge_run_plan.json`. They describe capabilities and required artifacts, not
completed experiments. Compute estimates remain unknown until actual profiling.
