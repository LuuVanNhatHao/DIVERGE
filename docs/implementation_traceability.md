# Mathematical and experimental traceability

The specification is `DIVERGE_IMPLEMENTATION_GUIDE.md`; the baseline audit is in
`repository_audit.md`. The completion source extends the existing mechanism.
Local numerical/contract tests below are software evidence. Actual benchmark
utility and GPU execution remain separate, pending measurements.

| Contract | Executable symbol | Configuration | Verification requirement |
|---|---|---|---|
| M=(d/r) Uhat diag(w) Uhat.T + epsilon I | metric.PrototypeMetric._anchors | metric_rank, metric_epsilon | Dense equivalence/positive definiteness |
| Exact class softmin | PrototypeMetric._class_logits | prototype_softmin_temperature | Sign, ties, zero-step equality |
| CAR features and detached BCE | evidence_features, correctness_targets, discriminative_numerator | correctness_hidden_dim, eta_correctness | Feature schema, gradient and held-out isolation |
| JDE distribution | EvidenceHeads.forward | evidence_hidden_dim | Temperature=1 equivalence; unimodal information masks |
| Affine class Jacobian | DiscriminativeGeometry._linearization | subprototypes_per_class | Autograd and finite differences |
| Conditional CE + proximal + hinge^p | objective_and_grad | lambda, beta, preservation_power | Analytic/outer gradients p=2/4; cross-Hessian |
| Hard positive trust box | build_problem, _project | trust_radius | Feasibility, zero radius, single-sample independence |
| Conservative finite PGD | solve | qp_* | Unit projected residual, FP64 reference, traces |
| Per-sample sufficient-decrease PGD | _local_curvature, _backtracking_step, solve | qp_step_policy, geometry.backtracking | Step-grid/Armijo checks, iterate gradients, reference and legacy equality |
| Exact final geometry | DiscriminativeGeometry.forward | geometry_mode | Final logits reconstructed, no additive JDE in Full |
| Staged main/CAR supervision | runner.train, curriculum.train_curriculum | curriculum.stages/losses | Active parameters, update counters, resume |
| Validation threshold | metrics.tune_binary_threshold | training.threshold | Ties, test isolation, restored checkpoint threshold |
| Independent controls | FusionBaseline; new registered DGO modes | versioned suite variants | Changed mechanism, comparable roles/budgets |
| S4 probability calibration | correctness.prepare_estimators/correctness_records; metrics.correctness_calibration_metrics | diverge.correctness | Group separation, AP/Brier/ECE independent computation |
| S1 six contrasts | reporting.diverge_statistics.paired_analysis/holm_family/required_pairs | diverge.statistics | Covariance identity, Holm, exact sign flips, noncentral-t power |
| Twelve table exports | reporting.diverge_tables/build_tables; diverge_validation; diverge.export_tables | experiments.diverge.reporting | T2–S4 key/hash consistency, missing evidence isolation |
| Single-seed utility and stage selections | reporting.diverge_records | Registered estimands and stage receipts | Key/label/initial-decision identity; no cohort imputation or new fitting |

| Verification | Permanent test | Actual scope |
|---|---|---|
| PSD/Jacobian/inner and outer gradients | test_discriminative_core | Tiny C=2/3/4, r=8/16, p=2/4; finite differences and independent numerical reference |
| Original behavior | test_diverge_compatibility | Eight archived modes x two powers; bitwise states and outputs |
| Independent direct control and loss isolation | test_diverge_protocol | Shared initialization, real readout gradient, stage-specific supervision, actual capacity |
| Correctness calibration and held-out fitting | test_diverge_protocol | Group-disjoint fitting, one-class unavailable status, exact bin-edge arithmetic |
| Actual preprocessing schema | verification/diverge_real_schema_audit.json | Four real records/split, 40 image decodes; no global leakage conclusion |
| Loader/train/validation/resume/evaluation | test_diverge_integration | Four train/two validation/two per test; one joint epoch, real engine and injected encoders |
| Numerical-store verification | test_diverge_integration; reporting.diverge_validation | Saved exact logits, all sampled PGD iterates, references, tamper rejection |
| Nonempty 12-table builders and signs | test_diverge_reporting | In-memory scenarios only; no fabricated measured files |
| Pending export and provenance | test_diverge_integration | Twelve CSV schemas, DOCX/LaTeX, immutable revisions, missing-cohort isolation |
| Alternative transformer schemas | test_diverge_protocol | Tiny randomly initialized RoBERTa/ViT, not pretrained execution |
| Runtime profiling accounting | test_diverge_reporting | Mocked reset/high-water bookkeeping, not measured CUDA performance |

Detailed requirement status and test paths are maintained in
`diverge_gap_matrix.json`. Numeric test results and exact execution commands are
recorded in `DIVERGE_VERIFICATION.md` and its linked logs; proposed tests are not
reported as passes. Real stage cohorts, pretrained compatibility and G2/G4–G6
artifacts are visibly pending in `research_evidence_report.md`.
