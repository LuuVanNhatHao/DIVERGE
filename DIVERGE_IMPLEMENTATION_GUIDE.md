# DIVERGE — Repository Migration, Implementation and Experimental Requirements

**Master instruction for research and coding agents**  
**Method:** Evidence-Guided Discriminative Geometry Adaptation for Multimodal Classification  
**Predecessor:** BMRGA-Net (Bidirectional Margin-Regularized Geometry Adaptation)  
**Primary benchmark:** MiRAGeNews · **Secondary benchmark:** MM-Health  
**Specification revision:** 2026-11-29 / v3 — archive-grounded transfer and completion
**Audited source:** `BMRGA-Net(1).zip` (SHA-256 `87983aece497d6688653d4c5214a3f0dd688a9cddcaad2c3f5fc5123f2006898`)

## 0. Mission and non-negotiable rules

Act as a research engineer, mathematical reviewer and reproducibility auditor. Inspect the existing repository first, identify which components are correct, incomplete or inconsistent, and complete DIVERGE through minimal, well-tested changes. Do not merely rename BMRGA, produce pseudocode, or generate result tables without executing the corresponding experiments. If DIVERGE already exists, audit it in place; do not replace functioning components solely to conform to suggested filenames.

The central research question is whether **instance-conditioned adaptation of modality-specific decision geometry, guided by joint class evidence and estimated correctness, provides discriminative utility beyond conventional fusion, evidence-only prediction, gating and direct logit correction**. This is a falsifiable hypothesis, not a predetermined conclusion.

Priority order: **scientific validity → numerical integrity → statistical reliability → reproducibility → computational efficiency → performance**. Retain negative results and tied configurations. Never manufacture, smooth, backfill or select numerical outputs to favor DIVERGE. No previously proposed target, synthetic score, or desired ranking constitutes an observed result or a pass/fail performance threshold.

Use the following evidence statuses throughout the project: `historical_measured`, `measured`, `published_verified`, `published_unverified`, `synthetic_test`, `engineering_budget`, `pending`, `failed`, `not_comparable`. Only actual runs with complete provenance may be labeled `measured`. A passing synthetic unit test demonstrates correctness of a calculation, not empirical superiority. Mark missing values explicitly; never convert missing results to zero.

### 0.1 Source material, audit scope and precedence

| Source | Role and limitations |
|---|---|
| `BMRGA-Net(1).zip` | Current implementation snapshot; inspected directly. Already implements the discriminative core under the BMRGA namespace. No data, result directories, trained weights or Git metadata included. |
| `BMRGA-Net.zip` | Earlier alignment implementation, compared by file contents with current archive. |
| `BMRGA_total_results.zip`, `summary_health.csv` | Historical alignment evidence only; not the current implementation's performance. |
| Previous `DIVERGE_AGENT_IMPLEMENTATION_GUIDE.md` | Design intent and 12-table requirements; this revision supersedes conflicting architecture/default/protocol instructions. |
| `DIVERGE_target_Research_Report.docx`, `DIVERGE_synthetic_calculation_audit.zip` | Prospective specifications and metric-test fixtures only. Never input to measured exports. |

**Precedence:** current executable source + resolved configs establish observed behavior; verified real manifests and output receipts establish measured outcomes; this document establishes required extensions. A requirement does not become implemented merely because it is documented. If source and guide differ, log the discrepancy; resolve by explicit design decision and versioning, not silent config edits. The user's statement that the project has completed experiments is not verifiable from the uploaded source archive. Recover outputs from their original run environment before claiming results.

### 0.2 Audit performed for this revision

- Byte-level archive comparison: 236 non-directory files in current snapshot versus 164 in the earlier snapshot; 72 added, 51 changed, none removed (relative paths). Current archive contains 160 Python files; all parsed successfully using Python AST. No benchmark artifacts or model weights were included. No commit or dirty-state information can be reconstructed from the ZIP.
- Inspected canonical YAMLs, model dispatch, PSD/prototype primitives, discriminative objective, evidence heads, loss engine, train roles, curriculum, roadmap, diagnostics, matching, reference solver, statistics, exporter and source identity logic. The archive includes 566-test historical log with 5 skips (`docs/verification/task3_full_suite.txt`); this is supplied historical evidence, **not** a rerun of the current snapshot's full test suite. No new DGO-specific test file was identified by the source-name search; explicitly add coverage for the new branches.
- Fresh CPU component smoke: PyTorch 2.10.0+cpu, seed 42, eight synthetic paired embeddings of dimension 16, two classes, three prototypes/class, rank 4, canonical geometry settings except penalty power. Both shipped canonical geometry configurations passed `validate_discriminative_geometry`. For p=2 and p=4, tested analytic gradient vs autograd on frozen inner problem, zero-step exact equality, box violation, objective change, eight dispatch modes and independent FP64 SciPy reference. This is an isolated component check, not encoder, dataset, training, GPU or performance validation.

| Fresh smoke check | p=2 | p=4 (canonical) |
|---|---:|---:|
| Max absolute gradient difference | 3.73e-8 | 3.35e-8 |
| Zero-step logits exactly equal base | yes | yes |
| Max hard box violation | 0 | 0 |
| Largest final-minus-initial objective | -1.99e-4 | -2.77e-5 |
| Reference residual-qualified cases (of 8) | 8 | 7 |
| Max PGD-minus-reference objective (FP32 re-evaluation) | 7.84e-4 | 4.78e-2 |
| Eight registered modes return finite logits | yes | yes |

The quartic result is an actionable diagnostic, not proof of a defect: the conservative curvature bound can slow finite PGD, and one reference did not satisfy the specified tolerance. Reproduce with representative real inputs and converged references before deciding whether to change the solver or penalty. No full CUDA or benchmark run was executed for this revision.

### 0.3 Transfer objective and evidence labels

This is **completion of an existing discriminative implementation**, not a new architecture rewrite. First preserve and evaluate the source-compatible core, then implement missing experiments and isolate any substantive algorithm change into a new version. Use `implemented_inspected`, `component_smoke_passed`, `needs_regression`, `partial`, `missing`, `blocked_missing_artifact` for code status; keep those separate from the measurement evidence statuses in §0. Do not relabel old BMRGA alignment results as DIVERGE or rebrand the current method's old runs without proving their exact source/config identity.

## 1. Research gap: why migrate BMRGA?

The predecessor already implements normalized low-rank metric learning, class subprototypes, modality-specific trust regions, a coupled box-constrained optimization problem and entropy-derived reliability proxies. Preserve its useful engineering infrastructure. The methodological weakness is that geometrical agreement does not necessarily improve class discrimination.

Historical evidence from BMRGA (MiRAGeNews, four OOD splits, five seeds; equal split means then seed means):

| Method | Macro-F1 (%) |
|---|---:|
| BMRGA Full | 86.1158 ± 2.0921 |
| BMRGA Static | 87.9211 ± 2.2033 |
| Conditional Gating | 90.0887 ± 1.5259 |

Historical full-minus-gating effect is −3.9729 percentage points (reported Holm-adjusted p = 0.017670 in predecessor S1, three-comparison family). Within-checkpoint adaptation was almost inactive: initial MF1 ≈86.0792%, final ≈86.1158%, 16 wrong-to-correct and 13 correct-to-wrong transitions among 10,000 sample–seed evaluations (historical report). Recheck exact scopes and aggregation when reproducing these values. The archive also documents weak sensitivity to relation interventions; inspect `Table_07.csv` rather than generalizing to all samples/configurations. Historical MM-Health seed 42: ACC 96.0311%, MF1 93.8225%, ROC-AUC 99.2012%, supports 932 Reliable and 227 Unreliable. Do not treat one seed as a population mean or as a DIVERGE measurement.

| Research gap | Required DIVERGE change | Critical test |
|---|---|---|
| Alignment optimizes agreement rather than class decisions | Replace primary alignment objective with class-evidence-guided CE on a local logit surrogate | Alignment replacement vs full (T5); objective vs classification utility (S2) |
| Entropy measures uncertainty, not probability of correctness | Learn CAR on held-out or out-of-fold correctness labels | CAR vs entropy/no-CAR (T5/T7); calibrated confidence and supervised linear probe (S4) |
| Learned relation matrix may be ineffective | Remove relation matrix/bias from full DIVERGE; couple through joint class evidence | Independent DGO vs coupled DGO (T5/T7) |
| Adaptation may leave predictions unchanged or corrupt them | Track correction/preservation per sample; use trust regions and soft anchor-drift penalty | Same-checkpoint transitions (T6/T7) |
| Direct prediction or gating may be sufficient | Include information-, capacity- and displacement-matched alternatives | JDE-only, direct logit, matched gating (T5/S1); fixed-checkpoint diagnostic (T7) |
| Solver convergence does not imply useful classification | Compare surrogate and exact logits, feasible displacement, residual, reference solution and runtime | S2 and T6 |

Do not claim CAR, prototype learning, metric learning, softmax CE, PGD or correctness prediction are individually unprecedented. The candidate novelty is the **integrated evidence-guided, correctness-conditioned geometry optimization mechanism**. Verify novelty against metric learning, test-time adaptation, dynamic classifiers/prototypes, calibration, multimodal fusion and recent concept reasoning literature. ReVR is especially relevant because the earlier report identifies correctness estimation/conflict resolution as related; verify the primary source before claiming overlap or novelty. An unrestricted logit correction can reproduce arbitrary output logits, so a universal superiority claim over all logit methods is untenable. The comparison concerns controlled inductive bias, efficiency and generalization under matched conditions.

## 2. Repository-specific migration and completion map

Produce `docs/repository_audit.md`, `docs/implementation_traceability.md` and a machine-readable gap matrix. Treat the following as the initial audit baseline, then confirm against the user's working checkout and run artifacts. Preserve a reproducible historical checkout and immutable output roots.

| Current source / symbol | Observed state | Required agent action |
|---|---|---|
| `models/network.py:BMRGANet` | Dispatches `geometry.objective: discriminative_utility` to `DiscriminativeGeometry`; classifies cached embeddings; preserves exact geometry | Retain interface and checkpoint keys; audit FP32 and stage gradient behavior. Introduce explicit method identity/alias without breaking old imports. |
| `models/metric.py:PrototypeMetric` | Shared affine PSD anchor distances, softmin logits, two-sided anchor-drift hinges | Reuse; test exact dense equivalence, zero margins, gradients and numerical stability. |
| `models/discriminative.py:DiscriminativeGeometry` | Full, static, JDE-only, no-CAR, no-preservation, independent, gating, matched gating; analytic CE PGD; p=2/4 | Keep canonical objective. Extend missing modes/interventions, evidence temperature and diagnostic logit pathways with tested dispatch. |
| `models/evidence.py:EvidenceHeads,evidence_features` | Joint MLP and detached-feature two-output CAR MLP | Keep; add explicit unimodal evidence pathways, train-only calibration/probe estimators, feature-schema/probability export. |
| `models/geometry.py`, `models/reliability.py` | Historical alignment and confidence mechanisms | Preserve for legacy comparison; alignment replacement control needs matched implementation, not historical result reuse. |
| `models/fusion.py:FusionBaseline` | Text/image-only, late fusion, concat and token cross-attention infrastructure | Reuse; discriminative config currently rejects conventional fusion. Build separate matched-role trainer/dispatch, do not set `fusion_mode` alone under DGO. |
| `models/encoders.py:_load_auto,DualEncoders` | Adapter explicitly requires DeBERTa-v3/deberta-v2 and SigLIP FixRes family | T4 RoBERTa/ViT **not supported by simply editing IDs**. Add explicit adapter, pooling, processor, revision and frozen-state regression tests. |
| `data/partition.py:training_roles`, `data/{schema,prepare,cleaning}.py` | Locked train-only fit/calibration roles grouped by exact image bytes | Preserve actual roles; add independent probability-calibration subdivision/OOF as new protocol if needed. Audit source grouping and actual counts. |
| `engine/{curriculum,runner,discriminative_loss}.py` | Staged base/evidence/joint training and separate CAR passes; validation checkpoint/threshold | Retain lifecycle, refit after base updates, denominators, resume and reports. Extend loss ablation declarations; zero eta_b/m does not automatically disable base stage. |
| `engine/displacement.py:calibrate_discriminative_gate` | Same-seed validation mean absolute weight displacement matching on scalar grid | Preserve receipt and unsuccessful-match status; extend to distributions and independent centered logit matching. |
| `engine/discriminative_diagnostics.py:capture_diagnostics,correctness_metrics` | Fixed inputs, interventions, prediction CSV, AUROC/Brier vs raw entropy; reference subset and solver diagnostics | Missing S4 raw correctness probability store and other estimators/AP/ECE; add per-sample keyed exports. Add T7 missing interventions, S2/S3 sweeps, and scope-safe validation oracle export. |
| `utils/optimization.py:solve_discriminative_reference` | Independent FP64 NumPy/SciPy L-BFGS-B CE solve with residual check | Preserve reference, expand reproducible sample roster, export convergence and residual qualification; don't use legacy QP solver as reference. |
| `experiments/roadmap.py`, `utils/discriminative_config.py` | Strict 28-run plan, exact permitted mode list, validation gates | Extend versioned registry and schema together. New variants cannot be appended in YAML alone. Separate pilot progression from reporting and complete prescribed comparisons. |
| `experiments/seed_statistics.py` | `ood_mean` = mean of four split scores; four primary controls per dataset; paired t/Holm | Preserve old estimand; add pooled OOD and cross-benchmark six-contrast family as explicit new reporting estimands. |
| `reporting/discriminative.py:export_discriminative_tables` | Generic measured CSV/DOCX/TeX export, not the requested 12-table suite | Extend with canonical 12 schemas, missing-run status, provenance, independent recomputation. Legacy `scientific_tables.py` is reusable infrastructure, not a DGO output source. |
| `engine/checkpoint.py:source_identity`, `roadmap.py:run_roadmap` | Executable source hash and protocol lock bind checkpoints/results | Never patch or bypass old hash checks. Separate output namespaces; preserve old checkout for old exports or verified read-only import. |
| `config/mirage_news.yaml`, `config/mm_health.yaml` | Both already select discriminative utility | Preserve as audited v1 compatibility configs; generate versioned DIVERGE suite configs. `config/archive/*_alignment.yaml` is historical. |
| `scripts/run.py`, `scripts/generate_paper_tables.py`, train/evaluate scripts | Exactly one positional YAML argument; roadmap-aware dispatch | Keep contract, add documented new YAML-controlled workflows and reporting. |
| `tests/`, `docs/verification/` | Extensive historical suite/logs; full current DGO validation not established | Rerun full suite in actual environment; add dedicated DGO gradient, staged CAR, mode isolation, provenance and all-table export integration tests. |

All paths in this map are relative to the current repo (`src/bmrga/` for Python modules). Do not create duplicate CAR/DGO implementations solely to rename files.

### 2.1 Identity migration: compatible core first

Current names `BMRGA-Net`, `BMRGANet`, `src/bmrga`, `geometry_mode: bmrga`, `variant: full` are ambiguous but functional. Retain existing package and serialization interfaces during migration. Add a human-facing `DIVERGE` display name and versioned method identity through an explicit compatibility alias, or a documented new namespace. Do not confuse `geometry.objective=discriminative_utility` with the old alignment model. Record `method_display_name`, `mechanism_version`, exact source hash, config hash, training protocol and checkpoint hash separately. New implementation changes get a new version/namespace e.g. `outputs/experiments/<dataset>/diverge_v2/` (proposal). Never rewrite `outputs/BMRGA_total_results`, existing `.../discriminative/`, or historical configs. A cosmetic rename of executable source changes `source_identity()`; preserve an original checkout even for reporting.

### 2.2 P0 blockers, P1 completion, P2 extensions

| Priority | Deliverable | Why |
|---|---|---|
| P0 | Recover current real output/checkpoint receipts; protect old code and hashes; lock exact default and OOD estimand | Prevent loss, incomparable results and accidental retraining. |
| P0 | Independent direct-logit control, exact-vs-affine diagnostic, six primary matched comparisons; actual CAR probability export and S4 estimators | Central novelty cannot be distinguished from score modulation with existing comparisons alone. |
| P0 | Dedicated DGO tests (p=2/4, outer gradients, calibration isolation, reference) and retain checkpoints | Current smoke is insufficient; diagnostic sweeps require weights. |
| P1 | Extend registry for conventional baselines, full retraining ablations, T7 missing interventions and 12-table export | Current 28 runs and generic export do not fulfill research specification. |
| P1 | Actual alternative encoder adapters, FT/Frozen run definitions and S3 sweeps | Current adapter restricts model families; no rank/utility retraining or temperature setting. |
| P1 | Profiling and grouped statistical analysis, immutable run ledger, missing run handling | No measured latency/VRAM or adequate confirmatory evidence in archive. |
| P2 | Verified external reproductions and untouched confirmation set | Novelty and SOTA claims require independent evidence. |

### 2.3 Important source-level traps to resolve

1. **Do not switch old defaults to match target tables.** Source uses ρ=.45, λ=1, β=.3, power=4, ηu=0, no evidence-temperature parameter. Older guide values (.30/.50/.10) are not actual defaults. Evaluate the shipped model first; any changed default is a new protocol chosen on validation.
2. **CAR conditions only preservation in the present core.** Bounds and proximal coefficient are constant; no reliability-conditioned radius or proximal schedule exists. `no_car` and `uniform_reliability` use ones. `no_preservation` sets β=0; in Full inference this removes the only pathway by which CAR affects DGO. Check that the claimed effects are not conflated with gating, where reliability is also a gate feature.
3. **Binary surrogate CE sees a single class-logit contrast.** JDE guidance plus low-dimensional correction may collapse to conditional score modulation. Independently trained direct-logit correction and same-checkpoint exact-vs-affine comparison are indispensable. A nonzero cross-Hessian or positive inner objective reduction does not establish geometry-specific utility.
4. **The existing exporter is not the proposed report.** `aggregate.csv` lacks some requested metrics and `correctness.csv` contains summary AUROC/Brier only. T2/T3/T5/T6/T7/T8/S1/S4 must derive from actual keyed predictions. Extend current paths rather than inventing results.
5. **Retention:** cleanup defaults to true and retires checkpoint files. Before further runs set `cleanup_checkpoints: false` in the approved namespace and reserve disk. Recover existing retired weights from authorized backup or reproduce under versioned config; cannot recover checkpoints from CSV. Distinguish a read-only table extension (existing predictions sufficient) from a new inference run (weights or proven equivalent cached state required).
6. **Roadmap gates:** validation oracle gate can pass on a reference subset of up to four initial errors, sampled in manifest order. This is a development heuristic, not a population estimate. Do not use gate failure to hide unfavorable comparison results; keep original gate policy archived and create a predeclared exploratory/completion plan with explicit gate status and authorized validation-only changes.

## 3. Mathematical contract

### 3.1 Retain exact prototype geometry

Let `m ∈ {t,v}`, input `x=(text,image)`, class `y∈{0,…,C−1}`, embedding dimension `d`, rank `r`, and `Kp` subprototypes per class. Define

$$z_m=\operatorname{normalize}(P_m E_m(x_m)),\qquad M_m(w_m)=\frac{d}{r}\hat U_m\operatorname{diag}(w_m)\hat U_m^\top+\epsilon I.$$

Normalize basis columns and each prototype. Base weights must be nonnegative (use a verified positive parameterization such as softplus plus offset). For `w ≥ 0`, `ε > 0`, `M` is positive definite, even if the low-rank part is singular.

$$D_{mck}(w_m)=(z_m-\hat p_{mck})^\top M_m(w_m)(z_m-\hat p_{mck})=Q_{mck}w_m+b_{mck}.$$

$$Q_{mck,j}=\frac{d}{r}[(z_m-\hat p_{mck})^\top\hat U_{m,j}]^2,\quad b_{mck}=\epsilon\|z_m-\hat p_{mck}\|_2^2.$$

$$\ell_{mc}(w_m)=\tau_p\log\sum_{k=1}^{K_p}\exp[-D_{mck}(w_m)/\tau_p],\quad \ell^0=\ell_t(w_t^0)+\ell_v(w_v^0).$$

Use stable `logsumexp`, no dense `d×d` metric materialization in the hot path. Tensor contract: `z [B,d]`, `Q [B,C,Kp,r]` (or `[B,C*Kp,r]` at the predecessor boundary), `b [B,C,Kp]`, `w [B,r]`, modality logits `[B,C]`. Keep `Kp` separate from solver iteration count.

### 3.2 Replace predecessor alignment (already implemented in canonical mode)

Canonical `DiscriminativeGeometry` inherits `PrototypeMetric`, not the alignment relation matrix. `relation_regularizer` is returned as zero for interface compatibility; `relation_override` is rejected. Preserve this separation. Use the old squared anchor alignment with relation/bias only in historical reproduction or a new matched alignment-objective control. That control is not currently registered in the discriminative roadmap; implement explicitly, declare extra parameters and supervision, and do not compare a historical alignment score as if trained under the new role policy.

### 3.3 Correctness-Aware Reliability (CAR)

Current `evidence_features` concatenates `[z_t,z_v,z_t-z_v,z_t⊙z_v,p_t,p_v,p_t-p_v,D_t,D_v,H_t,H_v,margin_t,margin_v]` with normalized entropy and top-two probability margins. For d=256, C=2, Kp=3: feature dimension `4d+3C+2CKp+4=1046`. Current `EvidenceHeads.correctness` is Linear(1046,32) → GELU → Linear(32,2); 33,570 parameters analytically, verify with `numel`. Its inputs are detached. Labels are constructed only by `discriminative_loss.correctness_targets` from base unimodal argmax, not the fused validation threshold.

$$c_m=\mathbf1[\arg\max_c\ell^0_{mc}=y],\qquad r_m=\sigma(f_\phi(s)_m),\qquad L_{CAR}=\sum_m BCE(c_m,r_m).$$

Current CAR is fitted on a grouped held-out train role, separate from base/JDE gradients, refit after base updates. Do not call its sigmoid calibrated without evidence. Add S4 calibrated confidence and linear correctness probe using the same real input observations/authorized fitting cases as appropriate. Calibrated confidence sees a predeclared scalar (e.g. entropy score or max class confidence), whereas linear probe sees exactly the CAR feature vector. For post-hoc probability calibration use an additional group-disjoint train-role calibration subset or group-wise cross-fitting within the held-out role. Preserve the original 80/20 training protocol as a separate run if modifying the role structure. For a fair S4 design, same frozen base checkpoint and identical correctness-label policy for all estimators; if the actual deployed CAR differs from the S4 post-calibrated CAR, report both and explicitly state which feeds DGO. Never use test labels for fitting, feature creation or calibration.

### 3.4 Joint Discriminative Evidence (JDE)

Current head: Linear(1046,64) → GELU → Linear(64,2), analytically 67,138 parameters, verify with `numel`. Its class distribution guides the inner objective; no direct addition to full logits. Present source uses `softmax(evidence_logits)` with implicit τe=1.

$$q=\operatorname{softmax}(g_\psi(s)/\tau_e),\qquad L_{JDE}=CE(y,g_\psi(s)).$$

τe is a **required new configurable inference-only diagnostic**, default 1 preserving current outputs; explicitly define any training-time temperature variant as a distinct protocol. Add text-only and vision-only evidence heads or declared mask-compatible pathway trained without cross-modal information. In T7 fixed-checkpoint interventions, use frozen authorized auxiliary heads fitted before evaluation; do not retrain per test condition or substitute unrelated unimodal logits without changing the experiment name. Fixed evidence from train prior or validation-mean evidence must have distinct provenance; uniform and shuffled interventions already exist.

### 3.5 Coupled Discriminative Geometry Optimization (DGO): exact current contract

For base weights `w_m^0=softplus(raw_base_m)+offset`, exact Jacobians:

$$a_{mck}=\operatorname{softmax}_k(-D_{mck}(w_m^0)/\tau_p),\quad J_{mc,:}=-\sum_k a_{mck}Q_{mck,:},\quad \tilde\ell=\ell^0+J_t\Delta w_t+J_v\Delta w_v.$$

Define each modality's positive top-two logit margin `γ_m`, `s_m=1[γ_m≥threshold and γ_m>0]`, budget `b_m=κγ_m` (κ=.45). The current source constructs two affine hinges per anchor from `[-Q_m;Q_m]` and `[-Q_m w_m^0−b_m;Q_m w_m^0−b_m]`. Let concatenated block constraints be `A`, rhs `h`; `v(w)=relu(h−Aw)`. Penalty vector `a` contains β·r_m·s_m repeated for each modality's two-sided hinges. This is the code's objective (current p=4, optional p=2):

$$\mathcal J(w)=-q^\top\log\operatorname{softmax}(\tilde\ell)+\frac{\lambda}{2}\|w-w^0\|_2^2+\frac12\sum_i a_i v_i(w)^p,\quad p\in\{2,4\}.$$

$$\max(0,w^0-\rho)\leq w\leq w^0+\rho.$$

Here λ and ρ are **constant**, not CAR schedules; r weights soft preservation. Quartic hinge arises from squared hinge followed by squared norm. No hard margin guarantee is implemented. If true absolute drift at every anchor is within κ times the base positive margin, logsumexp Lipschitzness preserves the unimodal argmax for κ<.5; this conditional statement does not certify the soft penalty or the fused threshold decision.

$$\nabla_w\mathcal J=J^\top(\operatorname{softmax}(\tilde\ell)-q)+\lambda(w-w^0)-A^\top[(p/2)a\odot v^{p-1}].$$

Freeze q,r,A,J,bounds, etc. with respect to the inner variable, not automatically the outer graph. λ>0, a≥0, fixed affine logits, convex hinges and nonempty box imply a unique conditional minimizer. The CE Hessian is `Jᵀ(diag(π)−ππᵀ)J`; cross-modal block `J_tᵀ(diag(π)−ππᵀ)J_v`. In binary classification its CE part has rank at most one; coupling can be degenerate. This is **not a QP** and does not imply improved exact loss or classification accuracy.

For the box [l,u], define `V_i=max(0,h_i−Σ_j min(A_ij*l_j,A_ij*u_j))`. Current `build_problem` uses a safe Frobenius bound:

$$L_{upper}=\lambda+\tfrac12\|J\|_F^2+\sum_i a_i\tfrac{p(p-1)}2 V_i^{p-2}\|A_i\|_2^2.$$

$$\alpha=\min(\alpha_{cap},safety/\max(L_{upper},floor)),\quad w^{k+1}=\Pi_{[l,u]}(w^k-\alpha\nabla\mathcal J(w^k)).$$

Code supports finite fixed steps, default 10; no adaptive-stopping policy in DGO. `qp_*` fields are compatibility names only. Retain FP32 geometry; reference is independent FP64 SciPy L-BFGS-B with explicit residual qualification, not a certified exact optimum. The source logs residual `||w−Π(w−∇J)||₂` (unit step); record that definition rather than substituting another without versioning. Compare p=2/4 in a controlled validation experiment if warranted, not after selecting favorable test results. Do not replace quartic by squared hinge or add reliability-dependent trust/proximal schedules silently; these are optional vNext hypotheses with new manifests and ablations.

**Current independent control** is not CE on isolated modality logits alone. It uses the sum `CE(q,softmax(ℓ0+J_tΔw_t))+CE(q,softmax(ℓ0+J_vΔw_v))` plus same proximal and preservation terms, other modality held at base inside each CE. Use this exact existing definition in T5/T7; disclose two CE terms and potential gradient-scale difference. If testing averaged or unimodal-only CE, label a separate variant. One-way interventions instead fix the other block's bounds throughout the solve.

**Final prediction** always recomputes the exact softmin logits for both updated geometries and sums them. JDE-only deliberately returns evidence logits. T7 matched-logit diagnostic must be distinguished from surrogate/exact fidelity and independently learned correction. Do not claim superiority over arbitrary logit functions; any unrestricted logit correction could reproduce final logits. For binary, a centered logit direction has effectively one degree of freedom; matching sign and magnitude per sample can reproduce decisions tautologically. Use independent validation-budget matching as the primary comparator; a solver-dependent per-example diagnostic is secondary and may be algebraically uninformative.

### 3.6 Actual stage-dependent outer objective and gradient contract

Base: `CE(y,ℓ0)+ηm[CE(y,ℓt0)+CE(y,ℓv0)]`. Evidence stage: `ηe CE(y,JDE logits)` on fit, with base frozen. CAR pass: `ηc Σ_m BCEWithLogits(c_m,CAR_logits_m)` on held-out role; source uses summed modality losses/sample denominator. Joint fit: `CE(y,ℓfinal)+ηb CE(y,ℓ0)+ηm Σ_m CE(y,ℓm0)+ηe CE(y,JDE logits)+ηu relu(CE(y,ℓfinal)−stopgrad(CE(y,ℓ0)))` per example. Current `ηb=.5, ηm=.25, ηe=1, ηc=1, ηu=0`; CAR BCE is **not** added to joint fit loss. CAR is frozen during main fit and refitted after epoch base updates. Static evidence stage has no JDE and refines base with frozen encoders. Preserve actual class-weighted CE denominator and separate CAR sample denominator, gradient accumulation and scheduler counters. Audit gradient propagation through unrolled PGD and active parameter sets. Do not label w/o Utility Loss as an ablation against a zero-utility full model; that is an identity by definition.

## 4. Architecture, defaults and training workflow

### 4.1 Canonical configuration frozen for compatibility

Both `config/mirage_news.yaml` and `config/mm_health.yaml` share these settings. Values are read from the supplied source, not tuned or inferred from target tables.

| Component / field | Observed canonical setting | Required action |
|---|---|---|
| Text / revision | `microsoft/deberta-v3-base` / `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` | Verify downloads/tokenizer, masked pooling, model identity. |
| Vision / revision | `google/siglip2-base-patch16-224` / `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` | Existing FixRes adapter; no generic RoBERTa/ViT support yet. |
| Model | text length 256, image 224, d=256, r=16, C=2, Kp=3 | Keep; alternate ranks require retraining. |
| Geometry | ε=.001, τp=.15, raw base init=.55, offset=.05, prototype std=.05 | Preserve exact formula. |
| DGO | ρ=.45, λ=1, β=.3, κ=.45, power=4, threshold margin=0 | Canonical, not older proposed .30/.50 values. |
| PGD | steps=10, cap=1, safety=.9, floor=1e-8, stationarity tolerance=1e-4 | Record fixed steps and residual definition. |
| Heads | JDE hidden=64, CAR hidden=32, displacement scale=1 | Verify actual parameter counts and feature availability. |
| Evidence temperature | implicit 1 (no config key) | Extend schema/model with explicit τe=1 preserving outputs. |
| Losses | ηb=.5, ηm=.25, ηe=1, ηc=1, ηu=0 | Optional utility objective only if explicitly enabled. |
| Runtime | auto precision, CUDA required, effective batch=32, auto batch/accumulation, TF32=false, fused AdamW | Record actual resolved precision/batch/device; add CPU smoke config separately. |
| Selection | strict_best validation macro-F1, patience=3, min_delta=.0005; binary threshold grid .05:.01:.95, closest to .5 tie rule | Inspect actual checkpoint and stopping semantics; do not tune on test. |
| Profile | `evaluation.profile.enabled: false`; raw robustness disabled | Enable in separate approved diagnostics; don't report budgets as measurements. |
| Retention | `cleanup_checkpoints: true` | Change to false before new experimental suite (retention-only setting); preserve old files. |

### 4.2 Current staged workflow — preserve and extend

| Stage | Epoch cap | Encoder LR / head LR | Role and parameter policy |
|---|---:|---|---|
| Base | 4 | 2e-5 / 3e-4 | Fit role only, encoder/projection/prototype/base metric; heads inactive. |
| Evidence | 2 | 2e-5 / 3e-4 | JDE on fit, frozen base/encoders; CAR-only pass on calibration role. Static differs: no evidence head. |
| Frozen utility | 0 | none | Validation diagnostic using base checkpoint's threshold. |
| Joint | 6 | 1e-5 / 1e-4 | Fit loss and separate CAR refit after each epoch. |

Weight decay=.01, warmup=.06, gradient clipping=1.0. Maximum 12 training epochs (early stopping per stage). CAR constant head LR; main scheduler advances on fit updates only. Fit and CAR optimizer update counts are not identical FLOPs across controls. Preserve role lock, optimizer/scaler/RNG resume, distinct model-only stage handoff and validation selection. Maintain sklearn direct classification report after each validation epoch and each test split, tqdm from data preparation through reporting. Never call a partial pilot a completed five-seed suite.

### 4.3 Current roadmap and revised execution policy

Current `phase: all` first runs seed 42 oracle → reliability → frozen utility gates on validation, then comparison plan. A STOP is an observed development limitation, not a software defect or a license to tune on test. The gates use oracle corrected fraction ≥.10 (or reference subset), positive AUROC/Brier gains vs raw entropy as implemented, positive frozen MF1 gain and correction/corruption ratio ≥1 (or beneficial without harm). Inspect `_gates()` and preserve exact gate outcomes. Distinguish original heuristics from scientific acceptance and provide an explicitly approved comparison-only completion policy that records failures and still reports prespecified negative findings. Do not bypass checks by lowering thresholds or selecting favorable seeds. Any change of gate protocol starts a new version; no test metric controls progression.

Existing registry: five variants (full/static/independent/conditional_gating/JDE-only) × five seeds =25; no-CAR/no-preservation/matched gating at seed42 =3; total 28 per benchmark. Utility >0 adds one seed42 `without_utility`. This does **not** satisfy full 12-table multi-seed requirements. Extend `validate_roadmap`, `_planned_configuration`, registry and runner together; use explicit run dependencies and deduplicate by complete effective configuration, not method name. Core six primary paired contrasts require all three alternatives across both datasets, including currently absent direct-logit correction and currently single-seed matched gating. Keep legacy four-control exploratory statistics separate. Use actual run inventory and compute budget; do not claim all runs have been executed.

### 4.4 Runtime requirements

Retain PyTorch/Transformers compatibility tests and pinned source revisions; use explicit model-family adapters, no silent generic fallback. Maintain `trust_remote_code: false`. Record actual GPU model/driver/CUDA/Torch, batch and effective batch, precision, runtime, seed and determinism flags (current `deterministic: false`). Profile solver-only and end-to-end separately. Add dedicated CPU smoke config with tiny fixtures and no downloads, plus CUDA smoke on user's environment before full suite. Keep test fixtures separate from actual output roots. No fabricated GPU utilization, latency or VRAM.

## 5. Data and protocol contract

### MiRAGeNews

| Official partition | Real | Fake | Entries |
|---|---:|---:|---:|
| Train | 5,000 | 5,000 | 10,000 |
| Validation | 1,250 | 1,250 | 2,500 |
| test1_nyt_mj (ID) | 250 | 250 | 500 |
| test2_bbc_dalle | 250 | 250 | 500 |
| test3_cnn_dalle | 250 | 250 | 500 |
| test4_bbc_sdxl | 250 | 250 | 500 |
| test5_cnn_sdxl | 250 | 250 | 500 |

Historical counts are not a new manifest inspection. Current `training_roles` groups exact image bytes and stratifies group-majority label; `calibration_fraction=.2` applies to groups with rounding, partition seed 7. Actual fit and held-out CAR support need not be exactly 8,000/2,000. JDE uses fit role, not a separate 1,500 subset; old 8,000/1,500/500 plan is superseded. Report actual group/sample/class counts and fingerprints. A new independent S4 calibration subdivision must be explicit and versioned, not invented in T1. Total 15,000 split entries, not unique independent samples. Historical 209 BBC/211 CNN overlapping pairs across corresponding generator tests; verify actual manifests, preserve authorized overlap exceptions, report grouped sensitivity and source-level leakage limitations. Config rejects cross-split exact duplicates except documented test overlaps; MiRAGeNews `reject_cross_split_source_ids: false` means no claim of article-level isolation. Audit exact and semantic/source grouping separately.

### MM-Health

Use `clean_exact_pairs_v1` (historical raw configuration maps 0→Unreliable, 1→Reliable; canonical internal labels 0→Reliable, 1→Unreliable). Verify the actual raw label map, canonical map and positive class from manifest, not an assumed numeric encoding. Original text and original image, image index 0, exact image references, no basename guessing. Historical test: 1,159 retained pairs, 932 Reliable and 227 Unreliable. Train/validation counts and actual development subdivisions **must be supplied or derived from real manifests**; do not infer them from test counts. Audit duplicates, label conflicts, image matching, source group overlap and excluded samples. Restricted single-pair results are not automatically comparable with full published Task 1 or prompting results. Keep clean/official protocols separately versioned. Report class imbalance and AP baseline.

### Aggregation and fair comparison

Current `seed_statistics._scores` computes equal mean of test2–5 per-split scores (`ood_mean`); preserve as **primary compatibility estimand** for current source/historical comparison. The prior synthetic report used pooled confusion matrices per seed. F1 is nonlinear: compute and retain both `ood_split_mean` (canonical alias of existing `ood_mean`) and `ood_pooled` from actual predictions; choose one primary explicitly in the analysis plan before seeing new outcomes. For this revision keep split-mean primary unless user approves a separately versioned pooled-primary plan. T2/T4/T5/T7/S1/S2/S3 default comparisons must use the same declared primary estimand; T6 pooled counts reconstruct pooled ACC/recall and pooled F1, not split-mean F1. For equal supports, ACC agrees; F1 generally does not. T8 generator pooling defined separately. Test1 remains separate. Never silently average metrics over seeds/splits with missing members. Preserve original result scope even if new tables use alternate estimand. Compare identical membership, label mapping, role policy, threshold selection, seed roster and compatible train budgets; report unavoidable differences rather than claiming identical compute.

## 6. Alternative mechanisms: fair experimental implementation

**Current support:** geometry modes full/static/JDE-only/no-CAR/no-preservation/independent/gating/matched gating exist. `FusionBaseline` exists but is not routed by discriminative roadmap; direct-logit correction, entropy-retrained and other requested ablations are missing in current mode registry.

Build these controls as real executable modes, not labels applied to the same predictions. Retain a shared data, encoding and evaluation interface. For all trainable controls, report the training budget, parameter counts, available features, auxiliary supervision and selection policy. Ablations must change the declared mechanism, not unrelated preprocessing, learning-rate or dataset policy.

| Mode | Required behavior |
|---|---|
| Text Only / Image Only | Single-modality classifier; other modality must not influence prediction, selection features or preprocessing. |
| Late Fusion | Train unimodal classifiers, fuse logits/probabilities by an explicit validation-fixed rule. |
| Concat MLP / Capacity-matched MLP | Fuse embeddings via MLP; include a version matched to full downstream capacity, report measured difference. |
| Cross-Attention | Explicit modality interaction; document token/pooled representation granularity, attention masks and heads. |
| Supervised Static | Independently trained static geometry classifier; no instance-specific optimization; distinguish from same-checkpoint initial geometry. |
| Conditional Gating | Current gate is a fixed dense cosine readout of JDE hidden/logits and CAR values followed by tanh, radius scaling and projection; identical learned heads to Full. Retain as one matched-capacity comparator, not a claim about all learned gates. |
| Displacement-matched Gating | Existing scalar grid matches per-modality mean absolute weight displacement to same-seed Full on validation, before joint validation/threshold selection. Current tolerance .10 per modality; retain `outside_tolerance`. Report quantiles, test achieved distributions (no test refit), zero-target handling and match receipt. |
| JDE-only | Predict class directly using the trained evidence head; independently train comparable feature pathway with no geometry solver. |
| Direct Logit Correction | Independently train a head producing `δℓ` from the same allowed features; final logits `ℓ0+δℓ`; match capacity and optionally centered logit displacement budget on validation. No test-label or per-instance solver output input. |
| BMRGA legacy | Reproduce predecessor objective and historical protocol as separate mechanism/version; do not silently change it to DGO. |

For displacement comparisons, distinguish metric-weight norm and logit norm. The spaces have different units and cannot be matched by equating raw magnitudes. Use the corresponding weight-space norm for gating and centered logit-space norm for logit correction (softmax is invariant to adding a constant). Define normalized distance and scaling before test, calibrate on validation and report quantiles (not only average). If a same-checkpoint diagnostic uses the solver's per-instance displacement as a magnitude reference, label it as a solver-dependent diagnostic, not a cheaper independently deployable method.

Implement an independent trainable direct-logit arm first, with same base/JDE/CAR observable features, matched effective capacity and an explicitly validation-fit budget; distinguish training loss and compute from Full. A matched logit diagnostic should use a predeclared alternative direction (e.g. centered `log(q)−ℓ0` with finite clipping), normalized and scaled to a declared centered displacement budget. Handle zero directions explicitly. Do not simply copy exact final DIVERGE logits: that would make equivalence tautological. In binary classification, exact per-sample centered norm plus matching sign can likewise determine the correction; prioritize a validation-calibrated distribution budget and report if any diagnostic uses actual solver outputs. If testing the affine `ℓ̃` itself, label it as **surrogate-vs-exact** diagnostic, not a learned direct-logit baseline.

## 7. Data lineage and artifact schema

Use a canonical run registry and prediction-level store. Preserve current `runs/<variant>__seed_<seed>/evaluation/summary.csv`, `predictions_<split>.csv`, `evaluation_manifest.yaml`, `result_completion.yaml`, `validation_diagnostics/`, `run_inventory.yaml`, `aggregate.csv`, `paired_seed_statistics.csv` and stage receipts as raw sources. Extend non-destructively; do not move existing files or invalidate hash receipts. Current diagnostic `predictions.csv` has condition, target, prediction, base prediction and probabilities; `geometry.csv` has displacements/linearization/argmax; `correctness.csv` contains aggregate AUROC/Brier only. Required S4 sample-level correctness scores and S2 per-iteration traces are extensions. For retired weights, explicitly mark missing diagnostics; CSV cannot reconstruct them.  Export all manuscript tables from these stores using deterministic code; never enter manual numerical values in measured cells. Use immutable run IDs and distinguish `method`, `training_variant`, `inference_intervention`, `encoder_regime`, `solver_budget`, `dataset`, `protocol_id`, `seed`, `split` and `checkpoint_hash`. Suggested structure (adapt to repository):

```text
outputs/
  registry.jsonl                 # run status, provenance, stage/checkpoint identities
  manifests/                     # data and development membership, hashes, overlaps
  runs/<run_id>/
    config_resolved.yaml
    environment.json
    history.json
    summary.csv
    predictions.parquet          # lossless scores and labels, one row per sample/scope
    correctness.parquet          # per-modality estimator probabilities and targets
    solver_traces.parquet        # iteration-level diagnostics or linked trace shards
    profile.json
    best.pt / last.pt             # retain according to reproducibility policy
  analysis/
    seed_metrics.csv
    split_metrics.csv
    transition_counts.csv
    paired_differences.csv
    calibration_seed_metrics.csv
    statistical_plan.json
    failure_log.jsonl
  paper_tables/
    Table_01.csv ... Table_08.csv
    Table_S1.csv ... Table_S4.csv
    tables.md
    tables.tex
    provenance.json
    consistency_report.json
```

Minimum prediction record: `run_id, checkpoint_hash, dataset, protocol_id, seed, split, sample_id, pair_hash, source_group_id_or_unknown, y_true, class_order, threshold, threshold_source, logits_text_base, logits_vision_base, logits_base, logits_surrogate, logits_final, probabilities_final, pred_base, pred_final, pred_text_base, pred_vision_base, intervention, solver_steps, config_hash`. Store exact numeric arrays losslessly or via referenced arrays; omit inapplicable fields with explicit reason. Intervention rows must join 1:1 to the original checkpoint and sample IDs; never align by row order. For independent training variants, join seed-level results and optionally comparable sample IDs, not checkpoint identities.

Correctness store: `run_id, seed, split, sample_id, modality, estimator_id, base_pred, correctness_label, raw_score, calibrated_probability, estimator_checkpoint_hash, feature_schema_hash, fit_manifest_hash, calibration_manifest_hash`. Verify `correctness_label == (base_pred==y_true)`. Persist raw and calibrated scores so changes in ranking and calibration can be separated. Solver store: `iteration, initial/final/reference objective, projected residual, step size, weight displacement, centered logit displacement, exact-vs-affine error, anchor drift, bound violation, converged flag`, with sample/run keys and units. Save actual weights or sufficient reconstruction data for diagnostic subsets. Record profiling conditions separately.

Published references belong in a distinct manifest, with author/title/venue/year, DOI/URL, paper table/page, original metric definition, aggregation, task, splits, modality, train/prompt regime, comparability flag and evidence status. Preserve original published values; never create a missing class F1 from unspecified reported F1. Do not silently mix historical, synthetic and current measured records.

## 8. Mandatory 12-table experimental suite

Every table must answer an independent scientific question or be identified as a derived diagnostic (T8 uses the same runs as T2). Maintain unrounded seed-level values; format only at export. The requested seed IDs 7, 13, 42, 44 and 46 constitute a pilot, not proof of sufficient power. Expand per the S1 plan. All metrics in percentage units unless stated. The following requirements supersede prior target/synthetic tables; no performance value is prescribed.

### 8.0 Current coverage versus required tables

This is a code-capability inventory, not a declaration that experiments have been executed. Every measured cell remains blocked until the real artifacts are recovered and validated.

| Table | Existing producer / reusable evidence | Required extension before completion |
|---|---|---|
| T1 | `prepare.py`, `schema.py`, `partition.py`, data locks | Recover actual prepared manifests, fit/CAR counts and Health train/val; expose overlap audit. |
| T2 | `roadmap.py:summarize`, `metrics.py`, `FusionBaseline` | Route conventional controls through matched data roles; add positive-F1/negative-F1 aggregation and reference provenance, verify external methods. |
| T3 | Same engine and canonical MM-Health YAML | Recover actual Health supports; complete conventional/mechanism controls and compatible class-specific metrics. |
| T4 | Existing encoder freeze flags and cached embeddings | Implement and validate actual RoBERTa/ViT adapters; add 3 other backbone/regime runs per seed and matched-logit diagnostics. |
| T5 | Eight discriminative modes; some single-seed | Add missing train variants, loss/evidence/entropy/alignment replacements and direct-logit arm; promote required controls to full matched cohort. |
| T6 | `capture_diagnostics` per-sample prediction/base prediction | Derive class-wise CC/CW/WC/WW by key from real artifacts; distinguish pooled counts and split-mean F1. |
| T7 | Existing base/JDE/uniform/shuffle/mean/entropy/independent/one-side/preservation interventions | Add authorized text/image evidence and matched-logit diagnostics; validation-only oracle reliability and separate oracle table scope. |
| T8 | Split-specific prediction files | Aggregate test2+3 / test4+5 within seed, report worst-generator and gap from exact same runs. |
| S1 | `seed_statistics.py`, paired t and Holm per dataset | Extend six-contrast cross-benchmark family, add independent paired-vector and power verification, group-aware sample analysis. |
| S2 | `solve`, `solve_discriminative_reference`, `capture_diagnostics`, `profiling.py` | Expand steps/reference cases, persist per-step quantities, measure hardware, distinguish exact/surrogate results. |
| S3 | Configurable rank/radius/λ/β, utility coefficient | Register proper retraining/inference sweeps and interaction grid, add explicit evidence temperature. |
| S4 | `correctness_metrics`: CAR vs raw entropy AUROC/Brier | Persist actual sample-level probabilities/targets and features or bound feature references; implement calibrated confidence, linear probe, AP, correctness ECE and paired statistics. |

For P0, audit `capture_diagnostics` outputs against `evaluation/summary.csv` and saved test prediction records, then recover exact checkpoint/threshold identities. Derive all available tables without retraining first. Do not infer unrecorded logits, correctness probabilities or solver state from hard predictions. For P1, produce a dependency-complete run plan, run isolated tests and a pilot on each benchmark, then execute the registered cohorts without outcome-driven omission. Report pending cells with their cause and exact required artifact or experiment. No manual fill of a table is accepted as completion.

### T1 — Dataset Statistics and Evaluation Protocol

Columns: benchmark, partition, domain/purpose, negative support, positive support, total entries, retained/excluded counts, manifest hash (machine-readable). Include official MiRAGeNews train/validation/test counts and actual fit/CAR role subdivision (and any versioned S4 calibration role); clarify parent vs child counts. Include MM-Health actual train/validation/test counts, not guessed supports. Record pair/group overlap, ID/OOD definition, cleaning policies and unique-vs-repeated entries. Fail if unauthorized split leakage or inconsistent labels; retain documented overlaps as explicit exceptions, not silently removed official entries.

### T2 — Comparative Performance on MiRAGeNews

Columns: `Method | Regime | ACC ↑ | Fake-F1 ↑ | Macro-F1 ↑`. Sort ascending ACC (document sorting policy); do not force DIVERGE to the last row if not highest. Report full DIVERGE as mean ± sample SD, baseline means in compact display with seed vectors/SD in supporting exports. Bold/underline best/second among comparable measured rows only; avoid ranking mismatched protocols together. No Source or Reported F1 column in the compact manuscript table; cite prior works by numeric reference alongside method names. Keep source/protocol metadata in provenance and footnotes.

Required prior-work candidates: HAMMER (ZS/FT), GPT-4o, Gemini 1.5, MiRAGe-T/I/Full, C3N, MGCA, PCGR, ReVR. Required local comparison diversity: Text Only, Image Only, Late Fusion, Concat MLP, Cross-Attention, Supervised Static, Full DIVERGE. Mechanism-specific comparisons reside mainly in T5; capacity-matched control must still be executed and archived even if not displayed in T2. Keep BMRGA legacy as a separate historical/reproduced comparison if protocol-compatible, or in research gap evidence otherwise. Run PCGR/ReVR and other feasible recent methods on the exact official OOD protocol; retain unavailable results as pending, do not invent them. If published accuracy is from alternate split protocol, mark `‡` and exclude from claims of matched superiority. Use `—` for unverified/non-equivalent F1, not a copied generic F1. Reconstruct metrics only from sufficient exact class counts/confusion matrices or clearly label approximate calculations from rounded class recalls; distinguish per-split averages from pooled estimand.

### T3 — Comparative Performance on MM-Health

Columns: method, regime, published Reliable MF1, published Unreliable MF1, ACC, Reliable-F1, Unreliable-F1, binary Macro-F1. Retain published prompting references GPT-4o, GPT-4o-mini, Llama-3.2-Vision, LLaVA, Qwen2-VL, MedGemma (ZS/FS where verified). Published group-level MF1 is not automatically class-specific F1. Require supervised Text Only, Image Only, Late Fusion, Concat MLP, Capacity-matched MLP, Cross-Attention, Supervised Static, Conditional Gating, JDE-only, Displacement-matched Gating, Direct Logit Correction and Full DIVERGE. Evaluate all on identical clean-pair protocol; record imbalance and threshold selection. Report minority-class recall and PR-AUC in diagnostic export. Cross-domain applicability with retraining is not zero-shot domain transfer; do not claim transfer unless separately executed.

### T4 — Backbone and Training-Regime Generalization

Four configurations: DeBERTa-v3/SigLIP2 and RoBERTa/ViT, each Frozen and FT. Report `Text Encoder | Vision Encoder | Regime | Initial MF1 | Matched Logit MF1 | DIVERGE MF1 | Δ vs Initial | Δ vs Logit`, all measured mean ± SD and paired differences. This is same-checkpoint utility, not separately trained static-vs-full; keep independently trained direct logit control in T5 or an explicitly labeled supporting export. Record actual encoder revisions, total/trainable params, frozen-state checks, epoch/stage budgets, optimizer, selection and exact membership. Train/execute the actual encoders; alternative synthetic representation distributions do not constitute this experiment. Original FT must reuse the full T2 run. Do not extrapolate two backbone pairs to universal backbone independence.

### T5 — Cross-Benchmark Component-wise Ablation

**Independently retrained** variants on both benchmarks. Columns: variant, MiRAGeNews MF1 mean ± SD, paired Δ vs full, MM-Health MF1 mean ± SD, paired Δ vs full. Define `Δ=variant−full` (negative favors full). For each seed pair compute actual difference before aggregation. Required controls (14 alternatives from the earlier specification, with the utility-loss contrast corrected for the actual default) + full:

| Variant | Isolation requirement |
|---|---|
| w/o Base Supervision | ηb=0 in joint fit; retain mandatory base-stage CE. Name `w/o Joint Base Supervision` to avoid suggesting base learning was removed. Schema already allows nonnegative auxiliary weight; test exact loss path. |
| w/o Unimodal Supervision | ηm=0 in base and joint fit; document both stages. Do not disable modality inference or remove CAR features unintentionally. |
| w/o CAR | Existing `no_car`: removes CAR head, r=ones in preservation; promote from seed42 to matched seeds. Distinguish from entropy replacement. |
| w/ Entropy Reliability | New retrained mode: substitute entropy into preservation coefficient; no CAR head/held-out BCE. Existing inference intervention is not equivalent. |
| Text Evidence Only | Train evidence head with text-only observable inputs; keep both modality geometries for adaptation. |
| Image Evidence Only | Analogous vision-only evidence; not Image Only classifier. |
| Fixed Evidence | Constant class distribution, defined from authorized train prior or uniform, fixed independently of sample; distinguish T7 uniform intervention. |
| Alignment Objective | Replace discriminative CE with documented legacy alignment objective; match remaining components as far as coherent. |
| Independent DGO | Existing independent mode: two CE terms using fused baseline with one block displacement at a time (§3.5); retain local regularization and fused exact prediction. Disclose scaling. |
| w/o Margin Preservation | β=0; preserve positive proximal and box constraints. |
| w/ Utility Loss (optional extension) | Canonical Full already has ηu=0. Compare a prespecified ηu>0 (e.g. .10) vs zero in a new configuration. If utility is later selected as part of Full on validation, use w/o Utility Loss with exact S3 zero run. Do not label an identical zero-vs-zero run as evidence. |
| JDE-only | No solver; independently optimized evidence prediction (Section 6). |
| Displacement-matched Gating | Independently trained gating and validation displacement matching (Section 6). |
| Direct Logit Correction | Independently trained, information/capacity-matched correction head (Section 6). |
| DIVERGE Full | Actual complete method, shared with T2/T3. |

An identical mean is not automatically a defect. Verify full precision, SD, seed vectors, config differences, changed predictions, parameter updates and intervention execution. Exact repeated distributions without a causal explanation are an audit trigger. Do not artificially differentiate repeated values. If mechanisms are scientifically redundant, report this and adjust the claim rather than hiding the outcome.

### T6 — Cross-Benchmark Discriminative Adaptation Utility

Same checkpoint, before vs after optimization, fixed decision rule and sample membership. Report class-stratified Real/Fake or Reliable/Unreliable and overall rows: `N | CC | CW | WC | WW | ECR | PPR | WC/CW | Net Gain`. Counts pooled over sample–seed evaluations, not independent observations. With five complete pilot seeds, nominal N=10,000 OOD and 5,795 Health only if test manifests match historical counts; derive actual N dynamically.

`CC`: correct both; `CW`: correct→wrong; `WC`: wrong→correct; `WW`: wrong both.

$$ECR=100\frac{WC}{WC+WW},\quad PPR=100\frac{CC}{CC+CW},\quad \Delta ACC=100\frac{WC-CW}{N}.$$

`Net Gain` per class is recall gain, overall accuracy gain. `WC/CW` is infinite if CW=0 and WC>0; undefined when both zero. Undefined denominators yield NA, not an arbitrary 0. Also export per-seed transition counts, initial/final ACC and MF1, confidence/margin and modality-specific preservation summaries. Check `N=CC+CW+WC+WW`, `correct_before=CC+CW`, `correct_after=CC+WC`. Full final predictions must be identical to T2/T3. Do not use an independently trained static model as the initial checkpoint. Stratify by initial correctness, modality conflict and estimated correctness where useful; avoid post-hoc cherry-picking of subgroups.

### T7 — Counterfactual Mechanism Verification

Fixed-checkpoint **inference interventions**, primary MiRAGeNews OOD (extend Health only if clearly reported). No retraining, no per-intervention test threshold fitting. Columns: intervention, MF1 mean ± SD, paired Δ vs full (`intervention−full`), WC, CW and net ACC gain relative to the **same initial** predictions. All ordinary interventions plus validation-only oracle diagnostics (18 requested rows, but do not pool validation and OOD into one rank):

| Intervention | Explicit change |
|---|---|
| Disable Adaptation | Zero steps, exact initial predictions. |
| Uniform Evidence | Replace q by 1/C. Do not assume no changes; test. |
| Shuffled Evidence | Permute q across instances within declared scope, deterministic seed; no label-guided permutation; preserve marginal distribution. |
| Text Evidence Only / Image Evidence Only | Use authorized modality-specific evidence head or a predeclared masking-compatible pathway; document whether the head is a fixed auxiliary head trained earlier. No intervention-specific retraining. |
| Constant Reliability | Use predeclared fixed reliability values/schedule; not test-derived. |
| Entropy Reliability | Substitute entropy-based r at inference. |
| Disable Preservation | β=0. |
| Text-side Adaptation / Vision-side Adaptation | Hold the other weight vector at base. Both logits still enter classification. |
| Independent Optimization | Separate modality objectives with the same checkpoint and q. |
| Direct JDE Prediction | Predict from actual q without solver; document fixed decision threshold policy and separate validation-calibrated sensitivity if appropriate. |
| Displacement-matched Logit Intervention | Use a defined non-geometry correction direction and explicit validation or solver-magnitude matching (Section 6). |
| Full DIVERGE | Canonical full inference output; same as T2/T6. |
| Oracle Reliability | Replace r by true base correctness for retrospective diagnostic only. |
| Oracle Evidence | Replace q by true class one-hot for retrospective diagnostic only. |
| Double Oracle | Both oracle replacements. |
| Double Oracle + Relaxed Bounds | Both oracle replacements and explicitly prespecified larger box; keep feasibility and positive weights. |

Current `capture_diagnostics(oracle=True)` explicitly rejects test splits; preserve guard. Existing validation oracle evidence, double oracle and expanded oracle exist; oracle reliability-only missing. Render oracle rows as separate validation diagnostic subtable with a matched validation Full/base reference (not OOD Δ); never enable test oracle just to fill the earlier table. Ordinary OOD table contains only label-free interventions. Oracle modes must remain inaccessible in deployment/normal evaluation and are not certified upper bounds. Preserve unfavorable oracle outcomes; more knowledge need not improve a constrained objective. Compare full vs preservation-off using both WC and CW, not MF1 alone. Report changed predictions even when rounded MF1 is tied. Test allowed field changes per intervention; verify unchanged checkpoint hash, features and initial predictions. A fixed-checkpoint JDE-only prediction is not T5's independently trained JDE-only model. If an auxiliary unimodal evidence head is unavailable, do not silently substitute an unrelated classifier: implement/validate it or mark the intervention pending.

### T8 — Comparative Distribution Robustness

Required methods: Supervised Static, Conditional Gating, Concat MLP, Cross-Attention, Displacement-matched Gating, Direct Logit Correction, DIVERGE Full; add verified matched recent competitors if available. Report DALL·E MF1 (test2+3 pooled within seed), SDXL MF1 (test4+5 pooled), worst-generator MF1 = min of generator means, absolute generator gap, plus seed-level values/SD in export. State that min of means differs from mean of per-seed minima. Also retain four publisher×generator split results. Derive from identical prediction runs used for T2/T5; do not average generator MF1 to obtain all-OOD pooled MF1. Report worst-domain gain and gap together: gap reduction alone may result from degrading the better domain. Consider source grouping for overlapping pairs.

### S1 — Paired Effect Analysis and Statistical Reliability

Current four-control within-dataset Holm family (static/gating/JDE/independent) is exploratory compatibility output; do not merge its adjusted p-values with the new family. Six prespecified primary contrasts: Full vs JDE-only, Direct Logit Correction, Displacement-matched Gating, each on both benchmarks. Direction `d_i=MF1_full,i−MF1_control,i` (opposite T5). Report `n | paired mean ± sample SD | wins/ties/losses | 95% CI | effect size dz | raw p | Holm-adjusted p | status`, and separate conditional power planning. Use complete compatible matched runs; report missing/failed seeds and reasons. No synthetic or missing-run inference. Compute

$$\bar d=\frac1n\sum_i d_i,\quad s_d^2=\frac1{n-1}\sum_i(d_i-\bar d)^2,\quad d_z=\bar d/s_d.$$

For n<2 SD is undefined. Handle zero SD and degenerate tests explicitly. Validate `s_d²=s_full²+s_control²−2cov(full,control)` using unrounded seed vectors. Do not assume perfect correlation or calculate paired SD by subtracting marginal SDs. For actual data, use prespecified paired test and CI (paired t only with appropriate assumptions; exact sign-flip under exchangeability/symmetry or other justified method). Holm adjustment across the complete six-contrast family; missing family members must be disclosed. Five paired seeds permit a minimum exact two-sided sign-flip p=2/2⁵=0.0625. Eight pairs permit minimum 0.0078125, potentially below 0.05/6 but do not guarantee power. Do not treat thousands of sample–seed rows as independent seeds; for prediction-level resampling, use grouped/clustered design and keep sample and training uncertainty distinct.

Use five seeds as pilot; estimate paired variance and define a confirmatory plan before new outcomes, including maximum compute and no outcome-driven optional stopping. A planning effect of 0.50 pp against zero, power 80%, two-sided α=0.05/6 is a proposed design. Use noncentral t power, `df=n−1`, `nc=δ√n/s_d`; find minimum n with rejection probability ≥0.8. Conditional examples at SD 1/2 pp are 52/198 pairs; verify in code. This is power for nonzero effect of that size, not evidence that improvement exceeds 0.50 pp. Superiority above a margin requires a different null/design. If resources limit seeds, report uncertainty and avoid unsupported significance claims. Do not retrospectively portray pilot-informed selection as preregistration.

### S2 — Numerical Fidelity and Optimization Efficiency

Use actual DGO solver with identical checkpoints, budgets 0, 5, 10, 20, 50, 100. Current settings only 0/10/50 and reference up to four cases per split; extend solver settings and diagnostics, predeclare representative sample roster by split/class or initial status independent of outcomes. Record failed reference cases and denominators, do not cherry-pick. Report MF1 mean ± SD, paired change vs 0, objective gap, projected residual, exact-vs-affine logit MAE, runtime, peak VRAM, violations. Obtain high-accuracy reference solve for the same frozen convex surrogate using independently checked PGD/backtracking or a suitable convex optimization routine on a reproducible diagnostic subset. A long iterative run is a reference estimate, not a certified optimum. Document tolerance and convergence status. Do not use legacy QP optimizer as an exact reference for the CE problem.

$$g_P(w)=\frac{w-\Pi_{box}(w-\alpha\nabla\mathcal J_D(w))}{\alpha},\quad G_k=\frac{\mathcal J_D(w^k)-\mathcal J_D(w^*)}{\mathcal J_D(w^0)-\mathcal J_D(w^*)},\quad R_k=\frac{\|g_P(w^k)\|}{\|g_P(w^0)\|}.$$

Use α=1 for residual compatibility with current implementation; if using another fixed α, record it and separately retain unit-step results. Report absolute gaps/residuals and normalized values (×100 for %) with declared reference and fixed residual step. Treat near-zero denominators separately; record floating-point tolerance, do not force negative gaps to zero unless within declared numerical tolerance. Larger negative gap means reference needs investigation. At step zero affine/exact logits agree. Use direct box feasibility checks, separate soft drift violations from hard violations. Compare objective improvement to classification improvement; constant predictions across steps can be valid. Record synchronized CUDA timings with warm-up, repeated batches, device/batch/precision, median and spread; separate encoder+solver end-to-end and solver-only costs. Reset peak memory stats at defined boundaries and report allocated vs reserved. No copied toy latency or constant VRAM budgets as measurements. Default 10-step full results must equal T2/T7 under the identical policy; reference settings must not silently replace full inference.

### S3 — Hyperparameter Sensitivity and Configuration Stability

Replace the old single-seed/noise-based sweep with two explicitly defined regimes. Use matched multi-seed analysis for both where feasible; do not infer retraining effects from synthetic perturbations. Columns: hyperparameter, regime, settings A/B/C with default marked, and corresponding MF1 mean ± SD (default may be at a boundary). Supporting rows: paired Δ vs default, changed predictions, WC/CW relative to default, realized displacement and objective diagnostics. If not executed, leave NA/status, not guessed scores.

| Hyperparameter | Regime | Setting A | Setting B | Setting C |
|---|---|---:|---:|---:|
| Metric Rank r | Independent retraining | 8 | **16** | 32 |
| Utility Loss Weight ηu | Independent retraining | **0.00 (default)** | 0.10 | 0.25 |
| Trust Radius ρ | Fixed-checkpoint inference | 0.30 | **0.45** | 0.60 |
| Proximal Coefficient λ | Fixed-checkpoint inference | 0.50 | **1.00** | 2.00 |
| Preservation Coefficient β | Fixed-checkpoint inference | 0.15 | **0.30** | 0.60 |
| Evidence Temperature τe | Fixed-checkpoint inference | 0.75 | **1.00** | 1.50 |

Rank changes `d×r` basis dimensions and representation training, not Gaussian evidence noise; report actual parameter shapes and counts. Utility weight modifies per-sample training loss, not inference noise; reuse T5 zero-utility run only if exactly same config. Inference sweep freezes checkpoint, calibration policy, sample IDs and other config fields. If a scalar also affects training, label this as conditional inference sensitivity; separately retrain if claiming training sensitivity. Map scalar ρ/λ/β to actual constant radius/proximal/preservation strength. These sweep anchors are new engineering proposals around observed defaults, not measured or optimized. Utility weight is a boundary default: render as three settings 0/.10/.25 rather than duplicate a low/default column; the general compact low/default/high header can instead be `Setting A/B/C` with default highlighted. Evidence temperature requires new config field and default equivalence test. All default rows reference the same canonical default where protocols match; repetition here is correct. Distinct low/high settings may tie; inspect actual prediction and weight changes. Under binary classification temperature scaling may preserve argmax but still alter optimization; do not infer inactivity from class labels alone.

Add 3×3 joint grid `ρ∈{0.30,0.45,0.60}` × `λ∈{0.50,1.00,2.00}` on matched checkpoints/seeds. Reuse existing one-factor cells and default; assert overlap equality. Unique OFAT configs = 13 including default; joint grid adds 4 off-axis combinations if the same protocol, for 17 total distinct settings (rank/utility settings require retraining, others inference). Report full grid with uncertainty. Select hyperparameters only on validation; a higher OOD result is a diagnostic, not a license to retune on test.

### S4 — Comparative Correctness Estimation and Reliability Calibration

Current `correctness_metrics` computes only CAR vs raw entropy AUROC/Brier and exports aggregates, not probability records. `engine.metrics.calibration_metrics` uses class-argmax confidence ECE, which is not the required binary correctness-probability ECE. Implement a distinct `correctness_calibration_metrics` using r and c. Main table must contain **absolute metrics first**, with mean ± sample SD across matched seeds. Twelve rows: 2 benchmarks × 2 modalities × 3 estimators (`Calibrated Confidence`, `Linear Correctness Probe`, `Actual CAR`). Columns: benchmark, modality, estimator, AUROC, AUPRC (average precision; define convention), Brier Score, ECE. Include correctness prevalence, test supports, estimator input/fit/calibration data identity in supporting exports. Report AP for error detection or risk–coverage as optional complementary measure; correctness-positive AP can be inflated by high correctness prevalence. Do not use logistic CAR proxy as actual CAR. Check estimator output is the probability of correctness rather than class-positive probability.

$$BS=\frac1N\sum_i(r_i-c_i)^2,\qquad ECE=\sum_{b=1}^M\frac{n_b}{N}|\overline r_b-\overline c_b|.$$

Use 15 equal-width bins on [0,1], include p=1 in last bin; empty bins contribute zero. Use binary correctness labels `c` and mean probability, not the accuracy of thresholded correctness predictions in each bin. Brier on [0,1], AUROC/AP/ECE/prevalence ×100 for table. Report NA for undefined AUROC if one correctness class is absent. Test calibration independently with synthetic edge cases, then use actual model probabilities. Report reliability diagrams and calibration intercept/slope or risk–coverage if useful. For each of 8 CAR–reference contrasts, calculate **absolute paired improvements** from the same seed records: `AUROC_CAR−AUROC_ref`, `AP_CAR−AP_ref`, `BS_ref−BS_CAR`, `ECE_ref−ECE_CAR`. Positive consistently favors CAR. Report mean ± SD of paired values. Optional relative reduction `100*(error_ref−error_CAR)/error_ref` must state mean of ratios vs ratio of means and handle near-zero denominators; not required in manuscript. No fixed 80% AUROC or repeated 3/1 pp and 20/5% improvements. A strong linear probe may equal or beat CAR; retain those results. Assess whether actual CAR affects T5/T7 transitions in addition to calibration performance. Calibration discrimination alone does not establish solver utility.

## 9. Metric computation, statistical and cross-table verification

Compute accuracy, per-class precision/recall/F1, Macro-F1 and weighted-F1 from integer confusion matrices. Explicit labels `[0,1]` and consistent positive class. For binary counts `TN,FP,FN,TP`:

$$ACC=(TP+TN)/N,\quad F1_+=2TP/(2TP+FP+FN),\quad F1_-=2TN/(2TN+FP+FN),\quad MF1=(F1_++F1_-)/2.$$

Use explicit zero-division policy, retain raw values in [0,1] and convert to percentages once. Cross-check with sklearn `classification_report`, `accuracy_score`, `f1_score`, `roc_auc_score`, `average_precision_score`, `brier_score_loss` and independently implemented ECE. Specify weighted vs macro, positive label and AP vs trapezoidal PR-AUC. Do not infer F1 from accuracy alone. SD uses `ddof=1`; paired differences use aligned seeds, not unpaired marginal means for uncertainty. Store full precision, display rounding consistently (typically two decimals for % and three/five decimals as needed for calibration/numerical diagnostics). Repeated means at displayed precision are not automatically suspicious.

### Required automated assertions (fail closed for measured exports)

| Assertion | Expected invariant |
|---|---|
| Run identity | No duplicate composite keys, no silent missing seeds, config/checkpoint/manifest hashes valid. |
| Label identity | Predictions join by sample key, exact class mapping, same authorized membership for matched runs. |
| Count conservation | Integer supports and confusion totals agree; per-seed/split counts roll up exactly. |
| Full consistency | T2/T3 full ↔ T4 original FT where applicable ↔ T5 full ↔ T6 after ↔ T7 full ↔ S2 default ↔ S3 default, same actual run IDs. |
| Base consistency | T6 before ↔ T7 disable ↔ S2 zero steps ↔ T4 initial (original FT), same final checkpoint threshold/estimand, not separate trained static or frozen pilot threshold. |
| Transition conservation | T6/T7 counts reconstruct accuracy and class recall; reconstruct MF1 from actual per-seed/class confusion, not pooled WC/CW alone. |
| T8 aggregation | Generator-specific counts come from T2/T5 run keys; pooled OOD and equal split means computed independently. |
| S1/T5 | Same paired vectors and exact sign reversal, same n and variance. |
| S3 | Default identity, grid overlap identity, independent retraining evidence for rank and utility; ηu=0 links T5 if exact config. |
| S4 | Correctness labels match base modality predictions; probability range, no fit/calibration/test overlap, same estimator comparison membership; deltas equal actual paired operations. |
| Solver | Exact final logits reconstructed, step-zero identity, finite gradients, box feasibility, reference/residual and objective trace consistency. |
| Published provenance | Non-comparable rows marked; missing metrics remain missing; verified source locator for each cited number. |
| Evidence isolation | Synthetic/historical/engineering records cannot be selected by measured table export. |

Export `consistency_report.json` with per-check counts, tolerances, max discrepancy, status and failure reason; never emit blanket PASS if checks were skipped or incomplete. Use independent verification code rather than comparing a function with itself. Cross-table matching should check prediction hashes or keys/values, not just matching rounded means.

## 10. Unit tests and scientific acceptance gates

### Numerical and implementation tests

- Verify dense vs affine distance equivalence, positive definiteness, normalized basis/prototypes, exact logsumexp sign, analytic Jacobian vs autograd/finite differences (FP64 small reference), DGO gradient vs autograd, cross-Hessian and convexity on small frozen problems; include degenerate Jacobian cases.
- Verify box projection, nonnegative weights, valid bounds, zero radius/zero-step identity, zero margin/ties, extreme finite logits, q normalization, positive λ, no NaN/Inf under FP32 and mixed precision. Compare batched solver to independently solved per-sample reference; verify no unintended cross-sample coupling.
- Verify outer gradient paths, staged freezing, CAR/JDE feature schema and correctness supervision independence. Test no labels accepted by ordinary inference interface; oracle test separate and guarded. Test that exact logits, not q or surrogate logits, determine final predictions.
- Verify ablation dispatch, loss coefficients and active parameter sets; no unused relation parameters in full; same checkpoint hash in interventions; validate shuffle determinism and modality masks; preserve initial predictions when changing solver only. Validate parameter and displacement matching independently.
- Test preprocessing leakage, group overlap reporting, label mapping, missing/corrupt image handling, calibration bin edge cases, one-class metric cases, threshold tie policy, checkpoint/resume reproducibility, missing/failed run handling and report generation. Use synthetic fixtures only in isolated test namespace.

### Execution gates

| Gate | Pass condition |
|---|---|
| G0 Repository audit | Actual current repository mapped; historical baseline and result sources immutable; all blockers and proposed config deviations documented. |
| G1 Mathematical verification | Geometry/solver gradient, feasibility, reference and exact-output tests pass; no hidden fallback. |
| G2 Data integrity | Manifest hashes, label mapping and authorized splits/overlaps validated; missing Health details explicitly blocked. |
| G3 Smoke run | CPU or small CUDA run executes all stages/exports with real code; synthetic smoke metrics labeled. |
| G4 Pilot | One real seed per benchmark completes base/CAR/JDE/full and key controls; audit outputs before scale-up. |
| G5 Core experiments | Five matched seeds and required comparison/intervention configurations run or explicitly failed/pending; no selective omission. |
| G6 Confirmation | Prespecified statistical plan and extra seeds as resources justify; uncertainty and negative findings retained. |
| G7 Reporting | Twelve tables exported from canonical measured stores with independent consistency audit; unresolved rows marked; no claim beyond evidence. |

These completion gates are software/data/protocol validity conditions, distinct from the existing roadmap validation performance heuristics (§4.3). A scientifically valid run in which DIVERGE loses is not a software test failure. Investigate defects only with reproducible evidence. Do not tune on test, modify the estimator or repeat runs until a desired novelty is supported. Any legitimate methodological revision starts a new version and a new validation/confirmation plan.

## 11. Scientific interpretation and claim boundaries

| Claim to evaluate | Primary evidence | Supplementary evidence | If evidence is unfavorable |
|---|---|---|---|
| Competitive classification | T2/T3 | T8 | Report actual ranking, protocol caveats; avoid SOTA claim. |
| Geometry has utility beyond alternative heads | T5/S1 | T4/T7 | If matched logit/gating is equivalent or better, narrow claim to efficiency, structure or conditions actually supported. |
| Discriminative objective improves over alignment | T5 | T6/T7/S2 | Verify objective implementation and compare actual correction; retain negative effects. |
| Joint evidence and coupling matter | T5/T7 | T6 | If independent solver ties, do not claim coupling necessary; examine measured cross-block/conditions. |
| Correctness-aware conditioning is useful | S4 and T5 | T6/T7 | If probe/entropy/constant wins, report estimator/conditioning limitations separately. |
| Selective correction and preservation | T6 | T7 | Report trade-off: corrections versus corruptions, class-wise and uncertainty. |
| Backbone/configuration robustness | T4/S3 | T8 | Restrict generalization claim to tested families/regimes; do not use test to choose defaults. |
| Numerical/computational justification | S2 | T4/T7 | If solver offers little gain or is expensive, quantify cost/benefit; convergence alone is insufficient. |

Avoid circular evidence: T2, T6 and T8 are different analyses of shared predictions, not independent replications. T5 compares training mechanisms; T7 diagnoses functions within fixed checkpoints; S1 measures seed-level uncertainty; S4 directly measures reliability estimation, and S2 verifies numerical optimization. Strong conclusions require converging evidence rather than a favorable average alone.

## 12. Agent work packages and required deliverables

Run in dependency order. Multiple agents may work on isolated branches but must share agreed data/config/output schemas and integrate through review. No agent may edit measured outputs to resolve a test or change another work package's definition without documenting the interface change.

| Agent | Responsibility | Required handoff |
|---|---|---|
| A — Repo/Math Audit | Audit predecessor/current code, verify equations, identify minimal migration, assess test coverage. | `repository_audit.md`, `implementation_traceability.md`, equation-to-code mapping, migration PR/patch. |
| B — Model/Solver | Implement or repair CAR/JDE/DGO and exact geometry; baseline compatibility; numerical and gradient tests. | Working model modules, config schema, solver reference tests, mechanism dispatch, feature contracts. |
| C — Data/Training | Manifest/leakage audit, stages, calibrators, loss/threshold/checkpoint handling, GPU runtime. | Data manifests, stage configs, smoke and pilot logs, actual classification reports, dependency lock. |
| D — Experimental Controls | Implement independently retrained variants, fixed interventions, capacity/displacement matching, backbone and sensitivity suite. | Experiment registry, executable controls, run IDs, matching audit, logs. |
| E — Statistics/Reporting | Canonical predictions → tables, paired/power/calibration metrics, profiling, independent verification. | 12 CSV tables, Markdown/LaTeX exports, raw seed stats, provenance, consistency report. |
| F — Scientific Review | Reassess novelty and actual evidence, verify prior work/protocols, identify unresolved limitations. | Claim-evidence matrix, literature audit, final validation checklist and reproducibility report. |

At each handoff provide: changed files, exact commands, tests run with status, measured vs pending tasks, dependency/compute blockers, configuration decisions and remaining risks. Inspect prior work outputs rather than blindly rerunning all experiments. Reuse a run only when hash/manifest/seed/mechanism/threshold provenance matches; otherwise rerun under a new run ID. Do not overwrite old tables in place without preserving source version.

### CLI / operational expectations

The supplied public scripts take exactly one positional YAML argument. Do not pass `--help` as a config path or add ad hoc flags. Existing commands below run from the repository root; first snapshot the checkout, validate the resolved config and choose the correct existing/new namespace. Do not launch `phase: all` blindly before protecting weights and inspecting existing receipts.

```bash
python scripts/check_env.py config/mirage_news.yaml
python scripts/prepare_data.py config/mirage_news.yaml
python scripts/run.py config/mirage_news.yaml
python scripts/generate_paper_tables.py config/mirage_news.yaml
# For MM-Health:
python scripts/check_env.py config/mm_health.yaml
python scripts/prepare_data.py config/mm_health.yaml
python scripts/run.py config/mm_health.yaml
python scripts/generate_paper_tables.py config/mm_health.yaml
# Full regression in the configured environment:
python -m unittest discover -s tests -v
```

The current `run.py` dispatches phases from YAML; `phase: summarize` refreshes existing verified evidence, while `scripts/train.py` and `scripts/evaluate.py` operate the separate manual namespace. Existing export invokes the roadmap summarize and checks source identity; use original checkout for old outputs. Do not run new source over old protocol lock. Add new suite YAML/registry paths and document exact commands once implemented. Extend the existing diagnostic/export commands under the same YAML contract. `scripts/generate_paper_tables.py` current behavior is generic discriminative export; the final 12-table exporter must be explicitly implemented, not assumed.

### Run planning and handoff accounting

Start with an inventory of existing completed runs from the user's actual environment. For each required row declare `benchmark, method, training_variant, backbone_pair, freeze_policy, seed, stages, loss_config, data_role_hash, eval_scope, checkpoint_ref, inference_condition, metric_estimand, status, dependencies`. Only independently trained settings consume a training run; fixed-checkpoint interventions, PGD budgets and inference-only sensitivities reuse checkpoint(s). Five-seed geometry controls in T5 reuse T2/T3 wherever exact configs agree. T4 original FT reuses Full; three extra backbone/regime configurations require training; other T4 logit diagnostics are inference-only. S3 rank changes require independent retraining; two nonzero utility arms require retraining unless already identical T5 runs. S4 probes/calibrators fit on authorized development features only, not full encoder retraining. Print exact counts from generated plan rather than multiplying tables/rows blindly. Plan minimum pilot and confirmatory roster separately; no outcome-dependent rerunning.

### Retired artifact recovery and export

If existing run receipts hash-match but weights retired, import classification/transition metrics only when sufficient records exist; explicitly leave missing S4, S2 or S3 diagnostics pending. If user has weights, restore to a verified copy under original source/config and verify checksum. New implementation cannot load old checkpoints through disabled source checks; define a documented state_dict migration with regression equivalence and new lineage only if necessary, otherwise retrain. For reporting-only extensions, use a read-only, independently verified artifact importer with original hash evidence and report-version hash, not a forged completion receipt. Preserve source data, prepared manifests, cached pretrained weights and historical results. Do not delete or rewrite user data during cleanup.

### Definition of done

- Complete traceable DIVERGE implementation or explicitly documented missing capabilities; BMRGA legacy reproducible separately.
- Mathematical/code/test alignment with CAR, JDE, coupled DGO, exact final geometry, staged supervision and controls.
- Dataset manifests and leakage audit for both benchmarks; actual MM-Health training/validation information supplied or visibly pending.
- Twelve table schemas and deterministic generator, with measured values populated only by valid actual outputs and pending values explicitly marked.
- Full experimental registry, per-seed and per-sample records, calibration and solver traces, hardware profiling, paired statistics and independent verification.
- Final `docs/research_evidence_report.md` containing the real claim-evidence matrix, negative results, known limitations, exact reproducibility instructions and recommendation for further experiments; no fabricated statistical or SOTA claims.

## 13. Prior-work verification queue (not a verified bibliography)

These references are inherited from the previous research report. Verify current availability, authors, venue, exact titles, metric definitions and protocol using primary sources before populating `published_verified` rows. Do not treat historical chat citations or the report alone as verification. The numbers previously copied into T2/T3 are deliberately omitted from this instruction file.

1. MiRAGeNews benchmark, Findings of EMNLP 2024: https://aclanthology.org/2024.findings-emnlp.959/ — inspect original Tables 1–2; verify HAMMER and MiRAGe variants and published averaging convention.
2. C3N: *Improving Multimodal Fake News Detection by Leveraging Cross-Modal Content Correlation* — inherited link https://www.sciencedirect.com/science/article/pii/S0306457325000627 ; verify metadata and separate original method paper from later MiRAGeNews reproduction.
3. MGCA: *Each Fake News is Fake in Its Own Way: An Attribution Multi-Granularity Benchmark for Multimodal Fake News Detection* — inherited AAAI 2025 reference; locate primary paper and verify baseline identity.
4. PCGR, inherited CVPR 2026 reference: https://arxiv.org/abs/2603.25203 — verify table and appendix, particularly reported 70/20/10 data protocol and F1 definition.
5. ReVR, inherited arXiv 2026 reference: https://arxiv.org/abs/2609.33195 — verify paper existence, version, experiment protocol, correctness-aware mechanism and availability of code.
6. MM-Health, Findings of EMNLP 2025: https://aclanthology.org/2025.findings-emnlp.1316/ — inspect Task 1, Text & Image — Human, Table 3; confirm group-level MF1 meaning and prompting setup.

## 14. First action for the receiving agent

Start by reading this file, the actual current repository and its real output manifests. First reconcile the inspected snapshot SHA-256 with the user’s checkout, secure existing artifacts/checkpoints, and create the versioned registry before any training. Explicitly deliver a compatibility baseline and a separate implementation-completion revision. Produce a concrete gap matrix with columns `requirement | existing code symbol/config | status | evidence/test | proposed fix | dependencies`. Identify existing DIVERGE runs that can be reused and runs that must be repeated because the method, protocol or provenance is invalid. Then implement and test the highest-priority unresolved mechanisms, not the easiest tables to fill. Preserve the user's existing measured outputs and compare them against canonical recomputation. Do not infer missing results from the old prospective report or synthetic audit.

### 14.1 Required first handoff (before editing implementation)

Deliver `docs/repository_audit.md` with the exact source hash and current vs required status for every row in §2; `docs/implementation_traceability.md` mapping each equation to executable symbol, config and test; `docs/migration_decisions.md` recording canonical default, penalty power, role policy, OOD estimand, threshold policy, identity/retention and new-versus-existing run rules. Include a generated run plan with table-row dependencies, missing controls and estimated compute based on measured profiling (or explicitly unknown). Separate source-inspected, test-executed and historical log evidence. Do not mark an experiment measured until actual artifacts pass independent verification. The final report must retain unfavorable results, unresolved blockers and exact commands.

**Final directive:** The purpose of this migration is to determine whether DIVERGE genuinely resolves the methodological limitations of BMRGA. Demonstrate the mechanism mathematically, execute it faithfully, evaluate it under controlled protocols and report what the evidence supports — even when the central hypothesis is not supported.
