# DIVERGE v2 — Major Methodological Update

**Research implementation & engineering specification — Agent 02**  
**Status:** Proposed research mechanism and mandatory implementation assignment; no v2 empirical claims.  
**Working name:** DIVERGE v2 — Reliability-Conditioned Prototype Geometry Adaptation. Retain DIVERGE as the project name; the subtitle is provisional, not a verified novel method name.  
**Primary benchmark:** MiRAGeNews. **External benchmark:** MM-Health (clean original-pair binary protocol).  
**Execution owner:** Researcher on Vast.ai. **Agent role:** implement, integrate, audit, test at bounded local scale, and hand off an executable research codebase.  
**Inputs:** `BMRGA-Net(2).zip`, `DIVERGE_CORE_MECHANISM_VALIDATION.md`, `DIVERGE_results_v1.zip`, `DIVERGE_results_v1_analysis.zip`, and the researcher's latest Git working tree / run store when accessible.

---

## 0. Non-negotiable directive

Read this entire specification and inspect the actual repository before editing. Implement the proposed mechanisms in the existing production framework, not in an isolated demonstration, and deliver working configuration, training, evaluation, statistical reporting and bounded verification. Do not stop at pseudocode or recommendations. Preserve all v1 behavior, source identities, results, checkpoints and historical configurations. Do not silently redefine DIVERGE v1 or edit its measured outputs.

The researcher alone executes full-scale training, full dataset preparation, complete benchmark evaluation and multi-seed cohorts on Vast.ai. Do not rent a GPU, start cloud jobs, or execute any full experiment locally. Local tests establish implementation correctness, not scientific effectiveness. Do not fabricate measurements, pass statuses, experimental results, citations, or expected ablation drops.

The current ZIP predates at least some of the core-validation infrastructure. The current working tree, not the historical ZIP, determines actual filenames and API contracts. If a capability is already implemented, audit and reuse it. If source/checkpoint/data artifacts are missing, report the missing artifact and implement what can be tested without it. Do not weaken provenance checks to make a historical run load.

## 1. Evidence ledger and scientific rationale

Use the following measured v1 findings as design motivation, not as targets to fit. The primary estimand is mean Macro-F1 over the four OOD splits, averaged over training seeds 7, 13, 42, 44, 46. Values below are percentages, except paired differences in percentage points (pp).

| Independently trained variant | Mean MF1 | Sample SD (pp) |
|---|---:|---:|
| Static | 83.3966 | 4.7821 |
| Full | 88.1605 | 3.2489 |
| Independent | 89.2875 | 2.6420 |
| JDE-only | 85.6344 | 4.7714 |
| Direct-logit | 84.5828 | 3.6791 |
| Matched gating | 84.1869 | 5.9443 |
| Conditional gating | 86.1446 | 4.5308 |

Sources: `core_main_results.csv`, `core_paired_effects.csv`, `core_predictions.csv`, `core_run_inventory.csv`, `core_statistical_plan.json` in the v1 results; `model_comparison.csv`, `same_checkpoint_interventions.csv`, `solver_diagnostics.csv`, `matching_audit_review.csv` in the analysis archive. Inspect actual artifacts, reconcile units, verify hashes, and preserve their contents.

| Observed result | Design implication (hypothesis, not established causality) |
|---|---|
| Full minus Static +4.7640 pp, paired CI includes zero | Retain prototype geometry and test training-time benefits; no superiority claim yet. |
| Full minus Independent −1.1270 pp, CI includes zero | Independent optimization is a mandatory reference; unconditional coupling is not justified. |
| Same-checkpoint Full 88.1605 vs base 88.2153, 99 wrong→correct and 104 correct→wrong | Direct inference utility is not established; measure train and inference contributions separately. |
| PGD 5/10/50/100 steps: 88.2797/88.1605/88.0012/87.9349; residual decreases | Optimize a better objective, not simply more steps. |
| Text-evidence intervention 90.9315 vs Full 88.1605; vision 79.4732 | Investigate asymmetric harmful transfer, not hard-code text dominance. |
| Uniform/mean/shuffled evidence: 85.6934/85.7478/84.4023 | Learned information matters, but its direction and strength must be disentangled. |
| Text evidence displacement 0.5268 vs Full 0.0772 (centered-logit L2 mean) | The apparent text advantage is confounded by intervention magnitude; compare dose-matched controls. |
| CAR/preservation interventions leave MF1 and decisions unchanged across five seeds | Replace the passive quartic hinge in the principal candidate; assess continuous changes too. |
| Vision CAR AUROC ~0.722 vs probe ~0.908; overconfidence under shift | Calibrate reliability and test whether it actually predicts transfer utility. |
| Full DALL-E/SDXL pooled MF1 ~83.01/93.31; Independent ~84.87/93.72 | Analyze worst generator and robustness, not only mean performance. |
| Full pooled AUROC ~96.762% vs Independent ~96.418% | Separate ranking, calibration and operating threshold. |
| Matched gating ineligible at seeds 7, 13, 46 | Never assert superiority against a qualified matched cohort that does not exist. |

All 35 v1 runs are reported complete; 200/218 consistency checks passed and 18 are pending (3 matching, 15 FP64 numerical reference coverage). Some historical checkpoints were retired: the inventory records receipt-backed results, not universal checkpoint availability. Preserve this distinction. These already inspected MiRAGeNews OOD splits are exploratory for v2. New training seeds do not turn them into untouched evaluation data. MM-Health has no established v1 controlled results in the supplied archives.

### Research question

Can sample-dependent discriminative prototype geometry be adapted using recipient-specific, reliability-aware evidence, without propagating harmful cross-modal guidance, and with measurable utility beyond scalar score correction?

### Falsifiable hypotheses

- H1: Prototype-level target information provides utility beyond a class-only adaptation objective and a capacity/information-matched direct-score correction.
- H2: Directed, utility-conditioned evidence transfer improves on local-only and unconditional transfer without disproportionately harming unreliable or conflicting samples.
- H3: Training with the refined objective and actually adapting at inference are separable; report both, and do not attribute training-only gains to inference reasoning.
- H4: Conditional coupling adds utility beyond independent recipient optimization only if demonstrated; it is optional, not a protected novelty.
- H5: Reliability estimates are useful only if they are calibrated, influence the actual solution, and improve downstream outcomes relative to simple controls.

No novelty claim relative to literature is established by these internal comparisons. Before manuscript claims, review prototype metric learning, adaptive metric learning, anchor-level distillation, conditional computation, modality reliability, and convex optimization layers. Cite only verified sources. Do not present standard mathematical facts as original theoretical contributions.

## 2. Source audit, versioning and implementation boundaries

Audit actual files and tests before coding. In the supplied source snapshot relevant locations include:

| Area | Existing implementation |
|---|---|
| Prototype geometry | `src/bmrga/models/metric.py`, `discriminative.py`, `geometry.py` |
| Evidence | `src/bmrga/models/evidence.py`, `reliability.py`, `network.py` |
| Curriculum / loss | `src/bmrga/engine/curriculum.py`, `discriminative_loss.py`, `runner.py`, `correctness.py`, `correctness_selection.py` |
| Evaluation | `src/bmrga/engine/discriminative_diagnostics.py`, `diverge_diagnostics.py`, `interventions.py`, `evaluation.py`, `matching.py`, `displacement.py` |
| Data | `src/bmrga/data/partition.py`, `cleaning.py`, `loader.py`, `schema.py`, `degradation.py` |
| Execution | `scripts/run.py`, `scripts/experiments.py`, `scripts/train.py`, `scripts/evaluate.py`, `src/bmrga/experiments/diverge.py`, `source_execution.py` |
| Config / reporting | `src/bmrga/utils/diverge_config.py`, `discriminative_config.py`, `src/bmrga/reporting/diverge*.py` |
| Docs | `docs/CORE_SPEC.md`, `docs/DIVERGE_PROTOCOL.md`, `docs/DIVERGE_RUNBOOK.md`, `DIVERGE_IMPLEMENTATION_GUIDE.md` |
| Existing tests | `tests/test_discriminative_core.py`, `test_diverge_solver.py`, `test_diverge_integration.py`, `test_diverge_protocol.py`, `test_source_execution.py`, `test_diverge_reporting.py` |

Record actual Git SHA, working-tree status, code hashes, environment, available run receipts and checkpoint presence. Do not destructively reset or modify unrelated user work. Add a separate mechanism identifier `diverge_v2`, separate configs, tests, output roots and provenance schema. Suggested new modules: `models/diverge_v2.py`, `models/prototype_evidence.py`, `engine/diverge_v2_loss.py`, `engine/diverge_v2_diagnostics.py`, `experiments/diverge_v2.py`, `reporting/diverge_v2.py`, integrated with existing dispatch. Names may change to follow the latest repo architecture; document mappings.

Keep DeBERTa-v3-base and SigLIP2-base-patch16-224 (existing pinned revisions), d=256, rank=16, K=3 per class, base metric primitives, encoders and data format as initial controlled defaults. New parameters must be functional and counted. No new backbone, GNN, retrieval system, or external corpus. Do not overwrite the v1 YAML or pinned numerical source. A v1→v2 warm start is optional research arm, not default; require checkpoint hash, explicit key mapping, and comparison against equally initialized controls. Fresh paired training is the principal comparison.

## 3. Core mechanism: directed evidence and prototype-resolved DGO (PR-DGO)

The implementation shall contain a single coherent candidate with three functional mechanisms: (A) recipient-specific class and prototype evidence; (B) directed transfer controlled by estimated utility and reliability; (C) convex prototype-resolved metric adaptation. Conditional coupling is a separate nested extension. Names are working identifiers, not novelty claims.

### 3.1 Preserve valid metric geometry

For sample x, modality m∈{t,v}, embedding z_m (L2 normalized), C classes, K prototypes per class, r basis vectors:

$$M_m(w_m)=\frac{d}{r}\widehat U_m\operatorname{diag}(w_m)\widehat U_m^\top+\epsilon I,\qquad w_m\ge0,\ \epsilon>0.$$

Use the existing normalized prototypes and normalized basis columns (do not claim orthogonality after learning). Define A=C K and retain the exact affine squared distances:

$$D_{m,ck}(w_m)=Q_{m,ck} w_m+o_{m,ck}.$$

Here Q has shape [B,C,K,r] (or flattened [B,A,r]), o [B,C,K], w [B,r]. Use the existing `_anchors`, `_class_logits`, `_expand_base` contracts where appropriate. Set w_m=w_m^0+δ_m. Define anchor logits a_m(δ_m)=-D_m(w_m^0+δ_m)/τ with τ>0, anchor distribution P_m=softmax over all C K anchors, class conditional H_m(k|c)=softmax over K anchors within c. Exact prototype logits are ℓ_{m,c}=τ logsumexp_k a_{m,ck}. Thus the class marginal of P_m is softmax(ℓ_m/τ), not softmax(ℓ_m); do not conflate temperatures. Final classifier remains the exact sum ℓ_t+ℓ_v, with existing supervised CE / calibration temperature outside the inner solve. No JDE, CAR or gate logit may be added directly in the principal method. Direct score readouts belong exclusively to controls.

### 3.2 Why the v1 objective is insufficient

For binary class CE on affine logits, write s+aᵀδ as the logit difference. Its task Hessian is σ(1−σ)aaᵀ, rank at most one. With isotropic proximal regularization, inactive preservation and no active constraints, δ* is parallel to a; box constraints can change the active solution but do not create independent class evidence directions. Splitting the same construction by modality merely yields two class-score optimization problems. Numerical convergence cannot resolve this limitation.

A new inner objective must respond to evidence about relative prototype organization in addition to class evidence. Demonstrate this property through mathematical analysis and discriminating numerical tests, not by counting the dimensions of w or the rank of the proximal Hessian.

### 3.3 Local evidence heads and prototype targets

For each modality, build local features φ_m from its embedding, own base logits/probabilities, own anchor distances, entropy and margin. No other-modality or cross-modal features enter its local head. Implement two outputs from a small shared local hidden layer: class evidence e_m∈R^C and conditional anchor evidence b_m∈R^{C×K}. Define p_m=softmax(e_m/T_m), h_m=softmax_k(b_m/T_h). Default T_m=T_h=1 before train-only calibration. Add a small joint feature head only if needed for utility estimation, not an unconditional joint class target. Test that altering the donor does not change p_m or h_m.

Prototype-head supervision must not use arbitrary cluster IDs or assume prototype index k corresponds across modalities. On the fit role, construct within-class teacher responsibilities h^clean_m(k|y)=softmax_k(−D^clean_{m,yk}(w_m^0)/τ_teacher) from a detached clean-view geometry of the same training example. Use same current parameters with stopped gradients and a consistent eval-mode/no-grad teacher (restore all module modes/RNG where necessary); no test-time clean view is required. The student receives the clean example or a label-preserving degraded view of the recipient. Supervise p_m by true-label CE and h_m on the true class with CE(h^clean_m, h_m(·|y)). A weak teacher merely reproducing the base responsibilities is a valid possibility, not a proven improvement. Use teacher temperatures and degradation policy selected only on development data. For other classes use the model's h_m only if it is adequately supported; in the principal initial implementation use a conservative mixture with detached current base H_m^0 on every class, with fixed 0≤α_h≤1 (start 0.5). Evaluate α_h=0 (base anchor target) and uniform h as controls. Report teacher entropy, effective prototype usage, collapse and target diversity; a constant/degenerate head is not a valid novelty.

No labels or teacher targets are passed to inference forward. The teacher is a train-only loss target. No per-sample ground truth is used to select a prototype, donor, radius or prediction during evaluation. No semantic equivalence of same-index prototypes across modalities is assumed.

### 3.4 Correctness and directed transfer utility

Separate two concepts: r_m estimates P(base modality argmax correct | observables); u_{n→m} estimates the expected benefit of transferring donor n's class evidence to recipient m. Correctness is not the same as donor usefulness. Implement local CAR and a compact directed utility head that receives detached recipient/donor observable features, p_m, p_n, calibrated r_m/r_n, and class disagreement (e.g. JS divergence), but no labels or post-solve test outcome. Train these heads only on designated held-out official-train roles with frozen base/local heads for each fitting snapshot.

Use counterfactual *evidence-level* utility supervision: for fixed g_ref=0.5, define p_mix=(1−g_ref)p_m+g_ref p_n. For a labeled training-role sample, U_{n→m}=NLL(y,p_m)−NLL(y,p_mix), with stable clamping and a fixed symmetric clip (initial ±5 nats). Fit a scalar u head with Huber loss to this signed utility. This is a proxy for benefit to evidence, not ground-truth DGO utility; later compare it with realized geometry-level benefit on authorized development data. If the proxy is unreliable, implement a separately registered extension based on frozen counterfactual geometry solves on the held-out training role; do not substitute it silently. For CAR use BCE with the existing modality argmax correctness target and a sample denominator (not class-weighted main CE). For binary calibration, fit Platt scaling on a separate calibration subset; use temperature/Platt for local class evidence as appropriate. Track one-class fit failure and calibration unavailability explicitly; no silent constant pretending to be learned reliability.

A concrete initial directed gate is

$$g_{n\to m}=g_{\max}r_n\,[\tanh(u_{n\to m}/s_u)]_+,$$

with g_max∈[0,1], s_u>0, default g_max=0.5 and s_u=1 nat. Gate zero on unavailable donor or unavailable qualified utility estimator (label the fallback). Use detached CAR/utility outputs in the main fit forward to prevent the main CE from turning them into uncalibrated free gates. Fit/calibrate them through dedicated losses/roles; report all detach choices. No threshold based on test outcomes. Use p_m as local target if g=0. Define

$$q_m=(1-g_{n\to m})p_m+g_{n\to m}p_n,$$
$$\bar h_{m,ck}=(1-\alpha_h)H^0_{m,ck}+\alpha_h h_{m,ck},\qquad T_{m,ck}=q_{m,c}\bar h_{m,ck}.$$

T is normalized over all anchors, and its marginal is q. The donor supplies class evidence only; conditional anchor targets remain in the recipient's prototype space. For unsupported classes use the base conditional target under the declared policy; support rules must be based on train-role counts, not true test class. Record directional gate distributions, disagreement, transfer benefit/harm and utility calibration. Compare both directions; never encode a special preference for text just because v1 text intervention performed well.

### 3.5 Prototype-resolved convex objective (principal mechanism)

Let J_m=−Q_m/τ flattened [B,A,r], a_m=a_m^0+J_mδ_m, π_m=softmax(a_m), and C_m(x)={δ: max(−w_m^0,−ρ_m)≤δ≤ρ_m}. Solve:

$$\boxed{F(\delta)=\sum_m\left[\omega_m\operatorname{CE}(T_m,\pi_m(\delta_m))+\frac{\lambda_m}{2}\|\delta_m\|_2^2\right]+\frac{\gamma}{2}\|B_t\delta_t-B_v\delta_v\|_2^2}$$

Principal initial candidate: γ=0 (independent recipient geometry), ω_m=1, λ_m=1, ρ_m=0.45. These are starting development settings, not optimized constants; anchor logits have different scaling from v1, so report magnitude and tune fair grids prospectively. Use one joint batch implementation even when the objective separates. Conditional coupling extension in §3.7. Do not reintroduce quartic preservation by default. Use the existing exact final prototype logits after the solve; there is no approximation of anchor distance or class readout in this objective.

The anchor CE decomposes exactly as

$$\operatorname{CE}(T_m,\pi_m)=\operatorname{CE}(q_m,\operatorname{softmax}(\ell_m/\tau))+\sum_c q_{m,c}\operatorname{CE}(\bar h_{m,c},H_m(c)).$$

Here H_m(c) denotes the within-class K-vector. The second term penalizes mismatches of relative anchor assignment, not merely class scores. This decomposition must be verified numerically. The direct class-marginal CE alone with exact softmin can be nonconvex in w; do not claim its convexity. For a convex class-only ablation use the v1-style linearized class logits with the same class-logit temperature, λ, bounds and q. Also implement the exact class-only objective as a separately labeled nonconvex diagnostic with appropriate solver and no convex guarantee.

### 3.6 Derivatives and conditional guarantees

For frozen sample-specific targets, basis, bounds, reliabilities and coefficients during the inner solve:

$$\nabla_{\delta_m} F_{anchor}=\omega_m J_m^\top(\pi_m-T_m)+\lambda_m\delta_m.$$
$$H_{task,m}=\omega_m J_m^\top[\operatorname{diag}(\pi_m)-\pi_m\pi_m^\top]J_m.$$

Coupling contributes γ B_tᵀ(B_tδ_t−B_vδ_v) and −γ B_vᵀ(B_tδ_t−B_vδ_v), respectively. Hessian contribution is γ [B_t,−B_v]ᵀ[B_t,−B_v]. All task/coupling Hessians are PSD for nonnegative weights. If λ_m≥λ_min>0, F is strongly convex with modulus at least λ_min; the closed nonempty compact box contains δ=0, and a unique minimizer exists. Positive metric weights and εI ensure SPD. A conservative gradient Lipschitz bound is max_m(λ_m+ω_m||J_m||_F²/2)+γ(||B_t||_F²+||B_v||_F²). Use it for reference-safe steps; verify any tighter bound. Strong convexity is conditional, not a guarantee about outer neural training, classification accuracy, or finite solver convergence.

Task Hessian rank ≤min(r,A−1) per modality and may be greater than 1 even for C=2, unlike binary affine class CE. Rank can still collapse if anchor rows are dependent or probabilities saturate; measure task-only spectrum (exclude λI and coupling), effective rank and non-collinearity. At fixed q, perturb h within a class and construct a case where JᵀΔT is nonzero and not parallel to the local binary class-gradient direction. Verify distinct feasible solutions and anchor responsibilities. Also include a negative control with identical anchor rows and a K=1 reduction. A higher-dimensional objective is not itself proof of geometric classification advantage: any final binary decision can be represented by a scalar margin, so the relevant claim concerns the mechanism, constraints and generalization against equally informed alternatives, not impossibility of scalar representation.

### 3.7 Optional conditional coupling (nested extension, not mandatory final method)

Do not align prototype indices across modalities. Define C×r B_m as the centered Jacobian of exact base class logits divided by a fixed positive normalization (e.g. max(Frobenius norm, ε)), using within-class base responsibilities as in `_linearization`; freeze B_m during each solve. It maps metric updates to centered first-order class-logit changes. Set γ(x)=γ_max sqrt(g_t→v g_v→t) (1−JS(p_t,p_v)/log 2), clipped to [0,γ_max]; default γ_max=0 for principal, test 0.25 and 1 on development. This regularizer coordinates mutually supported class-displacement directions, not semantic anchor alignment. Explicitly note that it may suppress helpful asymmetric corrections or enforce wrong agreement. Zero gate/zero γ recovers independent optimization exactly. A separate constant-γ control distinguishes conditionality from generic regularization. No claim that Full must include coupling: retain it only if prospectively validated.

### 3.8 Reliability-conditioned feasible set (nested, not silently combined)

Test a bounded, no-transfer-no-expansion policy rather than assuming low reliability always merits larger changes. Define ρ_m(x)=ρ_min+(ρ_max−ρ_min)g_{n→m}(1−r_m), λ_m(x)=λ_min+(λ_max−λ_min)r_m. Suggested development values ρ_min=0.10, ρ_max=0.45, λ_min=0.5, λ_max=2.0, with g≤1. This retains some local adaptation without donor, but larger movement requires support. Use fixed bounds/cost as principal until this extension is verified; isolate radius-only and cost-only effects. Compare equal-average constant budgets and shuffled reliability. No claim that dynamic bounds improve accuracy. Preserve hard feasibility and conditional strong convexity for λ_min>0. If gate unavailable use fixed-budget fallback only as a separately identified variant, or disable extension with a recorded reason; do not mix fallback into a qualified cohort silently.

## 4. Numerical solver and precision contract

Implement differentiable batched projected gradient for the new smooth convex objective, with per-sample safe backtracking, projection, finite values and a configurable iteration budget. Reuse v1 conventions only where mathematically valid; do not reuse the old CE-surrogate gradient/bound on the anchor objective. Initial candidate uses 10 fixed unrolled steps in training and inference; it is a starting point, not a conclusion from observed test sweeps. Reference-safe fixed-step mode using the Lipschitz bound is mandatory. Optional accelerated monotone PGD or adaptive stopping is a solver study, not a separate novelty. Define residual R_η=||δ−Π_C(δ−η∇F)||/η with fixed documented η for cross-solver comparisons. Stop by residual tolerance or max steps; log both, per-example convergence, backtracks, stalls, objective, min step, hard violations, task gradients and solver latency. Do not equate max-step termination with convergence. Retain fixed-step unrolling as gradient reference; do not switch to implicit differentiation without active-set and gradient verification.

Run solver arithmetic in FP32 under mixed-precision encoder training; use independent CPU FP64 reference (SciPy bound-constrained L-BFGS-B with independently written autograd/analytic objective, strict tolerances, and a KKT residual qualification; use multiple starts for nonconvex controls). Store actual residual, reference status and signed gap; never clamp away a meaningful negative gap. For qualified small convex cases verify solution, objective and feasibility with justified absolute+relative tolerances. Initial test tolerances: FP64 gradient relative ≤1e−5 away from active-set kinks, hard box ≤1e−8 FP64 and ≤1e−6 FP32, reference residual ≤1e−7 scaled, production-vs-reference objective gap ≤1e−5 relative for a sufficiently large reference-oriented iteration budget. Default 10-step production output need not pass high-budget convergence; report it honestly. Document any adjusted tolerance with scale reasoning, not just to make tests green.

Differentiate through the unrolled update with the intended outer gradients to Q, o, prototypes, basis, base weights, local evidence and anchor head. Inner derivative treats targets, coefficients and feasible set as constant with respect to δ; this does not require detaching local evidence from outer training. CAR/utility stop-gradient is deliberate. Detach line-search accept/reject decisions if necessary, not the entire solver trajectory; avoid in-place graph-breaking mutations. Validate finite differences on smooth interior points and one-sided/behavior tests at active constraints. At steps=0 return exact base logits, not recalibrated alternative. Inactive/missing modality requires an explicit mask, no fabricated evidence or accidental encoder invocation; document supported missing-input behavior and fail closed where unavailable.

## 5. Training protocol and gradient ownership

Retain v1-compatible curriculum structure as the initial schedule (base 4 epochs, evidence 2, joint 6; early stopping and validation selection only on authorized development data). This schedule is a development starting point; any change is separately registered and applied fairly. No full training locally.

### 5.1 Data roles

Build versioned group-disjoint official-train roles: fit, reliability/utility fit, calibration, and pseudo-OOD development. Suggested initial fractions 65/15/10/10% of groups; report actual sizes, labels and groups. Preserve original official validation/test splits. If groups or class counts make a split invalid, stop and document a deterministic alternative or cross-fitting design approved by the researcher; do not silently move data from test. All v2 arms use the same roles. Train-only data augmentation/degradation must be label-preserving and deterministic by sample/epoch/seed; avoid generator identity or shortcuts unavailable at deployment. Clean views for teachers and degraded student views stay in the same group. Use source/article IDs where authoritative, exact text/image hashes and near-duplicate audits; if source IDs are unavailable label grouping as incomplete. Pseudo-OOD development may use training-derived controlled perturbations and genuine source groups when possible; distinguish synthetic stress from real generator shift. No OOD test predictions/labels for parameter choice, matching, calibration, gates or stopping.

### 5.2 Stage contracts

Base: fit encoders, projection, basis, prototypes, base weights with base and unimodal CE; no adaptation, no evidence leakage. Evidence: freeze base, train local class/conditional anchor heads on fit; teacher is detached. Fit reliability and directed utility on frozen snapshots using dedicated role and optimizers; fit calibrators on calibration role. Select all hyperparameters/checkpoints on authorized development data, with fixed selection rule; do not repeatedly fit on official test. Joint: train base and local evidence with differentiable PR-DGO on fit, while correctness/utility/calibration heads remain frozen within the fit phase. Refit these auxiliary estimators after each selected base/local snapshot at defined epoch boundaries using their own roles; evaluate a consistent assembled snapshot, save its hash, and never mix heads from incompatible epochs. For every arm using auxiliary heads match schedules and fitting budgets. Store exact model/optimizer/scheduler/RNG states for resume; model-only composed snapshots are not resumable optimizer states. If refits are too expensive, freeze the base/local snapshot or adopt a prospectively fixed refit cadence as a separate protocol, not an accidental stale-head configuration.

### 5.3 Outer loss

Use actual final CE, base CE, unimodal CE, local class CE and true-class teacher anchor CE. Initial development weights: η_base=0.5, η_mod=0.25 per modality, η_class=0.5 per modality, η_anchor=0.25 per modality. Explicitly define per-sample reductions and denominators including gradient accumulation; do not unintentionally double the budget because there are two local heads. Keep a record of loss scale and gradients.

Optional training utility term: η_u [CE(final,y)−stopgrad(CE(base,y))]_+ per example (initial η_u=0 for principal, test 0.25 on development). It penalizes degradation but is not a guarantee of non-harm at inference. Compare identical λ/η budgets with and without adaptation, not simply inference disabling. Auxiliary BCE/Huber/calibration losses never enter main fit pass. All controls that share evidence heads receive the same relevant supervision; expose active parameter counts and actual updates. Test clean versus degraded-view training as a separate factor; do not attribute benefits from augmentation to geometry alone.

Calibration sequencing: split the calibration role into group-disjoint A/B partitions, or use a documented cross-fitted equivalent. A fits local probability and CAR calibration after the corresponding model fit; fit directed utility on its own role using the frozen A-calibrated inputs. B is reserved for utility calibration/validation if enabled. Do not evaluate a utility calibrator on data that fit it. Report sample support and explicitly flag unavailable branches. Use a separate development role for checkpoint, thresholds, hyperparameters and candidate selection. If support is too small, prefer a simpler uncalibrated comparator with explicit status rather than fitting an unstable model.

## 6. Development protocol and experiment registry

Build a versioned `diverge_v2` registry with a plan-only command that never starts training. Distinguish development, exploratory test, and locked external evaluation. All candidate variants, seeds, dependencies, data roles, model/optimizer budgets, thresholds, and scientific comparison eligibility must be serialized and hashed before the researcher runs them. Do not automatically launch dependent arms unless the researcher explicitly selects execution. Agent runs only bounded synthetic/real fixtures.

### 6.1 Stage A — mechanism screening (development only)

Use two predeclared development seeds (suggest 7 and 42; these are not untouched replication seeds) and training-derived clean/stress development views, with no official test evaluation. Construct the following arms using the same role partition, initialization policy and training budgets. The actual count is generated from the registry; do not expand Cartesian hyperparameter products implicitly.

| ID | Training configuration | Scientific contrast |
|---|---|---|
| A0 | Static with shared auxiliary heads and supervision, no adaptation | Isolate optimization during training; distinct from historical Static. |
| A1 | v1 independent DGO under new roles | Strong historical mechanism on matched development protocol. |
| A2 | Class-only affine independent optimization, local evidence, fixed budgets | Class-only reference; no transfer. |
| A3 | PR-DGO with local evidence and base anchor targets (α_h=0) | Anchor geometry structure vs A2. |
| A4 | PR-DGO with learned anchor targets, no transfer | Test learned conditional evidence vs A3. |
| A5 | PR-DGO with learned targets and fixed bidirectional transfer g=0.5 | Unconditional transfer. |
| A6 | PR-DGO with learned targets and directed utility/reliability transfer | Principal v2 candidate (§3.5). |
| A7 | A6 plus conditional coupling | Test incremental coupling. |
| A8 | A6 plus conditional radius | Test feasibility conditioning. |
| A9 | A6 plus conditional proximal strength | Test cost conditioning. |
| A10 | A6 with information-matched learned direct-logit correction | Geometry-specific comparison, no solver. |
| A11 | A6 with learned bounded metric gate, no iterative solver | Solver/optimization vs direct weight prediction. |

Initial screening: 12 arms × 2 seeds = 24 planned development training runs, not an agent execution budget. Generate all required variants and commands; researcher can explicitly select a subset for resource constraints, recording incomplete comparisons. All arms that share local evidence must use the same teacher and degradation budget; where an auxiliary branch is not needed for the contrast, report active and trained parameters, supervised losses and compute rather than inserting dormant parameters. For class-only A2, maintain the same evidence-head supervision and fixed weights as A3/A4 even if conditional outputs are not consumed by the inner objective. For A7/A8/A9, no other changes relative to A6. A combination of validated extensions may become A12 in a separately registered development step; never select via official test scores.

Do not run an exhaustive grid. First verify candidate functionality, then the researcher selects a limited, preregistered grid on development data (initial examples: λ∈{0.5,1,2}, ρ∈{0.1,0.25,0.45}, α_h∈{0,0.5,1}, g_max∈{0,0.25,0.5}, solver budget∈{5,10,20}). A one-factor or bounded search with explicit maximum trials is preferred over full product. Log all tried configurations, failures and objective/selection metric. Use the same opportunity for tuning controls. Select on the mean development MF1 over prespecified clean/stress groups, breaking ties by worst-group MF1 and then lower solver cost, not on OOD test. Record exact ordering and tie tolerance in the lock. Use ranking, calibration and net-correction diagnostics as supplementary decision evidence, not post-hoc selection criteria. Prefer simpler arms if benefits are indistinguishable.

### 6.2 Stage B — locked core cohort

After the researcher approves a candidate and freezes the development decision, prepare five-seed paired training on MiRAGeNews for the following mandatory comparison families. Use the v1 roster [7,13,42,44,46] for descriptive pairing, without representing them as independent of design choices. The registry must make all arm identities explicit and deduplicate only when numerical/config identity is exact.

| ID | Required trained arm | Purpose |
|---|---|---|
| B0 | v1 Full under v2 roles and selection policy | Matched historical architecture reference. |
| B1 | v1 Independent under v2 roles and selection policy | Strongest v1 reference. |
| B2 | Static with identical auxiliary supervision | Training-time adaptation necessity. |
| B3 | Local evidence-only classifier (no geometry solve) | Evidence readout necessity. |
| B4 | Class-only affine DGO with the selected evidence policy | Isolate prototype-resolved objective. |
| B5 | PR-DGO with base anchor targets | Learned conditional anchor target necessity. |
| B6 | PR-DGO, local only | Directed cross-modal transfer necessity. |
| B7 | PR-DGO, fixed transfer | Conditional vs unconditional evidence. |
| B8 | Selected v2 mechanism | Main candidate. |
| B9 | Strong learned direct-logit control | Geometry vs score correction. |
| B10 | Strong learned bounded weight gate | Iterative optimization necessity. |

Default 11 × 5 = 55 runs if all identities are distinct. Add conditional coupling ablation, fixed vs dynamic cost/radius ablations, and a no-utility-loss ablation only if the chosen candidate uses those mechanisms and the primary comparison plan needs them. For any extension adopted in A12, register isolated removal arms. If B8 equals B6 or B7, deduplicate and state H2 is not supported; do not manufacture distinct results. If candidate collapses to class-only, do not label it PR-DGO. All B-stage models retrain using the same frozen roles/schedule, not v1 historical results mixed with a new data partition. Historical v1 results may appear in a separate contextual table with protocol labels.

For MM-Health, configure the same candidate and controls before accessing its test outcomes; minimum B1/B2/B3/B4/B6/B8/B9 five paired seeds (35 if distinct), then additional arms if resources allow. Its existing `clean_exact_pairs_v1` label mapping is raw 0→unreliable, raw 1→reliable, internal positive class index 1=unreliable. Confirm actual dataset schema and label mapping before running; never invert labels to match an old table. Preserve original image/text variant selection, document all cleaning exclusions and use a new protocol ID for any changes. Select/calibrate from MM-Health training/development only using the locked recipe; no test adaptation or threshold fitting. Do not claim zero-shot cross-domain transfer when retraining on the target benchmark. If the MM-Health test has already informed design, label it exploratory too. A genuinely untouched benchmark or held-out group is required for stronger confirmatory claims; availability is not assumed. Optional multiclass evaluation is future work, not a requirement for the agent or a substitute for binary controls.

### 6.3 Mandatory fixed-checkpoint diagnostics (not training arms)

For each selected v2 checkpoint, implement: base/disable adaptation at fixed threshold; separately validation-selected base and full thresholds; fixed 0.5 operating point; no transfer; each directed transfer only; shuffled donor evidence within prespecified split with seeded, label-blind permutation; constant/shuffled/entropy reliability; local-only and uniform class evidence; base/uniform/shuffled conditional anchor targets while preserving class marginals; zero coupling if applicable; fixed bounds/cost if dynamic; text-side and vision-side adaptation; solver step sweep and exact/reference comparison on bounded diagnostic samples; direct bias-only and scalar margin correction controls. Clearly distinguish inference interventions from retrained arms. Use same frozen checkpoint, sample IDs, calibrators and threshold for the causal fixed-operating-point comparison, then report the separate threshold-controlled estimand. Do not refit thresholds or displacement scales on test. In tests changing h with q fixed must not change q or gate.

Implement a train/inference factorial (training with adaptation vs no adaptation, inference enabled vs disabled) with common modules and supervised losses. The no-adaptation trained arm may still run the solver at inference as a diagnostic if evidence heads are present and qualified; mark this train-test mismatch. Use this to distinguish representational training benefits from inference-time adaptation and report interactions descriptively with paired uncertainty.

### 6.4 Strong fairness controls and anti-degeneracy tests

Direct-score arm: use the same observable inputs, local class/anchor outputs, reliability/utility values and relevant training supervision as PR-DGO. Train a centered C-dimensional logit correction end to end, with a fully learned readout. It must not consume solver outputs from the principal model at inference. Include (a) unconstrained learned correction and (b) validation/dev magnitude-matched correction when feasible. Do not starve its gradient with a tiny fixed scale during learning: fit a post-training scale on authorized development or train under a declared normalized budget with nonvanishing gradient, report both conditions. A scalar binary margin readout is a valid strong comparator, not an inherently weak baseline. Add train-only learned bias-only and scalar correction from base margin and evidence disagreement; compare ranking/calibration effects. Metric-gate arm: learned bounded δ prediction from same features; project to the same feasible set and use exact prototype readout; no iterative solve. Count actual head parameters, FLOPs, train updates, runtime and memory. Aim for comparable functional capacity, not fake exact parameter parity through padding. Provide a stronger control if exact capacity match would be artificially weak.

Budget matching: report centered-logit L2 displacement, weight displacement per modality, anchor displacement and distribution quantiles; match on authorized clean/stress development groups jointly with tolerance set before evaluation (initial 10% relative for nonzero reference, separate absolute floor for near-zero). For multi-criterion gates, fit separate allowed modality scales if scientifically declared; disclose added flexibility. Compare unmatched and matched variants separately; if infeasible mark `outside_tolerance` and exclude the matched claim rather than hiding the data. OOD magnitude equality is descriptive only, not established by dev matching. Budget-matched interventions must distinguish changed final logits from changed actual geometry (post-hoc scaling is score-space only). Compare q/h interventions at a shared prespecified development-calibrated dose, not an oracle test dose. No test-label-dependent donor gates or per-test-example correction tuning.

Geometry-specific diagnostics: task-only Hessian eigenvalues/effective rank; centered anchor Jacobian rank; gradient component orthogonal to binary class-margin Jacobian; conditional anchor entropy/KL; displacement and realized class margins; near-degenerate/collapsed prototypes; within-class target perturbation at fixed q; scalar-equivalent control. Use parameter-matched synthetic cases with noncollinear anchor rows and adversarial conflicting modalities. Demonstrate distinct solutions at fixed class evidence where appropriate, but do not label numerical rank as empirical utility. Include K=1, α_h=0, duplicate-anchor, permutation-of-prototype-index and zero-radius limiting cases. A simultaneous permutation of each class's prototype rows and corresponding target coordinates must preserve class predictions. K=1 eliminates within-class shape; the objective becomes exact class CE on affine anchor scores. Report if actual data show near-rank-one behavior despite the theoretical possibility of higher rank.

## 7. Evaluation and scientific reporting

Reuse v1 reporting conventions without relabeling old tables. Separate v2 result namespaces, historical v1 reference tables, development metrics, full evaluation and smoke records. Preserve the established 12-table system; add v2-specific tables as required rather than squeezing incompatible estimands into existing columns. Suggested 8 main + 4 supplementary tables below; adapt to actual current table schemas and provide a migration map. All cells must trace to actual records, with `pending`, `not_applicable`, `unqualified` or `failed` instead of fake numbers. Smoke records must never populate scientific tables.

| Table | Content |
|---|---|
| T1 | Protocol, data membership and implementation/variant definition |
| T2 | MiRAGeNews main cohort, mean ± sample SD, per-seed data in supplementary CSV |
| T3 | MM-Health external same-protocol cohort; published results only if verified and comparable |
| T4 | Trained mechanism ablations and primary paired effects |
| T5 | Geometry-vs-score/gate controls, capacity and matching eligibility |
| T6 | Fixed-checkpoint interventions, WC/CW, net gain, threshold sensitivity |
| T7 | Generator/source-group robustness, worst-domain MF1, directional transfer |
| T8 | Efficiency, numerical convergence and memory |
| S1 | Development hyperparameter search, frozen selection and all failed candidates |
| S2 | Per-seed results, paired CIs, statistical tests and multiplicity |
| S3 | Prototype rank/entropy/gradient geometry diagnostics and FP64 reference coverage |
| S4 | Reliability/utility calibration, subgroup support and gate actionability |

MiRAGeNews primary metric: arithmetic mean of per-split macro F1 for official test2–test5, then mean across training seeds. Preserve ID test1 separately. Report pooled OOD metrics distinctly. Use sklearn labels=[0,1], zero_division=0 for binary macro F1. Report ACC, per-class precision/recall/F1, AUROC, Brier, 15-bin ECE (define exact calibration event), confusion matrices and operating threshold. Use paired seed deltas, mean/sample SD, median, wins/losses/ties, 95% t intervals and clearly qualified paired t / exact sign-flip sensitivity. Five nonzero seed pairs have minimum two-sided exact sign-flip p=0.0625, and are exploratory; no seed/split/sample pseudoreplication. If confirmatory claims are planned, choose sample size and primary hypotheses in advance using meaningful effect/power assumptions and an untouched test; adjust a prespecified eligible family (Holm or justified alternative). Missing or unqualified members remain visible. Group bootstrap on source groups, where actually available, is conditional on trained models and does not replace training-seed uncertainty. Do not pool duplicate/related generator cases as independent observations. Record limitations of source-level grouping and shared images.

Utility diagnostics: report prediction transitions relative to same-checkpoint base (WW, WC, CW, CC; define direction), counts, ECR=WC/(WC+WW), preservation=CC/(CC+CW), net ACC=(WC−CW)/N; class-specific and directional effects, base/adapted probability NLL difference and changed predictions. For utility heads report signed gain MAE, rank correlation, calibration by predicted gain bins, fraction positive transfer, realized evidence gain and actual geometry-level downstream gain, separated by direction, disagreement and recipient/donor correctness for analysis only. Report CAR AUROC, Brier, ECE, predicted vs empirical correctness, class support and comparison with confidence and linear probe. No inference use of true correctness. Report low reliability cases that should be abstained/fallback with declared rules; no hidden exclusion of difficult samples.

Provenance: save split IDs/fingerprints, role hashes, source revision and numerical source hash, config hashes, environment, encoder revision, seed and RNG, checkpoint hashes, calibration and teacher policy, candidate selection lock, exact threshold origin, matching receipts, raw per-example predictions/probabilities and optional safe diagnostics, confusion matrix, measured run status and checksums. Recompute tables from raw predictions and reject inconsistent metrics. Include an index with all artifacts, signed qualification state and missing run list. Existing v1 18 pending checks may be completed only with authentic artifacts and separate receipts; no retroactive overwrite or prerequisite that blocks unrelated v2 code development.

## 8. Local computational restrictions (mandatory)

| Item | Agent hard/default restriction |
|---|---|
| Synthetic tensors | 4–32 samples per test, tiny d/r/C/K where sufficient |
| Real-data smoke | 8–32 total sampled items per smoke invocation, only if already available locally |
| Batch size | 1–4 |
| Optimizer updates | At most 10 per smoke invocation; target 1–3 per stage; do not chain invocations to simulate full training |
| Encoder | Tiny deterministic injected encoder for CPU tests; actual pretrained forward/backward only if locally cached and resource safe |
| Solver / FP64 reference | Tiny independent numerical cases; no full official split |
| Data acquisition/preprocessing | No full downloads or full split preparation; use bounded fixtures |
| Full training/evaluation/cohort | Forbidden for agent |
| Vast.ai/cloud provisioning | Forbidden for agent |

Use separate smoke output roots and explicit `smoke` status. Default test paths must not download weights or initialize a large CUDA job. Make test resource guards fail closed. If CUDA is unavailable, CPU tests are valid logic checks; label CUDA/AMP and real-encoder checks pending, and provide a bounded optional researcher-run preflight. No fake pass status for unrun tests. Use tiny fixtures for both benchmark schemas and verify data roles, all stages, gradients, solver, checkpoint/resume, prediction and reporting from end to end.

## 9. Implementation test matrix

Implement automated tests covering at least the following groups. Name tests so failure identifies the violated invariant. Record actual commands, environment, counts and failures.

| ID | Mandatory verification |
|---|---|
| M01 | Affine anchor distances equal explicit SPD metric distances; positive spectrum and finite values |
| M02 | Exact logits and anchor marginal relation at τ; logsumexp stability with extreme logits |
| M03 | T normalization, class marginals q, within-class h, CE decomposition, no temperature confusion |
| M04 | Analytical gradient vs FP64 autograd and finite differences; coupling signs; Hessian PSD and Lipschitz bound |
| M05 | Strong convexity/unique solution in tiny qualified reference cases; KKT residual and gap |
| M06 | Rank>1 constructed task-only case, fixed-q perturbation of h, degenerate rank-one/identical rows and K=1 limits |
| M07 | Hard nonnegative w, trust box, zero radius, zero steps, batch independence and deterministic projections |
| M08 | Unimodal feature isolation, donor changes cannot alter local p/h, permutation invariance |
| M09 | Gate direction, g=0 recovery, unsupported donor fallback, independent γ=0, positive/negative utility |
| M10 | CAR and utility active path: controlled perturbation changes T or bounds/solution; not merely an output statistic |
| M11 | Dynamic bounds/cost limits, constant controls, no inactive donor expansion |
| M12 | Finite solver forward/backward; gradient ownership of encoders, basis, prototype, base and local heads; deliberate CAR detach |
| M13 | Teacher target detached; true label used only in loss/authorized estimator fitting, no forward labels |
| M14 | Stage freeze/unfreeze, separate optimizer steps, refit/calibrator snapshot binding and resume |
| M15 | Exact v1 regression fixtures; no changed v1 numerical path/config/checkpoint semantics |
| M16 | Trained controls actually bypass solver as declared, no hidden added scores in main path |
| M17 | Class-only surrogate vs exact nonconvex diagnostic labeled correctly, no false convex claims |
| M18 | Role group disjointness, sample/label maps, no test fitting or teacher clean-view leakage |
| M19 | Matching tolerances and failure receipts; zero target/floor; no test-dependent scaling |
| M20 | Metric/threshold interventions computed from same sample IDs and checkpoints; correct transition counts |
| M21 | Registry exact cohort counts, dependencies, explicit execution, resume/skip and no accidental full run |
| M22 | Raw prediction recomputation, units, paired CIs, Holm eligibility, incomplete cohorts and no smoke leakage |
| M23 | Config validation, strict checkpoint version/source mismatch rejection, old/new model dispatch |
| M24 | CPU end-to-end smoke (both dataset schemas), save/load/evaluate/report, finite losses and optimizer update |
| M25 | If hardware supports: cached real-encoder smoke and CUDA AMP, FP32 solver and CPU/GPU agreement |
| M26 | Bounded degradation/teacher view reproducibility; same group and label-preserving policy |
| M27 | Fit-role authorization and calibration sequencing, one-class/empty-role failure paths |
| M28 | Strong controls use functional features and nonzero gradients; no inactive parameter-padding parity |

For tests of nonzero solution changes choose synthetic fixtures where the relevant branch must be active; absence of effects on arbitrary random examples is not automatically a bug. Test gradients away from nonsmooth boundaries; document solver truncation and line-search differentiability limitations. Do not loosen tolerances silently. Run targeted tests and as much existing regression suite as feasible under local limits; report pre-existing failures separately. Full production training is neither required nor allowed as a test.

## 10. Engineering, deployment and operational requirements

Integrate existing tqdm/progress utility from data preparation through all training stages, auxiliary fitting, solver diagnostics, evaluation and reporting. After each validation epoch print the actual `sklearn.metrics.classification_report` (not hand-computed prose); include per-stage role counts, current LR, losses, MF1 and selected checkpoint in reproducible logs. No tqdm inside every tiny solver iteration if it causes excessive synchronization; stage/batch-level progress must be visible. Make logging noninterfering with numerical randomness.

Support pinned and compatible Transformers/PyTorch versions, existing revision/cache handling, CPU fixtures and CUDA; do not claim broad version compatibility without tests. Use modern AMP with supported fallback, gradient checkpointing, non-blocking transfers, configurable worker/prefetch/pin-memory, gradient accumulation, and auto-batch selection consistent with v1. Keep effective batch, optimizer update counts, scheduler and precision policies comparable across arms; measure actual throughput/VRAM on Vast.ai, not local synthetic extrapolation. Expose memory-safe solver chunking only if numerically equivalent and tested. Avoid redundant pretrained model loads and teacher activation storage where possible. Record actual software/hardware manifest. GPU utilization is a deployment objective, not a guaranteed percentage. Never hide OOM recovery or change effective training protocol silently.

Checkpoint/retention: save best/last resumable states atomically, include optimizer/scheduler/scaler/RNG/stage/role hashes; preserve calibration composition provenance. Validate any resumed run before training. Resume only compatible checkpoints; skip only completed verified runs with matching source, data, config and output receipts. Retired artifacts are not available for new interventions; report as pending or rerun explicitly by researcher. No destructive delete or automatic retention policy change without approval. Preserve raw predictions and diagnostics needed for final reporting. Provide storage estimate based on actual configs, not unsupported fixed size.

## 11. CLI and researcher handoff

Use the actual current script interface and add a separate v2 command if needed; the following are proposed interface names, not existing verified commands. Implement and test the exact interface you deliver, including argument parsing, plan-only behavior and output paths; do not present commands that were never implemented as runnable. Prefer one entry point with explicit action and phase, and no default action that starts full training.

```bash
# Proposed interface; agent must implement or provide the verified equivalent.
python scripts/diverge_v2.py audit --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py plan --phase development --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py smoke --device cpu --max-samples 16 --max-steps 3
# Researcher only after handoff and explicit approval:
python scripts/diverge_v2.py run --phase development --config config/diverge_v2_mirage_news.yaml --resume
python scripts/diverge_v2.py summarize --phase development --config config/diverge_v2_mirage_news.yaml
# Researcher selects candidate; lock records decision and tested development provenance.
python scripts/diverge_v2.py freeze --candidate <approved-id> --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py plan --phase core --config config/diverge_v2_mirage_news.yaml
python scripts/diverge_v2.py run --phase core --config config/diverge_v2_mirage_news.yaml --resume
python scripts/diverge_v2.py report --phase core --config config/diverge_v2_mirage_news.yaml
# Separate external config after recipe lock:
python scripts/diverge_v2.py plan --phase external --config config/diverge_v2_mm_health.yaml
python scripts/diverge_v2.py run --phase external --config config/diverge_v2_mm_health.yaml --resume
python scripts/diverge_v2.py report --phase external --config config/diverge_v2_mm_health.yaml
```

Provide exact tested commands in `docs/DIVERGE_V2_RUNBOOK.md`: environment setup (no hardcoded credentials), source pinning and data checks, bounded smoke, plan, explicit full run, selected run IDs/seeds, interruption/resume, status, result export, consistency validation and reporting. Include a dry-run proof that planning does not initialize encoders or train. Make official test evaluation an explicit post-freeze action or explicitly documented locked phase, never a development callback. Researcher controls when and whether to execute it. Do not schedule background jobs yourself.

Expected suggested output structure:

```text
outputs/experiments/<dataset>/diverge_v2/<protocol_id>/
  plan.json
  data_roles.json
  source_manifest.json
  selection_lock.json
  development/<variant>__seed_<seed>/...
  core/<variant>__seed_<seed>/...
  external/<variant>__seed_<seed>/...
  smoke/...
  reports/{development,core,external}/...
```

Separate numerical source hashes for training and evaluation/reporting when needed; reporting changes must not invalidate immutable numerical evidence unless the numerical path changed. Keep v1 roots untouched. Export a portable ZIP of actual report CSV/JSON/Markdown and raw predictions plus manifests, not just formatted tables; large checkpoints can remain on Vast.ai with verified receipts and availability flags. Include scientific status and evidence level in every table.

## 12. Required deliverables and acceptance gates

Deliver actual repository changes, not a second proposal-only Markdown. At minimum:

1. Integrated v2 model, evidence heads, solver, utility/reliability fitting, controls, loss and training/eval dispatch; new config(s) with strict schemas and default independent principal mechanism.
2. Versioned experiment registry, development-only selection, freeze/plan/run/report interfaces, safe resume and immutable v1 support.
3. Automated tests, bounded smoke fixtures and results; numerical reference and gradient evidence.
4. `docs/DIVERGE_V2_MATHEMATICS.md`: exact shapes, derivations, assumptions, guarantees, reduction cases and actual implementation mapping.
5. `docs/DIVERGE_V2_RUNBOOK.md`: verified commands and researcher-only deployment instructions.
6. `docs/DIVERGE_V2_IMPLEMENTATION_AUDIT.md`: source differences, changes, test outcomes, limitations, skipped requirements and unresolved issues.
7. `docs/DIVERGE_V2_EXPERIMENT_PLAN.json` (or equivalent generated registry): exact arms, seeds, dependencies, hypotheses and selection/qualification criteria.
8. Reporting outputs from fixtures only, clearly marked smoke, with empty/pending scientific tables and schema checks.

| Gate | Acceptance requirement |
|---|---|
| G1 | Source audit complete; v1 immutable and regression path verified or explicitly blocked |
| G2 | Principal PR-DGO implemented, not merely a renamed class-only solver |
| G3 | Correctness and utility heads have separate roles, genuine targets and active tested influence |
| G4 | Mathematical identity, derivatives, rank/non-equivalence example and conditional convexity verified |
| G5 | Numerical feasibility, stable gradients and qualified FP64 reference tests pass |
| G6 | Stage lifecycle, strict checkpoint/resume and calibrated snapshot binding pass |
| G7 | Fair controls, role locks, development isolation and no test-label use verified |
| G8 | Registry counts exact, plan does not train, smoke limits enforced |
| G9 | CPU bounded end-to-end smoke passes; CUDA/real encoder status honestly stated |
| G10 | Reporting recomputes measured metrics and handles missing/unqualified arms without fabrication |
| G11 | Researcher commands and deployment instructions verified at bounded scale |
| G12 | No full training or cloud execution by agent; handoff clearly differentiates readiness and untested science |

A gate can be `pass`, `fail`, `blocked`, or `not_applicable` with evidence. Do not label blocked gates passed. If data/weights/hardware/Git source are missing, complete feasible work and provide precise remediation. No full-training result is an acceptance criterion for the agent.

## 13. Scientific decision rules after researcher execution

Do not choose a final mechanism because it supports a predetermined publication narrative. Make development decisions in the following order, then freeze them before official evaluation:

- If anchor targets do not outperform class-only and strong direct-score/gate controls on development with meaningful, reasonably stable differences, do not claim geometry-specific utility. Investigate rank, collapse and target quality; prefer simpler model if warranted.
- If learned conditional targets do not improve over base or uniform h, remove the learned anchor head or retain it only as auxiliary supervision with an accurately narrowed claim.
- If learned directed transfer fails against local-only, constant transfer or simple confidence controls, keep local-only or a simpler gate; no reliability novelty claim. Check proxy utility vs realized utility and direction-specific failure cases before redesign.
- If conditional coupling fails against γ=0, remove it from the final method. Independence is a legitimate result, not a failed implementation by definition.
- If dynamic trust/cost fails, keep fixed constraints. If residual improvement does not improve development outcomes, treat solver optimization as engineering only.
- If training-time adaptation improves base geometry but inference adaptation does not help, consider a training-only method and state the actual scope. Do not describe it as beneficial inference-time reasoning.
- After freezing, report all eligible test outcomes, including negative results, and do not revise the locked method on the basis of those outcomes. Any redesign after observation creates a new exploratory protocol and requires fresh independent evaluation for confirmation.

No required MF1 target, required drop from an ablation, required SOTA status or required significance result. Desired scientific outcome is a defensible mechanism with measured utility, not artificially favorable results. Historical v1 numbers are context, never a numerical target or source of synthetic data.

## 14. Required final response from Agent 02

Return a concise but complete engineering handoff, in this order:

1. Repository source audit, actual implemented architecture, precise differences from v1 and any deviations from this specification.
2. Changed/added files with paths, actual numerical formulation and gradient ownership, active controls and registry counts.
3. Tests executed with exact commands, pass/fail/skip counts, numerical reference evidence and bounded smoke evidence (no invented outcomes).
4. Gate-by-gate status, missing data/weights/hardware/source blockers, and what remains unverified at full scale.
5. Exact researcher-only commands for Vast.ai, including preflight, development selection, freeze, core/external evaluation, resume, reporting and export.
6. Explicit confirmation that historical artifacts were not changed, no full cohort was launched, no test data were used for design selection, and no empirical superiority is claimed before measured results.

If implementation requires a material change to the proposed mathematics, state the reason, alternative derivation and new tests in the audit. Do not silently implement a different objective. Implement feasible parts and leave precise blockers instead of claiming readiness without evidence.

---

**End of specification.** The central objective is to determine whether prototype-resolved optimization and utility-conditioned transfer deliver real discriminative benefit. The agent's responsibility is correct, testable, reproducible implementation. The researcher's responsibility is full-scale execution, interpretation and final scientific decisions.
