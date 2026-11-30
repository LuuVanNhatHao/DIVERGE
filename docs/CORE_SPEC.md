# DIVERGE controlled training and numerical protocol (2026-11-30)

Current executable YAMLs use `diverge_controlled` roots. This release leaves the
conditional objective, PSD/prototype parameterization, analytic gradients,
backtracking solver, hard box, soft preservation and outer loss coefficients
unchanged. It corrects the matched-control scalar lifecycle and adds explicitly
post-geometry score diagnostics. Those score interventions are not new solutions
to the constrained geometric objective. Their raw metric weights and native
logits remain separately attributed; see DIVERGE_PROTOCOL.md.

The numerical derivation below records the earlier backtracking change.

The earlier numerical update explicitly selected `qp_step_policy: backtracking`
in the `diverge_backtracking` namespace. Current controlled runs reuse that
solver policy. The original
Lipschitz protocols are preserved in `config/archive/diverge_*_lipschitz.yaml`.
The objective, analytic gradient, metric/prototypes, CAR/JDE, trust box, quartic
penalty, ten unrolled iterations and outer losses are unchanged. This changes
the finite algorithm and its derivative; old optimizer resumes remain guarded.

At iterate w, compute a pointwise curvature estimate using the current hinge
violations instead of their maxima anywhere in the box. The CE contribution
is `0.5*sum(q)*||J||_F^2` (alignment uses `||A_align||_F^2`). Add lambda and
`sum_i a_i*p*(p-1)/2*v_i(w)^(p-2)*||A_i||^2`; inactive squared hinges contribute
zero to this estimate. This is not asserted to bound curvature along a proposed
step. Actual sufficient decrease is checked separately for each sample:

```text
alpha_0 = min(qp_step_size, qp_step_safety/max(local_curvature, floor))
alpha_j = alpha_0 * contraction^j
candidate = project_box(w - alpha_j * gradient E(w))
E(candidate) <= E(w) + armijo * <gradient E(w), candidate-w> + roundoff
roundoff = roundoff_factor * dtype_epsilon * (1 + abs(E(w)))
```

YAML sets contraction=.5, max_trials=24, armijo=.1 and roundoff_factor=4.
Exhausting the trial budget raises an explicit error. Roundoff is arithmetic
tolerance, not a convergence test or strict-decrease guarantee below machine
precision. Unit-step residual and FP32-stall definitions remain unchanged. The
finite solve remains approximate and does not guarantee classification gains.

Acceptance decisions have no derivative. The chosen step estimate and every
accepted iterate stay attached to autograd; rejected objective evaluations do
not retain extra graphs. Derivatives are of the finite, piecewise algorithm;
ordinary derivatives at branch/projection/hinge boundaries are not promised.
Numerical store version 2 saves actual iteration steps, reductions and policy.
NumPy independently verifies the local estimate, contraction grid, sufficient
decrease, projected update, objective, residual and bounds. Version 1 stores
remain readable under their original fixed-step contract.

The earlier canonical formulation and verification history follow. Their
Lipschitz descriptions apply to the preserved policy, not the new YAML default.

# DIVERGE completion protocol (2026-11-29)

The authoritative migration contract is `DIVERGE_IMPLEMENTATION_GUIDE.md`; executable details and new controls are documented in `docs/DIVERGE_PROTOCOL.md`. Full retains the existing CE/proximal/quartic-drift conditional objective and exact final geometry. The independent direct-logit control has its own trained checkpoint and retains CAR/JDE supervision. It is distinct from affine-vs-exact and same-checkpoint matched-logit diagnostics. Original historical formulations below remain attributable to their mechanism versions.

The following sections preserve the predecessor specification and verified data history.

# BMRGA mathematical mechanisms and verification

## Active canonical formulation: discriminative utility, 2026-11-28

Canonical YAMLs select `geometry.objective: discriminative_utility`; the alignment
derivation retained below is **historical**. The supervised stages and controls
are specified in [DISCRIMINATIVE_PROTOCOL.md](DISCRIMINATIVE_PROTOCOL.md).

Normalized prototypes/basis columns retain
`M(w)=(d/r) Uhat diag(w) Uhat.T+epsilon I`, positive definite for epsilon>0 and
nonnegative w. Distances are `D_ck=Q_ck w+b_ck`. Exact class logits remain
`ell_c=tau logsumexp_k(-D_ck/tau)`. At positive base `w0=softplus(raw)+offset`,
the analytic Jacobian is `J[c,j]=-sum_k softmax_k(-D_ck(w0)/tau)*Q[ck,j]`.

```text
ltilde = ell_t(wt0)+ell_v(wv0)+Jt*(wt-wt0)+Jv*(wv-wv0)
h = relu(a-Gw)
E(w) = -q.T log_softmax(ltilde) + lambda/2 ||w-w0||^2
       + 1/2 sum_i gamma_i h_i^s
gamma_i = beta * CAR_probability * label_free_stable_margin_selector
max(0,w0-rho) <= w <= w0+rho
```

q, CAR, J, bases and inequalities are fixed **with respect to inner w**, while
outer differentiation through their construction respects the training stage.
No labels enter ordinary problem construction/inference. Trust radius/proximal
strength do not shrink with entropy or CAR. The proposal describes V as
squared-hinge entries before taking its squared norm: default
`discriminative.preservation_power: 4` implements that literal convention,
`V_i=h_i^2`. Setting 2 explicitly selects ordinary squared hinge, `V_i=h_i`.
These penalties are not treated as interchangeable.

Two inequalities per anchor bound `|Q_a(w-w0)|` by a fraction <0.5 of the base
top-two class-logit margin. If all hold, softmin's infinity-norm Lipschitz property
preserves that modality's base argmax. They are **soft penalties**; finite beta
does not guarantee preservation. Only positivity/trust boxes are hard constraints.

Gradient is `J.T(p*sum(q)-q)+lambda*(w-w0)-(s/2)*G.T(gamma*h^(s-1))` (sum(q)
accounts exactly for finite-precision distributions). With lambda>0, the
fixed-coefficient surrogate is strongly convex for s=2 or 4 and has a unique exact
minimizer. Its CE Hessian cross block is `Jt.T(diag(p)-p p.T)Jv`; it is generally
coupled. **The surrogate is not a QP.** An attached safe curvature bound is

```text
hmax_i = relu(a_i-sum_j min(G_ij*lower_j,G_ij*upper_j))
L = lambda + 0.5*sum(q)*||[Jt,Jv]||_F^2
    + sum_i gamma_i*s*(s-1)/2*hmax_i^(s-2)*||G_i||^2
step = min(configured_max_step, safety/max(L,floor))
w[k+1] = project_box(w[k]-step*grad E(w[k]))
```

For s=4 the box-dependent curvature term is essential; the quadratic bound would
be wrong. Conservative bounds can slow finite PGD, particularly with enlarged
trust boxes. Gradients pass through the bound and every unrolled step; hinge and
projection active-set boundaries are nonsmooth. Final prediction uses **exact**
`ell_t(wt*)+ell_v(wv*)`, not surrogate/JDE logits. Strong convexity guarantees
neither lower exact classification loss nor higher accuracy.

Binary CE coupling has rank at most one and can still resemble conditional score
modulation. JDE-only, matched gating, independent directions and within-checkpoint
decision utility are necessary scientific controls. The independent control sums
two CEs with the opposite metric fixed at base. Numerical references use frozen
FP32 coefficients optimized with independent FP64 NumPy/SciPy L-BFGS-B, recording
termination and projected residual; they are not exact certificates. Oracle
references are validation-only diagnostics, not deployable method results.

Stationarity uses `||w-project_box(w-gradient)||_2`, independently of the small
PGD step, and records precision stalls. This prevents an FP32 rounded-to-zero
update from being mislabeled as convergence. Entropy reliability comparisons are
clamped to [0,1] so rounding near uniformity cannot produce negative penalties.

## Historical alignment formulation

## Historical alignment mechanism and numerical contract

The archived alignment model implements **bidirectional margin-regularized geometry
adaptation through one coupled constrained optimization problem**. Encoders
produce projected representations; a label-free conditional optimization changes
the two modality metrics. Labels enter outer supervised training and retrospective
evaluation, not problem construction or inference adaptation. The learned
relation has no direct relation-to-logit classification branch. This structure
does not by itself establish mechanism identifiability or scientific superiority.

This section describes the archived alignment implementation. The numerical records and
scalar/mean-margin derivation retained below concern their original archived
implementation. They are not newly measured results for the revised mechanism.
See [RELIABILITY_GEOMETRY.md](RELIABILITY_GEOMETRY.md) for the redesign derivation,
[ABLATIONS.md](ABLATIONS.md) for exact control semantics and
[STATUS.md](STATUS.md) for executed versus pending verification.

### PSD metric and affine computation

For normalized representation z, normalized class sub-prototype mu[c,k], and
column-normalized basis U in R^(d x r), the implemented modality metric is

```text
M_m(w_m) = (d/r) U_m diag(w_m) U_m^T + epsilon I,
Q_m[(c,k),j] = (d/r) (U_m[:,j]^T(z_m-mu_m[c,k]))^2,
o_m[c,k] = epsilon ||z_m-mu_m[c,k]||^2,
D_m(w_m) = Q_m w_m + o_m.
```

Nonnegative weights and epsilon>0 make M positive definite in exact arithmetic,
even if the learned basis loses rank. Its adaptive component has rank at most r;
the complete metric need not be low rank because of epsilon I. Column
normalization does not constrain the columns to remain independent or orthogonal.
Normal forwards use the affine distances and batched matrix products without
materializing d x d metrics. The base is
`w_m0=softplus(raw_base_m)+base_weight_offset`. Class logits are
`l_m[c]=tau*logsumexp_k(-D_m[c,k]/tau)`; joint logits are `l_t+l_v`.

### Fixed conditional coefficients and actual objective

Base modality logits determine temperature-softmax probabilities and confidence
`q_m=1-H(p_m)/log(C)`. Normalized Jensen–Shannon divergence J divides the
natural-log divergence by log(2). These are uncalibrated confidence/disagreement
proxies, not probabilities that a modality is correct. Their temperatures are
declared constants; test targets do not fit them.

With the corresponding switches enabled, the proxy rules are

```text
rho_proxy,m = rho_min + (rho_max-rho_min)*(1-q_m),
lambda_proxy,m = lambda_min + proximal_alpha*q_m,
beta_proxy,m = beta_min + preservation_gamma*q_m,
omega_proxy = (omega_min+(1-omega_min)*max(q_t,q_v))
              *(1-q_t*q_v*J).
```

The scalar `reliability.strength=s` in [0,1] interpolates each rule against its
non-conditioned scalar: `rho=(1-s)*trust_radius+s*rho_proxy`, with analogous
lambda/beta interpolation, and `omega=(1-s)+s*omega_proxy`. A disabled individual
rule already uses its scalar value; disabling reliability uses scalar rules.
The no-preservation control sets beta to zero after this construction. Explicit
alignment removal sets its objective contribution to zero.

All conditional coefficients, selected margins, R and b are constructed once
before inner iterations. They remain differentiable outer-network outputs, but
are fixed with respect to the optimization variable x. Define

```text
x = concat(w_t,w_v),  x0 = concat(w_t0,w_v0),
R = I + relational_scale*tanh(raw_R),
b = relational_scale*tanh(raw_b),
A = [Q_t, -R Q_v],  c = o_t-R o_v-b,
lower = max(0,x0-rho),  upper = x0+rho,
Lambda = diag(concat(lambda_t repeated r times, lambda_v repeated r times)).

F(x) = 0.5*omega*||A*x+c||^2
       + 0.5*(x-x0)^T Lambda (x-x0)
       + 0.5*sum_j gamma_j*relu(h_j-G_j*x)^2,
subject to lower <= x <= upper.

grad F(x) = omega*A^T*(A*x+c) + Lambda*(x-x0)
            - G^T*(gamma*relu(h-G*x)).
```

The alignment derivatives are `omega*Q_t^T*e` and
`-omega*(R*Q_v)^T*e`, where `e=A*x+c`. Both directions use the same joint
residual. R need not be symmetric, PSD or invertible for conditional convexity.
The residual's orientation does not imply modality-exchange invariance.

For fixed coefficients, omega>=0 and gamma>=0 give a convex continuously
differentiable piecewise-quadratic objective. Within an active-hinge region,

```text
H = omega*A^T*A + Lambda + G_active^T diag(gamma_active) G_active,
H >= min_i(lambda_i)*I.
```

Thus strictly positive proximal coefficients give conditional strong convexity
and a unique constrained optimum on the nonempty box. This conclusion concerns
the fixed inner problem, not joint neural-network training. Revised geometry and
training validation require positive proximal coefficients. Scalar lambda=0 is
retained only for explicit legacy/general mathematical audits; it has no general
uniqueness guarantee and is rejected for training.

### Classifier-margin preservation: conditional bound, soft penalty

The current `anchor_drift` surrogate uses the base softmin winner and its actual
top-versus-runner-up margin m0. It selects the modality only when m0>0 and meets
`margin_stability_threshold`. With `phi=drift_budget_fraction` in [0,0.5), set
`delta=phi*m0`. For selected modalities its penalty is

```text
0.5*beta_m*sum_j relu(abs(Q_m[j]*(w_m-w_m0))-delta)^2.
```

The two signed hinge blocks are `G=[-Q;Q]` and
`h=[-Q*w0-delta;Q*w0-delta]`; gamma contains beta times the modality-selection
indicator. The two modalities occupy disjoint variable blocks. Nonnegative
delta ensures the signed squared hinges equal the absolute-drift penalty.

Log-sum-exp is 1-Lipschitz in the infinity norm. **If every anchor drift actually
obeys the budget**, every class-logit change is at most delta, hence

```text
adapted_base_winner_margin >= m0-2*delta = (1-2*phi)*m0 > 0.
```

This is a conditional argmax-preservation bound, not a constraint enforced by the
solver. With maximum actual excess anchor drift v, the corresponding lower bound
is `(1-2*phi)*m0-2*v` for a selected modality. A finite soft penalty may leave v>0.
The hard constraints are only nonnegativity and the trust box. Reports separate
soft-preservation violations from hard-feasibility violations and actual margins.
Preserved unimodal winners do not generally preserve the fused classifier.

Binary deployed decisions compare probability against the selected validation
threshold t. For 0<t<1, this shifts the joint logit-margin boundary by
`log(t/(1-t))`. Argmax stability alone is not a locked-threshold correctness or
negative-transfer guarantee. No ground-truth class is needed for the construction.

### Approximate solver, precision and optional diagnostics

The revised global smoothness bound and projected-gradient step are

```text
L = omega*||A||_F^2 + max_i(lambda_i) + sum_j gamma_j*||G_j||^2,
alpha = min(qp_step_size, qp_step_safety/max(L,qp_lipschitz_floor)),
x_next = clamp(x-alpha*grad F(x), lower, upper).
```

With the declared safe policy and safety<=1, this is a descent step for the
fixed conditional problem in exact arithmetic. The bound and step stay attached
to autograd. Training differentiates the finite fixed-budget algorithm; it does
not use an implicit derivative of the exact optimum. Winner/selection changes,
projection faces and step-cap transitions remain nonsmooth boundaries.

Every iterate is projected. The unit-step infinity-norm projected residual is
`||x-clamp(x-grad F(x),lower,upper)||_infinity`; zero characterizes box KKT
stationarity in exact arithmetic. Feasibility, descent and a small finite budget
do not establish convergence. The independent NumPy FP64/SciPy numerical
reference reports its actual convergence/residual and is not an exact QP layer.

Geometry remains FP32 inside a disabled autocast region. Production runtime uses
the YAML TF32 policy; encoder precision is resolved separately. Finite checks
cover problem coefficients, every unrolled weight/objective/gradient, and output
scores. The fixed-budget loop accumulates validity on device and performs the
failure check after the loop, avoiding a host scalar extraction at every step.
Ordinary forwards do not store trace lists or compute optional matrix/basis SVD
diagnostics. Explicit research/solver requests enable those expensive diagnostics;
trace mode retains attached iterates for mathematical checks. Timing scopes must
state whether encoders or diagnostic calculations are included.

`solver_steps=0` is an explicit inference comparison on a fixed checkpoint.
Configuring `geometry.qp_steps: 0` additionally requires `inference_only: true`,
eval mode, disabled gradients and no adaptive stopping. Training rejects that
configuration. Adaptive stopping is inference-only and distinct from fixed-budget
unrolling; its executed iteration counts are reported rather than assumed.

### Conditionally consumed settings and scientific limits

`margin_tolerance` governs `legacy_mean`, while `drift_budget_fraction` governs
`anchor_drift`. Scalar trust/proximal/preservation settings supply disabled-rule
and strength-zero references; with fully enabled strength-one rules their active
counterparts are `rho_min/rho_max`, `lambda_min/proximal_alpha` and
`beta_min/preservation_gamma`. Gate initialization/parameterization affects only
the solver-free gate. Solver steps do not turn static or gating heads into
optimizers. These fields are retained for declared controls and archived runs,
not silently interpreted as effective sensitivity knobs in every mode.

The default outer loss is adapted CE plus relation regularization. Optional base
and base-unimodal CE terms are explicit YAML controls. Confidence can be wrong;
the relation can encode class information through a bounded geometric update;
learned bases can collapse; binary outputs can resemble conditional gating.
Mathematical/software checks do not establish that geometry improves accuracy,
that the proxy is calibrated, or that the research hypothesis is supported.

## Archived symmetric derivation and original verification records

The following records preserve their original dates, configurations and measured
tiny-test outcomes. Their scalar objective, step cap, old mode count and earlier
benchmark observations must not be read as current revised-study measurements.

## Checkpoint-bound research diagnostics, 2026-11-21

For the archived symmetric configuration, the inner objective, ten-step model
and parameter initialization remain unchanged. `encode_modalities` and `classify_embeddings` expose the same
forward in two stages, allowing fixed encoder features to be reused without a
direct classification bypass.

Nonmutating inference interventions include the base metric, no preservation,
identity relation, both single directions, mean relation and shuffled relation.
Mean relation/bias is estimated on train or validation without labels. A
deterministic whole-split ID derangement supplies shuffled relations independent
of batching and targets. Same-checkpoint interventions are distinct from
separately retrained ablations. All use the saved validation threshold.

W-to-C and C-to-W rates both divide by the total N, so
`100*(W_to_C-C_to_W)/N` equals the accuracy change in percentage points. Raw
true-class margins and threshold-aware margins are separate. The binary latter
is `(2*y-1)*(logit_1-logit_0-log(t/(1-t)))`. Targets enter retrospective metrics
only, never inner optimization or relation substitution.

The solver sweep changes inference steps on one checkpoint. Its independent
reference in `utils/optimization.py` uses NumPy float64 derivatives and SciPy
L-BFGS-B on the fixed squared-hinge box problem. It is inference-only and **not an
exact QP solver**. Optimizer status, residual, objective, feasibility and elapsed
time are retained; objective gaps require every reference example to satisfy
the configured stationarity tolerance. The existing exhaustive tiny active-set
QP test remains a separate verification. Empty alignment/hinge row sets are
valid for the reference; variables must remain nonempty. No test score selects
the training solver or its iteration budget.

Actual-checkpoint diagnostics include spectra, effective ranks, prototype
separation and stability certificates. For
`V=sqrt(d/r)*Uhat*diag(sqrt(w))`, the nonzero eigenvalues of `V*V.T` equal those
of `V.T*V`. Adding epsilon and the `d-r` complement yields the full metric
spectrum. For `r<d`, its minimum is epsilon structurally; a flag distinguishes
this identity from a full-rank numerical minimum. Negative FP32 Gram roundoff
is clamped and recorded. Entropy rank is `exp(H(eigenvalues/trace))` and
participation rank is `trace(M)^2/trace(M^2)`; the low-rank-only entropy rank
excludes the epsilon complement and is zero for zero low-rank mass.
Normalized prototype within/between-class distances measure static spread and
collapse, **not cross-seed prototype stability or semantic alignment**.

For actual coordinate box radii `r_i`, anchor bound `B_j=sum_i |Q_ji|*r_i`
follows directly from the trust constraint. Log-sum-exp is 1-Lipschitz in the
infinity norm; a class's combined logit bound sums each modality's largest
anchor bound within that class. With base winner b, a sufficient argmax
certificate is `min_c!=b(l0_b-l0_c-B_b-B_c)>0`. The binary threshold certificate
is `abs(l0_1-l0_0-log(t/(1-t)))>B_0+B_1`. Certificates predict stability, not
correctness; uncertified samples can still be stable. Actual bound/certificate
violations are exported.

Optional `geometry.regularization_space: metric_displacement` sets the **outer**
penalty to `relation_regularizer*mean((concat(wT,wV)-concat(wT0,wV0))^2)`,
matching the gating penalty's space. Default `legacy` preserves the original
relation/bias regularizer. Inner objective, constraints and logits at fixed
parameters are identical. This control requires separate training and cannot
reinterpret historical runs.

Current verification is recorded in [RESEARCH_VERIFICATION.md](RESEARCH_VERIFICATION.md).
The derivation and historical numerical evidence below remain applicable.

Task 5 extension: this derivation still governs the unchanged default `bmrga`
mode. Controlled alternative constraints/objectives and the explicitly
non-optimization gate are documented in [ABLATIONS.md](ABLATIONS.md). All nine
modes passed tiny C2/3/4 gradients/constraints; the original coupled mathematical
regressions still pass. No-joint and static are equivalent under the stated
objective. The original implementation checks did not measure scientific effects.
The subsequent 29-run results and 53-test post-experiment audit are documented in
[POST_EXPERIMENT_AUDIT.md](POST_EXPERIMENT_AUDIT.md): no implementation defect
was established, and full-model OOD superiority is not supported by those means.

Completion record: 2026-11-17. The mechanism remains **bidirectional margin-regularized geometry adaptation through one coupled constrained optimization problem**. There is no graph/GNN, generative LLM, direct relation-to-logit head, or ground-truth label in the inner solver. The production solver is **finite unrolled projected gradient, not an exact QP solver**.

Task 3 corrected a demonstrated numerical defect in the fixed step policy, made the actual objective/gradient explicit, and added independent mathematical regressions and diagnostics. It did not replace the objective or introduce an exact differentiable optimization backend. All mathematical checks used two synthetic examples and small tensors on CPU; no pretrained encoder, real dataset or training epoch was used for those checks.

## Files changed and integration

| File | Responsibility |
|---|---|
| `src/bmrga/models/geometry.py` | Affine anchor/margin construction, explicit joint objective/gradient, safe per-sample step, nonnegative trust projection, attached trace and diagnostics |
| `src/bmrga/models/network.py` | Forward the optional solver-state request while preserving the encoder autocast / FP32 geometry boundary |
| `src/bmrga/utils/config.py` | Shared finite/convex geometry setting validation and strict integer dimensions before encoder loading |
| `config/mirage_news.yaml`, `config/mm_health.yaml` | Explicit safe-step/numerical settings, original initialization values and strict FP32 matmul policy |
| `tests/qp_reference.py`, `tests/test_qp_reference.py` | Test-only independent NumPy active-set QP reference, closed-form/KKT reference checks |
| `tests/test_geometry.py` | PSD/anchor/margin/gradient/constraint/trace/QP/reciprocal/ranking regressions |
| This file and `docs/GEOMETRY_RISKS.md` | Formal objective, numerical evidence, reproducible interventions and scientific limits |

Existing production entrypoints remain `python scripts/<name>.py config/<dataset>.yaml`. Training/evaluation objectives, thresholds, data adapters and Transformer encoders were not modified in Task 3. The prior read-only evidence in [GEOMETRY_AUDIT.md](GEOMETRY_AUDIT.md) is historical; its fixed-step failure motivated the correction below.

## 1. Metric and affine anchor distances

For modality m in {T,V}, normalized embedding z_m in R^d, normalized learned sub-prototype mu_m,c,k, and column-normalized basis Uhat_m in R^(d x r), define

```text
M_m(w_m) = (d/r) Uhat_m diag(w_m) Uhat_m^T + epsilon I,
D_m,c,k(w_m) = (z_m-mu_m,c,k)^T M_m(w_m) (z_m-mu_m,c,k).
```

The `d/r` factor is implemented and must not be omitted when reconstructing the metric. The dynamic component has rank at most r; adding epsilon I makes the complete metric full-rank positive definite for epsilon>0 and w>=0. In exact arithmetic its smallest eigenvalue is at least epsilon, even if learned basis columns become dependent.

For anchor i=(c,k), let

```text
Q_m[i,j] = (d/r) (Uhat_m[:,j]^T (z_m-mu_m,i))^2,
o_m[i] = epsilon ||z_m-mu_m,i||^2,
D_m(w_m) = Q_m w_m + o_m.
```

Q is nonnegative and independent of w during the conditional optimization. Tests reconstruct M explicitly, verify eigenvalues and equality of quadratic versus affine distances. The normalized prototypes are learned individually; there is no hard constraint preserving their separation or basis independence during training.

Global modality-specific base weights remain

```text
w_m0 = softplus(raw_base_m) + base_weight_offset.
```

Their original initial raw value 0.55, offset 0.05 and prototype initialization std 0.05 now reside explicitly in YAML; their values were preserved.

## 2. Label-free candidate and mean-margin preservation

Write the class arithmetic means as Qbar_m,c=mean_k Q_m,c,k and obar_m,c=mean_k o_m,c,k. The baseline candidate is

```text
a_m = argmin_c (Qbar_m,c^T w_m0 + obar_m,c),
Delta_m,c0 = (Qbar_m,c-Qbar_m,a_m)^T w_m0 + obar_m,c-obar_m,a_m,
s_m = 1[min_{c!=a_m} Delta_m,c0 >= stability_threshold].
```

No y/labels enter this construction. The candidate can be wrong, and its mean-distance winner can differ even from the modality's baseline softmin winner. Selection is a confidence proxy, not a correctness oracle.

Set g_m,c=Qbar_m,c-Qbar_m,a_m and h_m,c=g_m,c^T w_m0-margin_tolerance. The preservation violation is

```text
v_m,c(w_m) = [Delta_m,c0 - margin_tolerance - Delta_m,c(w_m)]_+
           = [h_m,c-g_m,c^T w_m]_+.
```

The epsilon offsets cancel in this difference, but still affect baseline winner/selection. Winner rows have g=0 and h=-tolerance, so they contribute zero. Margin tolerance and stability threshold must be nonnegative.

Preservation is a **soft squared-hinge penalty on mean distances**. It is not a hard margin constraint, and finite penalties can remain. It does not guarantee correctness, preserve softmin decisions or supply label information at inference.

## 3. The actual per-example coupled objective

Conditional on fixed embeddings/prototypes/bases, relation outputs, base weights and selected candidates, solve approximately:

```text
e = Q_T w_T + o_T - R (Q_V w_V + o_V) - b

F(w_T,w_V) = 1/2 ||e||^2
           + lambda/2 (||w_T-w_T0||^2 + ||w_V-w_V0||^2)
           + beta/[2(C-1)] sum_m s_m sum_{c!=a_m} [h_m,c-g_m,c^T w_m]_+^2

subject to  w_m >= 0,  |w_m-w_m0| <= rho.
```

This is **one joint problem**: both updates use the same residual at the previous joint iterate. The vision residual derivative uses `-(R Q_V)^T`, not an uncoupled or separately gated score. Coupling remains when R=I and b=0.

Reciprocal adaptation does not imply modality-exchange invariance or equal importance: the residual is oriented as text minus transformed vision. No causal or symmetry guarantee follows from observing both perturbation directions.

With x=[w_T;w_V], A=[Q_T,-R Q_V], c=o_T-R o_V-b, block-embedded margin matrix G, target vector h and row weights gamma=beta*s_m/(C-1), this is

```text
F(x) = 1/2 ||Ax+c||^2 + lambda/2 ||x-x0||^2
       + 1/2 sum_j gamma_j [h_j-G_j x]_+^2.

grad F(x) = A^T(Ax+c) + lambda(x-x0)
            - G^T (gamma * [h-Gx]_+).
```

In modality form, the alignment gradients are Q_T^T e and -(R Q_V)^T e; add the proximal gradients and corresponding preservation gradients. Tests compare this analytic derivative to an independently written objective using the original class means/margins, PyTorch autograd and central differences.

For lambda,beta>=0, F is convex and continuously differentiable with piecewise-quadratic regions in the optimization variables. Lambda>0 supplies strong convexity and a unique conditional constrained optimum. Lambda=0 remains supported, but uniqueness is not promised. Globally the model is nonlinear/nonconvex in its learned parameters, including selection/projection boundaries.

The relation regularizer `relation_regularizer * mean((R-I)^2,b^2)` is the existing outer training regularizer, not an additional w-dependent inner term. Supervised CE and class weights remain outer-training quantities.

## 4. Demonstrated fixed-step defect and corrected policy

The old requested step 0.012 can be too large for valid learned aligned bases. A reproducible two-example d16/C2/K2/r8 case produced:

| Quantity | Actual FP32 objective |
|---|---:|
| Initial feasible base | 2281.76171875 |
| Fixed-policy result after 10 updates | 11852.5224609375 |
| Safe-policy result after 10 updates | 0.890965461730957 |

The fixed solver oscillates while remaining feasible: constraints alone do not prove numerical correctness. This is a mathematical stability defect, not a benchmark observation.

In any hinge region the conditional Hessian is

```text
H = A^T A + lambda I
    + beta/(C-1) blockdiag(G_T^T S_T G_T, G_V^T S_V G_V),
```

where diagonal S_m contains selected active-hinge indicators. A global upper bound on its largest eigenvalue is

```text
Lbar = ||A||_F^2 + lambda
       + beta/(C-1) max(s_T ||G_T||_F^2, s_V ||G_V||_F^2).
```

This follows from spectral norm <= Frobenius norm and the maximum norm of block-diagonal PSD blocks. The implemented per-sample step is

```text
alpha = min(qp_step_size,
            qp_step_safety / max(Lbar,qp_lipschitz_floor)),
0 < qp_step_safety <= 1.
```

The floor only makes a zero/tiny-curvature denominator finite. Lbar and alpha remain **attached to autograd**; detaching them would omit step derivatives from the actual unrolled map. Actual Hessian-eigenvalue tests verify the bound on constructed active regions, and a full-input finite-difference check forces the cap to be Lipschitz-limited to test this derivative path.

For fixed conditional coefficients, gradient smoothness and the projection optimality inequality give

```text
F(x_next) <= F(x) - (1/alpha-Lbar/2) ||x_next-x||^2.
```

Thus the default safe policy is a descent step in exact arithmetic. Standard conditional projected-gradient asymptotic behavior does **not** certify a finite 10-step unroll as solved, a global neural-network optimum, or immunity to FP32 rounding/overflow. The implementation raises on nonfinite problem coefficients, iterates, objectives, gradients or scores.

`qp_step_policy: fixed` remains an explicit legacy/counterexample option with no curvature safeguard. It must not be described as stable merely because its iterates satisfy the box. It reproduces the unsafe step policy, not bit-for-bit historical results: projection now implements the specified zero floor and vectorized arithmetic can reorder FP32 operations.

## 5. Projection, stationarity, precision and derivatives

The exact box is lower=max(0,x0-rho), upper=x0+rho. Projection uses elementwise min/max after **every** joint update. The old unconfigured 1e-4 lower floor was removed to implement the stated w>=0 constraint; epsilon I already supplies the positive-definite metric floor. Zero radius, zero coordinates and lambda=0 were checked separately with finite backward. Initial x0 is feasible by construction.

The reported projected residual is the **unit-step infinity norm**

```text
r_inf(x) = ||x - project_box(x-grad F(x))||_infinity.
```

It is zero iff the box KKT conditions hold; a nonzero unconstrained gradient at an active bound can still be optimal. This residual is not an objective gap, a feasibility violation or a gradient divided by the solver step. `converged_fraction` uses the explicit YAML tolerance and is a numerical diagnostic, not an exact-optimization certificate.

Every production geometry operation and parameter remains FP32 under disabled encoder autocast. Converting the geometry module itself to FP16/BF16/double raises; low-level helpers preserve supplied float64 for verification. Both YAMLs now set `training.tf32: false` to request strict FP32 matmuls. GPU numerical behavior was not tested on this CPU-only installation.

Trace mode (`return_solver_state=True`) returns attached initial/intermediate/final weights and objective values. Tests retain gradients on every iterate and check finite nonzero backward along a nonsaturated example. Ordinary forward does not retain a trace list. Derivatives are of the **finite algorithm**, not implicit derivatives of the exact QP optimum; ordinary derivatives are not promised at winner/selection changes, projection faces or step-cap transitions.

## 6. Class scores and observed geometric effects

Classification preserves the original differentiable sub-prototype softmin:

```text
d_m(c) = -temperature * logsumexp_k(-D_m,c,k/temperature),
logit_c = -d_T(c)-d_V(c).
```

No learned relation output is added directly to logits. Default constructor initialization gives R=I,b=0, yet reciprocal optimization is nontrivial.

Actual two-example interventions measured maximum opposite-modality weight changes:

- Perturb text with image fixed: Delta(w_V)=7.672e-4.
- Perturb image with text fixed: Delta(w_T)=1.399e-3.

R=I,b=0 and the requested step cap stayed unchanged in these tests, so the observation does not rely solely on a learned relation or adaptive-step modulation. The unperturbed second example remained unchanged.

Actual safe-solver seed21, C2/K2/r8/d16, with R=I,b=0 changed the text-side winner 1->0. The adapted metric's relative Frobenius residual against its best positive scalar multiple of the baseline was **0.154959**. This demonstrates a nonproportional metric and a real class/anchor rank change, rather than just positive uniform temperature scaling. That witness did **not** flip the fused joint prediction and supplies no frequency/performance claim.

## 7. Conditional-gating, binary identification and relation risks

- Binary output behavior has one observable logit margin. A ranking flip excludes positive uniform rescaling of a fixed score vector, not a generic conditional bias/gating representation. Multiple sub-prototypes do not establish mechanism identifiability.
- If normalized basis columns collapse to u, the dynamic metric reduces to `(d/r)*sum(w_j)*u u^T`; many weights can become one effective scalar. Orthogonal initialization does not constrain trained rank. For shipped binary C*K=6 and r=16, anchor maps also have a nullspace of dimension at least 10. Proximal uniqueness does not establish data-identifiable geometry.
- R=I+s*tanh(raw_R) is bounded **entrywise**: `||R-I||_2<=a*s` for a=C*K, not necessarily <=s. Bias norm is at most sqrt(a)*s. When a*s<1 (including shipped binary K3/scale0.1), this bound guarantees invertibility; general allowed settings need not. Symmetry/PSD/invertibility are not required for conditional convexity and do not establish semantic evidence alignment.
- In an interior no-hinge region, `dx*/db=(A^T A+lambda I)^-1 A^T`, generally nonzero. A supervised relation network can transmit class information through optimization while respecting the bounds.
- A real synthetic near-tie intervention, with embeddings/prototypes/bases/R fixed, used allowed biases bounded at +/-0.09 and changed the joint margin from **+0.012412548 to -0.012437820**, with zero constraint violation and unchanged 0.012 steps. This demonstrates local classifier-control capacity, not arbitrary global classifier expressiveness or evidence that a trained model exploits it.
- A feasible selected mean-margin example has zero preservation penalty while the softmin decision flips; preservation is not a decision oracle. The relational regularizer and trust box limit capacity but do not remove these risks.
- Growing base weights can make a fixed absolute trust radius relatively negligible. Changing C/K also changes residual dimension and relation parameter count, so K comparisons are not automatically matched capacity.

See [GEOMETRY_RISKS.md](GEOMETRY_RISKS.md) for three complete executed intervention commands, values and limits. Matched gating/fusion ablations, one-way/static/no-relation/no-preservation controls, corruption interventions and real multi-seed results remain future scientific work. No novelty, causal reasoning, trained robustness or accuracy advantage is established here.

## 8. Diagnostics and YAML settings

Existing prediction keys and diagnostics remain; new outputs `weights_t/weights_v` expose the adapted metrics. Optional solver state includes problem coefficients, bounds, attached traces, objective, gradient, alpha and stationarity. Network forwards the same explicit option. The default state contains no labels.

Detached scalar diagnostics include initial/final objective, max projected residual, converged fraction, constraint violation, step/L ranges, selected proportions/hinge violation, modality anchor/class rank changes, fused decision changes, relation spectral/deviation/bias norms and minimum normalized-basis singular values. These are geometry diagnostics, not benchmark metrics. The current runner still displays its existing weight deltas; automatic serialization of every diagnostic is not claimed.

| YAML key | Default / meaning |
|---|---|
| `qp_steps` | 10 finite updates, unchanged budget |
| `qp_step_policy` | lipschitz; fixed is explicit unsafe audit/legacy option |
| `qp_step_size` | 0.012 requested maximum |
| `qp_step_safety` | 0.9 |
| `qp_lipschitz_floor` | 1e-8 |
| `qp_stationarity_tolerance` | 1e-4 for unit projected residual |
| `base_weight_init`, `base_weight_offset`, `prototype_init_std` | 0.55, 0.05, 0.05; original values exposed in YAML |
| Existing lambda/beta/tolerance/radius/relation settings | Values unchanged; convexity/finiteness/signs now validated |
| `training.tf32` | false for strict FP32 matmul verification |

Dimensions/mode, finite scalar values, nonnegative convex coefficients/radius, positive epsilon/temperature and safety in (0,1] are validated before model loading and again by the geometry constructor. Static mode returns base weights without solver iterations. Reproducing an experiment requires its exact geometry settings; increasing iterations at evaluation changes the finite model and must not be silently treated as the same checkpoint protocol.

## 9. Executed checks and actual numerical outcomes

All commands ran from the repository root with bytecode disabled:

```powershell
python -B -m unittest discover -s tests -p test_geometry.py -v
python -B -m unittest discover -s tests -p test_qp_reference.py -v
python -B -m unittest discover -s tests -v
```

Actual outcomes: geometry **16/16 passed** in 6.176s; independent reference **4/4 passed** in 0.093s; final integrated suite **64 tests in 28.730s, 62 passed, 2 skipped**. The skips are Windows symlink privilege and unavailable CUDA/VRAM, not failed mathematical checks. Existing data/encoder tests use their own temporary tiny fixtures; mathematical checks load neither pretrained encoders nor datasets.

| Mathematical check | Actual outcome |
|---|---|
| C=2/3/4, K=2/3/4, rank8/16, d16, batch2 | All 18 configurations forward/backward finite; all parameter/input gradients nonzero with a test-only nonsaturated relation initialization |
| PSD / quadratic-to-affine distance / active label-free margin | Passed against explicit matrix and independent margin expressions |
| Joint analytic vs independent autograd/central differences | Max finite-difference error 3.098e-10 in float64 |
| All unrolled iterates | Feasible and attached; every retained iterate received finite nonzero gradients |
| Full FP32 unroll input derivative, fixed requested cap0.012 | Absolute FD error 5.791e-5 |
| Full FP32 unroll input derivative, genuinely L-limited requested cap1.0 | Absolute FD error 1.448e-5 |
| Conditional Hessian eigenvalue <= computed bound | Passed |
| Independent tiny QP, 2500 double updates | Max weight error 9.770e-15; objective gap 6.939e-17; unit residual 9.104e-15 |
| Bounds, zero lower face, static baseline, invalid settings and FP32 guard | Passed |

The production relation output layer remains zero-initialized. Consequently its preceding hidden layer has an expected zero gradient on the first backward. The all-nonzero-flow test initializes only that output layer with a tiny random std0.01 in memory; this is explicitly a test case, not a change to production initialization.

The independent test reference enumerates hinge active sets and each variable's lower/free/upper status, solves free KKT linear systems in NumPy float64, and verifies signs/feasibility/stationarity. It does not import production solver helpers or run PG. Its positive-definite base-Hessian restriction and tiny dimension guards are explicit. Here 'exact QP reference' means a complete active-set solution within stated floating-point tolerances, not symbolic arithmetic or a scalable production solver.

A separate `python -B -` stdin sweep reused the deterministic four-variable, two-example problem and the independent reference. Actual maxima over the two examples were:

| Updates | Objective gap | Weight error | Unit projected residual |
|---:|---:|---:|---:|
| 1 | 5.269876780e-1 | 2.011501333e-1 | 4.317649628e-1 |
| 10 | 2.434029930e-2 | 1.062241402e-1 | 2.383384942e-1 |
| 100 | 8.411108346e-5 | 7.104905853e-3 | 1.583635173e-2 |
| 1000 | 6.800116026e-16 | 3.264210280e-8 | 3.247825142e-8 |
| 2500 | 6.938893904e-17 | 9.769962617e-15 | 9.103828802e-15 |

This specifically demonstrates why default 10-step output must remain described as approximate. The longer tiny numerical solve is not training and does not justify a full-dataset run. Tests/reference/environment use Python3.10, Torch2.8.0+cpu and NumPy1.26.4; no dependency installation was required. GPU throughput/precision, trained rank-collapse frequency, empirical bypass behavior and statistical/benchmark claims remain unverified.

The sweep ran with `python -B -` and the following stdin (the deterministic fixture is part of the permanent test suite):

```python
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'tests')
import numpy as np
import torch
from test_geometry import GeometryTests
from qp_reference import solve_box_hinge_qp
torch.set_num_threads(1)
case = GeometryTests()
case.setUp()
model = case.module(classes=2, subprototypes=2, rank=2, dim=4,
    margin_stability_threshold=0., margin_tolerance=.01, preservation_strength=3.)
problem, _ = case.small_problem(model)
refs = []
for i in range(2):
    arrays = [problem[key][i].numpy() for key in ('A', 'c', 'base')]
    refs.append(solve_box_hinge_qp(*arrays, model.lam,
        *[problem[key][i].numpy() for key in ('G', 'h', 'gamma', 'lower', 'upper')]))
with torch.no_grad():
    for count in (1, 10, 100, 1000, 2500):
        model.steps = count
        result = model._solve(problem)
        gap = max(abs(float(result['objective'][i])-refs[i].objective) for i in range(2))
        error = max(float(np.max(np.abs(result['weights'][i].numpy()-refs[i].weights))) for i in range(2))
        print(count, gap, error, result['projected_residual'].max().item())
```
