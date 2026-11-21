# Reliability-aware BMRGA geometry

This specification describes the core redesign requested on 21 November 2026.
It is an experimentally falsifiable mechanism, not a claim of improved benchmark
performance. Data preparation, pretrained encoders, classifier dimensions and
validation-only selection remain the existing infrastructure.

## Metric foundation and base classifier

For modality m and normalized representation z, prototypes mu and column-normalized
basis U, the metric and anchor distances are

```text
M_m(w) = (d/r) U_m diag(w) U_m^T + epsilon I,
Q_m[j,i] = (d/r) (U_m[:,i]^T (z_m-mu_m[j]))^2,
o_m[j] = epsilon ||z_m-mu_m[j]||^2,
D_m(w) = Q_m w + o_m.
```

Weights are nonnegative and epsilon is positive, hence the full metric is
positive definite in exact arithmetic. Learned basis columns are normalized,
**not constrained to remain orthogonal**; rank collapse is possible. Base weights
are `softplus(raw_base)+base_weight_offset`. The actual class score is
`tau*logsumexp(-D[c,:]/tau)`, and joint logits add text and vision scores.

## Confidence proxies and conditional coefficients

`models/reliability.py` computes temperature-softmax probabilities, normalized
predictive entropy H/log(C), confidence q=1-H/log(C), top-two probability/raw-logit
gaps, total-variation disagreement and natural-log Jensen-Shannon divergence.
Normalized JS divides by log(2), so it lies in [0,1]. Stable log-domain formulas
avoid adding pseudo-mass; epsilon is a numerical range-check tolerance. These
scores are **uncalibrated confidence proxies, not correctness probabilities**.
Temperatures are YAML constants; no test labels fit them.

For each modality, independently switchable YAML rules give

```text
rho_m    = rho_min + (rho_max-rho_min)*(1-q_m),
lambda_m = lambda_min + proximal_alpha*q_m,
beta_m   = beta_min + preservation_gamma*q_m,
omega    = (omega_min+(1-omega_min)*max(q_t,q_v))
           *(1-q_t*q_v*normalized_JS).
```

Bounds are `lower=max(w0-rho,0)`, `upper=w0+rho`. Thus increased confidence reduces
the allowed displacement and increases proximal/preservation strength under this
hypothesis. Neither modality is hard-coded as reliable. Confident contradictory
predictions reduce alignment, but a confidently wrong modality remains a risk.
The four switches separately control trust, proximal, preservation and alignment
weighting. Disabling a switch uses the original corresponding scalar value.
Disabling the global confidence-conditioning switch leaves all four coefficients fixed; it does
not automatically replace anchor-drift preservation with the legacy surrogate.

All coefficients are computed **once before the inner iterations** from base
predictions, independent of optimized w. Their dependence on the outer network
remains differentiable. This is conditional optimization, not a detached
reliability oracle. Learning confidence can itself become a shortcut and needs
the declared ablations.

## Classifier-consistent convex preservation

Let b be the base softmin winner and `m0=l0[b]-max_c!=b l0[c]`. Select a modality
only when m0 is positive and meets the configured stability threshold. Set
`epsilon_margin=drift_budget_fraction*m0`, with fraction in [0,0.5).
For `drift=Q*(w-w0)`, the new penalty is

```text
0.5*beta_m*selected_m*sum_j relu(abs(drift_j)-epsilon_margin)^2.
```

It is convex in w. In `relu(h-Gw)` form, its two row sets are

```text
G_positive = -Q, h_positive = -Q*w0-epsilon_margin,
G_negative =  Q, h_negative =  Q*w0-epsilon_margin.
```

The positive/negative violations cannot both be positive for a nonnegative
budget, so the stacked squared hinges equal the absolute-drift penalty. Their
block embedding supplies P=4*C*K rows across the two modalities. The legacy
mean-distance formulation remains available as `preservation_mode: legacy_mean`.

The softmin score obeys `abs(delta_logit_c)<=max_k abs(delta_D[c,k])`.
Consequently, **if** every anchor drift actually respects the selected budget,
each class score changes by less than m0/2 and the modality's unique argmax is
preserved. A finite soft penalty does not enforce this condition exactly.
The code separately records surrogate violations, actual base-winner margins,
margin changes and decision flips. Preserving each unimodal winner does not
guarantee preservation of the summed classifier, especially for conflicting
modality winners.

Binary argmax preservation concerns threshold 0.5. A validation-selected threshold
t instead shifts the boundary by log(t/(1-t)); this is reported by separate
threshold-aware evaluation diagnostics/certificates. Labels enter retrospective
correctness metrics only, never preservation selection or the solver.

## Joint objective, derivative and strong convexity

Keep bounded `R=I+s*tanh(R_raw)` and `b=s*tanh(b_raw)`. With
`A=[Q_t,-R*Q_v]`, `c=o_t-R*o_v-b`, concatenate the base weights, bounds and
positive modality proximal coefficients into vectors. The implemented objective is

```text
F(w) = 0.5*omega*||A*w+c||^2
       +0.5*sum_i lambda_i*(w_i-w0_i)^2
       +0.5*sum_j gamma_j*relu(h_j-G_j*w)^2,

grad F = omega*A^T*(A*w+c) + lambda*(w-w0)
         -G^T*(gamma*relu(h-G*w)).
```

Revised coefficients satisfy omega>=0, gamma>=0 and every lambda_i>0. In any
active-hinge region the Hessian is
`omega*A^T*A+diag(lambda)+G_active^T*diag(gamma_active)*G_active`.
It is bounded below by `min(lambda)*I`, proving conditional strong convexity and
a unique constrained minimizer on the feasible box. The full neural-network
training problem remains nonconvex, with selection/projection boundaries.

An identity relation retains alignment: R=I,b=0. Disabling alignment removes its
objective contribution entirely. Since the feasible base has zero proximal and
preservation loss, with positive proximal coefficients the no-alignment optimum
is exactly the base metric; it is mathematically static. Single-direction
controls fix the opposite modality's box at its base. Independent adaptation
uses the other modality's base rather than its adapted iterate. Revised curvature
is recomputed after objective-changing ablations.

## Fixed-budget training, adaptive inference and reference

The valid smoothness bound is

```text
L_bound = omega*||A||_F^2 + max(lambda)
          +sum_j gamma_j*||G_j||_2^2,
step = min(requested_step, safety/max(L_bound,lipschitz_floor)),
w_next = clamp(w-step*grad, lower, upper).
```

The bound follows from the spectral norm triangle inequality and nonnegative
weighted rank-one terms. With safety<=1 and this bound, the projected step is a
descent step for the fixed conditional problem. The step remains attached to
autograd, including parameter-dependent coefficients. Training unrolls a fixed
number of iterations without ordinary trace storage. Every iterate remains
feasible. The stationarity measure is `||w-clamp(w-grad,lower,upper)||_infinity`.
Finite feasible descent is not evidence that ten iterations converge.

Canonical settings use a requested cap of 1.0, still bounded by 0.9/L; archived
symmetric settings retain cap 0.012. Inference supports explicit zero and the
configured 5/10/20/30/50/100-step sweeps. Optional adaptive inference freezes each
converged sample, stops when all are converged or its maximum budget is reached,
and records actual counts/stopping mode. It is rejected during gradient-enabled
training and cannot be combined with an explicit fixed budget. It is disabled by
default. Changing deployed inference rules requires validation selection under
the revised rule; it cannot be retrofitted using test scores.

All geometry runs inside disabled autocast with explicit FP32 inputs; low-level
helpers retain FP64 support for verification. This follows the
[PyTorch autocast subregion contract](https://docs.pytorch.org/docs/stable/amp.html).
`utils/optimization.py` independently expresses the weighted objective/gradient
in NumPy FP64 and uses SciPy L-BFGS-B. Its optimizer success flag is insufficient:
feasibility and the independently recomputed projected residual determine
convergence. Function-change and projected-gradient stopping are different
[SciPy criteria](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html).
Reference coefficients originate in the actual conditional problem; casting
reference weights back to FP32 can slightly change residuals/objective gaps.
It is a numerical verification reference, not an exact QP or training layer.

## Outer supervision, outputs and compatibility

The default outer loss remains adapted CE plus the existing relation regularizer.
Optional eta_base/eta_modality in YAML add base joint and both base unimodal CEs.
Both default to zero and have separate experiment controls. Weighted accumulation
uses the same class-weight denominator for every CE branch. Validation/test loss
retains the historical classification-only definition, including enabled auxiliary
terms; relation regularization is a separate training quantity. Batch calibration
includes enabled branches. Added supervision does not prove solver utility.

Geometry outputs include adapted/base joint and unimodal logits, adaptive/base
weights, confidence proxies, regularizer and scalar diagnostics. Solver state and
per-sample diagnostics are opt-in. Conventional heads expose the same keys with
genuine available scores and explicit None for inapplicable metric/reliability
values; no unused trainable classifier is added to fabricate missing branches.

The solver-free conditional gate retains the matched parameter count. Revised
settings use a single bounded affine metric modulation, configured nonzero output
initialization and the same reliability budgets. This allows nonstatic behavior;
it does not force learned adaptation or make gating a geometric solver.

Omitted new fields reproduce the archived scalar/mean-margin path and preserve
parameter names/shapes. Two complete configurations under `config/archive/`
record the exact symmetric base configuration from commit 429c0d6. Original
paths are retained for attributable historical continuation and remain protected
by normal no-overwrite checks; select fresh YAML output paths for a separate
reproduction. The historical controller points to this archive rather than the
new canonical geometry. Current YAMLs also contain a legacy_symmetric ablation. Weight loading can
remain strict; epoch-boundary resume still requires the recorded source/runtime
identity and is never silently authorized across changed algorithms. Existing
result files, checkpoints and official splits are not relabeled or overwritten.

The current canonical suites use fresh `reliability/main` destinations. They
declare 26 variants / 42 runs per benchmark, including independent confidence,
surrogate, alignment and auxiliary-supervision controls. Full/static/independent/
gating retain five paired seeds; additional controls use seed 42. No full-scale
training is performed by local verification. Sensitivity grids vary effective
rho_max/beta_min/preservation_gamma/lambda_min/proximal_alpha/drift-fraction and
temperature parameters, rather than bypassed legacy scalars. Exact commands/results and remaining
CPU/GPU/data limitations are recorded in STATUS and the verification logs.
