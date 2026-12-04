# DIVERGE v2 mathematical and numerical contract

Authority: `DIVERGE_V2_MAJOR_UPDATE.md` (SHA256
`effb47e99d6db456cb2e18cf915a13c2d332c99b266b0a21d914605bbe6d155a`).
Implementation: `src/diverge_v2`. This document describes implemented equations,
not measured benchmark superiority. Historical v1 lives unchanged in `src/bmrga`.

## 1. Representations, shapes and exact metric readout

For batch N, modalities m in {text, vision}, C classes, K prototypes/class and
rank r, projected representations z have shape [N,d], prototypes [C,K,d], basis
U [d,r], base weights w0 [N,r], distances [N,A] with A=CK. Production starts at
d=256, C=2, K=3, r=16. K=1 and C=3/4 are supported mathematical limits, not newly
validated datasets. Both encoders and projections use the unchanged v1 adapters.

Normalize z/prototypes along d and each basis column. Define

\[
M_m(w)={d\over r}\widehat U_m\operatorname{diag}(w)\widehat U_m^T+\epsilon I,
\quad w_m^0=\operatorname{softplus}(\theta_m)+b,\quad \epsilon,b>0.
\]

For prototype a=(c,k), v=z-pi, set Q_ar=(d/r)(v^T Uhat_:r)^2 and
o_a=epsilon ||v||². Then D_a(w)=Q_a w+o_a **exactly**, not a Taylor approximation.
For nonnegative w, M is SPD with minimum eigenvalue at least epsilon. Basis
normalization does not require orthogonality after learning; rank can collapse.

\[
a_a(w)=-D_a(w)/\tau,\quad
\ell_c(w)=\tau\log\sum_k\exp(a_{ck}(w)).
\]

The anchor distribution is pi=softmax over CK scores. Its class marginal is
softmax(ell/tau), **not softmax(ell)** unless tau=1. The final classifier uses
softmax(ell_text+ell_vision), with its independently development-selected binary
decision threshold. `geometry.py` reuses v1's exact `_anchors` and `_class_logits`
primitives; its own initializer supports K=1 and preserves paired initialization
order. No generative, graph or language-model evidence stage is introduced.

## 2. Recipient-owned evidence and a train-only teacher

`evidence.local_features` concatenates only a recipient's normalized embedding,
own base logits/probabilities, own anchor distances, entropy and probability
margin. Its dimension is d+2C+CK+2. `LocalEvidence` has one hidden layer and class
e [N,C] / conditional-anchor b [N,C,K] readouts. It cannot see a donor.

\[
p_m=\operatorname{softmax}(e_m/T_m),\quad
h_{m,c}=\operatorname{softmax}_k(b_{m,c}/T_h).
\]

Class temperatures T_m are initially 1, then fitted on calibration A. T_h=1
initially. The local class CE uses e/T_m, so supervision and inference p agree;
the local-only evidence classifier sums these calibrated local class logits.

On **fit-role** data only, a clean view of the same example produces

\[
h^{teacher}_{m}(k\mid y)=\operatorname{softmax}_k
             (-D^{clean}_{m,yk}(w_m^0)/\tau_{teacher}).
\]

Teacher evaluation is no-grad and deterministic; all prior module modes and
Python/NumPy/PyTorch/CUDA RNG states are restored. Labels select the true class
only in the loss. They never select a test prototype or donor. Teacher entropy,
effective usage and class support are exported from a bounded fit-role audit.
Brightness/blur student views retain the same ID/group/label. Label preservation
under mild photometric changes is an explicit assumption, not a medical or
semantic guarantee. Text perturbation is identity in the initial protocol.

## 3. Correctness is distinct from directed utility

CAR estimates P(base modality argmax correct | local observables), using a local
MLP and binary cross entropy. These targets concern argmax correctness, not the
tuned final decision rule. The utility head for recipient m receives detached
recipient/donor local features, p_m/p_n, calibrated r_m/r_n and JS disagreement.
Two distinct heads represent vision-to-text and text-to-vision utility.

For held-out reliability-fit role R, freeze the base/local snapshot and define

\[
p^{mix}_m=(1-g_{ref})p_m+g_{ref}p_n,\quad g_{ref}=0.5,
\]
\[
U_{n\to m}=\operatorname{clip}_{[-5,5]}
  [\log p^{mix}_m(y)-\log p_m(y)].
\]

Probabilities have a fixed numerical floor. Fit predicted signed U with Huber
loss (delta=1), separately from CAR and main CE. This is **evidence-level proxy
utility**, not ground-truth usefulness of a geometry update.

For every selected snapshot: (1) fit CAR on R, (2) fit positive-slope Platt CAR
and local temperatures on calibration A, (3) fit utility on R using those frozen
A-calibrated observables, (4) fit bounded affine utility calibration on B. A and
B are group-disjoint. Utility calibration minimizes bounded linear least squares
with SciPy BVLS; its objective is unchanged from affine squared-error fitting.
These calibrators are evaluated on development/test, never their fit subset.
Single correctness class, inadequate support/variance, or optimizer failure
produces explicit unqualified status and a documented fallback, not a learned
constant. Confidence and standardized linear-probe correctness baselines fit on
R, calibrate on A and are read-only at evaluation.

## 4. Directed class transfer, recipient-specific anchor targets

\[
g_{n\to m}=g_{max}r_n[\tanh(u_{n\to m}/s_u)]_+,
\quad g_{max}=0.5,\ s_u=1,
\]
\[
q_m=(1-g_{n\to m})p_m+g_{n\to m}p_n,
\quad \bar h_{m,c}=(1-\alpha_h)\operatorname{sg}(H^0_{m,c})+\alpha_h h_{m,c},
\quad T_{m,ck}=q_{m,c}\bar h_{m,ck}.
\]

H0 is the recipient's base conditional anchor distribution; alpha_h=0.5 starts
the development recipe. Unsupported classes use H0, based only on fit-role
class counts (initial minimum=10). No shared prototype-index semantics between
modalities is assumed. T sums to 1 and its class marginal is q.

CAR/utility predictions and thus gates are stopped in main fitting. A direction
needs a present donor, qualified donor CAR, qualified local probability
calibrators and its qualified utility estimator. Missing/unqualified directions
have gate 0 with explicit flags. Positive utility can enable a direction;
negative utility cannot expand it. Local p/h remain attached to the outer graph.

Control modes include no transfer, fixed g=0.5, directed transfer, constant or
entropy/shuffled reliability, and seeded label-blind donor shuffling within a
prespecified split. Inference labels do not enter any of these operations.

## 5. Principal prototype-resolved DGO

Set delta=w-w0, J=-Q/tau, a0=-D(w0)/tau. The feasible box is

\[
\max(-w_m^0,-\rho_m)\leq\delta_m\leq\rho_m.
\]

The exact implemented inner objective in `geometry.objective_gradient` is

\[
F(\delta)=\sum_m\left\{\omega_m\operatorname{CE}
 [T_m,\operatorname{softmax}(a_m^0+J_m\delta_m)]
 +{\lambda_m\over2}\|\delta_m\|^2\right\}
 +{\gamma\over2}\|B_t\delta_t-B_v\delta_v\|^2.
\]

Initial principal: gamma=0, omega_m=lambda_m=1, rho_m=0.45. The recipients are
independent in their inner variables but their **targets** can depend on donor
class evidence. Joint batched code is retained. There is no quartic preservation
or additive free classifier in the principal path. Its final logits are exactly
the sum of prototype readouts at the solved feasible weights.

For H_m(k|c;delta)=softmax_k(a_m), the identity

\[
\operatorname{CE}(T_m,\pi_m)=
\operatorname{CE}(q_m,\operatorname{softmax}(\ell_m/\tau))+
\sum_cq_{m,c}\operatorname{CE}(\bar h_{m,c},H_m(k\mid c;\delta))
\]

is verified numerically. Thus fixed class evidence q can still change the task
gradient/solution when h changes. This establishes a mechanism beyond the
binary affine class-only rank-one task; it does not prove generalization or
that a scalar representation of binary predictions is impossible.

## 6. Derivatives and conditional guarantees

During each inner solve T,Q,o,w0,bounds,lambda,omega,gamma,B are fixed functions
of the outer input/parameters, with no dependence on the independent inner
variable delta. The exact task-plus-proximal gradient is

\[
\nabla_m F=\omega_mJ_m^T(\pi_m-T_m)+\lambda_m\delta_m
 +s_m\gamma B_m^T(B_t\delta_t-B_v\delta_v),
\quad s_t=1,\ s_v=-1.
\]

Task Hessian H_m=omega_m J_m^T[diag(pi_m)-pi_m pi_m^T]J_m is PSD, and has rank
at most min(r,CK-1), possibly greater than one for binary C. Coupling adds
gamma [B_t,-B_v]^T[B_t,-B_v], also PSD. Positive lambda_min makes F strongly
convex with modulus at least lambda_min. The nonempty compact box contains
zero; a unique constrained minimizer exists. These statements apply to the
frozen inner problem, not neural training or classification accuracy.

A safe Lipschitz bound is

\[
L\leq\max_m\{\lambda_m+\omega_m\|J_m\|_F^2/2\}
       +\gamma(\|B_t\|_F^2+\|B_v\|_F^2).
\]

The factor 1/2 bounds the softmax covariance spectral norm. Tests independently
compare analytic derivatives, autograd Hessians and NumPy finite differences;
they verify the strong-convexity/Lipschitz bounds away from active-set kinks.

## 7. Optional nested extensions

B is the recipient's centered C-by-r Jacobian of ell/tau at base, divided by a
positive Frobenius-norm floor. It coordinates first-order class-score changes,
not same-index anchors. Conditional gamma is

\[
\gamma_{max}\sqrt{g_{v\to t}g_{t\to v}}
 [1-\operatorname{JS}(p_t,p_v)/\log2].
\]

The agreement factor is clipped to [0,1]. Screening gamma_max starts at 0.25;
1.0/constant coupling require explicitly registered trials. Zero gamma/gates
recovers independent optimization. Optional radius and cost are

\[
\rho_m=\rho_{min}+(\rho_{max}-\rho_{min})g_{n\to m}(1-r_m),
\quad\lambda_m=\lambda_{min}+(\lambda_{max}-\lambda_{min})r_m.
\]

Initial ranges are [0.10,0.45] and [0.5,2]. No donor means no donor-supported
radius expansion. Inadequately calibrated auxiliaries disable the extension,
use fixed budgets, and produce explicit unqualified-extension status. Radius,
cost, coupling, equal-development-average constants and shuffled reliability
are separated controls; none is mandatory for the final selected method.

## 8. Affine class control and nonconvex exact class diagnostic

The convex class-only control uses q and affine class logits
logsumexp_k(a0)+J_class delta, where J_class=d(ell/tau)/dw. Bounds/proximal/coupling
match the selected candidate. Its binary task Hessian has rank at most one.

The **exact** class-only objective replaces these logits by
logsumexp_k(a0+J delta). It is not generally convex. Its task Hessian is

\[
J^T\left[\operatorname{Cov}(\pi)-
 \operatorname{blockdiag}_c\{q_c\operatorname{Cov}(H_c)\}\right]J.
\]

The negative within-class term can dominate even with the configured proximal
cost. A test constructs negative total curvature. This diagnostic uses
backtracking and three deterministic FP64 starts; stationary references are
never labeled global optima. Cross-objective gaps are not computed. Frozen
sample anchor/affine/exact-class reference results have distinct scope tags.

## 9. Numerical solver and approximation limits

The production solver is unrolled projected gradient, initially 10 steps in
FP32 under disabled head autocast. It is **not an exact QP solver**. Safe fixed
steps use eta=0.9/L. Backtracking permits bounded growth/contraction and checks
projected sufficient decrease per sample, with an explicitly configured
floating-point roundoff allowance. Exhaustion raises; it never reports success.
Accept/reject booleans are detached while iterates, Q/prototypes, base weights,
local heads, and feasible-bound derivatives retain the intended outer graph.

The common stationarity residual is

\[
R_\eta=\|\delta-\Pi_{box}(\delta-\eta\nabla F)\|/\eta,\quad\eta=1.
\]

Export objective traces, steps, gradient norms, minimum steps, backtracks,
stalls, residual, convergence flag, hard violations and head-only latency. A
max-step termination is not convergence. Adaptive stopping is optional and
prospective; no hidden budget change occurs. Zero steps/radius returns exact
base readout. Projection permits w=0 because epsilon I still ensures SPD.

`reference.py` independently implements objective/gradient in NumPy FP64 and
uses SciPy L-BFGS-B. Library status and KKT qualification are separate. Require
R_eta/max(1,||delta||)<=1e-7 and box violation<=1e-8. Store signed objective gaps;
meaningful negative gaps trigger investigation, not clamping. High-budget tiny
PGD references use 2,500 steps to test convergence; this is numerical testing,
not a production hyperparameter or training optimizer update. Default 10-step
outputs need not satisfy the high-budget gap criterion.

## 10. Outer losses and ownership

For sample i, let weighted CE be class_weight[y_i] times ordinary CE. A gradient
accumulation window divides the sum of sample numerators by the sum of these
weights (N if weights are absent), including the final short window. Per sample:

- Base: CE(base)+0.25 sum_m CE(base_m).
- Evidence: 0.5 sum_m CE(y,p_m)+0.25 sum_m CE(teacher_m(.|y),h_m(.|y)).
- Joint: CE(final)+0.5 CE(base)+0.25 sum_m CE(base_m), plus the same local class
  and anchor terms above.
- Optional nonharm: eta_u [CE(final)-stopgrad CE(base)]_+, initially eta_u=0.

These coefficients are **per modality**, not an extra average over modalities.
The closed-form weighted-loss test checks reductions. Auxiliary CAR BCE and
utility Huber are each a mean over examples and directions, fit by separate
optimizers; they never enter main CE. Calibration fits are numerical optimizers
with frozen snapshots, not main neural updates.

Base trains encoders/projection/geometry. Evidence freezes them and trains local
class/anchor heads. Joint trains base/local modules through the unrolled solve;
CAR/utility/calibration remain frozen in that pass. After evidence/joint epochs,
refit authorized auxiliaries and evaluate/save the **assembled** snapshot. Main
parameter hashes bind calibration records. A structural detach audit deliberately
enables estimator parameter gradients and confirms main CE gives them none.

## 11. Strong controls and scientific interpretation

Static retains common supervision/modules but skips adaptation. Evidence-only
uses calibrated local logits. Direct-logit uses the same functional observables
and a learned centered C-vector correction, with native scale 1 during training.
Metric-gate predicts a bounded delta from those observables and projects it;
it uses exact geometry readout and no iterative solver. Bias/scalar controls
fit only on fit-role frozen representations. Counts include actual functional
parameters; there is no inactive padding to manufacture parity.

Post-training matching uses clean/stress development groups jointly: one scale
for direct logits; two declared modality scales for gates. Target summaries
include centered logit L2, per-modality weight/anchor displacement and quantiles.
Minimax relative errors use a 10% tolerance and a separate 1e-8 absolute floor.
All criteria must pass for a matched claim. Infeasible matches remain visible.
Frozen development scales are applied on test; OOD equality is descriptive only.
Dose-adjusted q/h interventions scale **scores after geometry**, are explicitly
labeled score-space controls and never described as changed actual geometry.

Uniform/shuffled final anchor targets preserve q and the gate. Factorial rows
separate static/adaptation training and disabled/enabled inference; running the
solver on a static-trained model is labeled a train/test mismatch. Thresholds
are fixed within checkpoint; cross-checkpoint threshold differences are exposed.

## 12. Evidence and unresolved assumptions

Tests and actual errors/gaps are in `docs/verification/diverge_v2_tests.json` and
its full command log. The fixed-q numerical example changes a qualified exact
prototype ranking from class 1 to class 0, under identical class evidence. It
is a constructed mechanism check, not a benchmark result. K=1, duplicated
anchors, zero radius, within-class permutations, rank 8/16 and C=2/3/4 are tested.

No theorem establishes empirical utility of learned anchor targets, utility
proxy calibration on unseen generators, coupling, dynamic bounds or inference
adaptation. Those hypotheses require the registered controlled experiments.
Source grouping is incomplete where authoritative article IDs are unavailable;
near-duplicate coverage is explicitly bounded and is not proof of leak freedom.
Real pretrained/CUDA/AMP/Blackwell execution remains a separate deployment gate.
