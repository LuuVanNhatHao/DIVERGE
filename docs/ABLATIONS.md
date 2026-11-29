# Mechanistic ablations: current controls and evidence boundary

## Active discriminative controls (2026-11-28)

Canonical modes are Full (`bmrga`), `static`, `conditional_gating`, `jde_only`,
`no_car`, `no_preservation`, `independent`, and `displacement_matched_gating`.
Full, static, independent, conditional gating and JDE-only use five seeds; the other
three use seed 42, totaling 28 runs after validation gates. A0 is historical
alignment evidence, not part of the new paired family. Mean/shuffled/uniform JDE,
unit-reliability, one-way and solver interventions use the same fixed checkpoint,
representations/prototypes and threshold. Full/gating heads have 112,004 parameters.
See [the active protocol](DISCRIMINATIVE_PROTOCOL.md) for exact budgets/semantics.
The study descriptions below are retained for the archived alignment framework.

## Current Task 3 study

The canonical [MiRAGeNews](../config/mirage_news.yaml) and
[MM-Health](../config/mm_health.yaml) YAMLs register **25 independently retrained
architectures** through the existing `DualEncoders`, projections, training,
checkpoint selection and evaluation pipeline. Geometric controls retain the
normalized representations, PSD basis metrics, subprototypes and distance-based
class scores. Conventional fusion heads use the same encoder/projection and
supervised-training infrastructure. No graph, GNN, generative LLM or direct
relation-to-logit branch was added.

`experiments.scientific.phase: pilot` is the shipped default: execute the 25
seed-42 trainings first. The immutable design still registers the initial paired
seeds `[7, 13, 42, 44, 46]`, or 125 planned trainings per benchmark. Set
`experiments.scientific.phase: matched` to execute the remaining registered
seeds; verified completed pilot runs are reused. A completed pilot is one
training seed, so five-seed SDs and paired training-seed inference remain
unavailable until the matched cohort completes. `main` and `mechanism` select
the same fine-tuned run catalog rather than duplicate retrainings. Frozen and
alternative encoder regimes use separate registrations and output namespaces.

Run the same `python scripts/run.py config/<dataset>.yaml` entrypoint after
editing the existing YAML. See [EXPERIMENTS.md](EXPERIMENTS.md) for actions,
family enable flags and continuation. A registration or planned configuration is
not an executed experiment. The revised 25-architecture comparisons have **not
been measured locally**. Historical results and checks are labeled separately
below; none become results for the revised mechanism.

## Shared protocol and full mechanism

Within an encoder regime, controls share pinned encoder revisions, 256-dimensional
projections, data membership/preprocessing, up to 12 epochs, effective batch size
32, optimizer/scheduler, validation selection, threshold-search budget and test
definitions. Automatic microbatching and accumulation resolve the effective
batch budget; early stopping can change actual epochs and compute. Record the
resolved configuration, parameter counts, checkpoint/source/data identities and
actual timing rather than infer equal compute from a shared nominal budget.
Each retrained model selects its own checkpoint and binary threshold using
validation only. Checkpoint reuse across architectures is not a retrained
ablation and is rejected by inference/resume configuration validation.

Full uses `model.fusion_mode: bmrga`, `model.geometry_mode: bmrga`, enabled
confidence conditioning, `geometry.preservation_mode: anchor_drift` and
`geometry.relation_mode: learned`. Let `x=concat(w_t,w_v)`, `x0` be the learned
base weights, `A=[Q_t,-R Q_v]`, and `c=o_t-R o_v-b`. Its fixed conditional problem
is

```text
F(x) = 0.5*omega*||A*x+c||^2
       + 0.5*(x-x0)^T*Lambda*(x-x0)
       + 0.5*sum_j gamma_j*relu(h_j-G_j*x)^2,
subject to max(0,x0-rho) <= x <= x0+rho.
```

The coefficients, relation and label-free preservation selections are constructed
once before the inner iterations. They remain differentiable outer-network
outputs but do not change with the optimization variable. Labels enter the outer
supervised objective and retrospective metrics, not construction of the inner
problem. Positive proximal coefficients make this fixed problem strongly convex;
that fact does not make neural training convex or the finite unroll converged.

The production solver is finite projected gradient, with 10 configured steps
and the attached safe Lipschitz step in the shipped YAMLs. It differentiates the
finite algorithm, **not an exact QP optimum**. Feasibility and objective descent
do not establish convergence. See [CORE_SPEC.md](CORE_SPEC.md) for the gradient,
curvature bound, preservation conditions and precision contract.

## The 25 retrained architectures

The following names are the exact keys in `experiments.variants`; unlisted
settings inherit the shared Full configuration. The tables contain 25 distinct
registered names, including Full. They do not imply 25 parameter-matched heads
or 25 independently identifiable mechanisms.

| Variant | Explicit change from Full and implemented meaning |
|---|---|
| `full` | No overrides; coupled bidirectional optimization with confidence-conditioned coefficients and anchor-drift preservation. |
| `symmetric` | `geometry.reliability.enabled: false` and `geometry.preservation_mode: legacy_mean`; scalar coefficients and the earlier mean-distance preservation surrogate. This is a newly retrained control, not an imported historical score. |
| `static` | `model.geometry_mode: static`; learned shared base weights, no sample-dependent metric adaptation and no unused trainable relation module. |
| `independent` | `model.geometry_mode: independent` plus `geometry.reliability.enabled: false`; separate directional objectives using the opposite base weights, with scalar coefficients and the inherited anchor-drift surrogate. |
| `reliability_independent` | `model.geometry_mode: independent`; the same separate objectives with Full's confidence-conditioned coefficients. |
| `text_to_vision` | `model.geometry_mode: text_to_vision`; freeze text metric weights exactly at their learned base and optimize visual weights. Text conditions visual geometry. |
| `image_to_text` | `model.geometry_mode: image_to_text`; freeze visual metric weights exactly at their learned base and optimize text weights. |
| `reliability_one_way` | `model.geometry_mode: reliability_one_way`; freeze the modality with greater base confidence and optimize the other. Equal confidences freeze both. |
| `no_preservation` | `model.geometry_mode: no_preservation`; set both effective preservation coefficients to zero after confidence-coefficient construction. |
| `legacy_preservation` | `geometry.preservation_mode: legacy_mean`; retain Full's confidence rules but replace anchor drift with mean-distance margin preservation. |
| `no_relation` | `model.geometry_mode: no_relation`; `R=I`, `b=0`, with no learned relation parameters. Alignment and both optimization directions remain active. |
| `no_alignment` | `geometry.relation_mode: disabled`; remove the alignment objective and learned relation module. Remaining proximal/preservation terms are minimized at the feasible base. |

`model.geometry_mode: no_joint` is also supported, but is not a separate entry in
the 25-architecture registry. Removing alignment leaves nonnegative proximal and
preservation terms. The base is feasible and has zero preservation loss under
both supported surrogates, so it attains their minimum. Thus `no_joint` and
`static` give identical logits with the same common parameters; `no_alignment`
also reduces to the base under this objective. These names must not be presented
as distinct empirical adaptation mechanisms merely because they have different
labels or optimization diagnostics.

For an independent control, write `A_t=Q_t`, `A_v=-R Q_v`, with the same `c`.
Its alignment contribution is

```text
0.5*omega*||A_t*w_t + A_v*w_v0 + c||^2
+ 0.5*omega*||A_t*w_t0 + A_v*w_v + c||^2.
```

Each modality's proximal and preservation terms is counted once. The Hessian
cross block is zero; the joint objective generally has a nonzero cross block.
Opposite **base** features, the relation and outer gradients remain
differentiable and cross-modal. Independent refers to adapted optimization
variables, not independent inputs or the removal of all cross-modal learning.
All optimizing controls retain the configured iteration budget, and direction
controls fix an entire box block exactly rather than dropping its gradients
after optimization.

### Confidence-conditioned coefficient controls

For each modality, the proxy `q_m=1-H(softmax(base_logits_m/T_m))/log(C)` is
computed from base unimodal class scores. `J` is Jensen-Shannon divergence
normalized by `log(2)`. These are uncalibrated confidence/disagreement proxies,
not probabilities of correctness. Declared temperatures default to 1; test
targets do not fit them. With the corresponding switch enabled,

```text
rho_proxy,m = rho_min + (rho_max-rho_min)*(1-q_m)
lambda_proxy,m = lambda_min + proximal_alpha*q_m
beta_proxy,m = beta_min + preservation_gamma*q_m
omega_proxy = (omega_min+(1-omega_min)*max(q_t,q_v))*(1-q_t*q_v*J).
```

`geometry.reliability.strength: s` interpolates each rule with its scalar
reference: `rho=(1-s)*trust_radius+s*rho_proxy`, and analogously for proximal and
preservation coefficients; `omega=(1-s)+s*omega_proxy`. A disabled individual
switch already uses its scalar reference. The five registered removals isolate
the declared switches while leaving the other Full settings in place:

| Variant | Exact override and effective reference |
|---|---|
| `no_reliability` | `geometry.reliability.enabled: false`; scalar trust/proximal/preservation coefficients and `omega=1`, retaining anchor-drift preservation. |
| `symmetric_trust` | `geometry.reliability.asymmetric_trust_regions: false`; both trust radii use `geometry.trust_radius`. |
| `fixed_proximal` | `geometry.reliability.reliability_proximal: false`; both proximal coefficients use `geometry.proximal_strength`. |
| `fixed_preservation` | `geometry.reliability.reliability_preservation: false`; both preservation coefficients use `geometry.preservation_strength`. |
| `unweighted_alignment` | `geometry.reliability.reliability_alignment: false`; alignment weight is 1, while learned alignment remains. |

Anchor drift selects a modality from its actual positive base softmin
top-versus-runner-up margin and penalizes per-anchor drift beyond
`drift_budget_fraction * base_margin`. The shipped fraction is 0.45. Its
winner-preservation bound is conditional on actual drift obeying the budget; a
finite squared-hinge penalty is not a hard margin constraint. Preserving each
unimodal winner does not guarantee the fused decision or a saved binary
threshold decision is preserved.

### Solver-free conditional gates

| Variant | Exact override and interpretation |
|---|---|
| `conditional_gating` | `model.geometry_mode: conditional_gating`; train a bounded conditional metric gate with the same active trainable geometry-head count as Full, without inner optimization. |
| `displacement_matched_gating` | The same gate plus `geometry.calibrate_displacement: true`; fit its inference displacement scale on validation against the selected Full reference of the same seed and encoder regime. |

For dimension `d`, rank `r`, anchors `A=C*K` and `h=floor(d/2)`, Full's relation
and both gates use the same MLP topology `2d -> h -> (A^2+A)`, with GELU. A fixed
dense cosine mixing matrix `S` of shape `[A^2+A,2r]` has normalized columns and
uses every nonlinear output feature. The current `bounded_affine`
parameterization computes

```text
features = MLP(concat(text,vision))
delta = concat(rho_t repeated r times,rho_v repeated r times)*tanh(features@S)
x_gate = project_box(x0+delta).
```

The gate is not an anchor relation or a QP solution. Common metric parameters
number `2Ad+2dr+2r`, and each MLP has `(2d+1)h+(h+1)(A^2+A)` parameters; neither
gate uses unused trainable padding. At shipped `d=256,C=2,K=3,r=16`, both Full
and gate geometry heads contain 82,378 trainable parameters; static has 11,296.
Full's relation output has zero final initialization; current gate YAMLs
explicitly use `gate_output_init_std: 0.01`. The optional `legacy` gate retains
an additional feature `tanh`; do not substitute that historical
parameterization for the current one.

For displacement matching, the suite binds
`training.displacement_matching.reference_run` to `full__seed_<same seed>`.
Before each candidate epoch's validation threshold/checkpoint selection, a
declared grid fits mean absolute metric-weight displacement against retained
Full **validation** evidence. No test inputs, labels or predictive scores enter
the displacement matching loss. The reference must match dataset membership,
preprocessing, encoder regime, seed, source and shared selection/training
protocol, with checkpoint/evidence hashes verified. The selected scale is
persisted in the checkpoint, affects validation/deployed inference and is not
fed into the next epoch's training objective. An out-of-tolerance fit is applied
and recorded as unsuccessful matching, never silently labeled a matched
control. Validation fitting does not guarantee displacement matching on test.

In the shipped configuration, `relation_regularizer` penalizes relation/bias
deviations for Full and actual projected metric displacement for gating. The
optional explicit `regularization_space: metric_displacement` changes that
choice; it is not the shipped default. The penalty-space and initialization
differences limit attributing a result solely to the solver. Parameter matching
does not establish equal FLOPs, latency, expressiveness or optimization
difficulty.

Non-optimizing heads report `optimization_ran=0` and do not report solver
stationarity or convergence as an achieved result. A gate's requested
solver-state objective is `reference_only`. Changing `solver_steps` does not
turn a gate or static head into an optimizer.

### Conventional supervised controls

These six registered variants set `model.fusion_mode` and retrain their actual
heads through the common pipeline:

| Variant | Implemented classifier |
|---|---|
| `text_only` | `text_only`; linear classifier on normalized projected text features. |
| `image_only` | `image_only`; linear classifier on normalized projected image features. |
| `late_fusion` | `late_fusion`; average the logits of separate text/image linear classifiers trained jointly. |
| `concat_mlp` | `concat_mlp`; MLP on concatenated normalized projected features. |
| `cross_attention` | `cross_attention`; reciprocal pooled queries attend to the opposite encoder's full projected token sequence, with text-padding masking, followed by the fusion MLP. |
| `capacity_matched_mlp` | `concat_mlp` with `model.fusion_hidden_dim` resolved from actual module counts to minimize the absolute head-count mismatch to Full. |

Capacity matching excludes common projections and encoders and records the
actual mismatch; the nearest positive integer hidden width need not yield exact
equality. This is a separately trained MLP, not copied Concat-MLP scores. Missing
unimodal classifiers, confidence scores and geometric diagnostics remain
explicitly unavailable for conventional controls rather than being fabricated.

## Fixed-checkpoint interventions are a separate experiment

The `interventions` family reevaluates one selected Full checkpoint, reusing
encoded features for paired conditions. It does not retrain a head or load the
separately trained controls above. All conditions lock the checkpoint's saved
validation threshold; no intervention refits it. The `fixed_head_state` guard
snapshots head parameters, buffers, module structure and plain configuration
state, rejects mutations and restores the original state. Overrides are forward
arguments, not persistent changes to the model. These checks bind the comparison
to the frozen predictor; they do not require a condition to change predictions.

| Intervention | Change on the same Full checkpoint |
|---|---|
| `full` | Original forward and inference policy. |
| `disable_adaptation` | Use the learned base metrics; exactly zero inference steps. |
| `disable_preservation` | Zero the effective preservation coefficients and recompute the safe bound. |
| `identity_relation` | Replace both relation components with `R=I,b=0`, retaining alignment. |
| `bias_only` | Set `R=I`, retain the learned conditional bias. |
| `linear_only` | Retain the learned conditional matrix, set `b=0`. |
| `text_side_only` | Adapt text only; freeze visual weights at base (`image_to_text` forward route). |
| `vision_side_only` | Adapt vision only; freeze text weights at base (`text_to_vision` forward route). |
| `mean_relation` | Substitute checkpoint-bound mean `R,b` fitted on validation inputs without labels. |
| `shuffled_relation` | Substitute another sample's `R,b` using a deterministic whole-split, nonself ID derangement, independent of batching and labels. |
| `equal_budgets` | Replace the two trust radii with their per-sample arithmetic mean; preserve the pair's total radius and keep the other confidence rules. |
| `disable_alignment` | Remove the alignment term, retaining the base-feasible proximal/preservation objective. |
| `displacement_matched_preservation` | Remove preservation, then validation-fit a projected displacement scale against Full on this same checkpoint; freeze that scale for test. |

`equal_budgets` is distinct from the retrained `symmetric_trust` control: the
latter uses the configured scalar trust radius. Likewise,
`displacement_matched_preservation` is a same-checkpoint preservation
intervention, whereas `displacement_matched_gating` is an independently trained
solver-free architecture. The preservation match records its same-checkpoint
hashes, validation fingerprint, fixed threshold and mismatch status. A failed
matching tolerance remains explicit.

The separate `solver` family varies inference budgets
`[0,5,10,20,30,50,100]` on the same Full checkpoint and saved threshold. Its
NumPy-FP64/SciPy numerical reference reports actual convergence, stationarity,
feasibility, objective and elapsed time; it is **not an exact QP solver**.
Reference objective-gap claims require the declared stationarity criterion.
Adaptive stopping is a distinct inference-only policy, disabled in the shipped
YAMLs, with executed iterations reported. Neither inference sweep changes the
training budget or establishes that the original short unroll converges.

## Reporting and interpretation

Paired comparisons require the same seed and encoder regime, declared shared
protocol, actual input membership and attributable selected checkpoints.
Registration hashes and comparison IDs do not themselves prove semantic label
validity, split independence, equal runtime or absence of leakage. Synthetic
forward/backward, feasibility and mathematical checks are implementation
evidence, not benchmark comparisons. No local revised-study accuracy/F1,
confidence interval, robustness gain, negative-transfer reduction or superiority
claim follows from them.

The canonical registrations declare prior historical test exposure and no
independent confirmatory set. Five additional registered training seeds
`[101,211,307,401,503]` can strengthen seed-level estimates for Full and the
primary contrasts; they do not make a previously inspected test set untouched.
Report pilot/matched/confirmatory completeness and failed matching explicitly.
See [STATUS.md](STATUS.md) for executed verification and remaining empirical
work, and [RELIABILITY_GEOMETRY.md](RELIABILITY_GEOMETRY.md) for mechanism limits.

## Historical implementation and evidence (2026-11-17 to 2026-11-21)

**The remainder of this document is the preserved historical record.** Its
unqualified references to the original/default objective, YAML settings, gate
initialization, test counts and evidence apply to that earlier scalar-coefficient,
mean-distance-preservation implementation, not to the current Task 3 redesign.
The current `symmetric` entry is a newly retrained scalar/legacy-surrogate
control in the revised protocol; it is not an import or relabeling of old Full
results. Preserve the archived YAMLs and historical run identities.

**2026-11-19 update:** the controls below are now executable as independent
matched-seed suites, with five additional fusion/backbone baselines. Use
[EXPERIMENTS.md](EXPERIMENTS.md) for main/mechanism/solver/sensitivity plans and
[RESEARCH_UPDATE.md](RESEARCH_UPDATE.md) for the document-to-code map. Current
YAMLs use automatic microbatches with an effective batch of 32; fixed batch16
notes below describe the earlier implementation. Benchmark scores remain
unmeasured by this update.

Task 5, 2026-11-17. All controls use the existing DualEncoders, projections,
normalized embeddings, PSD basis metrics, subprototypes, class-distance scoring,
supervised loss and common training/evaluation entrypoints. The default `bmrga`
objective and state-dict parameter keys are preserved. No graph, GNN or LLM was
added. These are implemented controls, not measured benchmark comparisons.

### Legacy YAML modes

Set `model.geometry_mode` in either existing dataset YAML. Use a distinct
`project.run_name` for each mode and seed. Keep every other scientific setting
and the paired seed unchanged. Train each mode from a fresh run; loading another
mode's checkpoint as an ablation is rejected by inference/resume validation.

| Mode | Effective mechanism |
|---|---|
| `bmrga` | Original coupled, bidirectional constrained objective, with finite unrolled projected gradient. |
| `static` | Trainable shared base metric per modality; no sample-dependent adaptation or learned relational module. |
| `no_joint` | Remove joint anchor alignment, retaining proximal/margin terms. Their exact feasible base optimum equals `static` under this formulation. |
| `text_to_vision` | Fix text metric weights to their learned base and optimize visual weights; text conditions visual geometry. |
| `image_to_text` | Fix visual metric weights to their learned base and optimize text weights. |
| `no_preservation` | Original coupled adaptation with effective beta=0, irrespective of the shared YAML preservation coefficient. |
| `no_relation` | Original coupled alignment with R=identity and b=0; remove the learned relational module. Alignment and bidirectional optimization remain. |
| `independent` | Two separate directional optimizations, each seeing the opposite base metric instead of its adapted iterate. |
| `conditional_gating` | Same-parameter-count trainable conditional metric gate, with no optimization iterations and no learned anchor relation. |

Let A_t=Q_t, A_v=-R Q_v and c=b_t-R b_v-b, following CORE_SPEC notation. With
P_t/P_v the existing label-free squared-hinge preservation terms, the default is

```text
J(w_t,w_v) = .5 ||A_t w_t + A_v w_v + c||²
             + .5 lambda (||w_t-w_t0||² + ||w_v-w_v0||²)
             + P_t(w_t) + P_v(w_v)
```

Every optimizing control keeps the nonnegative trust box and the attached safe
step bound. A single direction fixes one box block exactly at its base. The
independent control instead solves the separable objective

```text
J_ind = .5 ||A_t w_t + A_v w_v0 + c||²
        + .5 ||A_t w_t0 + A_v w_v + c||²
        + .5 lambda (||w_t-w_t0||² + ||w_v-w_v0||²)
        + P_t(w_t) + P_v(w_v)
```

Its Hessian has zero cross block; the original joint alignment generally has a
nonzero cross block. Opposing **base** features remain differentiable. Independent
does not mean the inputs, learned relation or outer supervised gradients cannot
be cross-modal. It means adapted optimization variables are not fed into each
other's iterations. The original full Frobenius curvature bound is also a safe,
possibly conservative bound for these independent blocks. All optimizing modes
retain the same configured iteration budget; none is an exact QP layer.

For `no_joint`, removing alignment leaves nonnegative proximal/preservation
terms. The base is feasible and its hinges are zero because margin tolerance is
nonnegative, so it achieves zero objective. `no_joint` and `static` therefore
give identical logits when initialized with the same common parameters. They
must not be presented as two distinct empirical mechanisms. Both names are
available to make the removal experiment explicit. Static/no-joint do not retain
unused trainable relation parameters.

### Legacy matched-parameter conditional gate

Write d for shared dimension, r for rank, A=C*K for anchors and h=floor(d/2).
Both the BMRGA relation and the gate use the same MLP topology
`2d -> h -> (A²+A)`, with GELU hidden activation and zero final initialization.
The gate interprets all outputs as nonlinear features, not an anchor operator:

```text
f = tanh(MLP(concat(text, vision)))
delta = trust_radius * tanh(f @ S)
w = project_box(concat(w_t0,w_v0) + delta)
```

S is a fixed dense cosine matrix of shape `[A²+A,2r]`, normalized per column;
every feature row contributes. There are no unused trainable padding parameters.
Common prototype/basis/base parameters number `2Ad + 2dr + 2r`; each conditional
MLP has `(2d+1)h + (h+1)(A²+A)` parameters. Thus the active trainable head counts
match exactly for every supported shape. The existing `relation_regularizer`
coefficient regularizes mean squared **actual projected metric displacement**
for gating; BMRGA uses it on relation/bias deviations. This change of penalty
space is explicit and is a limitation of attributing a difference solely to the
solver. Capacity, FLOPs, latency and optimization difficulty are not proven equal.

An actual constructor/count probe at the shipped d256/C2/K3/r16 settings gave
**82,378** trainable geometry-head parameters for both BMRGA and conditional
gating, versus **11,296** for static. This probe did not load encoders or data.

All modes emit the same logits/regularizer/weight interface. Non-optimizing
controls report `optimization_ran=0`, omit projected stationarity/convergence and
step diagnostics, and do not expose a solver gradient/residual as a convergence
claim. Gate solver-state objective values are explicitly `reference_only`;
there is no gate QP solution guarantee.

### Legacy comparison controls and evidence

Both primary YAMLs retain the same encoder revisions, data/split/preprocessing settings,
12 planned epochs, automatic microbatch/accumulation with effective batch size 32,
optimizer/scheduler, validation metric,
threshold grid, early stopping and evaluation definitions. Alter only mode and
run name for each paired seed. The summary records actual total/trainable/head
parameter counts and a `comparison_id`: it excludes mode, output run location,
cache/offline paths and reporting settings, but includes seed, architecture,
data protocol, geometry parameters and training budget. Different declared
budgets/seeds produce different IDs. Actual test byte hashes are recorded
separately. Matching IDs do not prove equal wall time or valid source labels.

Implemented and locally checked:

- All nine modes: two synthetic examples, 2/3/4 classes, rank8, finite
  forward/backward for every trainable parameter and both inputs, feasible boxes.
- Exact static/no-joint equivalence, zero preservation coefficients in
  no-preservation, and identity/no-bias/no-parameters relation removal.
- Both directional freezes and a perturbation response in the moving geometry.
- Zero independent optimization cross block versus a nonzero joint block.
- Exact gate/full parameter counts for C2/3/4, rank8/16; all gate parameter
  tensors receive finite nonzero gradients after a nonzero test initialization.
- Actual BMRGANet routing through a common tiny encoder fixture for full/gate,
  correct optimizer parameter coverage and equal total parameter counts.

The first five-test mathematical run passed in 2.224s. The expanded six-test
ablation suite passed inside the 102-test full regression run documented in
EVALUATION_PROTOCOL. No pretrained encoder, benchmark training or performance
comparison was run. The default coupled gradient/finite-difference/QP-reference
tests still pass unchanged.

At the original implementation stage, the following were unmeasured: paired-seed trained accuracy/F1 differences, confidence
intervals, corruption and counterfactual responses, class-ranking effects after
training, equal-compute alternatives, solver fraction/latency/VRAM, and the
frequency of binary gating or relation bypass. No novelty, causal-evidence,
robustness or superiority claim follows from these implementation checks.

The supplied historical 29-run MiRAGeNews summaries and the subsequent 2026-11-21 code audit
are now recorded in [POST_EXPERIMENT_AUDIT.md](POST_EXPERIMENT_AUDIT.md). Full
BMRGA did not outperform static/gating on those reported five-seed OOD means.
This measured result does not change the objective or turn a short PGD unroll
into a converged QP solution.
