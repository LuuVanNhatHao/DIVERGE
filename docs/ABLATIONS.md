# Mechanistic ablations: implementation and measurement boundary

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

## YAML modes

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

## Matched-parameter conditional gate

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

## Comparison controls and current evidence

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

The supplied 29-run MiRAGeNews summaries and the subsequent 2026-11-21 code audit
are now recorded in [POST_EXPERIMENT_AUDIT.md](POST_EXPERIMENT_AUDIT.md). Full
BMRGA does not outperform static/gating on the reported five-seed OOD means.
This measured result does not change the objective or turn a short PGD unroll
into a converged QP solution.
