# Method

DIVERGE classifies image-text pairs by comparing each modality with learned class prototypes. It uses evidence from the pair to adjust distances in a designated modality for each example. The classifier then recomputes the fused decision from the adjusted distances.

## Prototype geometry

Let $z_m$ be the normalized representation of modality $m \in \{t,v\}$, $u_{m,i}$ its normalized metric directions, and $\mu_{m,c,k}$ prototype $k$ of class $c$. The geometry uses a positive low-rank metric with an isotropic floor.

$$
M_m(w_m) = \frac{d}{r}\sum_{i=1}^{r} w_{m,i} u_{m,i}u_{m,i}^{\top}+\epsilon I,
\qquad w_{m,i}\geq 0,\quad \epsilon>0.
$$

The squared distance to each prototype is affine in $w_m$. With $w_m=w_m^0+\delta_m$, the anchor logits are $a_m^0+J_m\delta_m$. The readout aggregates the anchor scores within each class by log-sum-exp, then sums the class logits across modalities. The model uses width 256, metric rank 16 and three prototypes per class in the registered V2.5 study. [Model configuration](../config/diverge_v2_phase_b_compact_mirage_news.yaml)

## Evidence and constrained updates

The local head estimates class evidence $p_m$ and within-class prototype responsibilities. A directed transfer gate uses donor reliability and estimated transfer utility to compute recipient class evidence $q_m$. The recipient constructs its anchor target from $q_m$ and its local conditional prototype distribution $\bar h_m(k\mid c)$.

$$
T_{m,c,k}=q_{m,c}\,\bar h_m(k\mid c).
$$

For the prototype-resolved objective, the solver fits the anchor distribution to this target with proximal regularization.

$$
\min_{\delta\in\mathcal C_R}
\sum_m \left[\omega_m\,\mathrm{CE}\bigl(T_m,\mathrm{softmax}(a_m^0+J_m\delta_m)\bigr)
+ \frac{\lambda_m}{2}\|\delta_m\|_2^2\right].
$$

The feasible set $\mathcal C_R$ applies the original per-coordinate trust bounds and fixes $\delta_m=0$ for modalities outside the designated recipient set $R$. The V2.5 PR branch uses vision as recipient and ten projected solver steps. It evaluates the exact prototype readout at the resulting metric weights. The inner objective is convex with frozen targets and geometry. The finite-step solver returns an approximate solution. [Solver and objective](../src/diverge_v2/geometry.py) · [Recipient constraint](../src/diverge_direction/model.py)

The anchor loss separates into class-marginal cross-entropy and a class-weighted within-class prototype term. The affine-class control isolates the objective on a comparable metric update. Evidence-only reads out the calibrated class evidence. Scalar and metric-gate controls provide direct logit and feed-forward metric changes, respectively. [Policy definitions](../src/diverge/model.py)

## Selective correction

Selective correction evaluates a decision policy on the vision-recipient PR checkpoints. The available actions are the calibrated evidence readout and geometric correction at one-half or full displacement. Every positive PR action uses the same ten-step solver budget. Affine, scalar and metric-gate controls use the same policy family and action levels. [Study settings](../config/study.yaml)

For each action, the policy regresses an evidence-relative utility target on features available before the solve. The target gives credit for an incorrect-to-correct transition and penalizes a correct-to-incorrect transition. The policy selects the highest-scoring correction above a development-selected cutoff. The evidence readout covers the remaining examples.

The pilot fits readout calibration, utility and cutoff on separate content/source groups. The cutoff selection uses a **98.00%** preservation target on its development panel. The held-out audit measures realized correction, harm, preservation and coverage. An independent study is the basis for a generalization claim. [Policy implementation](../src/diverge/correction.py)
