# Task 3: geometry identification and relation risks

Task 5 follow-up: the required controlled modes, including an active
parameter-count-matched conditional gate, are now implemented and synthetically
checked; see [ABLATIONS.md](ABLATIONS.md). Empirical paired-seed and intervention
comparisons remain unmeasured, so the risks below are not resolved by this code.

Audit date: 2026-11-17. This document records mathematical limits, a tiny
feasible-metric counterexample, and actual stable-solver interventions. It supplies no benchmark result, causal claim,
prior-art novelty claim, or proof that all trained solutions avoid degeneration.
No encoder, dataset, training epoch, installation or download was used.

## Safe conditional step bound

Write the joint variable as `x=[wT;wV]`, alignment matrix as `A=[QT,-R QV]`,
and the affine residual as `A x+c`. Let `GT,GV` contain rival-minus-winner
arithmetic-mean anchor coefficients, with the winner row zero. Conditional on
fixed embeddings, prototypes, relation and baseline selection, the Hessian in
each hinge region is

```text
H = A^T A + lambda I
    + beta/(C-1) blockdiag(GT^T ST GT, GV^T SV GV),
```

where each diagonal entry of `ST,SV` is zero or one for selection/hinge activity.
Consequently, for nonnegative lambda and beta,

```text
L <= ||A||_F^2 + lambda
     + beta/(C-1) (||GT||_F^2 + ||GV||_F^2)
```

is a valid conservative gradient-Lipschitz bound over all hinge regions. The
block term can be tightened to the maximum of the two modality bounds. A step
`alpha=min(configured_max_step,safety/L)`, `0<safety<=1`, gives projected-gradient
descent in exact arithmetic; finite FP32 steps still need residual/finite checks.
Positive lambda makes the conditional objective strongly convex, but a finite
unroll is not a proof that its unique minimizer has been reached.

If L is recomputed from trainable model outputs, keep the bound/step attached
when validating derivatives of the actual forward map by finite differences.
Detaching alpha deliberately drops its parameter derivatives and produces a
surrogate derivative. Frobenius-squared bounds avoid eigenvector derivatives;
winner changes, selection thresholds, box faces and a capped-step transition
still introduce boundaries where ordinary derivatives need not exist.

## Mean-margin preservation does not preserve the softmin decision

Preservation operates on arithmetic-mean prototype distances. Classification
operates on softmin distances. This difference is substantive: preserving even
an improved, selected mean margin does not guarantee the same classifier winner.

The following actual feasible geometry was generated with the repository's
normalized prototypes/bases and a box-feasible weight change. It is a capacity
counterexample, **not a claim that the optimizer chose these weights**.

Configuration: batch=2, d=16, classes=2, K=2, rank=8, seed=14, default epsilon,
temperature, trust radius and preservation settings. Row 1 produced:

| Quantity | Baseline | Feasible adapted weights |
|---|---|---|
| Class-0 anchors | `[1.0374242,3.3838298]` | `[0.8454428,3.6028607]` |
| Class-1 anchors | `[2.4451663,0.8967157]` | `[1.9370476,0.8999811]` |
| Class softmin distances | `[1.0374242,0.8967108]` | `[0.8454428,0.8998322]` |
| Softmin winning class | 1 | 0 |
| Selected preservation indicator | 1 | 1 |
| Preservation penalty at adapted weights | — | 0 |

The mean winner remains class 1 and its margin improves from approximately
0.5397 to 0.8056. The feasible weight change has maximum absolute magnitude
0.45000005, equal to radius 0.45 within FP32 rounding. The softmin classifier
nevertheless flips to class 0. Therefore preservation is a label-free proxy on
one geometry summary, not a classifier-correctness or decision-stability oracle.

Exact executed command, from the repository root in PowerShell:

```powershell
@'
import sys
sys.path.insert(0,'src')
import torch,yaml
from torch.nn import functional as F
from bmrga.models.geometry import BMRGAGeometry
p=yaml.safe_load(open('config/mirage_news.yaml',encoding='utf8'))['geometry']
torch.set_num_threads(1)
torch.manual_seed(14)
m=BMRGAGeometry(16,2,2,8,p)
z=F.normalize(torch.randn(2,16),dim=-1)
q,b=m._anchors(z,m.prototypes_t,m.basis_t)
w0=F.softplus(m.raw_base_t)+.05
signs=torch.where(torch.randn(2,8)>=0,1.,-1.)
w=w0[None]+p['trust_radius']*signs
d0=torch.einsum('bar,r->ba',q,w0)+b
d=torch.einsum('bar,br->ba',q,w)+b
t=p['prototype_softmin_temperature']
c0=-t*torch.logsumexp(-d0.reshape(2,2,2)/t,-1)
c=-t*torch.logsumexp(-d.reshape(2,2,2)/t,-1)
_,pen,selected=m._margin_grad(q,b,w,w0)
print('base anchors',d0[1].detach().tolist())
print('adapt anchors',d[1].detach().tolist())
print('base softmin',c0[1].detach().tolist(),'adapt',c[1].detach().tolist())
print('selected',selected[1].item(),'penalty',pen[1].item())
assert selected[1] == 1 and pen[1] == 0
assert c0[1].argmin() != c[1].argmin()
assert (w-w0).abs().max() <= p['trust_radius']+1e-6
'@ | python -B -
```

The counterexample was located by a bounded seed search over tiny synthetic
geometries (seeds 0..14); the displayed seed reproduces it directly. No samples
were selected from validation or test data.

## What a ranking change establishes

A class/anchor ranking flip cannot be explained by a positive uniform scaling
of all that modality's scores, or a positive affine transform shared by classes.
It demonstrates that admissible metric changes can affect ordering. It does
not establish that a trained network usually makes meaningful changes or that
its observed gain exceeds a matched conditional-gating baseline.

For two classes, observable classifier behavior is still only the single logit
margin `logit1-logit0`. Any binary output can be represented by a suitable scalar
score function. A winner flip rules out only positive scaling of a fixed margin;
it does not rule out an additive conditional bias, signed scaling, or a general
conditional gating model. K>1 and anchor-order changes do not solve that
identification problem by themselves.

The shipped binary setting also has a=C*K=6 anchors and r=16 weights per
modality. Its linear distance map Q therefore has nullspace dimension at least
10. Anchor distances alone cannot identify all metric weights. Positive
proximal regularization can select a unique conditional optimum, but this is
not a proof of data-identifiable or causally meaningful geometry.

Even rank-r parameterization can collapse: if all normalized basis columns equal
u, then

```text
M = (d/r) (sum_j w_j) u u^T + epsilon I.
```

The r learned weights then supply only one dynamic scalar. Orthogonal
initialization is not a constraint keeping learned columns independent.
Weight deltas alone therefore cannot establish nontrivial metric adaptation.
Inspect basis singular values, nonproportional metric changes, anchor/class
rank changes and intervention effects under matched conditions.

## The bounded relation can still transmit classifier information

For a=C*K anchors and per-entry scale s, tanh bounds imply

```text
||R-I||_2 <= ||R-I||_F <= a*s,
||b||_2 <= sqrt(a)*s.
```

They do not imply a dimension-independent spectral bound s, orthogonality,
positive definiteness or invertibility of R. None of those properties is needed
for convexity of the fixed-parameter conditional alignment objective.

Within an unconstrained/no-hinge active region, hold R and the anchor matrices
fixed and write `c0=aT-R aV`. The conditional optimizer is

```text
x* = (A^T A + lambda I)^-1 [lambda*x0 - A^T(c0-b)],
dx*/db = (A^T A + lambda I)^-1 A^T.
```

The derivative is generally nonzero. Hence a relation MLP trained by outer
classification loss can communicate a class signal through the geometric
optimizer while respecting relation and trust bounds. A direct logit head is
not required for this pathway. Bounds/regularization restrict its amplitude;
arbitrarily small changes can still flip a near-tied classifier. The model has
no proven rule excluding such a shortcut.

For a clean bidirectionality intervention, hold R=I and b=0 and keep the step cap
below both samples' safe bounds. Then cross-modality effects cannot be explained
solely by the relation MLP or by a changed adaptive step size. Required scientific
checks still include no-relation/no-adaptation/independent adaptation, matched
conditional gating, corrupted/permuted modalities, and parameter/compute control.
Those experimental comparisons and any novelty conclusion remain unverified.

## Additional controls required for scientific interpretation

Base weights use softplus and are positive but not upper bounded. The trust
radius is absolute: as a learned base weight grows, its allowed relative change
shrinks like `rho/w0`. A nonzero absolute weight delta can coexist with nearly
static relative geometry. Inspect relative metric changes as well as absolute
weight deltas.

Changing C or K also changes alignment-vector length, the unnormalized alignment
sum, and relation-network parameter count. Keeping lambda/beta fixed therefore
does not automatically make these ablations equivalent in loss balance or
capacity. The current objective is preserved; these factors must be recorded
when interpreting future experiments.

The zero-initialized relation output layer deliberately makes its first hidden
layer's gradient zero on the first backward pass. Output-layer gradients can
then move it away from zero and permit subsequent hidden-layer learning. An
all-nonzero-parameter-gradient diagnostic should explicitly use a nonsaturated,
nonzero relation output-layer initialization in its synthetic test, rather than
mistake the intended initial zero gradient for a broken autograd path. This
diagnostic initialization is not a production architecture change.

## Actual stable-solver ranking witness

The completed production Lipschitz-step solver was exercised with seed 21,
batch=2, d=16, C=2, K=2, rank=8 and the current default ten steps. R was exactly
identity and b exactly zero, so no learned relation output supplied the change.

Row 1 text logits changed from `[-2.9170787,-2.4200826]` to
`[-2.3464885,-2.4582846]`: the text-class winner flipped 1 -> 0. The text anchor
and class ranking-change fractions were both 0.5 across the two examples. The
joint classifier did **not** flip in this witness (joint-change fraction 0).

Reconstructing M0 and M for the same row, the best positive scalar fit
`s=<M,M0>/||M0||F²` was 0.91404098 and
`||M-s M0||F/||M||F` was **0.15495895**. This establishes nonproportional metric
change, not just positive modality-score scaling or relative modality fusion.
Both examples had zero measured constraint violation. Steps remained 0.012
and their Lipschitz bounds were 14.0557976 and 19.0436401.

Executed reproduction command:

```powershell
@'
import sys
sys.path.insert(0,'src')
import torch,yaml
from torch.nn import functional as F
from bmrga.models.geometry import BMRGAGeometry
p=yaml.safe_load(open('config/mirage_news.yaml',encoding='utf8'))['geometry']
torch.set_num_threads(1);torch.manual_seed(21)
m=BMRGAGeometry(16,2,2,8,p)
t=torch.randn(2,16);v=torch.randn(2,16)
with torch.no_grad():
    out=m(t,v,return_solver_state=True)
    state=out['solver_state'];problem=state['problem']
    base=state['base_text_logits'];adapt=out['text_logits']
    assert base[1].argmax()!=adapt[1].argmax()
    assert torch.allclose(problem['relation'],torch.eye(4).expand(2,-1,-1))
    assert torch.count_nonzero(problem['bias'])==0
    u=F.normalize(m.basis_t,dim=0)
    w0=problem['base'][1,:8];w=out['weights_t'][1]
    M0=2*(u*w0)@u.T+p['metric_epsilon']*torch.eye(16)
    M=2*(u*w)@u.T+p['metric_epsilon']*torch.eye(16)
    scale=(M*M0).sum()/M0.square().sum()
    residual=(M-scale*M0).norm()/M.norm()
    assert residual>.001
    print('base text',base.tolist(),'adapt text',adapt.tolist())
    print('step',state['step_size'].tolist(),'L',state['lipschitz_bound'].tolist())
    print('nonproportional metric residual',residual.item(),'best scalar',scale.item())
    print('constraint violation',state['constraint_violation'].tolist())
'@ | python -B -
```

This is a synthetic capacity witness; its K/rank/dim settings are explicitly
smaller than the shipped experiment. It does not establish the frequency,
usefulness or learned causal meaning of rank changes on real data.

## Actual bounded relation-bias decision control

An engineered near-tie demonstrates the relation pathway on the new stable
solver. Seed 0, the same tiny geometry dimensions and default ten steps were
used. The first two random text candidates for row 1 had opposite joint margin
signs. Twenty-four bisections of that text segment produced a zero joint margin
at FP32 resolution. This is a synthetic input construction, not data selection
or supervised training.

Final text/image tensors, prototypes, bases and R=I were then held fixed. The
derivative of that row's `logit1-logit0` with respect to the four raw relation
bias entries was:

```text
[0.0022049902,-0.0088731935,-0.0020438675,-0.0006847219]
```

Opposite raw-bias interventions `+/-atanh(0.9)*sign(gradient)` produce bounded
actual biases `+/-[0.09,-0.09,-0.09,-0.09]`, strictly inside scale 0.1. The joint
margins became **+0.01241255** and **-0.01243782**, giving opposite class
decisions. Both constraint violations were zero and both steps stayed 0.012.
Thus the changed step size, embeddings and metric parameters cannot explain
the intervention: the allowed relation bias controls this near-tied decision
through the optimizer.

Executed command:

```powershell
@'
import sys
sys.path.insert(0,'src')
import torch,yaml
from bmrga.models.geometry import BMRGAGeometry
p=yaml.safe_load(open('config/mirage_news.yaml',encoding='utf8'))['geometry']
torch.set_num_threads(1);torch.manual_seed(0)
m=BMRGAGeometry(16,2,2,8,p)
t=torch.randn(2,16);v=torch.randn(2,16)
low=high=None
with torch.no_grad():
    for j in range(32):
        candidate=torch.randn(16);t[1]=candidate
        score=m(t,v)['logits'][1];margin=(score[1]-score[0]).item()
        if margin<0 and low is None:low=candidate.clone()
        if margin>0 and high is None:high=candidate.clone()
        if low is not None and high is not None:break
    assert low is not None and high is not None
    for _ in range(24):
        middle=(low+high)/2;t[1]=middle
        score=m(t,v)['logits'][1];margin=(score[1]-score[0]).item()
        if margin<0:low=middle
        else:high=middle
    t[1]=(low+high)/2
original=m(t,v)
margin=original['logits'][1,1]-original['logits'][1,0]
grad=torch.autograd.grad(margin,m.relation[-1].bias)[0][-4:]
with torch.no_grad():
    m.relation[-1].bias[-4:].copy_(torch.atanh(torch.tensor(.9))*grad.sign())
    plus=m(t,v,return_solver_state=True)
    m.relation[-1].bias[-4:].neg_()
    minus=m(t,v,return_solver_state=True)
pm=(plus['logits'][1,1]-plus['logits'][1,0]).item()
mm=(minus['logits'][1,1]-minus['logits'][1,0]).item()
assert pm*mm<0
assert plus['solver_state']['problem']['bias'].abs().max()<p['relational_scale']
assert torch.equal(plus['solver_state']['step_size'],minus['solver_state']['step_size'])
print('near-tie base',margin.item(),'plus',pm,'minus',mm)
print('raw bias gradient',grad.tolist())
print('constraints',plus['solver_state']['constraint_violation'].tolist(),
                    minus['solver_state']['constraint_violation'].tolist())
'@ | python -B -
```

The intervention changes a constant relation-bias parameter, not a trained
conditional classifier. It establishes a local controllable route that a
feature-conditioned relation network could use. It does **not** prove arbitrary
global classifier expressiveness or show that a trained benchmark model takes
this shortcut. The matched ablations and modality interventions remain required.
