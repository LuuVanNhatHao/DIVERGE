# Read-only geometry audit: 2026-11-16

Historical v0.1 evidence. The subsequent explicit Task 3 request authorized the mathematical implementation and corrected the fixed-step defect without changing the joint objective. Use [CORE_SPEC.md](CORE_SPEC.md) and the permanent mathematical tests for current behavior, settings and outcomes; commands/results below describe the earlier audit rather than a new finite-solver guarantee.

This audit inspected the existing implementation without changing models, the solver,
or either experiment configuration. It does **not** close D1, D2, D3, or any other
completion gate. The real-data D1 gate remains a prerequisite for model changes.
All experiments below used at most two synthetic samples, CPU tensors, no encoders,
no dataset downloads, no training epochs, and no output artifacts. The 10,000-step
calculation is a four-variable numerical optimization check, not model training.

Environment observed: Python 3.10.0, PyTorch 2.8.0+cpu, NumPy 1.26.4,
SciPy 1.15.2; CUDA unavailable. No packages were installed. SciPy was inspected
but is not required by the independent active-set reference below.

## Objective and analytic derivatives

For one example, let `Q_T,Q_V` be the anchor coefficient matrices and `a_T,a_V`
the epsilon-identity offsets returned by `_anchors`. Write

```text
D_T = Q_T w_T + a_T; D_V = Q_V w_V + a_V
e = D_T - R D_V - b
F = 1/2 ||e||² + lambda/2 (||w_T-w_T0||² + ||w_V-w_V0||²)
    + beta/[2(C-1)] sum_{m,c != winner_m} s_m [h_mc-g_mc^T w_m]_+²
```

Here `g_mc` is the arithmetic-mean rival-minus-winner anchor coefficient,
`h_mc = g_mc^T w_m0 - margin_tolerance`, and `s_m` is the baseline separation
selection indicator. The offsets cancel from the preservation slack after the
baseline margin is substituted. Winner and selection use no ground-truth labels.
For fixed embeddings, prototypes, relation outputs, base weights, and selection,
this is convex piecewise quadratic when `lambda,beta >= 0`.

```text
grad_T = Q_T^T e + lambda(w_T-w_T0)
         - beta/(C-1) sum_c s_T g_Tc [h_Tc-g_Tc^T w_T]_+
grad_V = -(R Q_V)^T e + lambda(w_V-w_V0)
         - beta/(C-1) sum_c s_V g_Vc [h_Vc-g_Vc^T w_V]_+
```

These match `geometry.py`'s analytic updates. The text and vision updates share
the same residual and use the previous iterate simultaneously. The objective is
coupled even when `R=I,b=0`; reciprocal conditioning is not dependent on a trained
relation network. Projection enforces the intersection of the trust box with
`w>=1e-4`; the documented mathematical feasible set uses `w>=0`.

The implemented metric is
`M=(d/r) normalize(U) diag(w) normalize(U)^T + epsilon I` because `_anchors`
multiplies squared projections by `d/r`. It is PSD for nonnegative `w` and
positive epsilon. The shorter formula in CORE_SPEC implicitly needs the effective
basis `sqrt(d/r)*normalize(U)` to describe this implementation exactly.

Preservation uses **arithmetic-mean** class distances; final classification uses
soft-min prototype distances. Preserving the first does not guarantee preserving
the second, and a confidently incorrect baseline remains possible. Winner/selection
changes and active projections introduce nondifferentiable boundaries. Gradient
checks below deliberately avoid asserting differentiability at those boundaries.

## Actual numerical results

| Check | Observed outcome |
|---|---|
| `C=2,3,4; K=2,3,4; r=8,16; d=16; batch=2` | All 18 forward/backward cases passed; all parameter gradients present and finite |
| Active preservation penalty, float64 | Analytic versus autograd max error `0.0` |
| Full coupled gradient, central finite differences, float64 | Max error `7.688993886034723e-11` |
| Independent four-variable exact active-set reference | One feasible KKT candidate, objective `0.3439993948983777` |
| 10,000 tiny PG updates versus reference | Objective gap `5.551115123125783e-17`; maximum weight error `9.547918011776346e-15`; projected stationarity `9.103828801926284e-15` |
| Default 10 updates on that reference case | Objective gap `0.1093632567087161`; projected stationarity `0.3712059655426928` |
| End-to-end FP32 input derivative | Finite difference `-0.04616379365324974`; autograd `-0.04613571986556053`; error `2.8073787689208984e-05` |
| Perturb text with vision fixed | Maximum opposite-modality weight change `5.626678466796875e-05` |
| Perturb vision with text fixed | Maximum opposite-modality weight change `0.0003783702850341797` |
| PSD reconstruction | Minimum eigenvalue `0.000999679323285818`, epsilon `0.001`; within `1e-6` tolerance |
| Recorded PG iterates | Nonnegative and inside both trust boxes |

The all-nonzero-gradient check used a tiny random relation output-layer weight
initialization (`std=0.01`) to avoid the expected zero first-layer gradient at the
repository's zero output-layer initialization. This was an in-memory test only.
There is no claim of trained relation behavior or real-data performance.

## Runnable verification commands

Run these PowerShell blocks from the repository root. `python -B -` reads the
diagnostic from stdin and prevents local bytecode caches. These are audit commands,
not new production entrypoints; production continues to take one YAML path.

The shape and active preservation checks were executed as follows:

```powershell
@'
import sys
sys.path.insert(0, 'src')
import torch, yaml
from torch.nn import functional as F
from bmrga.models.geometry import BMRGAGeometry
p = yaml.safe_load(open('config/mirage_news.yaml'))['geometry']
torch.manual_seed(729)
torch.set_num_threads(1)
for c in (2, 3, 4):
    for k in (2, 3, 4):
        for r in (8, 16):
            m = BMRGAGeometry(16, c, k, r, p)
            t = torch.randn(2, 16, requires_grad=True)
            v = torch.randn(2, 16, requires_grad=True)
            out = m(t, v)
            F.cross_entropy(out['logits'], torch.tensor([0, c-1])).backward()
            assert out['logits'].shape == (2, c)
            assert torch.isfinite(out['logits']).all()
            assert all(x.grad is not None and torch.isfinite(x.grad).all()
                       for x in m.parameters())
print('PASS 18 shape configurations and finite gradients')
m = BMRGAGeometry(4, 3, 2, 2, p)
q = torch.rand(2, 6, 2, dtype=torch.float64)
b = torch.rand(2, 6, dtype=torch.float64) * .01
w0 = torch.tensor([1., 1.], dtype=torch.float64)
w = torch.tensor([[.2, 1.8], [1.8, .2]], dtype=torch.float64,
                 requires_grad=True)
m.stability_thresh = 0.
m.margin_tol = 0.
g, penalty, _ = m._margin_grad(q, b, w, w0)
ag = torch.autograd.grad(penalty.sum(), w)[0]
assert torch.allclose(g, ag, atol=1e-13, rtol=1e-12)
print('PASS active preservation derivative; max error', (g-ag).abs().max().item())
'@ | python -B -
```

The independent reference enumerates all hinge active sets and lower/free/upper
box states, solves their linear systems, then checks feasibility, active-set
consistency, and KKT signs. It is a finite-dimensional exact convex QP reference
in the numerical linear-algebra sense, subject to the printed floating-point
tolerances. It is neither an iterative SciPy solve nor a production exact backend.

```powershell
@'
import sys, itertools
sys.path.insert(0, 'src')
import torch, numpy as np, yaml
from bmrga.models.geometry import BMRGAGeometry
p = yaml.safe_load(open('config/mirage_news.yaml'))['geometry']
p = dict(p, margin_stability_threshold=0., margin_tolerance=.01,
         preservation_strength=3.)
torch.manual_seed(901)
torch.set_num_threads(1)
m = BMRGAGeometry(4, 2, 2, 2, p)
qt = torch.rand(1, 4, 2, dtype=torch.float64)
qv = torch.rand(1, 4, 2, dtype=torch.float64)
bt = torch.rand(1, 4, dtype=torch.float64) * .01
bv = torch.rand(1, 4, dtype=torch.float64) * .01
R = torch.eye(4, dtype=torch.float64)[None] + .05 * torch.rand(1, 4, 4, dtype=torch.float64)
bias = torch.rand(1, 4, dtype=torch.float64) * .03
w0 = torch.ones(2, dtype=torch.float64)
x0 = np.ones(4)
A = torch.cat((qt[0], -(R@qv)[0]), 1).numpy()
c = (bt - (R@bv[:, :, None]).squeeze(-1) - bias)[0].numpy()
G, h = [], []
for pos, (q, b) in enumerate(((qt, bt), (qv, bv))):
    qc = q.numpy().reshape(2, 2, 2).mean(1)
    bc = b.numpy().reshape(2, 2).mean(1)
    win = (qc@np.ones(2)+bc).argmin()
    direction = qc[1-win]-qc[win]
    row = np.zeros(4)
    row[pos*2:pos*2+2] = direction
    G.append(row)
    h.append(direction@np.ones(2)-m.margin_tol)
G, h = np.asarray(G), np.asarray(h)
lam, beta = m.lam, m.beta
lo, hi = x0-m.radius, x0+m.radius
def objective(x):
    return (.5*np.sum((A@x+c)**2) + .5*lam*np.sum((x-x0)**2)
            + .5*beta*np.sum(np.maximum(h-G@x, 0)**2))
def gradient(x):
    return A.T@(A@x+c) + lam*(x-x0) - beta*G.T@np.maximum(h-G@x, 0)
x = np.array([.8, 1.2, 1.3, .7])
wt = torch.tensor(x[:2][None], requires_grad=True)
wv = torch.tensor(x[2:][None], requires_grad=True)
residual = ((qt@wt[:, :, None]).squeeze(-1)+bt
            - (R@((qv@wv[:, :, None])+bv[:, :, None])).squeeze(-1)-bias)
gt = ((qt.transpose(1, 2)@residual[:, :, None]).squeeze(-1)
      + lam*(wt-w0)+m._margin_grad(qt, bt, wt, w0)[0])
gv = (-((R@qv).transpose(1, 2)@residual[:, :, None]).squeeze(-1)
      + lam*(wv-w0)+m._margin_grad(qv, bv, wv, w0)[0])
analytic = np.r_[gt.detach().numpy()[0], gv.detach().numpy()[0]]
fd = np.asarray([(objective(x+np.eye(4)[j]*1e-6)-objective(x-np.eye(4)[j]*1e-6))/2e-6
                 for j in range(4)])
assert np.allclose(analytic, fd, atol=1e-8, rtol=1e-8)
print('Gradient finite-difference max error', np.max(np.abs(analytic-fd)))
candidates = []
for active in itertools.product((False, True), repeat=2):
    ga, ha = G[np.asarray(active)], h[np.asarray(active)]
    H = A.T@A + lam*np.eye(4) + beta*ga.T@ga
    f = A.T@c - lam*x0 - beta*ga.T@ha
    for state in itertools.product((-1, 0, 1), repeat=4):
        state = np.asarray(state)
        free, fixed = state == 0, state != 0
        sol = np.zeros(4)
        sol[state == -1] = lo[state == -1]
        sol[state == 1] = hi[state == 1]
        if free.any():
            sol[free] = np.linalg.solve(H[np.ix_(free, free)],
                -f[free]-H[np.ix_(free, fixed)]@sol[fixed])
        if np.any(sol < lo-1e-9) or np.any(sol > hi+1e-9):
            continue
        if any((s < -1e-9 if a else s > 1e-9)
               for s, a in zip(h-G@sol, active)):
            continue
        g = gradient(sol)
        if (np.any(g[state == -1] < -1e-8) or np.any(g[state == 1] > 1e-8)
                or np.any(np.abs(g[free]) > 1e-8)):
            continue
        candidates.append(sol)
assert candidates
exact = min(candidates, key=objective)
L = np.linalg.norm(A, 2)**2 + lam + beta*np.linalg.norm(G, 2)**2
alpha = min(m.step, 1/L)
sol = x0.copy()
for _ in range(10000):
    sol = np.clip(sol-alpha*gradient(sol), lo, hi)
    assert np.all(sol >= lo-1e-12) and np.all(sol <= hi+1e-12)
stationarity = np.max(np.abs(sol-np.clip(sol-gradient(sol), lo, hi)))
assert np.max(np.abs(sol-exact)) < 1e-8 and stationarity < 1e-8
print('Reference objective', objective(exact), 'KKT candidates', len(candidates))
print('PG objective gap', objective(sol)-objective(exact),
      'max weight error', np.max(np.abs(sol-exact)), 'stationarity', stationarity)
sol10 = x0.copy()
for _ in range(m.steps):
    sol10 = np.clip(sol10-m.step*gradient(sol10), lo, hi)
print('Default 10-step objective gap', objective(sol10)-objective(exact),
      'stationarity', np.max(np.abs(sol10-np.clip(sol10-gradient(sol10), lo, hi))))
print('PASS independent reference and analytic gradient checks')
'@ | python -B -
```

The full-module derivative, reciprocal conditioning, PSD, and projection checks
used this command:

```powershell
@'
import sys, types
sys.path.insert(0, 'src')
import torch, yaml
from torch.nn import functional as F
from bmrga.models.geometry import BMRGAGeometry
p = yaml.safe_load(open('config/mirage_news.yaml'))['geometry']
torch.set_num_threads(1)
torch.manual_seed(811)
m = BMRGAGeometry(16, 3, 2, 8, p)
with torch.no_grad():
    m.relation[-1].weight.normal_(0, .01)
t = torch.randn(2, 16, requires_grad=True)
v = torch.randn(2, 16, requires_grad=True)
target = torch.tensor([0, 2])
seen, original = [], m._margin_grad
def capture(self, q, b, w, w0):
    seen.append((w, w0, q, b))
    return original(q, b, w, w0)
m._margin_grad = types.MethodType(capture, m)
def forward(left, right):
    seen.clear()
    out = m(left, right)
    return out, seen[-2][0].detach().clone(), seen[-1][0].detach().clone()
out, wt, wv = forward(t, v)
loss = F.cross_entropy(out['logits'], target)+out['relation_regularizer']
loss.backward()
assert all(x.grad is not None and torch.isfinite(x.grad).all()
           and x.grad.norm() > 0 for x in m.parameters())
step = .002
with torch.no_grad():
    tp, tm = t.clone(), t.clone()
    tp[0, 2] += step
    tm[0, 2] -= step
    op, _, _ = forward(tp, v)
    om, _, _ = forward(tm, v)
    lp = F.cross_entropy(op['logits'], target)+op['relation_regularizer']
    lm = F.cross_entropy(om['logits'], target)+om['relation_regularizer']
    fd, ag = ((lp-lm)/(2*step)).item(), t.grad[0, 2].item()
    assert abs(fd-ag) < 5e-5
    print('Outer derivative', fd, ag, 'absolute error', abs(fd-ag))
    _, _, wv2 = forward(tp, v)
    vp = v.clone()
    vp[0, 2] += .02
    _, wt2, _ = forward(t, vp)
    assert (wv2-wv).abs().max() > 0 and (wt2-wt).abs().max() > 0
    print('Text->vision', float((wv2-wv).abs().max()),
          'vision->text', float((wt2-wt).abs().max()))
    for w, base, q, b in seen:
        assert torch.all(w >= 0)
        assert torch.all(w >= base-m.radius-1e-6)
        assert torch.all(w <= base+m.radius+1e-6)
    min_eigenvalue = float('inf')
    for w, basis in ((wt, m.basis_t), (wv, m.basis_v)):
        u = F.normalize(basis, dim=0)*(m.dim/m.rank)**.5
        matrix = torch.einsum('dr,br,er->bde', u, w, u)+m.eps*torch.eye(m.dim)
        min_eigenvalue = min(min_eigenvalue, float(torch.linalg.eigvalsh(matrix).min()))
    assert min_eigenvalue >= m.eps-1e-6
    print('Minimum PSD eigenvalue', min_eigenvalue, 'epsilon', m.eps)
print('PASS full-module derivative, conditioning, PSD and recorded iterate bounds')
'@ | python -B -
```

## Reproduced fixed-step instability: unresolved critical D3 issue

Finite updates should not be described as an accurate optimum. More strongly,
the configured fixed step is not safe for every valid learned geometry. A legal
case with aligned unit-normalized basis columns produced the following objective
sequence (initial state followed by 10 updates):

```text
2281.7622, 179.2084, 11852.5127, 179.2084, 11852.5127,
179.2084, 11852.5127, 179.2084, 11852.5127, 179.2084, 11852.5127
```

The following exact command reproduced it. This deliberately degenerate geometry
is a numerical counterexample, not an observed benchmark failure.

```powershell
@'
import sys, types, math
sys.path.insert(0, 'src')
import torch, yaml
from bmrga.models.geometry import BMRGAGeometry
p = yaml.safe_load(open('config/mirage_news.yaml'))['geometry']
torch.set_num_threads(1)
m = BMRGAGeometry(16, 2, 2, 8, p)
with torch.no_grad():
    m.basis_t.zero_()
    m.basis_t[0, :] = 1
    m.basis_v.copy_(m.basis_t)
    m.prototypes_t.zero_()
    m.prototypes_t[:, :, 0] = -1
    m.prototypes_v.zero_()
    m.prototypes_v[:, :, 0] = 1-math.sqrt(2)
    m.prototypes_v[:, :, 1] = math.sqrt(1-(1-math.sqrt(2))**2)
t = torch.zeros(1, 16)
t[:, 0] = 1
v = t.clone()
history, original = [], m._margin_grad
def capture(self, q, b, w, w0):
    history.append((q.detach(), b.detach(), w.detach().clone(), w0.detach()))
    return original(q, b, w, w0)
m._margin_grad = types.MethodType(capture, m)
m(t, v)
def objective(left, right):
    q1, b1, w1, base1 = left
    q2, b2, w2, base2 = right
    residual = ((q1@w1[:, :, None]).squeeze(-1)+b1
                -(q2@w2[:, :, None]).squeeze(-1)-b2)
    return float(.5*residual.square().sum()
        + .5*m.lam*((w1-base1).square().sum()+(w2-base2).square().sum()))
values = [objective(history[i], history[i+1]) for i in range(0, len(history), 2)]
print('Fixed-step objective sequence', values)
assert values[-1] > values[0]
print('CONFIRMED: fixed-step solver can oscillate; D3 remains open')
'@ | python -B -
```

In this example the alignment Hessian has largest eigenvalue about `2561.0012`,
while the configured step is `0.012`. A sufficient descent bound for a projected
gradient update on this convex smooth objective is `step <= 1/L`, where a
conservative bound is
`L <= ||[Q_T,-R Q_V]||_2² + lambda + beta/(C-1)*(||G_T||_2²+||G_V||_2²)`.
An implementation change after D1 should provide a configurable safe step or
backtracking and expose projected stationarity/objective diagnostics. Feasibility
alone does not demonstrate solver accuracy or convergence.

Other unresolved points: constructor/config validation does not yet reject every
nonfinite or negative convexity parameter; an unsupported directly supplied mode
falls through to static behavior; only `bmrga`/`static` are implemented; K=1 is
not supported for the suggested diagnostic ablation. Relation bounds are
entrywise (`|R-I|<=relational_scale`), not a dimension-independent spectral bound.
The relation head can still encode classification information. Multiple anchors,
reciprocal conditioning, and PSD constraints do not establish identifiability,
novelty, causal alignment, or improved binary classification performance.

No real pretrained encoder backward, GPU AMP, benchmark training, corruption
study, mechanistic ablation suite, or prior-art comparison was verified here.
No exact backend was added, and no gate or empirical claim is marked complete.
