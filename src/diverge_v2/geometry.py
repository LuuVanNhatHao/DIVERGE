"""Convex anchor-CE geometry, exact readout and differentiable projected solves.

Targets and coefficients are constant with respect to the inner variable, but
remain attached to the outer neural graph. No class/evidence score is added to
the principal classifier. The optional exact-class objective is NONCONVEX.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from bmrga.models.metric import PrototypeMetric


def finite(name, *values):
    if not torch.stack([torch.isfinite(value).all() for value in values]).all():
        raise FloatingPointError('Nonfinite v2 ' + name)


class PrototypeGeometry(nn.Module):
    """Reuse v1 distance/readout primitives, including the meaningful K=1 limit."""

    _anchors = PrototypeMetric._anchors
    _class_logits = PrototypeMetric._class_logits
    _expand_base = staticmethod(PrototypeMetric._expand_base)

    def __init__(self, dim, classes, prototypes, rank, settings):
        super().__init__()
        if not (dim >= 2 and 2 <= classes <= 4 and 1 <= prototypes <= 16 and 1 <= rank <= dim):
            raise ValueError('Invalid v2 prototype geometry dimensions')
        self.dim, self.classes, self.k, self.rank = dim, classes, prototypes, rank
        self.anchors = classes * prototypes
        self.temperature = float(settings['temperature'])
        self.eps = float(settings['metric_epsilon'])
        self.base_offset = float(settings['base_weight_offset'])
        if min(self.temperature, self.eps, self.base_offset) <= 0:
            raise ValueError('Temperature, epsilon and base offset must be positive')
        # Same base initialization order as v1 for paired fresh comparisons.
        self.prototypes_t=nn.Parameter(torch.randn(classes,prototypes,dim)*settings['prototype_init_std'])
        self.prototypes_v=nn.Parameter(torch.randn(classes,prototypes,dim)*settings['prototype_init_std'])
        self.basis_t=nn.Parameter(torch.empty(dim,rank));self.basis_v=nn.Parameter(torch.empty(dim,rank))
        nn.init.orthogonal_(self.basis_t);nn.init.orthogonal_(self.basis_v)
        self.raw_base_t=nn.Parameter(torch.full((rank,),float(settings['base_weight_init'])))
        self.raw_base_v=nn.Parameter(torch.full((rank,),float(settings['base_weight_init'])))

    def coefficients(self, text, vision):
        result = []
        for suffix, z in (('t', text), ('v', vision)):
            z = F.normalize(z, dim=-1)
            q, offset = self._anchors(z, getattr(self, 'prototypes_' + suffix), getattr(self, 'basis_' + suffix))
            base = self._expand_base(F.softplus(getattr(self, 'raw_base_' + suffix)) + self.base_offset, len(z))
            distances = torch.einsum('bar,br->ba', q, base) + offset
            a0 = -distances / self.temperature
            logits = self._class_logits(distances)
            h0 = a0.reshape(len(z), self.classes, self.k).softmax(-1)
            # d(ell/tau)/dw = sum_k H0_k (-Q_k/tau).
            class_j = ((-q / self.temperature).reshape(len(z), self.classes, self.k, self.rank)
                       * h0.unsqueeze(-1)).sum(2)
            result.append({'q': q, 'offset': offset, 'base': base, 'a0': a0,
                'jacobian': -q / self.temperature, 'logits': logits, 'h0': h0,
                'class_jacobian': class_j})
        return result

    def readout(self, coefficients, delta):
        scores = []
        for m, item in enumerate(coefficients):
            weights = item['base'] + delta[:, m]
            distances = torch.einsum('bar,br->ba', item['q'], weights) + item['offset']
            scores.append(self._class_logits(distances))
        return scores


def make_problem(coefficients, targets, omega, lam, radius, gamma, *, objective='anchor', normalization_floor=1e-8, exact_target_mass=False):
    if objective not in ('anchor', 'affine_class', 'exact_class'):
        raise ValueError('Unknown prototype objective')
    base = torch.stack([item['base'] for item in coefficients], 1)
    lower = torch.maximum(-base, -radius[..., None].expand_as(base))
    upper = radius[..., None].expand_as(base)
    maps = []
    for item in coefficients:
        centered = item['class_jacobian'] - item['class_jacobian'].mean(1, keepdim=True)
        maps.append(centered / centered.square().sum((1, 2), keepdim=True).sqrt().clamp_min(normalization_floor))
    problem = {'a0': torch.stack([x['a0'] for x in coefficients], 1),
        'j': torch.stack([x['jacobian'] for x in coefficients], 1), 'targets': targets,
        'base': base, 'lower': lower, 'upper': upper, 'omega': omega, 'lam': lam,
        'gamma': gamma, 'maps': torch.stack(maps, 1), 'objective': objective,
        'classes': coefficients[0]['logits'].shape[-1],
        'class_base': torch.stack([x['logits'] for x in coefficients], 1),
        'class_j': torch.stack([x['class_jacobian'] for x in coefficients], 1),
        'exact_target_mass':bool(exact_target_mass)}
    if (lam <= 0).any() or (omega < 0).any() or (gamma < 0).any() or (radius < 0).any():
        raise ValueError('Require positive proximal costs and nonnegative weights/radii')
    if not torch.allclose(targets.sum(-1), torch.ones_like(targets[..., 0]), atol=1e-6):
        raise ValueError('Anchor targets must be normalized')
    if (targets < 0).any():raise ValueError('Negative anchor target')
    if (lower > 0).any() or (upper < 0).any():raise ValueError('Trust box must contain zero')
    finite('problem', *[problem[k] for k in ('a0','j','targets','base','lower','upper','omega','lam','gamma','maps','class_j')])
    return problem


def project(delta, problem):
    return torch.maximum(torch.minimum(delta, problem['upper']), problem['lower'])


def objective_gradient(problem, delta):
    """Independent inner-variable derivative; no autograd.grad in production."""
    a = problem['a0'] + torch.einsum('bmar,bmr->bma', problem['j'], delta)
    target = problem['targets'];classes = problem['classes']
    batch, modalities, anchors = a.shape
    conditional = a.reshape(batch, modalities, classes, anchors // classes)
    q = target.reshape_as(conditional).sum(-1)
    # Phase B explicitly versions this precision repair. Historical default
    # behavior stays available for pinned Phase A replay, never silently resumed.
    mass=target.sum(-1,keepdim=True) if problem.get('exact_target_mass',False) else torch.ones_like(target[...,:1])
    if problem['objective'] == 'anchor':
        task = -(target * a.log_softmax(-1)).sum(-1)
        gradient = torch.einsum('bmar,bma->bmr', problem['j'], mass*a.softmax(-1) - target)
    elif problem['objective'] == 'affine_class':
        # class_base is ell; a0 already contains the required ell/tau marginal.
        base = torch.logsumexp(problem['a0'].reshape_as(conditional), -1)
        logits = base + torch.einsum('bmcr,bmr->bmc', problem['class_j'], delta)
        task = -(q * logits.log_softmax(-1)).sum(-1)
        gradient = torch.einsum('bmcr,bmc->bmr', problem['class_j'], mass*logits.softmax(-1) - q)
    else:
        # Exact class marginal CE is not generally convex in metric weights.
        logits = torch.logsumexp(conditional, -1)
        task = -(q * logits.log_softmax(-1)).sum(-1)
        derivative = (conditional.softmax(-1) * (mass*logits.softmax(-1) - q)[..., None]).flatten(2)
        gradient = torch.einsum('bmar,bma->bmr', problem['j'], derivative)
    task = (problem['omega'] * task).sum(-1)
    proximal = .5 * (problem['lam'] * delta.square().sum(-1)).sum(-1)
    mapped = torch.einsum('bmcr,bmr->bmc', problem['maps'], delta)
    difference = mapped[:, 0] - mapped[:, 1]
    coupling = .5 * problem['gamma'] * difference.square().sum(-1)
    gradient = problem['omega'][..., None] * gradient + problem['lam'][..., None] * delta
    direction = torch.stack((difference, -difference), 1)
    gradient = gradient + problem['gamma'][:, None, None] * torch.einsum('bmcr,bmc->bmr', problem['maps'], direction)
    value = task + proximal + coupling
    finite('objective/gradient', value, gradient)
    return value, gradient, {'task': task, 'proximal': proximal, 'coupling': coupling}


def lipschitz_bound(problem):
    jacobian = problem['class_j'] if problem['objective'] == 'affine_class' else problem['j']
    mass=problem['targets'].sum(-1) if problem.get('exact_target_mass',False) else torch.ones_like(problem['lam'])
    bound = (problem['lam'] + .5 * problem['omega'] * mass * jacobian.square().sum((-1, -2))).amax(-1)
    bound = bound + problem['gamma'] * problem['maps'].square().sum((-1, -2, -3))
    # This is reference-safe only for the declared convex objectives. Exact
    # class CE uses sufficient-decrease search and has no convex rate claim.
    return bound


def projected_residual(problem, delta, eta):
    _, gradient, _ = objective_gradient(problem, delta)
    return (delta - project(delta - eta * gradient, problem)).flatten(1).norm(dim=-1) / eta


def solve(problem, settings, *, steps=None):
    count = settings['steps'] if steps is None else steps
    if type(count) is not int or count < 0:raise ValueError('Solver steps must be a nonnegative integer')
    delta = torch.zeros_like(problem['base'])
    bound = lipschitz_bound(problem).clamp_min(settings['curvature_floor'])
    if settings['policy'] == 'safe_fixed' and problem['objective'] == 'exact_class':
        raise ValueError('The exact class-only diagnostic requires nonconvex backtracking')
    objective_trace = [];backtracks = torch.zeros_like(bound);stalls = torch.zeros_like(bound)
    step = settings['safety'] / bound
    minimum_step=step
    for _ in range(count):
        value, gradient, _ = objective_gradient(problem, delta)
        if settings['policy'] == 'backtracking':
            # Acceptance is detached. Iterates, coefficients and gradients keep
            # their outer graph. Start conservatively then permit larger steps.
            step = torch.minimum(torch.full_like(bound, settings['initial_step']), step * settings['growth'])
            accepted = torch.zeros_like(bound, dtype=torch.bool)
            chosen = delta
            chosen_step = step
            for _trial in range(settings['max_backtracks']):
                candidate = project(delta - step[:, None, None] * gradient, problem)
                current, _, _ = objective_gradient(problem, candidate)
                change = candidate - delta
                threshold = value + settings['armijo'] * (gradient * change).sum((1, 2))
                roundoff = settings['roundoff_factor'] * torch.finfo(delta.dtype).eps * (1 + value.detach().abs())
                take = ((current.detach() <= threshold.detach() + roundoff) & ~accepted)
                chosen = torch.where(take[:, None, None], candidate, chosen)
                chosen_step = torch.where(take, step, chosen_step)
                accepted = accepted | take
                if bool(accepted.all()):break
                backtracks = backtracks + (~accepted).to(bound.dtype)
                step = torch.where(accepted, step, step * settings['contraction'])
            if not bool(accepted.all()):
                raise FloatingPointError('PR-DGO sufficient-decrease search exhausted; no convergence claim')
            step = chosen_step
        elif settings['policy'] == 'safe_fixed':
            chosen = project(delta - step[:, None, None] * gradient, problem)
        else:
            raise ValueError('Unknown PR-DGO step policy')
        residual = projected_residual(problem, delta, settings['residual_eta'])
        if settings['adaptive_stopping']:
            chosen = torch.where((residual.detach() > settings['tolerance'])[:, None, None], chosen, delta)
        stalls = stalls + (chosen.detach() == delta.detach()).flatten(1).all(-1).to(bound.dtype)
        delta = chosen
        minimum_step=torch.minimum(minimum_step,step)
        objective_trace.append(objective_gradient(problem, delta)[0])
    objective, gradient, terms = objective_gradient(problem, delta)
    residual = projected_residual(problem, delta, settings['residual_eta'])
    violation = torch.maximum((problem['lower'] - delta).clamp_min(0), (delta - problem['upper']).clamp_min(0)).flatten(1).amax(-1)
    return delta, {'objective': objective, 'residual': residual, 'converged': residual <= settings['tolerance'],
        'steps': count, 'step_size': step, 'minimum_step':minimum_step,'backtracks': backtracks, 'stalls': stalls,
        'hard_violation': violation, 'gradient_norm': gradient.flatten(1).norm(dim=-1),
        'lipschitz_bound': bound, 'objective_trace': objective_trace, **terms}


def task_hessian(problem, delta, modality):
    """Task-only spectrum; excludes proximal and coupling ranks by design."""
    mass=problem['targets'][:,modality].sum(-1) if problem.get('exact_target_mass',False) else torch.ones_like(delta[:,modality,0])
    if problem['objective']=='affine_class':
        j=problem['class_j'][:,modality]
        classes=problem['classes'];base=problem['a0'][:,modality].reshape(len(delta),classes,-1).logsumexp(-1)
        a=base+torch.einsum('bcr,br->bc',j,delta[:,modality])
        probability=a.softmax(-1)
        covariance=torch.diag_embed(probability)-probability[...,None]*probability[:,None,:]
        return (problem['omega'][:,modality]*mass)[:,None,None]*(j.transpose(-1,-2)@covariance@j)
    a = problem['a0'][:, modality] + torch.einsum('bar,br->ba', problem['j'][:, modality], delta[:, modality])
    probability = a.softmax(-1)
    covariance = torch.diag_embed(probability) - probability[..., None] * probability[:, None, :]
    j = problem['j'][:, modality]
    hessian=mass[:,None,None]*(j.transpose(-1,-2)@covariance@j)
    if problem['objective']=='exact_class':
        classes=problem['classes'];k=a.shape[-1]//classes
        conditional=a.reshape(len(a),classes,k).softmax(-1)
        q=problem['targets'][:,modality].reshape_as(conditional).sum(-1)
        jclass=j.reshape(len(j),classes,k,j.shape[-1])
        within=torch.diag_embed(conditional)-conditional[...,None]*conditional[:,:,None,:]
        hessian=hessian-(q[...,None,None]*(jclass.transpose(-1,-2)@within@jclass)).sum(1)
    return problem['omega'][:, modality, None, None] * hessian
