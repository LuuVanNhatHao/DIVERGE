"""Independent NumPy/FP64 objective and bound-constrained numerical reference."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp


def numpy_problem(problem, index):
    result = {key: value[index].detach().cpu().double().numpy() for key, value in problem.items()
              if hasattr(value, 'detach')}
    result.update(objective=problem['objective'], classes=problem['classes'])
    return result


def value_gradient(p, flat):
    delta = np.asarray(flat, dtype=np.float64).reshape(p['base'].shape)
    a = p['a0'] + np.einsum('mar,mr->ma', p['j'], delta)
    k = a.shape[-1] // p['classes'];conditional = a.reshape(2, p['classes'], k)
    q = p['targets'].reshape(conditional.shape).sum(-1)
    # Preserve literal archived targets. FP32 probabilities promoted to FP64
    # need not sum to exactly one; differentiating their CE requires the mass.
    mass = p['targets'].sum(-1, keepdims=True)
    if p['objective'] == 'anchor':
        task = -(p['targets'] * (a - logsumexp(a, axis=-1, keepdims=True))).sum(-1)
        gradient = np.einsum('mar,ma->mr', p['j'], mass*softmax(a, axis=-1) - p['targets'])
    elif p['objective'] == 'affine_class':
        logits = logsumexp(p['a0'].reshape(conditional.shape), axis=-1) + np.einsum('mcr,mr->mc', p['class_j'], delta)
        task = -(q * (logits - logsumexp(logits, axis=-1, keepdims=True))).sum(-1)
        gradient = np.einsum('mcr,mc->mr', p['class_j'], mass*softmax(logits, axis=-1) - q)
    else:
        logits = logsumexp(conditional, axis=-1)
        task = -(q * (logits - logsumexp(logits, axis=-1, keepdims=True))).sum(-1)
        derivative = (softmax(conditional, axis=-1) * (mass*softmax(logits, axis=-1) - q)[..., None]).reshape(a.shape)
        gradient = np.einsum('mar,ma->mr', p['j'], derivative)
    difference = p['maps'][0] @ delta[0] - p['maps'][1] @ delta[1]
    gradient = p['omega'][:, None] * gradient + p['lam'][:, None] * delta
    gradient[0] += p['gamma'] * p['maps'][0].T @ difference
    gradient[1] -= p['gamma'] * p['maps'][1].T @ difference
    value = (p['omega'] * task).sum() + .5 * (p['lam'] * (delta * delta).sum(-1)).sum() + .5 * p['gamma'] * np.dot(difference, difference)
    if not np.isfinite(value) or not np.isfinite(gradient).all():raise FloatingPointError('Nonfinite FP64 reference')
    return float(value), gradient.ravel()


def value_hessian(p, flat, *, task_only=False):
    """FP64 Hessian of the same literal CE; exact-class may be indefinite."""
    delta=np.asarray(flat,dtype=np.float64).reshape(p['base'].shape)
    a=p['a0']+np.einsum('mar,mr->ma',p['j'],delta)
    classes=int(p['classes']);k=a.shape[-1]//classes;rank=delta.shape[-1]
    q=p['targets'].reshape(2,classes,k).sum(-1);mass=p['targets'].sum(-1)
    result=np.zeros((2*rank,2*rank),dtype=np.float64)
    for m in range(2):
        if p['objective']=='affine_class':
            j=p['class_j'][m]
            scores=logsumexp(p['a0'][m].reshape(classes,k),axis=-1)+j@delta[m]
        else:j=p['j'][m];scores=a[m]
        probability=softmax(scores)
        h=mass[m]*(j.T@(np.diag(probability)-np.outer(probability,probability))@j)
        if p['objective']=='exact_class':
            conditional=softmax(a[m].reshape(classes,k),axis=-1)
            for c in range(classes):
                jc=j.reshape(classes,k,rank)[c];pc=conditional[c]
                h-=q[m,c]*(jc.T@(np.diag(pc)-np.outer(pc,pc))@jc)
        section=slice(m*rank,(m+1)*rank)
        result[section,section]=p['omega'][m]*h
        if not task_only:result[section,section]+=p['lam'][m]*np.eye(rank)
    if not task_only:
        coupled=np.concatenate((p['maps'][0],-p['maps'][1]),axis=-1)
        result+=p['gamma']*(coupled.T@coupled)
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite FP64 Hessian')
    return (result+result.T)*.5


def solve_reference(p, settings):
    lower, upper = p['lower'].ravel(), p['upper'].ravel()
    starts = [np.zeros_like(lower)]
    if p['objective'] == 'exact_class':
        starts += [lower + fraction * (upper - lower) for fraction in settings['nonconvex_start_fractions']]
    records = []
    for start in starts:
        result = minimize(lambda x: value_gradient(p, x), start, jac=True, method='L-BFGS-B',
            bounds=list(zip(lower, upper)), options={'maxiter': settings['max_iterations'],
                'ftol': settings['function_tolerance'], 'gtol': settings['gradient_tolerance'], 'maxls': settings['max_line_search']})
        value, gradient = value_gradient(p, result.x)
        eta = settings['residual_eta']
        residual = float(np.linalg.norm(result.x - np.clip(result.x - eta * gradient, lower, upper)) / eta)
        violation = float(max(0., np.max(lower - result.x), np.max(result.x - upper)))
        scale = max(1., float(np.linalg.norm(result.x)))
        qualified = residual <= settings['qualification_tolerance'] * scale and violation <= settings['box_tolerance']
        records.append({'delta': result.x.reshape(p['base'].shape), 'objective': value,
            'projected_residual': residual, 'scaled_residual': residual / scale, 'hard_violation': violation,
            'qualified': bool(qualified), 'library_success': bool(result.success), 'message': str(result.message),
            'iterations': int(result.nit), 'global_optimum_claim': p['objective'] != 'exact_class' and bool(qualified)})
    qualified = [r for r in records if r['qualified']]
    selected = min(qualified or records, key=lambda r: r['objective'])
    return {**selected, 'starts': len(records), 'objective_kind': p['objective'],
        'status': 'qualified' if selected['qualified'] else 'unqualified_residual_or_bounds'}
