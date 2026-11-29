"""Independent float64 box-optimization reference for inference diagnostics.

This numerical reference is neither the unrolled training solver nor an exact
QP backend. It has no dependency on model, data or training modules.
"""
from __future__ import annotations
import math
import time
import numpy as np


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _objective_and_gradient(x, a, c, g, h, gamma, base, omega, proximal):
    """Independent NumPy expression for one fixed conditional problem.

    ``proximal`` is either the historical scalar coefficient or a positive
    coordinate vector. This helper deliberately imports no production geometry
    operations, and its derivative is checked by central differences.
    """
    residual, delta = a@x+c, x-base
    violation = np.maximum(h-g@x, 0.)
    alignment = .5*residual@residual
    alignment_gradient = a.T@residual
    if omega != 1.:
        alignment = omega*alignment
        alignment_gradient = omega*alignment_gradient
    if np.ndim(proximal) == 0:
        penalty = .5*proximal*(delta@delta)
    else:
        penalty = .5*np.dot(proximal, delta**2)
    value = alignment+penalty+.5*np.dot(gamma, violation**2)
    gradient = alignment_gradient+proximal*delta-g.T@(gamma*violation)
    if not math.isfinite(float(value)) or not np.isfinite(gradient).all():
        raise FloatingPointError('Nonfinite reference objective or derivative')
    return float(value), gradient


def solve_reference(problem, proximal_strength, options):
    """Numerically minimize each fixed smooth convex box problem in float64.

    Optional ``omega[B]`` weights alignment and ``lambda_vector[B,D]`` supplies
    strictly positive coordinate proximal penalties. Missing fields retain the
    historical unit alignment/scalar proximal problem. Other fixed coefficients
    and bounds have exactly the same contract in both cases.

    Analytic derivatives are independently expressed in NumPy. Convergence is
    reported from the unit projected residual, not assumed from an optimizer's
    success flag. Caller must inspect records before describing an accurate
    reference. This function is intentionally outside the training gradient path.
    """
    from scipy.optimize import minimize
    fields = {'max_iterations', 'gradient_tolerance', 'function_tolerance',
              'stationarity_tolerance', 'max_line_search_steps'}
    if not isinstance(options, dict) or set(options) != fields:
        raise ValueError('Reference options require exactly: '+', '.join(sorted(fields)))
    for key in ('max_iterations', 'max_line_search_steps'):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f'Reference {key} must be a positive integer')
    for key in fields-{'max_iterations', 'max_line_search_steps'}:
        if isinstance(options[key], bool) or not math.isfinite(float(options[key])) or options[key] <= 0:
            raise ValueError(f'Reference {key} must be finite and positive')
    if isinstance(proximal_strength, bool) or not math.isfinite(float(proximal_strength)) or proximal_strength < 0:
        raise ValueError('Reference proximal strength must be finite and nonnegative')
    arrays = {key: _array(problem[key]).astype(np.float64, copy=False)
              for key in ('A', 'c', 'G', 'h', 'gamma', 'base', 'lower', 'upper')}
    if any(not np.isfinite(value).all() for value in arrays.values()) or not arrays['base'].size:
        raise ValueError('Reference coefficients must be finite and the variable batch nonempty')
    base = arrays['base']
    if base.ndim != 2:
        raise ValueError('Reference base must have shape [batch,dimensions]')
    batch, dimensions = base.shape
    if (arrays['A'].ndim != 3 or arrays['G'].ndim != 3
            or arrays['A'].shape[0] != batch or arrays['A'].shape[2] != dimensions
            or arrays['G'].shape[0] != batch or arrays['G'].shape[2] != dimensions
            or arrays['c'].shape != arrays['A'].shape[:2]
            or arrays['h'].shape != arrays['G'].shape[:2]
            or arrays['gamma'].shape != arrays['G'].shape[:2]
            or arrays['lower'].shape != base.shape or arrays['upper'].shape != base.shape):
        raise ValueError('Reference coefficient shapes disagree')
    if (arrays['lower'] > arrays['upper']).any() or (arrays['gamma'] < 0).any():
        raise ValueError('Reference bounds or squared-hinge coefficients are invalid')
    omega = _array(problem.get('omega', np.ones(batch)))
    if omega.dtype.kind not in 'fiu' or omega.shape != (batch,) or not np.isfinite(omega).all() or (omega < 0).any():
        raise ValueError('Reference omega must have finite nonnegative shape [batch]')
    omega = omega.astype(np.float64, copy=False)
    proximal = None
    if 'lambda_vector' in problem:
        proximal = _array(problem['lambda_vector'])
        if proximal.dtype.kind not in 'fiu' or proximal.shape != base.shape or not np.isfinite(proximal).all() or (proximal <= 0).any():
            raise ValueError('Reference lambda_vector must have finite strictly positive shape [batch,dimensions]')
        proximal = proximal.astype(np.float64, copy=False)
    weights, records = [], []
    for index in range(len(base)):
        a, c, g, h, gamma = (arrays[key][index] for key in ('A', 'c', 'G', 'h', 'gamma'))
        x0, lower, upper = (arrays[key][index] for key in ('base', 'lower', 'upper'))
        evaluations=0
        def objective(x):
            nonlocal evaluations
            evaluations+=1
            return _objective_and_gradient(x, a, c, g, h, gamma, x0, omega[index],
                proximal_strength if proximal is None else proximal[index])
        started = time.perf_counter()
        if np.array_equal(lower, upper):
            optimum, success, iterations, message = lower.copy(), True, 0, 'All variables fixed by the declared box'
        else:
            result = minimize(objective, np.clip(x0, lower, upper), method='L-BFGS-B', jac=True,
                bounds=list(zip(lower, upper)), options={'maxiter': options['max_iterations'],
                    'gtol': options['gradient_tolerance'], 'ftol': options['function_tolerance'],
                    'maxls': options['max_line_search_steps']})
            optimum, success, iterations, message = result.x, bool(result.success), int(result.nit), str(result.message)
        value, gradient = objective(optimum)
        residual = float(np.max(np.abs(optimum-np.clip(optimum-gradient, lower, upper))))
        violation = float(np.maximum(np.maximum(lower-optimum, optimum-upper), 0.).max())
        if not np.isfinite(optimum).all() or not math.isfinite(residual) or violation > 1e-8:
            raise FloatingPointError('Reference optimizer returned nonfinite or infeasible weights')
        converged = residual <= options['stationarity_tolerance']
        weights.append(optimum)
        records.append({'status': 'converged' if converged else 'not_converged',
            'converged': bool(converged), 'optimizer_success': success,
            'iterations': iterations, 'objective_evaluations':evaluations,
            'gradient_evaluations':evaluations,'objective': value, 'projected_residual': residual,
            'constraint_violation': violation, 'elapsed_seconds': time.perf_counter()-started,
            'message': message})
    return {'weights': np.stack(weights), 'records': records}
def solve_discriminative_reference(problem, proximal_strength, rank, *, max_iterations, tolerance):
    """Independent FP64 NumPy/SciPy box-convex reference (CE is not a QP).

    L-BFGS-B termination is recorded, never presented as an exact certificate.
    Coefficients and evidence are frozen to the supplied sample problem.
    """
    import numpy as np
    import torch
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax
    values={key:value.detach().double().cpu().numpy() if isinstance(value,torch.Tensor) else value
            for key,value in problem.items()}
    weights,records=[],[]
    for index,base in enumerate(values['base']):
        j,target,baseline=(values[key][index] for key in ('jacobian','target','baseline'))
        g,h,penalty=(values[key][index] for key in ('constraints','rhs','penalty'))
        lower,upper=values['lower'][index],values['upper'][index]
        def objective(w):
            delta=w-base
            if 'alignment_matrix' in values:
                matrix=values['alignment_matrix'][index]
                residual=matrix@w+values['alignment_offset'][index]
                ce=.5*(residual@residual)
                gradient=matrix.T@residual
            elif values['independent']:
                scores=np.stack((baseline+j[:,:rank]@delta[:rank],baseline+j[:,rank:]@delta[rank:]))
                residual=softmax(scores,axis=-1)*target.sum()-target
                ce=-(target*(scores-logsumexp(scores,axis=-1,keepdims=True))).sum()
                gradient=np.concatenate((j[:,:rank].T@residual[0],j[:,rank:].T@residual[1]))
            else:
                scores=baseline+j@delta
                ce=-(target*(scores-logsumexp(scores))).sum()
                gradient=j.T@(softmax(scores)*target.sum()-target)
            violation=np.maximum(h-g@w,0.)
            power=values['preservation_power']
            value=ce+.5*proximal_strength*(delta@delta)+.5*(penalty*violation**power).sum()
            return value,gradient+proximal_strength*delta-g.T@((power/2)*penalty*violation**(power-1))
        result=minimize(objective,base.copy(),method='L-BFGS-B',jac=True,bounds=list(zip(lower,upper)),
                        options={'maxiter':max_iterations,'gtol':tolerance,'ftol':tolerance*np.finfo(float).eps})
        value,gradient=objective(result.x)
        residual=np.linalg.norm(result.x-np.clip(result.x-gradient,lower,upper))
        if not np.isfinite(result.x).all() or not np.isfinite(value):
            raise FloatingPointError('Independent CE reference produced nonfinite output')
        weights.append(result.x)
        records.append({'objective':float(value),'projected_residual':float(residual),
                        'residual_definition':'l2_norm(w-clip(w-gradient,lower,upper))',
                        'converged':bool(residual<=tolerance),'optimizer_success':bool(result.success),
                        'iterations':int(result.nit),'termination':str(result.message),
                        'weights_fp64':result.x.tolist()})
    return torch.as_tensor(np.stack(weights),device=problem['base'].device,dtype=problem['base'].dtype),records
