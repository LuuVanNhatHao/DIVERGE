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


def solve_reference(problem, proximal_strength, options):
    """Numerically minimize each fixed smooth convex box problem in float64.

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
    if not math.isfinite(float(proximal_strength)) or proximal_strength < 0:
        raise ValueError('Reference proximal strength must be finite and nonnegative')
    arrays = {key: _array(problem[key]).astype(np.float64, copy=False)
              for key in ('A', 'c', 'G', 'h', 'gamma', 'base', 'lower', 'upper')}
    if any(not np.isfinite(value).all() for value in arrays.values()) or not arrays['base'].size:
        raise ValueError('Reference coefficients must be finite and the variable batch nonempty')
    base = arrays['base']
    if base.ndim != 2 or (arrays['lower'] > arrays['upper']).any() or (arrays['gamma'] < 0).any():
        raise ValueError('Reference bounds or squared-hinge coefficients are invalid')
    batch, dimensions = base.shape
    if (arrays['A'].ndim != 3 or arrays['G'].ndim != 3
            or arrays['A'].shape[0] != batch or arrays['A'].shape[2] != dimensions
            or arrays['G'].shape[0] != batch or arrays['G'].shape[2] != dimensions
            or arrays['c'].shape != arrays['A'].shape[:2]
            or arrays['h'].shape != arrays['G'].shape[:2]
            or arrays['gamma'].shape != arrays['G'].shape[:2]
            or arrays['lower'].shape != base.shape or arrays['upper'].shape != base.shape):
        raise ValueError('Reference coefficient shapes disagree')
    weights, records = [], []
    for index in range(len(base)):
        a, c, g, h, gamma = (arrays[key][index] for key in ('A', 'c', 'G', 'h', 'gamma'))
        x0, lower, upper = (arrays[key][index] for key in ('base', 'lower', 'upper'))
        def objective(x):
            residual, delta = a@x+c, x-x0
            violation = np.maximum(h-g@x, 0.)
            value = .5*residual@residual+.5*proximal_strength*(delta@delta)+.5*np.dot(gamma, violation**2)
            gradient = a.T@residual+proximal_strength*delta-g.T@(gamma*violation)
            if not math.isfinite(float(value)) or not np.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite reference objective or derivative')
            return float(value), gradient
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
            'iterations': iterations, 'objective': value, 'projected_residual': residual,
            'constraint_violation': violation, 'elapsed_seconds': time.perf_counter()-started,
            'message': message})
    return {'weights': np.stack(weights), 'records': records}
