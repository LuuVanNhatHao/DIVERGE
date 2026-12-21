"""Train-role calibration with explicit support and snapshot qualification."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, lsq_linear
from scipy.special import expit, logsumexp


def _inputs(values, targets, minimum):
    x, y = np.asarray(values, dtype=np.float64), np.asarray(targets)
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Calibration values/targets must be finite and paired')
    return x, y, len(y) >= minimum


def temperature_fit(logits, labels, settings):
    x, y, supported = _inputs(logits, labels, settings['minimum_samples'])
    if not supported or set(y.tolist()) != set(range(x.shape[-1])):
        return {'status': 'unavailable_class_support', 'qualified': False, 'temperature': 1., 'samples': len(y)}
    def objective(v):
        scores = x / np.exp(v[0])
        return float(np.mean(logsumexp(scores, axis=-1)-scores[np.arange(len(y)), y.astype(int)]))
    result = minimize(objective, [0.], method='L-BFGS-B', bounds=[(np.log(settings['temperature_min']), np.log(settings['temperature_max']))],
                      options={'maxiter': settings['max_iterations'], 'ftol': settings['fit_tolerance']})
    if not result.success or not np.isfinite(result.fun):
        return {'status': 'failed_temperature_optimizer', 'qualified': False, 'temperature': 1., 'samples': len(y), 'message': str(result.message)}
    return {'status': 'fitted_calibration_A', 'qualified': True, 'temperature': float(np.exp(result.x[0])), 'samples': len(y)}


def platt_fit(logits, correct, settings):
    x, y, supported = _inputs(logits, correct, settings['minimum_samples'])
    if not supported or set(y.tolist()) != {0, 1}:
        return {'status': 'unavailable_one_class_or_small_support', 'qualified': False,
                'slope': 1., 'intercept': 0., 'samples': len(y), 'identity_is_learned': False}
    def value_grad(v):
        slope = np.exp(v[0]);score = slope*x+v[1];error = expit(score)-y
        loss = np.mean(np.logaddexp(0, score)-y*score)
        return float(loss), np.array([np.mean(error*x)*slope, np.mean(error)])
    result = minimize(value_grad, [0., 0.], jac=True, method='L-BFGS-B',
        bounds=[(settings['log_slope_min'], settings['log_slope_max']), (-settings['intercept_limit'], settings['intercept_limit'])],
        options={'maxiter': settings['max_iterations'], 'ftol': settings['fit_tolerance']})
    good = bool(result.success and np.isfinite(result.fun))
    return {'status': 'fitted_calibration_A' if good else 'failed_platt_optimizer', 'qualified': good,
            'slope': float(np.exp(result.x[0])) if good else 1., 'intercept': float(result.x[1]) if good else 0.,
            'samples': len(y), 'identity_is_learned': good, 'message': str(result.message)}


def utility_fit(predicted, observed_gain, settings):
    x, y, supported = _inputs(predicted, observed_gain, settings['minimum_samples'])
    if not supported or x.var() <= settings['minimum_variance']:
        return {'status': 'unavailable_utility_variance_or_support', 'qualified': False, 'slope': 1., 'intercept': 0., 'samples': len(y)}
    # This is a two-parameter bounded linear least-squares problem, not a
    # neural objective. BVLS avoids a generic nonlinear optimizer's loose
    # default gradient stopping tolerance without changing the criterion.
    design=np.column_stack((x,np.ones_like(x)))
    result=lsq_linear(design,y,bounds=([0.,-settings['utility_intercept_limit']],
        [settings['utility_slope_max'],settings['utility_intercept_limit']]),method='bvls',
        tol=settings['fit_tolerance'],max_iter=settings['max_iterations'])
    good = bool(result.success and np.isfinite(result.x).all() and np.isfinite(result.cost))
    return {'status': 'fitted_calibration_B' if good else 'failed_utility_calibration', 'qualified': good,
            'slope': float(result.x[0]) if good else 1., 'intercept': float(result.x[1]) if good else 0.,
            'samples': len(y), 'message': str(result.message),'solver':'bounded_linear_least_squares_BVLS',
            'optimality':float(result.optimality),'fit_role': 'calibration_B', 'performance_evaluation_role': 'development_only'}
