"""Common-base correction outcomes, calibration, and honest nullable metrics."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from diverge.core.metrics import score_records


def transitions(rows, threshold):
    y = np.array([int(r['target']) for r in rows])
    q = np.array([float(r['base_prob_1']) >= threshold for r in rows])
    f = np.array([float(r['prob_1']) >= threshold for r in rows])
    cc = int(((q == y) & (f == y)).sum()); cw = int(((q == y) & (f != y)).sum())
    wc = int(((q != y) & (f == y)).sum()); ww = int(((q != y) & (f != y)).sum())
    return {'CC': cc, 'CW': cw, 'WC': wc, 'WW': ww, 'N': len(y),
        'ECR': wc/(wc+ww) if wc+ww else None,
        'preservation': cc/(cc+cw) if cc+cw else None,
        'net_accuracy_gain': (wc-cw)/len(y) if len(y) else None,
        'base_wrong': wc+ww, 'base_correct': cc+cw}


def choose_policy_threshold(rows, settings):
    if not rows or any(r['role'] != 'policy_selection' for r in rows):
        raise ValueError('Readout threshold fitting requires policy_selection inputs')
    from sklearn.metrics import f1_score
    grid = np.linspace(settings['min'], settings['max'], settings['num_steps']) if settings['enabled'] else [.5]
    views = sorted({r['view'] for r in rows}); scores = []
    for threshold in grid:
        values = []
        for view in views:
            part = [r for r in rows if r['view'] == view]
            values.append(f1_score([r['target'] for r in part], [r['prob_1'] >= threshold for r in part],
                labels=[0, 1], average='macro', zero_division=0))
        scores.append((float(np.mean(values)), float(threshold)))
    best = max(v for v, _ in scores)
    ties = [t for v, t in scores if abs(v-best) <= 1e-12]
    return min(ties, key=lambda t: (abs(t-.5), t))


def summarize(rows, labels, threshold, quantiles=(.1, .25, .5, .75, .9)):
    if not rows:
        raise ValueError('Cannot score an empty mechanistic study panel')
    metrics = score_records(rows, labels, threshold)[0]
    doses = np.array([float(r['centered_logit_delta_l2']) for r in rows])
    from sklearn.metrics import roc_auc_score
    truth = np.array([int(r['target']) for r in rows])
    margin = np.array([float(r['logit_1'])-float(r['logit_0']) for r in rows])
    probability = np.array([float(r['prob_1']) for r in rows])
    return {**metrics, **transitions(rows, threshold), 'threshold': float(threshold),
        'ranking_auroc_from_margin': float(roc_auc_score(truth, margin)) if len(set(truth)) == 2 else None,
        'binary_logit_nll': float(np.mean(np.logaddexp(0, margin)-truth*margin)),
        'probability_saturation_fraction': float(((probability == 0) | (probability == 1)).mean()),
        'mean_output_dose': float(doses.mean()),
        'output_dose_quantiles': [float(v) for v in np.quantile(doses, quantiles)],
        'quantile_levels': list(quantiles)}


def fit_probability_calibration(rows, *, role):
    if role != 'policy_selection' or any(r['role'] != role for r in rows):
        raise ValueError('mechanistic study probability calibration only fits the declared policy-selection role')
    margin = np.array([float(r['logit_1'])-float(r['logit_0']) for r in rows])
    y = np.array([int(r['target']) for r in rows])
    if len(set(y)) != 2 or not np.isfinite(margin).all():
        raise ValueError('Finite margins and both classes are required for calibration')
    def objective(x):
        scale = np.exp(-x[0]); z = margin*scale+x[1]
        residual = expit(z)-y
        return float(np.mean(np.logaddexp(0, z)-y*z)), np.array([
            np.mean(residual*(-margin*scale)), np.mean(residual)])
    result = minimize(objective, [0., 0.], jac=True, method='L-BFGS-B',
        bounds=[(math.log(.05), math.log(20.)), (-20., 20.)],
        options={'maxiter': 200, 'ftol': 1e-12})
    qualified = bool(result.success and np.isfinite(result.x).all() and np.isfinite(result.fun))
    return {'temperature': float(np.exp(result.x[0])), 'bias': float(result.x[1]),
        'qualified': qualified, 'fit_role': role, 'fit_samples': len(rows),
        'positive_temperature_preserves_AUROC_ranking': True, 'test_fitted': False}


def calibrated(rows, calibration):
    if not calibration['qualified']:
        raise ValueError('An unqualified probability calibration cannot be used silently')
    result = []
    for row in rows:
        margin = (row['logit_1']-row['logit_0'])/calibration['temperature']+calibration['bias']
        probability = float(expit(margin))
        result.append({**row, 'logit_0': -.5*margin, 'logit_1': .5*margin,
            'prob_0': 1-probability, 'prob_1': probability})
    return result


def margin_regression(rows):
    if any(r['role'] != 'policy_selection' for r in rows):
        raise ValueError('Donor association fits only policy-selection inputs')
    x = np.array([[r['base_text_margin'], r['base_vision_margin']] for r in rows], dtype=float)
    y = np.array([r['logit_1']-r['logit_0'] for r in rows])
    mean, scale = x.mean(0), x.std(0)
    if (scale < 1e-12).any():
        return {'qualified': False, 'reason': 'constant_modality_margin', 'causal_claim': False}
    design = np.column_stack((np.ones(len(x)), (x-mean)/scale))
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    corr = float(np.corrcoef(x.T)[0, 1])
    vif = 1/(1-corr*corr) if abs(corr) < 1-1e-12 else None
    return {'qualified': int(rank) == 3, 'intercept': float(beta[0]),
        'standardized_coefficients': beta[1:].tolist(), 'input_mean': mean.tolist(),
        'input_scale': scale.tolist(), 'VIF': vif, 'design_rank': int(rank),
        'fit_role': 'policy_selection', 'causal_claim': False,
        'coefficient_above_one_does_not_establish_double_counting': True}


def regression_audit(rows, fitted):
    if not fitted['qualified']:
        return {'R_squared': None, 'qualified': False}
    x = np.array([[r['base_text_margin'], r['base_vision_margin']] for r in rows], dtype=float)
    y = np.array([r['logit_1']-r['logit_0'] for r in rows])
    predicted = fitted['intercept']+((x-np.array(fitted['input_mean']))/np.array(fitted['input_scale']))@np.array(fitted['standardized_coefficients'])
    denominator = float(((y-y.mean())**2).sum())
    return {'R_squared': 1-float(((predicted-y)**2).sum())/denominator if denominator > 0 else None,
        'qualified': True, 'causal_claim': False}


def formatted_percent(value):
    return 'NA' if value is None else f'{100*value:.2f}%'.replace('.', ',')
