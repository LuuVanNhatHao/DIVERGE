"""The original development-only Powell matching with guarded numerical probes."""
import numpy as np
from scipy.optimize import minimize

from tools.diverge_core.common import ROOT, file_hash, read_sealed


def fit_scales(evaluate, target, options, *, role, dimensions):
    if role != 'development': raise ValueError('Control scale fitting is development-only')
    if dimensions not in (1, 2): raise ValueError('Only declared one/two dimensional matching is supported')
    names = ['logit_l2'] if dimensions == 1 else ['weight_mae', 'anchor_l2', 'logit_l2']
    reference = np.concatenate([np.asarray(target[k]['mean'], dtype=float) for k in names])
    maximum = float(options['matching_maximum_scale'])
    floor, relative = float(options['matching_absolute_floor']), float(options['matching_relative_tolerance'])
    if (not len(reference) or not np.isfinite(reference).all() or (reference < 0).any()
            or not np.isfinite([maximum, floor, relative]).all() or maximum < 1 or floor <= 0 or relative <= 0):
        raise ValueError('Invalid declared matching domain/reference/tolerances')
    allowed = np.maximum(floor, relative*reference)
    # This tolerance applies only to floating-point membership in the declared
    # box. It NEVER increases the scientific matching tolerance in `allowed`.
    epsilon = 64*np.finfo(np.float64).eps*max(1., maximum)
    counters = {'roundoff_probes_projected': 0, 'nonfinite_probes_rejected': 0,
        'out_of_bounds_probes_rejected': 0, 'invalid_solver_results_discarded': 0}
    examples = []

    def bounded(scales):
        value = np.asarray(scales, dtype=float)
        if value.shape != (dimensions,): raise ValueError('Matching proposal dimension differs')
        finite = bool(np.isfinite(value).all())
        violation = float(np.maximum(-value, value-maximum).max()) if finite else float('inf')
        if not finite or violation > epsilon:
            key = 'nonfinite_probes_rejected' if not finite else 'out_of_bounds_probes_rejected'
            counters[key] += 1
            if len(examples) < 4:
                examples.append({'reason': key, 'scales': [float(v) if np.isfinite(v) else str(v) for v in value]})
            return None
        clipped = np.clip(value, 0., maximum)
        if not np.array_equal(value, clipped): counters['roundoff_probes_projected'] += 1
        return clipped

    def measure(scales):
        value = bounded(scales)
        if value is None: raise ValueError('Never measure an invalid matching candidate')
        result = evaluate(value)
        measured = np.concatenate([np.asarray(result[k]['mean'], dtype=float) for k in names])
        if measured.shape != reference.shape or not np.isfinite(measured).all() or (measured < 0).any():
            raise ValueError('Nonfinite/negative measured displacement at a valid declared scale')
        return measured

    def error(scales):
        value = bounded(scales)
        if value is None: return float('inf')
        return float(np.max(np.abs(measure(value)-reference)/allowed))

    candidates = [np.zeros(dimensions), np.ones(dimensions), np.full(dimensions, maximum)]
    messages = []
    for start in candidates[1:]:
        solved = minimize(error, start, method='Powell', bounds=[(0., maximum)]*dimensions,
            options={'maxiter': options['matching_iterations'], 'xtol': 1e-8, 'ftol': 1e-8})
        point = bounded(solved.x)
        if point is not None: candidates.append(point)
        else: counters['invalid_solver_results_discarded'] += 1
        messages.append(str(solved.message))
    selected = min(candidates, key=lambda value: (error(value), float(np.linalg.norm(value-np.ones(dimensions)))))
    achieved = measure(selected); normalized = np.abs(achieved-reference)/allowed
    patch = read_sealed(ROOT/'docs/verification/diverge_external_matching_patch.json')
    return {'status': 'matched' if np.max(normalized) <= 1 else 'outside_tolerance',
        'scales': selected.tolist(), 'dimensions': dimensions, 'criteria': names, 'target': reference.tolist(),
        'achieved': achieved.tolist(), 'allowed_absolute_errors': allowed.tolist(), 'normalized_errors': normalized.tolist(),
        'qualified': bool(np.max(normalized) <= 1), 'fit_role': 'development', 'test_fitting': False,
        'uses_labels': False, 'native_training_scale': 1., 'optimizer_messages': messages,
        'added_flexibility': 'two independent modality scales' if dimensions == 2 else 'one centered-logit scale',
        'matching_runtime_patch_sha256': patch['sha256'],
        'optimizer_probe_guard': {'domain': [0., maximum], 'bound_roundoff_epsilon': epsilon,
            **counters, 'rejected_examples': examples, 'matching_tolerances_unchanged': True,
            'source_sha256': file_hash(__file__)}}
