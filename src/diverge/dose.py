"""Selection-only operating points, no monotonicity or held-out preservation fiction."""
from __future__ import annotations

import numpy as np

from diverge.metrics import summarize


def common_support(left, right, settings):
    a = np.asarray(left['output_dose_quantiles'], dtype=float)
    b = np.asarray(right['output_dose_quantiles'], dtype=float)
    floor = settings['absolute_floor']; tolerance = settings['relative_tolerance']
    mean_error = abs(left['mean_output_dose']-right['mean_output_dose'])/max(
        left['mean_output_dose'], right['mean_output_dose'], floor)
    errors = np.abs(a-b)/np.maximum(np.maximum(a, b), floor)
    overlap = min(a[-1], b[-1])-max(a[0], b[0])
    qualified = bool(min(left['mean_output_dose'], right['mean_output_dose']) > floor
        and overlap > floor and mean_error <= tolerance and bool((errors <= tolerance).all()))
    return {'qualified': qualified, 'mean_relative_error': float(mean_error),
        'quantile_relative_errors': errors.tolist(), 'central_quantile_overlap': float(overlap),
        'relative_tolerance': tolerance, 'scope': 'centered_logit_output_distribution_only',
        'per_example_signed_margin_matching': False, 'latent_geometry_matching_claimed': False}


def choose_operating_pair(left_policy, right_policy, evaluate, settings, labels, threshold, target, *,
                          selection_metric='ECR', target_output_dose=None):
    """evaluate(policy) returns observed selection rows; audit/test rows are rejected."""
    cache = {}
    def measured(name, policy, alpha):
        key = name, float(alpha)
        if key not in cache:
            rows = evaluate({**policy, 'alpha': float(alpha)})
            if any(r['role'] != 'policy_selection' for r in rows):
                raise ValueError('Operating points may only fit policy_selection, never audit/test')
            cache[key] = summarize(rows, labels, threshold, settings['quantiles'])
        return cache[key]
    grids = {}
    for name, policy in (('left', left_policy), ('right', right_policy)):
        grids[name] = [{'alpha': float(a), 'metrics': measured(name, policy, a)} for a in settings['amplitudes']]
    if selection_metric not in ('ECR', 'macro_f1'):
        raise ValueError('Unknown predeclared selection endpoint')
    feasible = {name: [x for x in values if x['metrics']['preservation'] is not None
        and x['metrics']['preservation'] >= target and x['metrics']['mean_output_dose'] > settings['absolute_floor']]
        for name, values in grids.items()}
    if selection_metric == 'ECR':
        feasible = {name: [x for x in values if x['metrics']['ECR'] is not None] for name, values in feasible.items()}
    initial = {'preservation_target_on_selection': target, 'fit_role': 'policy_selection',
        'threshold': threshold, 'grid': grids, 'test_fitted': False,
        'selection_endpoint': selection_metric,
        'heldout_preservation_is_measured_not_assumed': True}
    if any(not values for values in feasible.values()):
        return {**initial, 'qualified': False, 'reason': 'no_positive_preserving_common_dose',
            'left_policy': left_policy, 'right_policy': right_policy}
    maximum = min(max(x['metrics']['mean_output_dose'] for x in values) for values in feasible.values())
    budget = maximum if target_output_dose is None else float(target_output_dose)
    if not settings['absolute_floor'] < budget <= maximum+settings['absolute_floor']:
        return {**initial, 'qualified': False, 'reason': 'requested_budget_outside_observed_common_support',
            'left_policy': left_policy, 'right_policy': right_policy, 'target_output_dose': budget}
    selected = {}
    for name, policy in (('left', left_policy), ('right', right_policy)):
        candidates = []
        for low, high in zip(grids[name], grids[name][1:]):
            a, b = low['alpha'], high['alpha']
            fa = low['metrics']['mean_output_dose']-budget
            fb = high['metrics']['mean_output_dose']-budget
            if fa*fb > 0:
                continue
            # A local continuous bracket is sufficient; global monotonicity is never assumed.
            for _ in range(settings['root_iterations']):
                middle = (a+b)/2
                value = measured(name, policy, middle)
                fm = value['mean_output_dose']-budget
                if abs(fm) <= max(settings['absolute_floor'], budget*1e-5):
                    break
                if fa*fm <= 0:
                    b = middle; fb = fm
                else:
                    a = middle; fa = fm
            if (value['preservation'] is not None and value['preservation'] >= target
                    and value[selection_metric] is not None):
                candidates.append((middle, value))
        if not candidates:
            return {**initial, 'qualified': False, 'reason': 'preserving_root_not_attainable',
                'left_policy': left_policy, 'right_policy': right_policy, 'target_output_dose': budget}
        selected[name] = max(candidates, key=lambda v: (v[1][selection_metric], -v[0]))
    support = common_support(selected['left'][1], selected['right'][1], settings)
    return {**initial, 'qualified': support['qualified'],
        'reason': 'qualified' if support['qualified'] else 'output_distribution_matching_failed',
        'target_output_dose': budget, 'support': support,
        'left_policy': {**left_policy, 'alpha': selected['left'][0]},
        'right_policy': {**right_policy, 'alpha': selected['right'][0]},
        'selection_left': selected['left'][1], 'selection_right': selected['right'][1]}


def search_operating_pair(left, right, evaluate, settings, labels, threshold):
    """Search the predeclared positive dose range on policy_selection only."""
    target = settings['primary_preservation']
    initial = choose_operating_pair(left, right, evaluate, settings, labels, threshold, target)
    cap = initial.get('target_output_dose')
    attempts = [{'dose': cap, 'qualified': initial['qualified'], 'reason': initial['reason']}]
    if initial['qualified'] or cap is None:
        return {**initial, 'attempted_budgets': attempts}
    for fraction in (0.75, 0.5, 0.25):
        candidate = choose_operating_pair(left, right, evaluate, settings, labels, threshold, target,
                                          target_output_dose=cap*fraction)
        attempts.append({'dose': cap*fraction, 'qualified': candidate['qualified'], 'reason': candidate['reason']})
        if candidate['qualified']:
            return {**candidate, 'attempted_budgets': attempts}
    return {**initial, 'attempted_budgets': attempts}


def choose_principal_shift(unimodal, settings):
    """Select solely by unimodal degradation, never by the recipient contrast."""
    clean_t, clean_v = unimodal['clean']['text'], unimodal['clean']['vision']
    candidates = []
    for ti in range(len(settings['text_fractions'])):
        for vi in range(len(settings['image_blur_radii'])):
            text = unimodal['text_shift_'+str(ti)]
            vision = unimodal['vision_shift_'+str(vi)]
            dt = clean_t-text['text']; dv = clean_v-vision['vision']
            candidates.append((abs(dt-dv), ti+vi, ti, vi, dt, dv,
                text['vision']-text['text'], vision['vision']-vision['text']))
    eligible = [x for x in candidates if min(x[4], x[5]) >= settings['minimum_degradation']]
    if not eligible:
        return {'qualified': False, 'reason': 'no_two_sided_unimodal_degradation',
            'text_index': 1, 'image_index': 1, 'candidates': [list(x) for x in candidates],
            'selection_uses_recipient_performance': False}
    item = min(eligible)
    crossover = item[6] > 0 and item[7] < 0
    strength_matched = abs(abs(item[6])-abs(item[7])) <= settings['strength_gap_tolerance']
    return {'qualified': bool(crossover and strength_matched),
        'reason': 'qualified' if crossover and strength_matched else 'strength_confound_not_resolved',
        'text_index': item[2], 'image_index': item[3], 'text_degradation': item[4],
        'vision_degradation': item[5], 'strength_crossover': bool(crossover),
        'strength_gap_matched': bool(strength_matched), 'fit_role': 'policy_selection',
        'selection_uses_recipient_performance': False, 'candidates': [list(x) for x in candidates]}
