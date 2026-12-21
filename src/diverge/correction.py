"""Group-separated fitting and evidence-relative correction for the selective correction pilot."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import sqrt

import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge

from diverge.core.metrics import score_records, transitions
from diverge.records import digest
from diverge import dose, metrics


FIT_ROLE = 'policy_selection'
AUDIT_ROLE = 'validation_audit'
V3_ROLES = ('readout_calibration', 'utility_fit', 'gate_selection')
FEATURES = ('calibrated_evidence_margin', 'base_text_margin', 'base_vision_margin',
            'reliability_text', 'reliability_vision', 'evidence_margin_disagreement', 'g_t_to_v')


def actions(spec):
    return {family: [f'{family}_{alpha:g}' for alpha in spec['amplitudes']]
            for family in ('pr', *spec['comparators'])}


def identities(rows):
    return [(r['id'], r['group_id'], r['role'], r['view'], r['input_sha256'], int(r['target'])) for r in rows]


def validate_panel(tables, spec, role, view):
    if role not in (FIT_ROLE, AUDIT_ROLE) or view not in ('clean', 'stress') or role == FIT_ROLE and view != 'clean':
        raise ValueError('selective correction may only use clean policy selection and the declared validation audit views')
    names = {'evidence', 'strong_evidence', *(key for keys in actions(spec).values() for key in keys)}
    if set(tables) != names:
        raise ValueError('Missing or undeclared selective correction candidate readout')
    rows = tables['evidence']
    keys = identities(rows)
    if (not keys or len({r['id'] for r in rows}) != len(rows)
            or any(r['role'] != role or r['view'] != view for r in rows)
            or {r['target'] for r in rows} != {0, 1}):
        raise ValueError('A selective correction panel requires complete same-role inputs with both classes')
    for name, values in tables.items():
        if identities(values) != keys or not np.isfinite(raw_margin(values)).all():
            raise ValueError('Mismatched input, target or nonfinite margin for '+name)
    return rows


def split_groups(rows, seed):
    """Stratify by each observed group's majority class and never split a group."""
    if not rows or {row['role'] for row in rows} != {FIT_ROLE}:
        raise ValueError('Split only the upstream policy_selection role')
    groups = defaultdict(Counter)
    for row in rows:
        groups[row['group_id']][int(row['target'])] += 1
    strata = defaultdict(list)
    for group, counts in groups.items():
        strata[min(counts, key=lambda label: (-counts[label], label))].append(group)
    if set(strata) != {0, 1} or any(len(s) < len(V3_ROLES) for s in strata.values()):
        raise ValueError('Three disjoint pilot roles need groups from each class')
    allocation = {role: [] for role in V3_ROLES}
    for groups_of_class in strata.values():
        ordered = sorted(groups_of_class, key=lambda group: digest([seed, group]))
        for index, group in enumerate(ordered):
            allocation[V3_ROLES[index % len(V3_ROLES)]].append(group)
    return {role: sorted(groups) for role, groups in allocation.items()}


def raw_margin(rows):
    return np.array([r['logit_1'] - r['logit_0'] for r in rows], dtype=float)


def group_indices(rows, groups):
    members = set(groups)
    return np.array([i for i, row in enumerate(rows) if row['group_id'] in members], dtype=int)


def _fit_calibration(rows, indices):
    result = metrics.fit_probability_calibration([rows[i] for i in indices], role=FIT_ROLE)
    if not result['qualified']:
        result.update(temperature=1., bias=0., identity_used_for_descriptive_metrics=True)
    return result


def margins(tables, calibrations, spec):
    families = {key: family for family, keys in actions(spec).items() for key in keys}
    result = {}
    for name, rows in tables.items():
        cal = calibrations[families.get(name, name)]
        result[name] = raw_margin(rows) / cal['temperature'] + cal['bias']
    return result


def features(rows, evidence_margin):
    values = np.array([[m, r['base_text_margin'], r['base_vision_margin'], r['reliability_text'],
        r['reliability_vision'], abs(r['evidence_text_margin']-r['evidence_vision_margin']), r['g_t_to_v']]
        for r, m in zip(rows, evidence_margin)], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('selective correction policy features must be finite and available before solving')
    return values


def _labels(rows):
    return np.array([int(r['target']) for r in rows], dtype=int)


def _decision(z, threshold):
    return expit(z) >= threshold


def _fit_utility(x, base, candidate, y, spec):
    base_correct = base == y
    corrected = candidate == y[:, None]
    repair = ~base_correct[:, None] & corrected
    harm = base_correct[:, None] & ~corrected
    target = repair.astype(float) - spec['harm_weight'] * harm.astype(float)
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.
    regression = Ridge(alpha=spec['ridge_alpha'], solver='svd').fit((x-center)/scale, target)
    return {'center': center.tolist(), 'scale': scale.tolist(), 'coef': regression.coef_.tolist(),
            'intercept': regression.intercept_.tolist(), 'repair': repair.sum(0).tolist(),
            'harm': harm.sum(0).tolist(), 'base_errors': int((~base_correct).sum())}


def _utility(x, fitted):
    standardized = (x-np.asarray(fitted['center']))/np.asarray(fitted['scale'])
    scores = standardized @ np.asarray(fitted['coef']).T + np.asarray(fitted['intercept'])
    scores[:, np.asarray(fitted['repair']) == 0] = 0.
    return scores


def choose_actions(scores, cutoff):
    """Column zero is evidence; positive actions use the first best score on ties."""
    if cutoff is None:
        return np.zeros(len(scores), dtype=int)
    j = scores.argmax(axis=1)
    return np.where(scores[np.arange(len(scores)), j] > cutoff, j+1, 0)


def _picked(candidates, baseline, choice):
    return np.column_stack((baseline, candidates))[np.arange(len(choice)), choice]


def _selection_stats(base, pred, y, choice, displacement):
    return {**transitions(base, pred, y), 'correction_coverage': float((choice > 0).mean()),
            'mean_output_dose': float(displacement.mean())}


def _choice_key(record):
    return (record['net_accuracy_gain'], record['preservation'], -record['correction_coverage'])


def _fit_cutoff(scores, calibrated, base_margin, y, threshold, preserve):
    if not len(y):
        raise ValueError('Empty gate-selection panel')
    base = _decision(base_margin, threshold)
    kept = {'cutoff': None, 'reason': 'no_supported_positive_gain',
            'selection': _selection_stats(base, base, y, np.zeros(len(y)), np.zeros(len(y)))}
    if kept['selection']['ECR'] is None or kept['selection']['preservation'] is None:
        kept['reason'] = 'base_error_or_correct_support_missing'
        return kept
    for cutoff in np.unique(np.r_[0., scores[scores > 0]]):
        choice = choose_actions(scores, cutoff)
        predicted = _picked(calibrated, base_margin, choice)
        change = abs(predicted-base_margin)/sqrt(2.)
        measured = _selection_stats(base, _decision(predicted, threshold), y, choice, change)
        if (measured['preservation'] >= preserve and measured['net_accuracy_gain'] > 0.
                and _choice_key(measured) > _choice_key(kept['selection'])):
            kept = {'cutoff': float(cutoff), 'reason': 'positive_gain_at_selection_preservation',
                    'selection': measured}
    return kept


def _threshold(rows, indices, calibration, settings):
    part = [rows[i] for i in indices]
    if not calibration['qualified']:
        return .5
    return metrics.choose_policy_threshold(metrics.calibrated(part, calibration), settings)


def _dose_summary(delta, settings):
    return {'mean_output_dose': float(delta.mean()),
            'output_dose_quantiles': np.quantile(delta, settings['quantiles']).tolist()}


def fit(tables, spec, dose_settings, threshold_settings):
    rows = validate_panel(tables, spec, FIT_ROLE, 'clean')
    allocation = split_groups(rows, spec['split_seed'])
    calibration, utility, selection = (group_indices(rows, allocation[role]) for role in V3_ROLES)
    families = actions(spec)
    calibrations = {name: _fit_calibration(tables[key], calibration) for name, key in (
        ('evidence', 'evidence'), ('strong_evidence', 'strong_evidence'),
        *((family, keys[-1]) for family, keys in families.items()))}
    locked = _threshold(rows, calibration, calibrations['evidence'], threshold_settings)
    strong_locked = _threshold(tables['strong_evidence'], calibration, calibrations['strong_evidence'], threshold_settings)
    z = margins(tables, calibrations, spec)
    base = z['evidence']
    x, y = features(rows, base), _labels(rows)
    uncertainty = (1.-abs(2.*expit(base)-1.))[:, None]
    preserve = dose_settings['primary_preservation']
    policies = {}; selected_dose = {}
    for family, names in families.items():
        choices = np.column_stack([z[k] for k in names])
        estimator = _fit_utility(x[utility], _decision(base[utility], locked),
                                _decision(choices[utility], locked), y[utility], spec)
        scores = _utility(x[selection], estimator)
        can_calibrate = calibrations['evidence']['qualified'] and calibrations[family]['qualified']
        if not can_calibrate:
            scores.fill(0.)
        baseline = base[selection]
        alternatives = choices[selection]
        truth = y[selection]
        gate = _fit_cutoff(scores, alternatives, baseline, truth, locked, preserve)
        if not can_calibrate:
            gate['reason'] = 'readout_calibration_unqualified'
        confidences = []
        for index, measured_repairs in enumerate(estimator['repair']):
            confidence = (uncertainty[selection] if can_calibrate and measured_repairs else
                          np.zeros((len(selection), 1)))
            cut = _fit_cutoff(confidence, alternatives[:, index:index+1], baseline, truth, locked, preserve)
            confidences.append({**cut, 'action': index+1})
        confidence = max(confidences, key=lambda item: (_choice_key(item['selection'])
                         if item['selection']['preservation'] is not None else (0., 0., 0.), -item['action']))
        policies[family] = {'utility': estimator, 'gate': gate, 'confidence': confidence}
        post = _picked(alternatives, baseline, choose_actions(scores, gate['cutoff']))
        selected_dose[family] = _dose_summary(abs(post-baseline)/sqrt(2.), dose_settings)
    matching = {name: dose.common_support(selected_dose['pr'], selected_dose[name], dose_settings)
                for name in spec['comparators']}
    return {'group_roles': allocation, 'fit_counts': dict(zip(V3_ROLES, map(len, (calibration, utility, selection)))),
            'calibration': calibrations, 'threshold': locked, 'strong_evidence_threshold': strong_locked,
            'features': list(FEATURES), 'policies': policies, 'selection_dose': selected_dose,
            'selection_dose_matching': matching, 'minimum_preservation_on_selection': preserve,
            'dose_reference': 'calibrated_evidence_centered_logits', 'official_test_fitted': False}


def _measure(out, baseline, truth, threshold, baseline_threshold, choices, labels, settings):
    prob = expit(out)
    records = [{'prob_0': float(1.-p), 'prob_1': float(p), 'target': int(t)} for p, t in zip(prob, truth)]
    score, pred, _ = score_records(records, labels, threshold)
    delta = abs(out-baseline)/sqrt(2.)
    change = _selection_stats(_decision(baseline, baseline_threshold), pred, truth, choices, delta)
    return {**score, **change, **_dose_summary(delta, settings), 'threshold': threshold,
            'action_counts': dict(sorted(Counter(str(int(i)) for i in choices).items())),
            'binary_logit_nll': float(np.mean(np.logaddexp(0, out)-truth*out)),
            'observed_preservation_passed': change['preservation'] is not None
                and change['preservation'] >= settings['primary_preservation']}


def evaluate(tables, locked, spec, settings, labels, view, parent_thresholds):
    rows = validate_panel(tables, spec, AUDIT_ROLE, view)
    if {r['group_id'] for r in rows} & {group for groups in locked['group_roles'].values() for group in groups}:
        raise ValueError('Validation audit groups overlap the fitted selective correction policy')
    z = margins(tables, locked['calibration'], spec)
    base, threshold = z['evidence'], locked['threshold']
    y = _labels(rows)
    x = features(rows, base)
    zero = np.zeros(len(rows), dtype=int)
    full = np.full(len(rows), len(spec['amplitudes']), dtype=int)
    outputs = {'evidence': (base, threshold, zero),
        'strong_evidence': (z['strong_evidence'], locked['strong_evidence_threshold'], zero),
        'strong_evidence_native': (raw_margin(tables['strong_evidence']), parent_thresholds['EVIDENCE_ONLY'], zero),
        'pr_native': (raw_margin(tables[actions(spec)['pr'][-1]]), parent_thresholds['PR'], full)}
    uncertainty = (1.-abs(2.*expit(base)-1.))[:, None]
    for family, keys in actions(spec).items():
        configured = locked['policies'][family]
        choices = np.column_stack([z[k] for k in keys])
        choice = choose_actions(_utility(x, configured['utility']), configured['gate']['cutoff'])
        confidence = configured['confidence']
        alternative = choose_actions(uncertainty, confidence['cutoff'])*confidence['action']
        outputs[family+'_fixed'] = (choices[:, -1], threshold, full)
        outputs[family+'_confidence'] = (_picked(choices, base, alternative), threshold, alternative)
        outputs[family+'_utility'] = (_picked(choices, base, choice), threshold, choice)
    summary = {name: _measure(out, base, y, cutoff, threshold, choice, labels, settings)
               for name, (out, cutoff, choice) in outputs.items()}
    records = [{k: row[k] for k in ('id', 'group_id', 'role', 'view', 'input_sha256', 'target')} for row in rows]
    for name, (out, cutoff, choice) in outputs.items():
        for row, p, action in zip(records, expit(out), choice):
            row[name+'_prob_1'] = float(p)
            row[name+'_prediction'] = int(p >= cutoff)
            row[name+'_action'] = int(action)
    matching = {name: dose.common_support(summary['pr_utility'], summary[name+'_utility'], settings)
                for name in spec['comparators']}
    return summary, matching, records
