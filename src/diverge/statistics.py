"""Seed-paired inference and shared-group/hierarchical uncertainty; no sample inflation."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import norm


def sign_flip(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Exact sign-flip requires finite paired seed effects')
    observed = abs(float(values.mean())); count = 0; total = 1 << len(values)
    bits = np.arange(len(values), dtype=np.uint64)
    for start in range(0, total, 4096):
        masks = np.arange(start, min(total, start+4096), dtype=np.uint64)
        signs = 2*((masks[:, None] >> bits) & 1).astype(float)-1
        count += int((np.abs(signs@values/len(values)) >= observed-1e-14).sum())
    return count/total


def holm(pvalues):
    values = [1. if p is None else float(p) for p in pvalues]
    if any(not 0 <= p <= 1 for p in values):
        raise ValueError('P-values must be in [0,1]')
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    adjusted = [None]*len(values); previous = 0.
    for rank, index in enumerate(order):
        previous = max(previous, min(1., (len(values)-rank)*values[index]))
        adjusted[index] = previous
    return adjusted


@dataclass
class Cell:
    metric: str
    coefficient: float
    y: np.ndarray
    prediction: np.ndarray
    base_prediction: np.ndarray
    group_names: list


def cell(rows, threshold, metric, coefficient, *, shared_group_scope=None):
    if not rows:
        raise ValueError('Empty primary contrast cell')
    keys = [(r['role'], r['id'], r['view']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate primary observation')
    return Cell(metric, coefficient, np.array([int(r['target']) for r in rows]),
        np.array([r['prob_1'] >= threshold for r in rows]),
        np.array([r['base_prob_1'] >= threshold for r in rows]),
        [(shared_group_scope or r['role'])+':'+r['group_id'] for r in rows])


def _score(part, weights):
    y, q, base = part.y, part.prediction, part.base_prediction
    if part.metric == 'ECR':
        wrong = base != y; denominator = float(weights[wrong].sum())
        return float(weights[wrong & (q == y)].sum())/denominator if denominator else None
    if part.metric != 'macro_f1':
        raise ValueError('Unknown primary metric')
    tp = float(weights[(y == 1) & q].sum()); tn = float(weights[(y == 0) & ~q].sum())
    fp = float(weights[(y == 0) & q].sum()); fn = float(weights[(y == 1) & ~q].sum())
    if tp+tn+fp+fn == 0:
        return None
    positive = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    negative = 2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0.
    return .5*(positive+negative)


def effect(cells, multipliers=None, indices=None):
    result = 0.
    for j, part in enumerate(cells):
        weights = np.ones(len(part.y)) if multipliers is None else multipliers[indices[j]]
        value = _score(part, weights)
        if value is None:
            return None
        result += part.coefficient*value
    return float(result)


def paired_summary(values):
    x = np.asarray(values, dtype=float)
    return {'paired_seeds': len(x), 'mean_effect': float(x.mean()),
        'sample_sd': float(x.std(ddof=1)) if len(x) > 1 else None,
        'median_effect': float(np.median(x)), 'wins': int((x > 1e-12).sum()),
        'losses': int((x < -1e-12).sum()), 'ties': int((abs(x) <= 1e-12).sum()),
        'seed_effects': x.tolist()}


def bootstrap(cases, settings):
    """Resample the same observed source/content groups across every seed/view."""
    group_names = sorted({g for cells in cases for part in cells for g in part.group_names})
    lookup = {name: i for i, name in enumerate(group_names)}
    indices = [[np.array([lookup[g] for g in part.group_names]) for part in cells] for cells in cases]
    conditional = []; hierarchical = []
    rng = np.random.default_rng(settings['bootstrap_seed'])
    from tqdm.auto import tqdm
    for _ in tqdm(range(settings['bootstrap_iterations']), desc='mechanistic study shared-group/seed bootstrap',
                  unit='replicate', disable=settings['bootstrap_iterations'] <= 32):
        sample = rng.integers(0, len(group_names), size=len(group_names))
        counts = np.bincount(sample, minlength=len(group_names))
        estimates = [effect(cells, counts, index) for cells, index in zip(cases, indices)]
        if any(value is None for value in estimates):
            continue
        conditional.append(float(np.mean(estimates)))
        seeds = rng.integers(0, len(cases), size=len(cases))
        hierarchical.append(float(np.mean(np.asarray(estimates)[seeds])))
    tail = (1-settings['confidence'])/2
    def interval(values):
        return np.quantile(values, [tail, 1-tail]).tolist() if values else None
    return {'conditional_on_seeds_group_CI': interval(conditional),
        'hierarchical_seed_and_shared_group_CI': interval(hierarchical),
        'requested_replicates': settings['bootstrap_iterations'], 'valid_replicates': len(conditional),
        'source_or_observable_content_groups': len(group_names),
        'shared_group_resample_across_seeds_and_views': True,
        'complete_source_group_coverage_claimed': False}


def power_sensitivity(n, settings):
    """SESOI/SD sensitivity, not a fabricated empirical power qualification."""
    family = len(settings['primary_family']); alpha = settings['alpha']/family
    critical = norm.ppf(1-alpha/2); target = norm.ppf(settings['target_power'])
    rows = []
    for ratio in (.25, .5, .75, 1., 1.5):
        z = math.sqrt(n)*ratio
        power = float(norm.sf(critical-z)+norm.cdf(-critical-z))
        required = math.ceil(((critical+target)/ratio)**2)
        rows.append({'SESOI_divided_by_paired_SD': ratio, 'normal_approximation_power': power,
            'normal_approximation_required_seeds': required})
    return {'kind': 'mechanistic_prospective_power_sensitivity', 'paired_seeds': n,
        'family_size': family, 'conservative_per_contrast_alpha': alpha,
        'target_power': settings['target_power'], 'curves': rows,
        'variance_source': 'sensitivity_assumptions_not_fabricated_empirical_variance',
        'CONFIRMATORY_POWER_VERIFIED': False,
        'reason': 'No validated paired variance for every new contrast; normal approximation is planning only. Ten seeds do not guarantee 80% power.',
        'automatic_extra_seeds_or_optional_stopping': False}


def inference(cases, settings, *, qualified, reasons, sesoi):
    values = [effect(cells) for cells in cases]
    complete = bool(cases) and all(v is not None for v in values)
    if not complete:
        return {'qualified': False, 'status': 'not_testable', 'reasons': reasons+['incomplete_or_undefined_endpoint'],
            'paired_seeds': len(cases), 'raw_p': None, 'scientific_superiority_supported': False}
    result = paired_summary(values)
    uncertainty = bootstrap(cases, settings)
    all_replicates = uncertainty['valid_replicates'] >= .95*uncertainty['requested_replicates']
    qualified = bool(qualified and all_replicates)
    if not all_replicates:
        reasons = reasons+['insufficient_valid_group_bootstrap_replicates']
    sd = result['sample_sd']
    critical = norm.ppf(1-settings['alpha']/(2*len(settings['primary_family'])))+norm.ppf(settings['target_power'])
    planned_n = math.ceil((critical*sd/sesoi)**2) if sd is not None and sesoi > 0 else None
    return {**result, **uncertainty, 'qualified': qualified, 'status': 'evaluated' if qualified else 'inconclusive',
        'reasons': reasons, 'raw_p': sign_flip(values) if qualified else None,
        'unqualified_p_is_not_replaced_by_a_convenient_subset': True,
        'SESOI': sesoi, 'variance_based_future_planning_seeds_normal_approximation': planned_n,
        'future_planning_not_observed_power_proof': True,
        'scientific_superiority_supported': False}
