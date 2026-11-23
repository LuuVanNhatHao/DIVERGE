"""Seed-level contrasts and split-mean cluster uncertainty for research tables.

Training seeds and test groups are different replication units. Their intervals
are exported separately; prediction clusters are never treated as extra seeds.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import t as student_t
from tqdm.auto import tqdm

from ..utils.io import _atomic_file, write_csv

OOD_SPLITS = ('test2_bbc_dalle', 'test3_cnn_dalle', 'test4_bbc_sdxl', 'test5_cnn_sdxl')
SCORE_METRICS = {'accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'positive_f1',
                 'positive_precision', 'positive_recall', 'macro_precision', 'macro_recall',
                 'roc_auc'}


def _names(values, field):
    if (not isinstance(values, list) or not values
            or any(not isinstance(value, str) or not value.strip() for value in values)
            or len(set(values)) != len(values)):
        raise ValueError(f'{field} must contain distinct nonempty names')
    return values


def _confidence(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError('confidence must be finite and within (0,1)')
    return float(value)


def _mean_sd(values):
    return (statistics.mean(values) if values else None,
            statistics.stdev(values) if len(values) > 1 else None)


def _scores(rows, scope, metric):
    needed = set(OOD_SPLITS) if scope == 'ood_mean' else {scope}
    selected = {row['split']: row for row in rows if row['split'] in needed}
    if set(selected) != needed or any(row.get(metric) in (None, '', 'TBD') for row in selected.values()):
        return None
    values = [float(row[metric]) for row in selected.values()]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError(f'{metric} requires finite classification scores within [0,1]')
    return statistics.mean(values)


def stratified_seed_intervals(rows, *, strata, metrics, confidence):
    """Per-stratum training-seed intervals, separate from sample uncertainty.

    Empty-stratum metrics stay unavailable. Each metric reports its contributing
    seeds, and support ranges expose changing membership in own-base bins.
    """
    confidence=_confidence(confidence);grouped=defaultdict(list)
    for row in rows:
        key=tuple(row[name] for name in ('variant',*strata))
        grouped[key].append(row)
    output=[]
    for key,values in grouped.items():
        seeds=[int(row['seed']) for row in values]
        if len(set(seeds))!=len(seeds):raise ValueError('Repeated seed within a research stratum')
        support=[int(row['support']) for row in values if row.get('support') not in (None,'')]
        for metric in metrics:
            measured=[(seed,float(row[metric])) for seed,row in zip(seeds,values) if row.get(metric) not in (None,'')]
            if any(not math.isfinite(value) for _,value in measured):raise ValueError('Nonfinite stratum metric')
            scores=[value for _,value in measured];mean,sd=_mean_sd(scores);lo=hi=None
            if len(scores)>1:
                half=float(student_t.ppf((1+confidence)/2,len(scores)-1))*sd/math.sqrt(len(scores))
                lo,hi=mean-half,mean+half
            output.append(dict(zip(('variant',*strata),key))|{'metric':metric,'seed_count':len(scores),
                'seed_ids':json.dumps(sorted(seed for seed,_ in measured)),'mean':mean,'sample_sd':sd,
                'ci_lower':lo,'ci_upper':hi,'confidence':confidence,
                'support_min':min(support) if support else None,'support_max':max(support) if support else None,
                'uncertainty_unit':'training_seed','status':'measured_exploratory' if len(scores)>1 else 'insufficient_measured_seeds'})
    return output


def seed_contrasts(summary_rows, settings):
    """Full-minus-control t intervals on paired per-seed metrics, never test rows."""
    if settings is None:
        return []
    if not isinstance(settings, dict):
        raise ValueError('Statistics settings must be a mapping')
    if settings.get('enabled', True) is False:
        return []
    required = {'reference', 'scopes', 'metrics', 'confidence', 'primary_controls'}
    optional = {'enabled', 'primary_scope', 'primary_metric','expected_seeds'}
    if (not isinstance(settings, dict) or not required.issubset(settings)
            or set(settings)-required-optional or type(settings.get('enabled', True)) is not bool):
        raise ValueError('Statistics settings require reference/scopes/metrics/confidence/primary_controls')
    scopes = _names(settings['scopes'], 'scopes')
    metrics = _names(settings['metrics'], 'metrics')
    controls = _names(settings['primary_controls'], 'primary_controls')
    if any(metric not in SCORE_METRICS for metric in metrics):
        raise ValueError('Seed contrasts support higher-is-better classification scores')
    reference = settings['reference']
    if not isinstance(reference, str) or not reference.strip() or reference in controls:
        raise ValueError('reference must name a separate reference variant')
    confidence = _confidence(settings['confidence'])
    roster=settings.get('expected_seeds')
    if roster is not None and (not isinstance(roster,list) or not roster or len(set(roster))!=len(roster)
            or any(type(seed) is not int or not 0<=seed<2**32 for seed in roster)):
        raise ValueError('Statistics expected_seeds must be distinct uint32 integers')
    primary_scope = settings.get('primary_scope', scopes[0])
    primary_metric = settings.get('primary_metric', metrics[0])
    if primary_scope not in scopes or primary_metric not in metrics:
        raise ValueError('Primary statistics scope/metric must be among the declared outputs')
    rows = list(summary_rows)
    if roster is not None:rows=[row for row in rows if int(row['seed']) in roster]
    if not rows:
        return []
    identities = {(row['dataset'], row['data_protocol']) for row in rows}
    if len(identities) != 1:
        raise ValueError('Seed statistics cannot mix datasets or data protocols')
    dataset, protocol = next(iter(identities))
    if 'ood_mean' in scopes and dataset != 'mirage_news':
        raise ValueError('ood_mean is defined only for the four named MiRAGeNews OOD splits')
    runs, seen = defaultdict(list), set()
    for row in rows:
        seed = int(row['seed'])
        if str(seed) != str(row['seed']) or not 0 <= seed <= 2**32-1:
            raise ValueError('Seed statistics require uint32 seed identities')
        identity = row['variant'], seed, row['split']
        if identity in seen:
            raise ValueError('Duplicate variant/seed/split in seed statistics')
        seen.add(identity); runs[identity[:2]].append(row)
    available = list(dict.fromkeys(row['variant'] for row in rows if row['variant'] != reference))
    available.extend(control for control in controls if control not in available)
    output = []
    for scope in scopes:
        for metric in metrics:
            values = {(variant, seed): value for (variant, seed), run in runs.items()
                      if (value := _scores(run, scope, metric)) is not None}
            for control in available:
                left = {seed: value for (variant, seed), value in values.items() if variant == reference}
                right = {seed: value for (variant, seed), value in values.items() if variant == control}
                paired = sorted(left.keys() & right.keys())
                differences = [left[seed]-right[seed] for seed in paired]
                delta, sd = _mean_sd(differences)
                lo = hi = pvalue = tvalue = effect_size = None
                status = 'insufficient_paired_seeds'
                if len(paired) > 1:
                    if sd == 0:
                        lo = hi = delta
                        status = 'zero_variance_difference; t_test_undefined'
                    else:
                        standard_error = sd/math.sqrt(len(paired))
                        half = float(student_t.ppf((1+confidence)/2, len(paired)-1))*standard_error
                        lo, hi = delta-half, delta+half
                        tvalue = delta/standard_error
                        effect_size = delta/sd
                        pvalue = float(2*student_t.sf(abs(tvalue), len(paired)-1))
                        status = 'measured_exploratory'
                if roster is not None:
                    if set(left)!=set(right) or set(paired)!=set(roster):
                        lo=hi=pvalue=tvalue=effect_size=None
                        status='incomplete_matched_cohort; inference_unavailable'
                    elif sd==0:
                        lo=hi=None
                        status='zero_variance_difference; inference_undefined'
                lm, ls = _mean_sd(list(left.values())); rm, rs = _mean_sd(list(right.values()))
                primary = control in controls and scope == primary_scope and metric == primary_metric
                output.append({'dataset': dataset, 'data_protocol': protocol,
                    'reference': reference, 'control': control, 'scope': scope, 'metric': metric,
                    'reference_seeds': len(left), 'control_seeds': len(right), 'paired_seeds': len(paired),
                    'paired_seed_ids': json.dumps(paired), 'reference_mean': lm, 'reference_sample_sd': ls,
                    'control_mean': rm, 'control_sample_sd': rs, 'delta_reference_minus_control': delta,
                    'delta_sample_sd': sd, 'ci_lower': lo, 'ci_upper': hi, 'confidence': confidence,
                    't_statistic': tvalue, 'effect_size_dz': effect_size,
                    'p_paired_t': pvalue, 'p_holm': None,
                    'reference_wins': sum(value > 0 for value in differences),
                    'ties': sum(value == 0 for value in differences), 'primary_family': primary,
                    'holm_family_size': len(controls) if primary else 0,
                    'holm_status': 'pending_family' if primary else 'not_in_primary_family', 'status': status})
    family = [row for row in output if row['primary_family']]
    if family and all(row['p_paired_t'] is not None for row in family) and len(family) == len(controls):
        maximum = 0.
        for index, row in enumerate(sorted(family, key=lambda row: row['p_paired_t'])):
            maximum = max(maximum, min(1., (len(family)-index)*row['p_paired_t']))
            row.update(p_holm=maximum, holm_status='complete_prespecified_family')
    else:
        for row in family:
            row['holm_status'] = 'incomplete_or_undefined_primary_family'
    return output


def write_seed_statistics(summary_rows, output_dir, settings):
    """Refresh real seed statistics; an empty/pending suite creates no fake rows."""
    rows = list(summary_rows)
    contrasts = seed_contrasts(rows, settings)
    if not contrasts:
        return []
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print(f'Writing seed statistics: {len(contrasts)} contrasts; seed and sample uncertainty remain separate', flush=True)
    write_csv(output/'seed_statistics.csv', contrasts)
    payload = {'format_version': 1, 'estimand': 'paired_training_seed_split_mean',
               'delta_direction': 'reference_minus_control', 'settings': settings,
               'summary_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False,
                                                          allow_nan=False).encode('utf8')).hexdigest(),
               'notes': ['Classification scores and confidence limits use 0-1 units; multiply deltas by 100 for percentage points.',
                         'MiRAGe OOD means average Test2-Test5 within each seed before computing seed uncertainty.',
                         'Paired t intervals assume independent training-seed differences and are exploratory at small n.',
                         'Holm applies only to the explicitly declared control/scope/metric family, when complete.',
                         'These intervals do not include article/group sampling uncertainty or establish equivalence.'],
               'contrasts': contrasts}
    with _atomic_file(output/'seed_statistics.json') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False); handle.write('\n')
    return contrasts


def compare_split_mean_predictions(left_paths, right_paths, *, split_names,
        group_map=None, group_column=None, iterations=2000, rng_seed=2026, confidence=.95):
    """Paired cluster bootstrap of an equal-weight mean of split metrics.

    Groups are stratified by their split-membership pattern. Each group draw
    retains all its repeated observations, including cross-split copies. This
    conditions on observed stratum composition and avoids empty split draws.
    """
    from .significance import load_predictions, _groups, _scores as confusion_scores
    splits = _names(list(split_names), 'split_names')
    confidence = _confidence(confidence)
    if type(iterations) is not int or not 100 <= iterations <= 100000:
        raise ValueError('Bootstrap iterations must be within [100,100000]')
    if type(rng_seed) is not int or not 0 <= rng_seed <= 2**32-1:
        raise ValueError('Bootstrap RNG seed must be uint32')
    left = load_predictions(left_paths, group_column=group_column)
    right = load_predictions(right_paths, group_column=group_column)
    for field in ('dataset', 'data_protocol', 'seed', 'label_mapping'):
        if left['identity'][field] != right['identity'][field]:
            raise ValueError(f'Paired split-mean predictions differ in {field}')
    selected = set(splits)
    left['rows'] = {key: value for key, value in left['rows'].items() if key[0] in selected}
    right['rows'] = {key: value for key, value in right['rows'].items() if key[0] in selected}
    if {key[0] for key in left['rows']} != selected or left['rows'].keys() != right['rows'].keys():
        raise ValueError('Paired split-mean predictions require identical complete selected split/sample sets')
    if left['pair_hashes_present'] != right['pair_hashes_present']:
        raise ValueError('Paired predictions have different input-hash coverage')
    for key, row in left['rows'].items():
        other = right['rows'][key]
        if row['target'] != other['target'] or row['pair_sha256'] != other['pair_sha256']:
            raise ValueError('Paired targets or input hashes differ')
    keys, labels, grouping = _groups(left, right, group_map=group_map, group_column=group_column)
    groups = sorted(set(labels))
    if len(groups) < 2:
        raise ValueError('Split-mean bootstrap requires at least two declared groups')
    group_index = {value: index for index, value in enumerate(groups)}
    split_index = {value: index for index, value in enumerate(splits)}
    classes = len(left['identity']['label_mapping'])
    lc = np.zeros((len(groups), len(splits), classes, classes), dtype=np.int64)
    rc = np.zeros_like(lc); membership = defaultdict(set); audit = []
    for key, group in zip(keys, labels):
        lrow, rrow = left['rows'][key], right['rows'][key]
        index, split = group_index[group], split_index[key[0]]
        lc[index, split, lrow['target'], lrow['prediction']] += 1
        rc[index, split, rrow['target'], rrow['prediction']] += 1
        membership[index].add(split)
        audit.append({'split': key[0], 'id': key[1], 'group': group, 'target': lrow['target'],
                      'group_pair_sha256': lrow['pair_sha256'], 'left_prediction': lrow['prediction'],
                      'right_prediction': rrow['prediction']})
    strata = defaultdict(list)
    for index, pattern in membership.items():
        strata[tuple(sorted(pattern))].append(index)
    if not any(len(indices) > 1 for indices in strata.values()):
        raise ValueError('No replicated groups within split-membership strata for bootstrap uncertainty')
    def split_scores(counts):
        return np.stack([confusion_scores(split) for split in counts])
    left_split, right_split = split_scores(lc.sum(0)), split_scores(rc.sum(0))
    point = (left_split-right_split).mean(0)
    draws = np.empty((iterations, 2), dtype=np.float64); rng = np.random.default_rng(rng_seed)
    for draw in tqdm(range(iterations), desc='Paired split-mean group bootstrap', unit='draw'):
        multiplicity = np.zeros(len(groups), dtype=np.int64)
        for indices in strata.values():
            multiplicity[indices] = rng.multinomial(len(indices), np.full(len(indices), 1/len(indices)))
        left_draw = split_scores(np.tensordot(multiplicity, lc, axes=(0, 0)))
        right_draw = split_scores(np.tensordot(multiplicity, rc, axes=(0, 0)))
        draws[draw] = (left_draw-right_draw).mean(0)
    alpha = (1-confidence)/2
    bounds = np.quantile(draws, [alpha, 1-alpha], axis=0, method='linear')
    metrics = [{'metric': metric, 'left': float(left_split[:, i].mean()),
                'right': float(right_split[:, i].mean()), 'delta_left_minus_right': float(point[i]),
                'ci95_lower': float(bounds[0, i]) if confidence == .95 else None,
                'ci95_upper': float(bounds[1, i]) if confidence == .95 else None,
                'ci_lower': float(bounds[0, i]), 'ci_upper': float(bounds[1, i]), 'confidence': confidence}
               for i, metric in enumerate(('accuracy', 'macro_f1'))]
    per_split = [{'split': name, 'samples': int(lc.sum(0)[i].sum()),
                  'left_accuracy': float(left_split[i, 0]), 'right_accuracy': float(right_split[i, 0]),
                  'left_macro_f1': float(left_split[i, 1]), 'right_macro_f1': float(right_split[i, 1])}
                 for i, name in enumerate(splits)]
    return {'format_version': 1, 'scope': 'equal_weight_split_mean', 'delta_direction': 'left_minus_right',
            'left': {'identity': left['identity'], 'sources': left['sources']},
            'right': {'identity': right['identity'], 'sources': right['sources']},
            'samples': len(keys), 'splits': splits, 'groups': len(groups), 'grouping_source': grouping,
            'metrics': metrics, 'per_split': per_split, 'pairing_audit': audit,
            'bootstrap': {'method': 'paired_group_split_membership_stratified_percentile',
                          'iterations': iterations, 'rng_seed': rng_seed, 'confidence': confidence,
                          'stratum_group_counts': {','.join(splits[i] for i in pattern): len(indices)
                                                   for pattern, indices in strata.items()}},
            'mcnemar': {'available': False, 'pvalue': None,
                        'reason': 'Group-resampled split means are not independent row-level McNemar observations.'},
            'notes': ['Intervals condition on this fitted pair of checkpoints and exclude training-seed uncertainty.',
                      'Group independence and article/image grouping are declared assumptions, not inferred facts.',
                      'Resampling preserves cross-split group membership and conditions on observed stratum composition.',
                      'The estimand averages split metrics equally; it is not pooled-instance Macro-F1.']}
