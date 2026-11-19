"""Strict paired comparisons of exported, validation-locked test predictions.

Intervals resample independent declared groups while preserving every model
pair and repeated observation within a group. They condition on trained models;
they do not measure training-seed variability or establish causal attribution.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.stats import binomtest

from ..utils.io import _atomic_file, write_csv


REQUIRED_IDENTITY = ('dataset', 'data_protocol', 'run_name', 'seed',
                     'checkpoint_sha256', 'evaluation_id', 'label_mapping',
                     'threshold', 'threshold_source', 'geometry_mode')
OPTIONAL_IDENTITY = ('project', 'comparison_id', 'fusion_mode', 'checkpoint_kind',
                     'data_image_overlap_policy', 'configured_image_overlap_exceptions',
                     'checkpoint_epoch', 'checkpoint_best_epoch', 'selection_metric',
                     'selection_score', 'checkpoint_validation_score',
                     'decision_rule', 'threshold_applied')


def _integer(value, field, *, maximum=None):
    if not isinstance(value, str) or not re.fullmatch(r'0|[1-9][0-9]*', value):
        raise ValueError(f'{field} must contain an unsigned integer, not floats/NaN/booleans')
    result = int(value)
    if maximum is not None and result > maximum:
        raise ValueError(f'{field} exceeds {maximum}')
    return result


def _number(value, field):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{field} must be finite numeric data') from exc
    if not math.isfinite(result):
        raise ValueError(f'{field} must be finite numeric data')
    return result


def _csv_rows(path, required):
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    with io.StringIO(raw.decode('utf-8-sig'), newline='') as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        if (not header or len(header) != len(set(header))
                or any(not field for field in header) or not set(required).issubset(header)):
            raise ValueError(f'{path}: missing required columns or duplicate/empty CSV headers')
        rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'{path}: empty or malformed CSV rows')
    return path, rows, hashlib.sha256(raw).hexdigest()


def _label_mapping(value):
    def unique(pairs):
        mapping = {}
        for key, label in pairs:
            if key in mapping:
                raise ValueError('Duplicate label_mapping key')
            mapping[key] = label
        return mapping
    try:
        mapping = json.loads(value, object_pairs_hook=unique)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError('label_mapping must be a JSON object of class indices') from exc
    if (not isinstance(mapping, dict) or not 2 <= len(mapping) <= 4
            or set(mapping) != {str(i) for i in range(len(mapping))}
            or any(not isinstance(label, str) or not label.strip() for label in mapping.values())
            or len({label.lower() for label in mapping.values()}) != len(mapping)):
        raise ValueError('label_mapping must declare 2-4 unique classes with consecutive indices')
    return {str(i): mapping[str(i)] for i in range(len(mapping))}


def load_predictions(paths, *, group_column=None):
    """Read one model run; refuse mixed checkpoints, seeds, thresholds or classes."""
    paths = list(paths)
    if not paths:
        raise ValueError('Provide at least one prediction CSV per model')
    rows, identity, sources, seen_paths = {}, None, [], set()
    hash_coverage = None
    required = (*REQUIRED_IDENTITY, 'split', 'id', 'target', 'prediction')
    if group_column:
        required = (*required, group_column)
    for source in paths:
        path, records, checksum = _csv_rows(source, required)
        if path in seen_paths:
            raise ValueError(f'Duplicate prediction input path: {path}')
        seen_paths.add(path)
        sources.append({'path': str(path), 'sha256': checksum,
                        'samples': len(records)})
        for record in records:
            current = {key: record[key] for key in REQUIRED_IDENTITY}
            current.update({key: record[key] for key in OPTIONAL_IDENTITY if key in record})
            if any(not isinstance(value, str) or not value.strip() for value in current.values()):
                raise ValueError(f'{path}: empty provenance identity')
            current['fusion_mode'] = current.get('fusion_mode', 'bmrga')
            current['seed'] = _integer(current['seed'], 'seed', maximum=2**32 - 1)
            current['label_mapping'] = _label_mapping(current['label_mapping'])
            classes = len(current['label_mapping'])
            expected_rule = 'binary_threshold' if classes == 2 else 'argmax'
            if 'decision_rule' in current and current['decision_rule'] != expected_rule:
                raise ValueError('decision_rule disagrees with binary/multiclass semantics')
            if 'threshold_applied' in current:
                applied = current['threshold_applied'].lower()
                if applied not in ('true', 'false') or (applied == 'true') != (classes == 2):
                    raise ValueError('threshold_applied disagrees with binary/multiclass semantics')
                current['threshold_applied'] = applied == 'true'
            current['threshold'] = _number(current['threshold'], 'threshold')
            if not 0 <= current['threshold'] <= 1 or current['threshold_source'] != 'validation':
                raise ValueError('Comparisons require saved validation thresholds within [0,1]')
            if any(not re.fullmatch(r'[0-9a-f]{64}', current[key])
                   for key in ('checkpoint_sha256', 'evaluation_id')):
                raise ValueError('Checkpoint/evaluation identities require SHA-256 hex strings')
            for key in ('selection_score', 'checkpoint_validation_score'):
                if key in current:
                    current[key] = _number(current[key], key)
            for key in ('checkpoint_epoch', 'checkpoint_best_epoch'):
                if key in current and _integer(current[key], key) < 1:
                    raise ValueError(f'{key} must be positive')
            if identity is None:
                identity = current
            elif current != identity:
                raise ValueError('Prediction inputs mix checkpoint/seed/protocol/threshold/run identities within one model')
            key = (record['split'], record['id'])
            if any(not isinstance(value, str) or not value.strip() for value in key):
                raise ValueError('Prediction split and id must be nonempty strings')
            if key in rows:
                raise ValueError(f'Duplicate prediction sample split+id: {key}')
            target = _integer(record['target'], 'target', maximum=classes - 1)
            prediction = _integer(record['prediction'], 'prediction', maximum=classes - 1)
            if {name for name in record if name.startswith('prob_')} != {f'prob_{i}' for i in range(classes)}:
                raise ValueError('Prediction CSV must contain exactly one prob_<index> column per configured class')
            probabilities = [_number(record[f'prob_{i}'], f'prob_{i}') for i in range(classes)]
            if any(value < 0 or value > 1 for value in probabilities) or not math.isclose(sum(probabilities), 1., rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError('Prediction probabilities must be within [0,1] and sum to one')
            derived = (int(probabilities[1] >= identity['threshold']) if classes == 2
                       else int(np.argmax(probabilities)))
            if derived != prediction:
                raise ValueError('Exported prediction disagrees with saved threshold/probabilities')
            for field, index in (('target_label', target), ('prediction_label', prediction)):
                if field in record and record[field] != identity['label_mapping'][str(index)]:
                    raise ValueError(f'{field} disagrees with class index and label_mapping')
            group = record.get(group_column) if group_column else None
            if group_column and (not isinstance(group, str) or not group.strip()):
                raise ValueError('Grouping column must contain nonempty group IDs')
            has_hash = 'group_pair_sha256' in record
            pair_hash = record.get('group_pair_sha256')
            if has_hash and not re.fullmatch(r'[0-9a-f]{64}', pair_hash):
                raise ValueError('group_pair_sha256 must contain a nonempty SHA-256 hex string when present')
            if hash_coverage is None:
                hash_coverage = has_hash
            elif hash_coverage != has_hash:
                raise ValueError('Prediction inputs mix pair hash coverage within one model')
            # Content identity is retained independently of the declared unit
            # for resampling (which may be an article/image rather than a pair).
            rows[key] = {'target': target, 'prediction': prediction, 'group': group,
                         'pair_sha256': pair_hash}
    return {'identity': identity, 'rows': rows, 'sources': sources,
            'pair_hashes_present': hash_coverage}


def _groups(left, right, *, group_map, group_column):
    keys = sorted(left['rows'])
    splits = {key[0] for key in keys}
    if group_map is not None and group_column:
        raise ValueError('Use one grouping source: group_map or group_column')
    groups, source = {}, 'one_observation_per_split_id'
    if group_map is not None:
        path, records, checksum = _csv_rows(group_map, ('split', 'id', 'group'))
        for record in records:
            key = (record['split'], record['id'])
            if key in groups or any(not record[field].strip() for field in ('split', 'id', 'group')):
                raise ValueError('Group map requires unique split+id keys and nonempty group IDs')
            groups[key] = record['group']
        if set(keys) - groups.keys():
            raise ValueError('Group map does not cover every paired prediction')
        source = {'path': str(path), 'sha256': checksum,
                  'unused_map_rows': len(groups.keys() - set(keys))}
    elif group_column:
        for key in keys:
            if left['rows'][key]['group'] != right['rows'][key]['group']:
                raise ValueError('Left and right grouping columns disagree')
            groups[key] = left['rows'][key]['group']
        source = {'column': group_column}
    else:
        if len(splits) > 1 or left['identity']['dataset'] == 'snli_ve':
            raise ValueError('Multi-split comparisons and SNLI-VE require explicit independent-group mapping (shared articles/images)')
        if left['pair_hashes_present']:
            groups = {key: left['rows'][key]['pair_sha256'] for key in keys}
            source = {'column': 'group_pair_sha256', 'automatic': True}
        else:
            groups = {key: json.dumps(key, ensure_ascii=False) for key in keys}
    pair_groups = {}
    for key in keys:
        pair_hash = left['rows'][key]['pair_sha256']
        if pair_hash is not None:
            if pair_hash in pair_groups and pair_groups[pair_hash] != groups[key]:
                raise ValueError('Grouping must not split identical pair hashes across different groups')
            pair_groups[pair_hash] = groups[key]
    return keys, [groups[key] for key in keys], source


def _scores(counts):
    samples = float(counts.sum())
    correct = np.diag(counts).astype(np.float64)
    denominator = counts.sum(axis=0) + counts.sum(axis=1)
    f1 = np.divide(2 * correct, denominator, out=np.zeros_like(correct), where=denominator > 0)
    return np.array([correct.sum() / samples, f1.mean()])


def compare_predictions(left_paths, right_paths, *, group_map=None, group_column=None,
                        iterations=2000, rng_seed=2026, independent_groups=False):
    """Return paired left-minus-right deltas; grouping is a declared assumption.

    Pooled-instance metrics weight every evaluated pair equally. In particular,
    pooled macro-F1 is different from averaging MiRAGeNews split macro-F1s.
    Group draws retain all rows (including cross-split duplicates) together.
    """
    if type(iterations) is not int or not 100 <= iterations <= 100000:
        raise ValueError('Bootstrap iterations must be an integer within [100,100000]')
    if type(rng_seed) is not int or not 0 <= rng_seed <= 2**32 - 1:
        raise ValueError('Bootstrap RNG seed must be an integer within [0,2**32-1]')
    if type(independent_groups) is not bool:
        raise ValueError('independent_groups must be boolean')
    left = load_predictions(left_paths, group_column=group_column)
    right = load_predictions(right_paths, group_column=group_column)
    for field in ('dataset', 'data_protocol', 'seed', 'label_mapping'):
        if left['identity'][field] != right['identity'][field]:
            raise ValueError(f'Models differ in required paired protocol: {field}')
    if left['rows'].keys() != right['rows'].keys():
        raise ValueError('Left and right predictions must have identical test sample sets (split+id)')
    if any(row['target'] != right['rows'][key]['target'] for key, row in left['rows'].items()):
        raise ValueError('Paired prediction targets disagree')
    if left['pair_hashes_present'] != right['pair_hashes_present']:
        raise ValueError('Left and right predictions have mixed pair hash coverage')
    if left['pair_hashes_present'] and any(
            row['pair_sha256'] != right['rows'][key]['pair_sha256'] for key, row in left['rows'].items()):
        raise ValueError('Paired prediction input hashes disagree at matching split+id')
    keys, group_labels, grouping_source = _groups(left, right, group_map=group_map, group_column=group_column)
    classes = len(left['identity']['label_mapping'])
    group_names = sorted(set(group_labels))
    if len(group_names) < 2:
        raise ValueError('Bootstrap uncertainty requires at least two independent declared groups')
    group_index = {name: i for i, name in enumerate(group_names)}
    left_counts = np.zeros((len(group_names), classes, classes), dtype=np.int64)
    right_counts = np.zeros_like(left_counts)
    audit, group_sizes = [], defaultdict(int)
    for key, group in zip(keys, group_labels):
        lrow, rrow = left['rows'][key], right['rows'][key]
        target, lp, rp = lrow['target'], lrow['prediction'], rrow['prediction']
        left_counts[group_index[group], target, lp] += 1
        right_counts[group_index[group], target, rp] += 1
        group_sizes[group] += 1
        audit.append({'split': key[0], 'id': key[1], 'group': group,
                      'group_pair_sha256': lrow['pair_sha256'], 'target': target,
                      'left_prediction': lp, 'right_prediction': rp,
                      'left_correct': int(lp == target), 'right_correct': int(rp == target)})
    left_score, right_score = _scores(left_counts.sum(axis=0)), _scores(right_counts.sum(axis=0))
    rng = np.random.default_rng(rng_seed)
    draws = np.empty((iterations, 2), dtype=np.float64)
    # Confusion-count resampling is exactly equivalent to copying all rows from
    # every sampled cluster. Its memory is O(groups*classes^2), not O(draws*N).
    for index in range(iterations):
        multiplicity = rng.multinomial(len(group_names), np.full(len(group_names), 1 / len(group_names)))
        lc = np.tensordot(multiplicity, left_counts, axes=(0, 0))
        rc = np.tensordot(multiplicity, right_counts, axes=(0, 0))
        draws[index] = _scores(lc) - _scores(rc)
    bounds = np.quantile(draws, (.025, .975), axis=0, method='linear')
    metrics = [{'metric': name, 'left': float(left_score[i]), 'right': float(right_score[i]),
                'delta_left_minus_right': float(left_score[i] - right_score[i]),
                'ci95_lower': float(bounds[0, i]), 'ci95_upper': float(bounds[1, i])}
               for i, name in enumerate(('accuracy', 'macro_f1'))]
    discord_left = sum(row['left_correct'] and not row['right_correct'] for row in audit)
    discord_right = sum(row['right_correct'] and not row['left_correct'] for row in audit)
    singleton = all(size == 1 for size in group_sizes.values())
    single_split = len({key[0] for key in keys}) == 1
    eligible = singleton and (single_split or independent_groups)
    if eligible:
        discord = discord_left + discord_right
        pvalue = float(binomtest(discord_left, discord, p=.5, alternative='two-sided').pvalue) if discord else 1.
        reason = 'Single observation per declared group; independence is assumed, not verified by this tool.'
    else:
        pvalue = None
        reason = ('Repeated observations occur within groups; row-level exact McNemar is inapplicable.'
                  if not singleton else 'Multiple splits require an explicit declaration of independent singleton groups for McNemar.')
    per_split = []
    for split in sorted({key[0] for key in keys}):
        lc, rc = np.zeros((classes, classes), dtype=np.int64), np.zeros((classes, classes), dtype=np.int64)
        for row in audit:
            if row['split'] == split:
                lc[row['target'], row['left_prediction']] += 1
                rc[row['target'], row['right_prediction']] += 1
        ls, rs = _scores(lc), _scores(rc)
        per_split.append({'split': split, 'samples': int(lc.sum()),
                          'left_accuracy': float(ls[0]), 'right_accuracy': float(rs[0]),
                          'left_macro_f1': float(ls[1]), 'right_macro_f1': float(rs[1])})
    return {'format_version': 1, 'scope': 'pooled_paired_instances', 'delta_direction': 'left_minus_right',
            'left': {'identity': left['identity'], 'sources': left['sources']},
            'right': {'identity': right['identity'], 'sources': right['sources']},
            'samples': len(keys), 'splits': sorted({key[0] for key in keys}),
            'input_pair_identity': ('matched_exported_sha256' if left['pair_hashes_present']
                                    else 'unverified_legacy_missing_hashes'),
            'groups': len(group_names), 'largest_group': max(group_sizes.values()),
            'grouping_source': grouping_source, 'metrics': metrics, 'per_split': per_split,
            'bootstrap': {'method': 'paired_group_percentile', 'confidence': .95,
                          'iterations': iterations, 'rng_seed': rng_seed, 'class_zero_division': 0},
            'mcnemar': {'available': eligible, 'pvalue': pvalue,
                        'left_correct_right_wrong': discord_left,
                        'right_correct_left_wrong': discord_right,
                        'independent_groups_declared': independent_groups, 'reason': reason},
            'notes': ['Intervals condition on this matched training seed and these fitted checkpoints; they exclude optimization-seed uncertainty.',
                      ('Exported exact-pair hashes match for every paired observation.' if left['pair_hashes_present']
                       else 'Legacy exports lack pair hashes on both sides; matched IDs and labels do not verify input bytes.'),
                      'Cluster independence and correct grouping are user assumptions; exact duplicate, article/image, and near-duplicate grouping may differ.',
                      'Pooled macro-F1 is not the MiRAGeNews mean of four split macro-F1s; observed per-split scores are reported separately.',
                      'No multiple-comparison correction is performed. No causal or universal performance claim follows from these intervals.'],
            'pairing_audit': audit}


def write_comparison(report, output):
    """Reserve a fresh output directory only after the full comparison succeeds."""
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = {key: value for key, value in report.items() if key != 'pairing_audit'}
    with _atomic_file(output / 'comparison.json') as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    write_csv(output / 'metrics.csv', report['metrics'])
    write_csv(output / 'per_split.csv', report['per_split'])
    write_csv(output / 'paired_predictions.csv', report['pairing_audit'])
    return output
