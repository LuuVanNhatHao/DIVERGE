"""Pure retrospective robustness summaries with fixed, attributable references."""
from __future__ import annotations

import json
import math
import re

from sklearn.metrics import accuracy_score, f1_score


GROUPS = ('both_correct', 'text_dominant', 'image_dominant', 'both_wrong')


def _integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be an integer')
    try:
        converted = int(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if str(converted) != str(value):
        raise ValueError(f'{name} must be an integer')
    return converted


def _records(records, labels):
    indexed, identity = {}, None
    expected_labels = {str(i): label for i, label in enumerate(labels)}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError('Reference predictions must be row dictionaries')
        sample_id = row.get('id', row.get('sample_id'))
        if (not row.get('split') or sample_id is None or not str(sample_id)
                or ('id' in row and 'sample_id' in row and str(row['id']) != str(row['sample_id']))):
            raise ValueError('Prediction identity requires consistent split and sample ID')
        key = str(row['split']), str(sample_id)
        if key in indexed:
            raise ValueError('Prediction input repeats a split/sample ID')
        target, prediction = _integer(row.get('target'), 'target'), _integer(row.get('prediction'), 'prediction')
        if not 0 <= target < len(labels) or not 0 <= prediction < len(labels):
            raise ValueError('Prediction class index lies outside the shared label mapping')
        digest = row.get('group_pair_sha256')
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise ValueError('Predictions require original input-pair SHA256 identity')
        mapping = row.get('label_mapping')
        if isinstance(mapping, str):
            mapping = json.loads(mapping)
        if mapping != expected_labels:
            raise ValueError('Prediction label mapping differs from the shared reference mapping')
        checksum = row.get('checkpoint_sha256')
        if not isinstance(checksum, str) or not re.fullmatch('[0-9a-f]{64}', checksum):
            raise ValueError('Reference prediction checkpoint SHA256 is invalid')
        current = {name: row.get(name) for name in ('dataset', 'data_protocol', 'run_name', 'seed',
                                                   'checkpoint_sha256', 'evaluation_id')}
        if any(current[name] in (None, '') for name in ('dataset', 'data_protocol', 'run_name', 'seed')):
            raise ValueError('Reference predictions lack dataset/protocol/run/seed provenance')
        if row.get('threshold_source', 'validation') != 'validation':
            raise ValueError('Reference decisions must use a validation-selected threshold')
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError('Prediction inputs mix run or checkpoint identities')
        indexed[key] = {'target': target, 'prediction': prediction, 'pair_sha256': digest}
    if not indexed:
        raise ValueError('Prediction input is empty')
    return indexed, identity


def _scores(rows, labels):
    support = len(rows)
    result = {'support': support, 'status': 'complete' if support else 'empty_group',
              'accuracy': None, 'macro_f1': None}
    for index in range(len(labels)):
        count = sum(row['target'] == index for row in rows)
        result[f'class_{index}_support'] = count
        result[f'class_{index}_fraction'] = count/support if support else None
    if support:
        true = [row['target'] for row in rows]; pred = [row['prediction'] for row in rows]
        result.update(accuracy=float(accuracy_score(true, pred)),
                      macro_f1=float(f1_score(true, pred, labels=list(range(len(labels))),
                                            average='macro', zero_division=0)))
    return result


def disagreement_rows(predictions, text_reference, image_reference, labels):
    """Partition each split using ONE fixed pair of unimodal reference exports.

    Labels only assign retrospective evaluation groups. They never condition
    corruption, reliability weights or model inference. Counts/metrics are per
    split; callers must preserve equal-split OOD averaging rather than pooling.
    """
    if (not isinstance(labels, (list, tuple)) or len(labels) < 2
            or len(set(labels)) != len(labels) or any(not isinstance(x, str) or not x for x in labels)):
        raise ValueError('Robustness analysis requires a complete unique class mapping')
    candidate, identity = _records(predictions, labels)
    text, text_identity = _records(text_reference, labels)
    image, image_identity = _records(image_reference, labels)
    for reference, reference_identity in ((text, text_identity), (image, image_identity)):
        if set(reference) != set(candidate):
            raise ValueError('Fixed reference sample coverage differs from candidate predictions')
        if any(reference_identity[key] != identity[key] for key in ('dataset', 'data_protocol')):
            raise ValueError('Fixed reference protocol differs from candidate predictions')
        if any(reference[key]['target'] != row['target'] or reference[key]['pair_sha256'] != row['pair_sha256']
               for key, row in candidate.items()):
            raise ValueError('Fixed reference targets/input pairs differ from candidate predictions')
    provenance = dict(identity)
    for prefix, reference_identity in (('text_reference', text_identity), ('image_reference', image_identity)):
        provenance.update({f'{prefix}_{key}': value for key, value in reference_identity.items()
                           if key in ('run_name', 'seed', 'checkpoint_sha256', 'evaluation_id')})
    result = []
    for split in sorted({key[0] for key in candidate}):
        selected = {key: value for key, value in candidate.items() if key[0] == split}
        groups = {name: [] for name in GROUPS}
        for key, row in selected.items():
            t = text[key]['prediction'] == row['target']; v = image[key]['prediction'] == row['target']
            name = 'both_correct' if t and v else 'text_dominant' if t else 'image_dominant' if v else 'both_wrong'
            groups[name].append(row)
        for name in GROUPS:
            metrics = _scores(groups[name], labels)
            result.append({**provenance, 'split': split, 'group': name,
                           'support_fraction': metrics['support']/len(selected), **metrics})
    return result


def normalized_robustness_auc(rows, *, severity_key='severity', metric_key='macro_f1'):
    """Normalized trapezoidal metric--severity area, never classification ROC-AUC."""
    rows = list(rows)
    if len(rows) < 2:
        raise ValueError('Robustness area requires at least two measured severity levels')
    fields = ('kind', 'modality', 'split', 'run_name', 'seed', 'checkpoint_sha256')
    for key in fields:
        if len({row.get(key) for row in rows}) != 1:
            raise ValueError(f'Robustness area cannot mix {key} curves')
    pairs = []
    for row in rows:
        severity, score = row.get(severity_key), row.get(metric_key)
        if (isinstance(severity, bool) or isinstance(score, bool)
                or not isinstance(severity, (int, float)) or not isinstance(score, (int, float))
                or not math.isfinite(severity) or not math.isfinite(score)
                or severity < 0 or not 0 <= score <= 1):
            raise ValueError('Robustness area needs finite nonnegative severities and measured [0,1] scores')
        pairs.append((float(severity), float(score)))
    pairs.sort()
    if len({x for x, _ in pairs}) != len(pairs):
        raise ValueError('Robustness severity levels must be distinct')
    width = pairs[-1][0]-pairs[0][0]
    area = sum((right[0]-left[0])*(right[1]+left[1])/2
               for left, right in zip(pairs[:-1], pairs[1:]))
    return {'normalized_auc': area/width, 'severity_min': pairs[0][0],
            'severity_max': pairs[-1][0], 'measured_levels': len(pairs),
            'metric': metric_key, 'integration': 'normalized_trapezoid_over_declared_severity'}


def _edges(values):
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        raise ValueError('Operating-region bins require explicit ordered edges')
    converted = []
    for index, value in enumerate(values):
        if value is None and index in (0, len(values)-1):
            converted.append(-math.inf if index == 0 else math.inf)
        elif (isinstance(value, bool) or not isinstance(value, (int, float))
              or not math.isfinite(value)):
            raise ValueError('Bin edges must be finite numbers, with optional unbounded outer tails')
        else:
            converted.append(float(value))
    if any(right <= left for left, right in zip(converted[:-1], converted[1:])):
        raise ValueError('Operating-region edges must be strictly increasing')
    return converted


def _bin(value, edges):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Operating-region coordinates must be finite numbers')
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        if lower <= value < upper or (index == len(edges)-2 and value == upper):
            return index
    raise ValueError('Declared operating-region bins do not cover every observation')


def operating_region_rows(records, labels, margin_edges, disagreement_edges, *,
                          margin_key='base_confidence_margin', disagreement_key='baseline_disagreement',
                          delta_margin_key='delta_true_margin', base_prediction_key='base_prediction'):
    """Report utility over locked validation bins without fitting any test bins.

    Coordinates must describe label-free baseline confidence/disagreement.
    Targets only determine retrospective correctness and signed true margins.
    All rates use the group's N denominator; missing groups have None metrics.
    """
    records = list(records)
    indexed, identity = _records(records, labels)
    margins, disagreements = _edges(margin_edges), _edges(disagreement_edges)
    members = {}
    for row in records:
        key = str(row['split']), str(row.get('id', row.get('sample_id')))
        margin_bin = _bin(row.get(margin_key), margins)
        disagreement_bin = _bin(row.get(disagreement_key), disagreements)
        base_prediction = _integer(row.get(base_prediction_key), base_prediction_key)
        if not 0 <= base_prediction < len(labels):
            raise ValueError('Baseline decision lies outside the shared class mapping')
        delta = row.get(delta_margin_key)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
            raise ValueError('Operating regions require measured finite true-margin changes')
        members.setdefault((key[0], margin_bin, disagreement_bin), []).append(
            {**indexed[key], 'base_prediction': base_prediction, 'delta_margin': float(delta)})
    result = []
    for split in sorted({key[0] for key in indexed}):
        for i in range(len(margins)-1):
            for j in range(len(disagreements)-1):
                group = members.get((split, i, j), [])
                metrics = _scores(group, labels); count = len(group)
                before = sum(row['base_prediction'] == row['target'] for row in group)
                after = sum(row['prediction'] == row['target'] for row in group)
                beneficial = sum(row['base_prediction'] != row['target'] and row['prediction'] == row['target']
                                 for row in group)
                harmful = sum(row['base_prediction'] == row['target'] and row['prediction'] != row['target']
                              for row in group)
                result.append({**identity, 'split': split, 'margin_bin': i, 'disagreement_bin': j,
                    'margin_lower': margin_edges[i], 'margin_upper': margin_edges[i+1],
                    'disagreement_lower': disagreement_edges[j], 'disagreement_upper': disagreement_edges[j+1],
                    **metrics, 'base_accuracy': before/count if count else None,
                    'delta_accuracy': (after-before)/count if count else None,
                    'wrong_to_correct_rate': beneficial/count if count else None,
                    'correct_to_wrong_rate': harmful/count if count else None,
                    'mean_delta_true_margin': sum(row['delta_margin'] for row in group)/count if count else None})
    return result
