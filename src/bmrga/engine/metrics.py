"""Validated sklearn reports and validation-only binary threshold selection."""
from __future__ import annotations

import logging
import math
from numbers import Integral, Real
import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             balanced_accuracy_score, f1_score, roc_auc_score)


def _class_count(classes):
    if isinstance(classes, bool) or not isinstance(classes, Integral) or classes < 2:
        raise ValueError('Classification requires an integer class count >=2')
    return int(classes)


def _threshold(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Classification threshold must be finite and within [0,1]')
    return float(value)


def _probabilities(probabilities, classes):
    values = np.asarray(probabilities)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != classes:
        raise ValueError(f'Expected nonempty probabilities with shape [samples,{classes}]')
    if values.dtype.kind not in 'fiu':
        raise ValueError('Probabilities must contain real numeric values')
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError('Probabilities must be finite and within [0,1]')
    if not np.allclose(values.sum(axis=1), 1., rtol=1e-5, atol=1e-7):
        raise ValueError('Each probability row must sum to one')
    return values


def _targets(y_true, samples, classes):
    values = np.asarray(y_true)
    if values.ndim != 1 or values.shape[0] != samples or samples == 0:
        raise ValueError('Targets must be a nonempty one-dimensional vector matching predictions')
    if values.dtype.kind not in 'iu' or np.any(values < 0) or np.any(values >= classes):
        raise ValueError(f'Targets must be integer class indices in [0,{classes-1}]')
    return values.astype(np.int64, copy=False)


def validate_threshold_settings(settings: dict) -> None:
    if type(settings['enabled']) is not bool:
        raise ValueError('threshold.enabled must be boolean')
    if settings['objective'] not in ('macro_f1', 'f1', 'balanced_accuracy'):
        raise ValueError('Threshold objective must be macro_f1, f1 or balanced_accuracy')
    low, high = _threshold(settings['min']), _threshold(settings['max'])
    if low > high:
        raise ValueError('Threshold range requires min <= max')
    count = settings['num_steps']
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 2:
        raise ValueError('threshold.num_steps must be an integer >=2')
    if settings['tie_break'] not in ('closest_to_0.5', 'lowest', 'highest'):
        raise ValueError('threshold.tie_break must be closest_to_0.5, lowest or highest')


def apply_threshold(probabilities: np.ndarray, threshold: float, classes: int) -> np.ndarray:
    classes = _class_count(classes)
    values = _probabilities(probabilities, classes)
    threshold = _threshold(threshold)
    return (values[:, 1] >= threshold).astype(np.int64) if classes == 2 else values.argmax(axis=1)


def _threshold_score(true, prediction, objective):
    if objective == 'macro_f1':
        return float(f1_score(true, prediction, labels=[0, 1], average='macro', zero_division=0))
    if objective == 'f1':
        return float(f1_score(true, prediction, pos_label=1, zero_division=0))
    return float(balanced_accuracy_score(true, prediction))


def tune_binary_threshold(y_true, probabilities, settings, progress=None) -> tuple[float, float]:
    """Select from supplied validation predictions only; no split or test lookup exists."""
    validate_threshold_settings(settings)
    values = _probabilities(probabilities, 2)
    true = _targets(y_true, values.shape[0], 2)
    if not settings['enabled']:
        pred = (values[:, 1] >= .5).astype(np.int64)
        logging.info('Validation threshold tuning disabled; using 0.5')
        return .5, _threshold_score(true, pred, settings['objective'])
    grid = np.linspace(settings['min'], settings['max'], int(settings['num_steps']))
    logging.info('Selecting binary threshold from validation predictions only: objective=%s, candidates=%d',
                 settings['objective'], len(grid))
    best = -float('inf')
    candidates = []
    iterator = progress(grid, desc='Tune validation threshold', unit='threshold') if progress else grid
    for threshold in iterator:
        pred = (values[:, 1] >= threshold).astype(np.int64)
        score = _threshold_score(true, pred, settings['objective'])
        if score > best + 1e-12:
            best, candidates = score, [float(threshold)]
        elif abs(score - best) <= 1e-12:
            candidates.append(float(threshold))
    if settings['tie_break'] == 'highest':
        chosen = max(candidates)
    elif settings['tie_break'] == 'lowest':
        chosen = min(candidates)
    else:
        distance = min(abs(value-.5) for value in candidates)
        chosen = min(value for value in candidates if abs(abs(value-.5)-distance) <= 1e-12)
    logging.info('Validation threshold selected %.8g | objective %.8g | tie_break=%s',
                 chosen, best, settings['tie_break'])
    return chosen, best


def report_and_metrics(y_true, probabilities, labels: list[str], threshold: float, digits: int):
    if (not isinstance(labels, (list, tuple)) or len(labels) < 2
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError('Class names must be distinct nonempty strings')
    if set(labels).intersection(('accuracy', 'macro avg', 'weighted avg', 'micro avg', 'samples avg')):
        raise ValueError('Class names cannot collide with sklearn report summary keys')
    if isinstance(digits, bool) or not isinstance(digits, Integral) or digits < 0:
        raise ValueError('classification_digits must be a nonnegative integer')
    classes = len(labels)
    probabilities = _probabilities(probabilities, classes)
    true = _targets(y_true, probabilities.shape[0], classes)
    threshold = _threshold(threshold)
    pred = apply_threshold(probabilities, threshold, classes)
    universe = list(range(classes))
    # Both report representations come directly from sklearn; do not hand-format.
    report = classification_report(true, pred, labels=universe, target_names=labels,
                                   digits=int(digits), zero_division=0)
    details = classification_report(true, pred, labels=universe, target_names=labels,
                                    output_dict=True, zero_division=0)
    result = {'samples': int(len(true)), 'accuracy': float(accuracy_score(true, pred)),
              'balanced_accuracy': float(balanced_accuracy_score(true, pred)),
              'macro_precision': float(details['macro avg']['precision']),
              'macro_recall': float(details['macro avg']['recall']),
              'macro_f1': float(details['macro avg']['f1-score']),
              'weighted_precision': float(details['weighted avg']['precision']),
              'weighted_recall': float(details['weighted avg']['recall']),
              'weighted_f1': float(details['weighted avg']['f1-score']),
              'threshold': threshold,
              'positive_precision': None, 'positive_recall': None, 'positive_f1': None,
              'roc_auc': None, 'roc_auc_ovr': None}
    if classes == 2:
        positive = details[labels[1]]
        result.update(positive_precision=float(positive['precision']),
                      positive_recall=float(positive['recall']),
                      positive_f1=float(positive['f1-score']))
        result['roc_auc'] = float(roc_auc_score(true, probabilities[:, 1])) if np.unique(true).size == 2 else None
    else:
        result['roc_auc_ovr'] = (float(roc_auc_score(true, probabilities, labels=universe, multi_class='ovr'))
                                 if np.unique(true).size == classes else None)
    for label in labels:
        for metric in ('precision', 'recall', 'f1-score', 'support'):
            key = f'{label}_{metric.replace("-", "_")}'
            if key in result:
                raise ValueError(f'Class name collides with aggregate metric column: {key}')
            result[key] = details[label][metric]
    return pred, report, result, confusion_matrix(true, pred, labels=universe)
