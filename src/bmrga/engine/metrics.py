"""Validated sklearn reports and validation-only binary threshold selection."""
from __future__ import annotations

import logging
import math
from statistics import NormalDist
from numbers import Integral, Real
import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             balanced_accuracy_score, f1_score, roc_auc_score)


def correctness_calibration_metrics(targets,probabilities,bins=15):
    """Binary probability-of-correctness ECE; distinct from class confidence ECE.

    Scores remain in [0,1]; signed_calibration_bias is in [-1,1].
    AP is sklearn average precision, not trapezoidal
    PR-AUC. One-class AUROC and zero-positive AP are explicitly unavailable.
    """
    from sklearn.metrics import average_precision_score,brier_score_loss
    y=np.asarray(targets);p=np.asarray(probabilities,dtype=np.float64)
    if y.ndim!=1 or not len(y) or p.shape!=y.shape or not np.isin(y,[0,1]).all():
        raise ValueError('Correctness metrics require paired nonempty binary targets and probabilities')
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any() or type(bins) is not int or bins<1:
        raise ValueError('Correctness probabilities must be finite in [0,1], with positive bins')
    indices=np.minimum((p*bins).astype(int),bins-1)
    calibration=[];ece=0.
    for index in range(bins):
        members=indices==index;n=int(members.sum())
        confidence=float(p[members].mean()) if n else None
        frequency=float(y[members].mean()) if n else None
        if n:ece+=n/len(y)*abs(confidence-frequency)
        calibration.append({'bin':index,'lower':index/bins,'upper':(index+1)/bins,
                            'samples':n,'mean_probability':confidence,'correctness_frequency':frequency})
    both=len(np.unique(y))==2
    return {'samples':len(y),'correct':int(y.sum()),'incorrect':int((1-y).sum()),'prevalence':float(y.mean()),
            'mean_probability':float(p.mean()),'signed_calibration_bias':float(p.mean()-y.mean()),
            'auroc':float(roc_auc_score(y,p)) if both else None,
            'average_precision':float(average_precision_score(y,p)) if y.any() else None,
            'error_average_precision':float(average_precision_score(1-y,1-p)) if (1-y).any() else None,
            'brier':float(brier_score_loss(y,p)),'ece':float(ece),
            'auroc_status':'defined' if both else 'undefined_single_correctness_class',
            'ap_status':'defined' if y.any() else 'undefined_no_positive_correctness',
            'error_ap_status':'defined' if (1-y).any() else 'undefined_no_errors',
            'bins':calibration}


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


def wilson_interval(correct: int, samples: int, confidence: float = 0.95) -> tuple[float, float]:
    """Within-split binomial interval; does not estimate training-seed uncertainty."""
    if type(samples) is not int or samples < 1 or type(correct) is not int or not 0 <= correct <= samples:
        raise ValueError('Wilson interval requires integer 0 <= correct <= positive samples')
    if isinstance(confidence, bool) or not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise ValueError('confidence must be within (0,1)')
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    rate = correct / samples
    denominator = 1.0 + z * z / samples
    center = (rate + z * z / (2 * samples)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / samples + z * z / (4 * samples * samples)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def calibration_metrics(y_true, probabilities, bins: int = 15) -> dict:
    """Raw-probability calibration; ECE uses argmax, independent of tuned threshold.

    Brier is the sum over all classes (range [0,2]); binary_brier uses
    positive-class probability only (range [0,1]). No test fitting occurs.
    """
    if type(bins) is not int or bins < 1:
        raise ValueError('Calibration bins must be a positive integer')
    raw = np.asarray(probabilities)
    if raw.ndim != 2:
        raise ValueError('Calibration requires a probability matrix')
    classes = _class_count(raw.shape[1])
    values = _probabilities(raw, classes)
    true = _targets(y_true, len(values), classes)
    confidence = values.max(axis=1)
    correct = values.argmax(axis=1) == true
    # Confidence 1 belongs to the last bin; confidence 0 to the first.
    indices = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    ece = 0.0
    for index in range(bins):
        mask = indices == index
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    one_hot = np.eye(classes, dtype=np.float64)[true]
    return {'argmax_ece_15' if bins == 15 else f'argmax_ece_{bins}': ece,
            'multiclass_brier': float(np.square(values - one_hot).sum(axis=1).mean()),
            'binary_brier': float(np.square(values[:, 1] - true).mean()) if classes == 2 else None}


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
    low, high = wilson_interval(int(np.count_nonzero(pred == true)), int(len(true)))
    result.update(accuracy_wilson95_low=low, accuracy_wilson95_high=high,
                  **calibration_metrics(true, probabilities))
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
