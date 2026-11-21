"""Measured within-checkpoint transitions and threshold-aware margins.

Labels appear only in retrospective metrics, never in the inner geometric
optimization or its inference interventions.
"""
from __future__ import annotations

import math

import numpy as np


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _inputs(logits, labels):
    scores = _array(logits).astype(np.float64, copy=False)
    true = _array(labels)
    if (scores.ndim != 2 or scores.shape[0] < 1 or not 2 <= scores.shape[1] <= 4
            or not np.isfinite(scores).all()):
        raise ValueError('Mechanism logits must be finite nonempty [samples,2..4]')
    if (true.shape != (len(scores),) or true.dtype.kind not in 'iu'
            or (true < 0).any() or (true >= scores.shape[1]).any()):
        raise ValueError('Mechanism labels must be paired integer class indices')
    return scores, true.astype(np.int64, copy=False)


def _threshold(value, classes):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(float(value)):
        raise ValueError('Mechanism threshold must be a finite number')
    value = float(value)
    if not 0 <= value <= 1 or (classes == 2 and not 0 < value < 1):
        raise ValueError('Binary logit-margin analysis requires threshold strictly between zero and one')
    return value


def true_class_margins(logits, labels):
    """Raw true-class logit margin, independent of a binary operating threshold."""
    scores, true = _inputs(logits, labels)
    competing = scores.copy()
    competing[np.arange(len(scores)), true] = -np.inf
    return scores[np.arange(len(scores)), true] - competing.max(axis=1)


def decision_margins(logits, labels, threshold):
    """Signed margin to the actual configured classification boundary.

    Binary: (2*y-1)*(logit_1-logit_0-logit(threshold)). For multiclass this is
    the ordinary true-class margin. Zero follows the classifier's tie rule,
    which is recorded separately by prediction-based transition indicators.
    """
    scores, true = _inputs(logits, labels)
    threshold = _threshold(threshold, scores.shape[1])
    if scores.shape[1] == 2:
        boundary = math.log(threshold)-math.log1p(-threshold)
        return (2*true-1)*(scores[:, 1]-scores[:, 0]-boundary)
    return true_class_margins(scores, true)


def _probabilities(scores, supplied):
    if supplied is None:
        shifted = scores-scores.max(axis=1, keepdims=True)
        values = np.exp(shifted)
        return values/values.sum(axis=1, keepdims=True)
    values = _array(supplied).astype(np.float64, copy=False)
    if (values.shape != scores.shape or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1., atol=1e-6, rtol=1e-5)):
        raise ValueError('Supplied mechanism probabilities must match logits and sum to one')
    return values


def transition_details(base_logits, adapted_logits, labels, threshold, *,
                       base_probabilities=None, adapted_probabilities=None):
    """Return per-sample measured transitions; all rates later use total N.

    Pass the probabilities already produced by the evaluation forward when
    exact floating-point agreement with saved predictions is required.
    """
    base, true = _inputs(base_logits, labels)
    adapted, _ = _inputs(adapted_logits, true)
    if adapted.shape != base.shape:
        raise ValueError('Base and adapted logits must have identical shapes')
    threshold = _threshold(threshold, base.shape[1])
    p0 = _probabilities(base, base_probabilities)
    p1 = _probabilities(adapted, adapted_probabilities)
    pred0 = (p0[:, 1] >= threshold).astype(np.int64) if base.shape[1] == 2 else p0.argmax(axis=1)
    pred1 = (p1[:, 1] >= threshold).astype(np.int64) if base.shape[1] == 2 else p1.argmax(axis=1)
    correct0, correct1 = pred0 == true, pred1 == true
    margin0, margin1 = true_class_margins(base, true), true_class_margins(adapted, true)
    decision0, decision1 = decision_margins(base, true, threshold), decision_margins(adapted, true, threshold)
    return {'base_prediction': pred0, 'adapted_prediction': pred1,
            'base_correct': correct0, 'adapted_correct': correct1,
            'wrong_to_correct': ~correct0 & correct1,
            'correct_to_wrong': correct0 & ~correct1,
            'true_margin_base': margin0, 'true_margin_adapted': margin1,
            'true_margin_change': margin1-margin0,
            'decision_margin_base': decision0, 'decision_margin_adapted': decision1,
            'decision_margin_change': decision1-decision0,
            'margin_degraded': decision1 < decision0,
            'argmax_flip': base.argmax(axis=1) != adapted.argmax(axis=1),
            'decision_flip': pred0 != pred1}


def transition_metrics(base_logits, adapted_logits, labels, threshold, *,
                       base_probabilities=None, adapted_probabilities=None):
    """Aggregate same-checkpoint effects without fitting any threshold or model."""
    from sklearn.metrics import f1_score
    scores, true = _inputs(base_logits, labels)
    detail = transition_details(scores, adapted_logits, true, threshold,
        base_probabilities=base_probabilities, adapted_probabilities=adapted_probabilities)
    count = len(true)
    wc, cw = int(detail['wrong_to_correct'].sum()), int(detail['correct_to_wrong'].sum())
    accuracy0, accuracy1 = float(detail['base_correct'].mean()), float(detail['adapted_correct'].mean())
    f0 = float(f1_score(true, detail['base_prediction'], labels=list(range(scores.shape[1])), average='macro', zero_division=0))
    f1 = float(f1_score(true, detail['adapted_prediction'], labels=list(range(scores.shape[1])), average='macro', zero_division=0))
    net = 100.*(wc-cw)/count
    if not math.isclose(net, 100.*(accuracy1-accuracy0), abs_tol=1e-10):
        raise ArithmeticError('Transition counts disagree with measured accuracy change')
    return {'samples': count, 'base_accuracy': accuracy0, 'adapted_accuracy': accuracy1,
            'base_macro_f1': f0, 'adapted_macro_f1': f1,
            'delta_macro_f1_pp': 100.*(f1-f0), 'delta_accuracy_pp': net,
            'wrong_to_correct_count': wc, 'correct_to_wrong_count': cw,
            'wrong_to_correct_pct': 100.*wc/count, 'correct_to_wrong_pct': 100.*cw/count,
            'net_gain_pp': net, 'mean_true_margin_change': float(detail['true_margin_change'].mean()),
            'mean_decision_margin_change': float(detail['decision_margin_change'].mean()),
            'margin_degradation_fraction': float(detail['margin_degraded'].mean()),
            'argmax_flip_fraction': float(detail['argmax_flip'].mean()),
            'decision_flip_fraction': float(detail['decision_flip'].mean())}
