"""Label-free confidence proxies computed once from base modality classifiers.

Entropy-derived confidence is not a calibrated probability of correctness.
These operations remain differentiable to the outer network, but callers must
hold their outputs fixed with respect to the inner metric optimization variable.
There are no learned parameters or checkpoint state in this module.
"""
from __future__ import annotations

import math
from numbers import Real

import torch
from torch.nn import functional as F


def _settings(settings):
    required = {'temperature_text', 'temperature_vision', 'eps'}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError(f'Reliability settings require exactly {sorted(required)}')
    result = {}
    for key in required:
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Reliability {key} must be finite and positive')
        result[key] = float(value)
    return result


def estimate_reliability(text_logits, vision_logits, settings):
    """Return FP32 confidence, uncertainty and disagreement diagnostics.

    ``entropy_t/v`` is predictive entropy divided by log(C); confidence is
    1-entropy. ``probability_margin_t/v`` uses the top two temperature-softmax
    probabilities, whereas ``base_margin_t/v`` uses the original classifier's
    top-two logit gap. Disagreement is total variation distance, and normalized
    Jensen-Shannon divergence divides the natural-log divergence by log(2).

    Stable log-domain evaluation avoids adding pseudo-mass to probabilities.
    ``eps`` controls the probability-range validation tolerance, with an FP32
    roundoff floor; it does not bias the entropy or JS expressions. Rounding
    outside mathematical ranges is clamped only after that validation.

    Inputs are paired finite floating tensors [B,C], with C in {2,3,4}. Labels
    are deliberately absent. Temperatures are declared constants, not fitted
    here; any external fitting must use authorized train/validation data only.
    """
    options = _settings(settings)
    if not isinstance(text_logits, torch.Tensor) or not isinstance(vision_logits, torch.Tensor):
        raise TypeError('Reliability inputs must be PyTorch tensors')
    if (text_logits.ndim != 2 or text_logits.shape != vision_logits.shape
            or text_logits.shape[0] < 1 or text_logits.shape[1] not in (2, 3, 4)):
        raise ValueError('Reliability requires paired nonempty [batch,2..4] logits')
    if text_logits.device != vision_logits.device:
        raise ValueError('Reliability modality logits must share a device')
    if not text_logits.is_floating_point() or not vision_logits.is_floating_point():
        raise TypeError('Reliability logits must be floating point')
    if not torch.isfinite(text_logits).all() or not torch.isfinite(vision_logits).all():
        raise ValueError('Reliability logits must be finite')

    with torch.autocast(device_type=text_logits.device.type, enabled=False):
        text, vision = text_logits.float(), vision_logits.float()
        scaled_t, scaled_v = text/options['temperature_text'], vision/options['temperature_vision']
        if not torch.isfinite(scaled_t).all() or not torch.isfinite(scaled_v).all():
            raise FloatingPointError('Reliability temperature scaling overflowed FP32')
        log_t, log_v = F.log_softmax(scaled_t, dim=-1), F.log_softmax(scaled_v, dim=-1)
        if not torch.isfinite(log_t).all() or not torch.isfinite(log_v).all():
            raise FloatingPointError('Reliability log probabilities overflowed FP32')
        p_t, p_v = log_t.exp(), log_v.exp()
        classes = text.shape[1]
        entropy_t = -(p_t*log_t).sum(-1)/math.log(classes)
        entropy_v = -(p_v*log_v).sum(-1)/math.log(classes)
        log_mixture = torch.logaddexp(log_t, log_v)-math.log(2.)
        js = .5*((p_t*(log_t-log_mixture)).sum(-1)
                  +(p_v*(log_v-log_mixture)).sum(-1))
        disagreement = .5*(p_t-p_v).abs().sum(-1)
        normalized_js = js/math.log(2.)
        tolerance = max(options['eps'], classes*torch.finfo(torch.float32).eps)
        for name, value in (('entropy_t', entropy_t), ('entropy_v', entropy_v),
                            ('disagreement', disagreement), ('normalized_js_divergence', normalized_js)):
            if not torch.isfinite(value).all() or (value < -tolerance).any() or (value > 1.+tolerance).any():
                raise FloatingPointError(f'Reliability {name} left its probability-derived range')
        entropy_t, entropy_v = entropy_t.clamp(0., 1.), entropy_v.clamp(0., 1.)
        prob_t, prob_v = p_t.topk(2, dim=-1).values, p_v.topk(2, dim=-1).values
        raw_t, raw_v = text.topk(2, dim=-1).values, vision.topk(2, dim=-1).values
        output = {
            'reliability_t': (1.-entropy_t).clamp(0., 1.),
            'reliability_v': (1.-entropy_v).clamp(0., 1.),
            'entropy_t': entropy_t, 'entropy_v': entropy_v,
            'probability_margin_t': prob_t[:, 0]-prob_t[:, 1],
            'probability_margin_v': prob_v[:, 0]-prob_v[:, 1],
            'base_margin_t': raw_t[:, 0]-raw_t[:, 1],
            'base_margin_v': raw_v[:, 0]-raw_v[:, 1],
            'disagreement': disagreement.clamp(0., 1.),
            'js_divergence': js.clamp(0., math.log(2.)),
            'normalized_js_divergence': normalized_js.clamp(0., 1.),
            'probabilities_t': p_t, 'probabilities_v': p_v,
        }
        if any(not torch.isfinite(value).all() for value in output.values()):
            raise FloatingPointError('Nonfinite reliability diagnostics after FP32 conversion')
        return output
