"""Unimodal prototype evidence and separately supervised directed estimators."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def entropy(p):
    return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)


def js_divergence(p, q):
    middle = .5 * (p + q)
    return (.5 * ((p * (p.clamp_min(1e-12).log() - middle.clamp_min(1e-12).log())).sum(-1)
               + (q * (q.clamp_min(1e-12).log() - middle.clamp_min(1e-12).log())).sum(-1))).clamp(0, math.log(2))


def local_features(z, item):
    """Only this recipient's observables; donor information is impossible here."""
    probability = item['logits'].softmax(-1)
    margin = probability.topk(2, -1).values.diff(dim=-1).neg()
    distances = -(item['a0'])
    return torch.cat((F.normalize(z, dim=-1), item['logits'], probability,
                      distances, entropy(probability)[:, None], margin), -1)


class LocalEvidence(nn.Module):
    def __init__(self, feature_dim, classes, prototypes, hidden):
        super().__init__()
        self.classes, self.k = classes, prototypes
        self.hidden = nn.Sequential(nn.Linear(feature_dim, hidden), nn.GELU())
        self.classifier = nn.Linear(hidden, classes)
        self.conditional = nn.Linear(hidden, classes * prototypes)

    def forward(self, features):
        hidden = self.hidden(features)
        return {'features': features, 'hidden': hidden, 'class_logits': self.classifier(hidden),
                'anchor_logits': self.conditional(hidden).reshape(len(features), self.classes, self.k)}


class CalibrationState(nn.Module):
    """Persisted fitted transforms; identity buffers are never called learned."""
    def __init__(self):
        super().__init__()
        for name, value in [('class_temperature', torch.ones(2)), ('car_slope', torch.ones(2)),
                            ('car_intercept', torch.zeros(2)), ('utility_slope', torch.ones(2)),
                            ('utility_intercept', torch.zeros(2))]:
            self.register_buffer(name, value)
        for name in ('class_available', 'car_available', 'utility_available'):
            self.register_buffer(name, torch.zeros(2, dtype=torch.bool))

    def reliability(self, logits):
        return (logits * self.car_slope + self.car_intercept).sigmoid()

    def utility(self, values):
        return values * self.utility_slope + self.utility_intercept


class DirectedEstimators(nn.Module):
    """Direction index is RECIPIENT: 0=vision->text, 1=text->vision."""
    def __init__(self, feature_dim, classes, car_hidden, utility_hidden):
        super().__init__()
        self.car = nn.ModuleList([nn.Sequential(nn.Linear(feature_dim, car_hidden), nn.GELU(), nn.Linear(car_hidden, 1)) for _ in range(2)])
        utility_dim = 2 * feature_dim + 2 * classes + 3
        self.utility_heads = nn.ModuleList([nn.Sequential(nn.Linear(utility_dim, utility_hidden), nn.GELU(), nn.Linear(utility_hidden, 1)) for _ in range(2)])

    def correctness_logits(self, local):
        return torch.cat([head(local[m]['features'].detach()) for m, head in enumerate(self.car)], -1)

    def utility_logits(self, local, probabilities, reliability, donor_indices=None, donor_context=None):
        batch = len(reliability)
        index = torch.arange(batch, device=reliability.device) if donor_indices is None else donor_indices
        values = []
        for m, head in enumerate(self.utility_heads):
            n = 1 - m
            pm = probabilities[m]
            pn = probabilities[n][index] if donor_context is None else donor_context['p'][:,n]
            donor_features=local[n]['features'][index] if donor_context is None else donor_context['features'][:,n]
            donor_r=reliability[index,n:n+1] if donor_context is None else donor_context['reliability'][:,n:n+1]
            features = torch.cat((local[m]['features'], donor_features, pm, pn,
                reliability[:, m:m+1], donor_r, js_divergence(pm, pn)[:, None]), -1).detach()
            values.append(head(features))
        return torch.cat(values, -1)


def utility_targets(probabilities, labels, reference_gate, clip):
    """Train-role NLL gain; no label is accepted by the inference heads."""
    gains = []
    for m in range(2):
        pm, pn = probabilities[m].detach(), probabilities[1-m].detach()
        mixture = (1-reference_gate)*pm + reference_gate*pn
        own = pm.gather(1, labels[:, None]).squeeze(1).clamp_min(1e-12)
        mixed = mixture.gather(1, labels[:, None]).squeeze(1).clamp_min(1e-12)
        gains.append((mixed.log()-own.log()).clamp(-clip, clip))
    return torch.stack(gains, -1)


def recipient_targets(local, coefficients, estimators, calibration, options, supports,
                      *, transfer, present, alpha_h, donor_indices=None,
                      reliability_override=None, utility_override=None, h_override=None,
                      q_override=None, allowed_directions=None, donor_context=None):
    calibrated_logits=[value['class_logits'].div(calibration.class_temperature[m]) for m,value in enumerate(local)]
    probabilities = [value.softmax(-1) for value in calibrated_logits]
    conditional = [value['anchor_logits'].div(options['anchor_temperature']).softmax(-1) for value in local]
    car_logits = estimators.correctness_logits(local)
    reliability = calibration.reliability(car_logits).detach()
    if reliability_override is not None:reliability = reliability_override.detach()
    if donor_context is not None:
        if donor_indices is not None:raise ValueError('Choose batch permutation or explicit observed donor context')
        if set(donor_context)!={'features','p','reliability','present'}:raise ValueError('Invalid donor context fields')
        if any(len(value)!=len(present) for value in donor_context.values()):raise ValueError('Donor context coverage differs')
        if any(value.is_floating_point() and not torch.isfinite(value).all() for value in donor_context.values()):
            raise ValueError('Nonfinite donor observations')
    utilities_raw = estimators.utility_logits(local, probabilities, reliability, donor_indices, donor_context)
    utility = calibration.utility(utilities_raw).detach()
    if utility_override is not None:utility = utility_override.detach()
    if reliability.shape != present.shape or utility.shape != present.shape:
        raise ValueError('Reliability/utility overrides must have [batch,2] recipient shape')
    if not torch.isfinite(reliability).all() or (reliability < 0).any() or (reliability > 1).any():
        raise ValueError('Reliability must be finite in [0,1]')
    if not torch.isfinite(utility).all():raise ValueError('Nonfinite directed utility')
    batch = len(present)
    index = torch.arange(batch, device=present.device) if donor_indices is None else donor_indices
    if index.shape != (batch,) or index.dtype != torch.long or (index < 0).any() or (index >= batch).any():
        raise ValueError('Donor permutation must be a valid label-blind batch index')
    available = present & (present[index] if donor_context is None else donor_context['present']).flip(-1)
    qualified = (calibration.car_available.flip(-1) & calibration.class_available.all()
                 & calibration.utility_available)[None].expand_as(available)
    donor_r = (reliability[index] if donor_context is None else donor_context['reliability']).flip(-1)
    if transfer == 'none':gate = torch.zeros_like(reliability)
    elif transfer == 'fixed':gate = torch.full_like(reliability, options['fixed_gate'])
    elif transfer == 'directed':
        gate = options['maximum_gate'] * donor_r * torch.tanh(utility / options['utility_scale']).clamp_min(0)
        gate = gate * qualified.to(gate.dtype)
    else:raise ValueError('Unknown directed evidence policy')
    gate = gate * available.to(gate.dtype)
    if allowed_directions is not None:gate = gate * allowed_directions
    targets, q_values, h_values = [], [], []
    for m in range(2):
        donor_p=probabilities[1-m][index] if donor_context is None else donor_context['p'][:,1-m]
        q = (1-gate[:, m:m+1])*probabilities[m] + gate[:, m:m+1]*donor_p
        if q_override is not None:q = q_override[:, m]
        base = coefficients[m]['h0'].detach()
        h = conditional[m] if h_override is None else h_override[:, m]
        h = torch.where(supports[m][None, :, None], h, base)
        mixed = (1-alpha_h)*base + alpha_h*h
        targets.append((q[..., None]*mixed).flatten(1));q_values.append(q);h_values.append(mixed)
    target = torch.stack(targets, 1)
    if (target < 0).any() or not torch.allclose(target.sum(-1), torch.ones_like(target[..., 0]), atol=1e-6):
        raise ValueError('Recipient target is not a normalized anchor distribution')
    return {'targets': target, 'q': torch.stack(q_values, 1), 'h': torch.stack(h_values, 1),
            'calibrated_class_logits':torch.stack(calibrated_logits,1),
            'p': torch.stack(probabilities, 1), 'raw_h': torch.stack(conditional, 1),
            'reliability': reliability, 'utility': utility, 'gate': gate,
            'car_logits': car_logits, 'utility_raw': utilities_raw,
            'transfer_qualified': qualified & available,
            'fallback_no_qualified_donor': available & ~qualified,
            'fallback_missing_donor':~available,'unsupported_anchor_classes':~supports,
            'direction_order': ('vision_to_text', 'text_to_vision')}
