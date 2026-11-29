"""Supervised class evidence and held-out correctness estimation.

Neither head accepts labels. Correctness targets belong to the training engine;
CAR inputs are detached to prevent its BCE from changing the base classifier.
"""
from __future__ import annotations

import math
import torch
from torch import nn


def entropy_reliability(logits):
    """Bound the entropy comparator despite FP32 rounding near uniformity."""
    probabilities=logits.softmax(-1)
    entropy=-(probabilities*probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()).sum(-1)
    return (1-entropy/math.log(probabilities.shape[-1])).clamp(0,1)


def evidence_features(text, vision, text_logits, vision_logits, distances_t, distances_v):
    pt, pv = text_logits.softmax(-1), vision_logits.softmax(-1)
    entropy = torch.stack([-(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)
                           / math.log(p.shape[-1]) for p in (pt, pv)], -1).clamp(0,1)
    margins = torch.stack([p.topk(2, -1).values.diff(dim=-1).neg().squeeze(-1)
                           for p in (pt, pv)], -1)
    return torch.cat((text, vision, text-vision, text*vision, pt, pv, pt-pv,
                      distances_t, distances_v, entropy, margins), -1)


def feature_schema(dim, classes, anchors):
    """Ordered, hashable observable schema shared by JDE, CAR and controls."""
    widths = (dim, dim, dim, dim, classes, classes, classes, anchors, anchors, 2, 2)
    names = ('text', 'vision', 'difference', 'product', 'text_probability',
             'vision_probability', 'probability_difference', 'text_distance',
             'vision_distance', 'normalized_entropy', 'probability_margin')
    offset = 0
    schema = []
    for name, width in zip(names, widths):
        schema.append({'name': name, 'start': offset, 'stop': offset + width})
        offset += width
    return schema


def modality_feature_mask(dim, classes, anchors, scope):
    """A unimodal JDE never sees a cross-modal difference/product or other tower."""
    if scope not in ('joint', 'text', 'vision'):
        raise ValueError('Evidence scope must be joint, text or vision')
    schema = feature_schema(dim, classes, anchors)
    mask = torch.ones(schema[-1]['stop']) if scope == 'joint' else torch.zeros(schema[-1]['stop'])
    if scope != 'joint':
        for field in schema:
            if field['name'] in (scope, scope + '_probability', scope + '_distance'):
                mask[field['start']:field['stop']] = 1
            if field['name'] in ('normalized_entropy', 'probability_margin'):
                mask[field['start'] + (scope == 'vision')] = 1
    return mask


class EvidenceHeads(nn.Module):
    def __init__(self, dim, classes, anchors, hidden_dim, correctness_hidden_dim, *, correctness=True,
                 evidence_scope='joint',direct_correction=False):
        super().__init__()
        inputs = 4*dim + 3*classes + 2*anchors + 4
        self.joint = nn.Sequential(nn.Linear(inputs, hidden_dim), nn.GELU())
        self.classifier = nn.Linear(hidden_dim, classes)
        self.correctness = (nn.Sequential(nn.Linear(inputs, correctness_hidden_dim), nn.GELU(),
                                          nn.Linear(correctness_hidden_dim, 2)) if correctness else None)
        if direct_correction and not correctness:raise ValueError('Information-matched logit control requires actual CAR')
        self.correctness_readout=None
        if direct_correction:
            # Additional functional weights do not perturb the shared base/head
            # initialization stream, and are included in the capacity audit.
            with torch.random.fork_rng(devices=[]):self.correctness_readout=nn.Linear(2,classes,bias=False)
        self.evidence_scope = evidence_scope
        if evidence_scope != 'joint':
            self.register_buffer('evidence_mask', modality_feature_mask(dim, classes, anchors, evidence_scope))

    def forward(self, features):
        hidden = self.joint(features if self.evidence_scope == 'joint' else features * self.evidence_mask)
        logits=self.classifier(hidden)
        correctness=self.correctness(features.detach()) if self.correctness is not None else None
        return {'evidence_logits':logits,'evidence_hidden':hidden,'correctness_logits':correctness,
                'direct_correction_logits':logits+self.correctness_readout(correctness.sigmoid())
                    if self.correctness_readout is not None else None}
