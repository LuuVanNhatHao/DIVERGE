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


class EvidenceHeads(nn.Module):
    def __init__(self, dim, classes, anchors, hidden_dim, correctness_hidden_dim, *, correctness=True):
        super().__init__()
        inputs = 4*dim + 3*classes + 2*anchors + 4
        self.joint = nn.Sequential(nn.Linear(inputs, hidden_dim), nn.GELU())
        self.classifier = nn.Linear(hidden_dim, classes)
        self.correctness = (nn.Sequential(nn.Linear(inputs, correctness_hidden_dim), nn.GELU(),
                                          nn.Linear(correctness_hidden_dim, 2)) if correctness else None)

    def forward(self, features):
        hidden = self.joint(features)
        return {'evidence_logits': self.classifier(hidden), 'evidence_hidden': hidden,
                'correctness_logits': (self.correctness(features.detach())
                                       if self.correctness is not None else None)}
