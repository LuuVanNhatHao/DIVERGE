"""Role-specific supervision; CAR labels never enter a model forward."""
from __future__ import annotations
import torch
from torch.nn import functional as F


def correctness_targets(output, labels):
    return torch.stack([(output[f'base_{modality}_logits'].detach().argmax(-1)==labels).float()
                        for modality in ('text','vision')], -1)


def discriminative_numerator(output, labels, cfg, weights=None):
    stage = output['training_stage']
    losses = cfg['training']['curriculum']['losses']
    eta = cfg['training']['auxiliary_losses']
    def ce(key):
        value = output[key]
        if value is None or value.shape != (len(labels),cfg['model']['num_classes']):
            raise ValueError(f'Declared supervision requires valid {key}')
        return F.cross_entropy(value.float(),labels,weight=weights,reduction='none')
    if cfg['model'].get('fusion_mode','bmrga')!='bmrga':
        value=ce('logits')
        if eta['eta_modality']:
            value=value+eta['eta_modality']*(ce('base_text_logits')+ce('base_vision_logits'))
        return value.sum()
    if stage == 'car':
        if weights is not None:raise ValueError('CAR BCE uses a sample denominator, not class-weighted CE')
        logits = output.get('correctness_logits')
        if logits is None:raise ValueError('CAR pass requires a correctness head')
        value = losses['eta_correctness']*F.binary_cross_entropy_with_logits(
            logits,correctness_targets(output,labels),reduction='sum')
    elif stage == 'base' or stage == 'evidence' and output.get('evidence_logits') is None:
        value = (ce('base_logits')+eta['eta_modality']*(ce('base_text_logits')+ce('base_vision_logits'))).sum()
    elif stage == 'evidence':
        value = losses['eta_evidence']*ce('evidence_logits').sum()
    else:
        final, base = ce('logits'), ce('base_logits')
        value = final+eta['eta_base']*base+eta['eta_modality']*(ce('base_text_logits')+ce('base_vision_logits'))
        if output.get('evidence_logits') is not None:
            value = value+losses['eta_evidence']*ce('evidence_logits')
        if losses['eta_utility']:
            value = value+losses['eta_utility']*F.relu(final-base.detach())
        value = value.sum()
    if not torch.isfinite(value):raise FloatingPointError('Nonfinite discriminative supervision')
    return value
