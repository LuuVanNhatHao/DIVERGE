"""Resolve hardware batching separately from the requested scientific config."""
from __future__ import annotations
import copy
import logging

from .checkpoint import capture_rng,restore_rng,validate_resolved_batching
from ..utils.runtime import resolve_precision


def effective_config(cfg,plan):
    validate_resolved_batching(cfg,plan)
    result=copy.deepcopy(cfg)
    result['training'].update(batch_size=plan['train']['batch_size'],
        eval_batch_size=plan['validation']['batch_size'],
        accumulation_steps=plan['train']['accumulation_steps'])
    return result


def resolve_training_batches(cfg,model,train_loader,device,checkpoint=None):
    if checkpoint is not None and checkpoint.get('resolved_batching') is not None:
        plan=copy.deepcopy(checkpoint['resolved_batching'])
        validate_resolved_batching(cfg,plan)
        if plan['resolved_precision']!=resolve_precision(cfg['training']['precision'],device):
            raise ValueError('Resolved AMP precision changed; exact resume requires its original runtime')
        logging.info('Restored batch plan from checkpoint; no batch recalibration on resume')
        return effective_config(cfg,plan),plan
    automatic=any(cfg['training'][key]=='auto' for key in ('batch_size','eval_batch_size','accumulation_steps'))
    if checkpoint is not None and automatic:
        raise ValueError('Auto-batch resume requires its saved resolved_batching metadata')
    from .batching import resolve_batching
    sample=None
    if automatic and device.type=='cuda':
        rng=capture_rng()
        try:
            # The engine's seed loader has zero workers and a bounded batch.
            sample=next(iter(train_loader))
        finally:
            restore_rng(rng)
    train=resolve_batching(cfg,model,sample,device,phase='train')
    validation=resolve_batching(cfg,model,sample,device,phase='evaluation',reserve_optimizer=True)
    plan={'train':train,'validation':validation,
          'resolved_precision':resolve_precision(cfg['training']['precision'],device)}
    validate_resolved_batching(cfg,plan)
    logging.info('Runtime batch plan | train=%d x accumulation=%d | validation=%d | effective=%d | precision=%s',
        train['batch_size'],train['accumulation_steps'],validation['batch_size'],
        train['batch_size']*train['accumulation_steps'],plan['resolved_precision'])
    return effective_config(cfg,plan),plan
