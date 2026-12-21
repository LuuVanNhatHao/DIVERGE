"""Training/validation with exact accumulation and epoch-boundary resume."""

from __future__ import annotations


import math


import torch


from diverge.execution import resolve_precision


def _grad_scaler(precision,device):
    return torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and resolve_precision(precision,device)=='fp16')

def _scheduler(optimizer,cfg,total_steps):
    if type(total_steps) is not int or total_steps<1:
        raise ValueError('Scheduler requires a positive planned update count')
    warmup=int(cfg['training']['warmup_ratio']*total_steps)
    def decay(step):
        if step<warmup:
            return float(step+1)/warmup
        position=min(1.,(step-warmup)/max(1,total_steps-warmup))
        return 0.5*(1.+math.cos(math.pi*position))
    functions=[(lambda step:1.) if group.get('role')=='correctness' else decay for group in optimizer.param_groups]
    return torch.optim.lr_scheduler.LambdaLR(optimizer,functions)
