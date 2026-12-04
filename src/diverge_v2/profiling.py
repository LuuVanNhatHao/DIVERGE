"""Measured head-operator FLOPs, with explicit profiler coverage limits."""
from __future__ import annotations

import torch


def counted_forward(function,samples):
    if type(samples) is not int or samples<1:raise ValueError('Positive bounded profiling sample count required')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,with_flops=True) as profile:
        with torch.no_grad():function()
    counted={event.key:int(event.flops) for event in profile.key_averages() if event.flops}
    uncovered=sorted({event.key for event in profile.key_averages() if event.key.startswith('aten::') and not event.flops})
    total=sum(counted.values())
    return {'status':'measured_supported_operator_lower_bound','samples':samples,
        'counted_operator_flops':total,'counted_operator_flops_per_sample':total/samples,
        'counted_operators':counted,'operators_without_flop_formulas':uncovered,
        'scope':'cached-representation head forward; excludes encoders, backward and data loading',
        'not_total_model_flops':True,'training_optimizer_updates':0}
