"""Bounded startup microbatch calibration without learning or test selection.

CUDA auto mode measures real model forward/backward memory for a finite YAML
candidate set. It repeats one already processed example batch, never loads an
extra dataset or pretrained checkpoint, and never steps an optimizer. This is a
memory-fit probe, not a guarantee of maximal throughput or future OOM immunity.
"""

from __future__ import annotations

from contextlib import contextmanager


import logging


import torch


from diverge.core.rng import capture_rng, restore_rng

def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value

def _selection_metadata(batch_size, accumulation, selection, *, probes=None,
                        memory_budget=None, optimizer_reserve=0):
    return {'batch_size':batch_size,'accumulation_steps':accumulation,
            'effective_batch_size':batch_size*accumulation if accumulation is not None else None,
            'selection':selection,'probes':probes or [],
            'memory_budget_bytes':memory_budget,'optimizer_reserve_bytes':optimizer_reserve}

def _accumulation(settings,batch_size,*,automatic_batch):
    configured=settings['accumulation_steps']
    if automatic_batch or configured=='auto':
        target=_positive_int(settings['effective_batch_size'],'training.effective_batch_size')
        if target%batch_size:
            raise ValueError('Resolved train microbatch must divide effective_batch_size exactly')
        return target//batch_size
    return _positive_int(configured,'training.accumulation_steps')

def _adam_reserve_bytes(model,already_allocated):
    # AMP retains the configured FP32 trainable parameters. Account conservatively
    # for two FP32 Adam moments even if an injected backbone has lower precision.
    expected=2*sum(parameter.numel()*max(4,parameter.element_size())
                   for parameter in model.parameters() if parameter.requires_grad)
    return max(0,expected-already_allocated)

@contextmanager
def _preserve_probe_state(model):
    """Restore RNG, gradients, every mode and registered buffer after each probe."""
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError('Calibrate before training: existing gradients must not be discarded')
    rng=capture_rng()
    modes=[(module,module.training) for module in model.modules()]
    buffers=[]
    for module in model.modules():
        snapshot={name:(value,None if value is None else value.detach().cpu().clone())
                  for name,value in module._buffers.items()}
        buffers.append((module,snapshot,set(module._non_persistent_buffers_set)))
    try:
        yield
    finally:
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for module,snapshot,nonpersistent in buffers:
                module._buffers.clear()
                for name,(original,saved) in snapshot.items():
                    if original is not None:
                        original.copy_(saved)
                    module._buffers[name]=original
                module._non_persistent_buffers_set.clear()
                module._non_persistent_buffers_set.update(nonpersistent)
        for module,training in modes:
            # Assign individually: a recursive train() would destroy frozen
            # encoder eval modes captured independently from the parent model.
            module.training=training
        restore_rng(rng)

def _repeat_inputs(example,cfg,batch_size,device):
    inputs={}
    for key in ('input_ids','attention_mask','pixel_values'):
        value=example.get(key)
        if not isinstance(value,torch.Tensor) or value.ndim<1 or value.shape[0]<1:
            raise ValueError(f'Calibration requires a nonempty batched tensor {key}')
        indices=torch.arange(batch_size,device=value.device)%value.shape[0]
        inputs[key]=value.detach().index_select(0,indices).to(device)
    expected_tokens=(batch_size,cfg['model']['text_max_length'])
    expected_pixels=(batch_size,3,cfg['model']['image_size'],cfg['model']['image_size'])
    if tuple(inputs['input_ids'].shape)!=expected_tokens or tuple(inputs['attention_mask'].shape)!=expected_tokens:
        raise ValueError('Calibration text tensors must use the full configured padded length')
    if tuple(inputs['pixel_values'].shape)!=expected_pixels:
        raise ValueError('Calibration pixels must use the configured processor image size')
    # A padded tensor shape alone is insufficient for a worst-case probe:
    # attention backends may unpad/pack according to this mask. Activate every
    # configured token position in the isolated probe while keeping existing
    # valid token IDs. Real data masks and the source example are untouched.
    inputs['attention_mask']=torch.ones_like(inputs['attention_mask'])
    # Never inspect dataset/test labels. Synthetic cyclic targets only create a
    # complete backward graph, whose gradients are discarded after this probe.
    labels=torch.arange(batch_size,device=device,dtype=torch.long)%cfg['model']['num_classes']
    return inputs,labels

def resolve_batching(cfg,model,example_batch,device,*,phase='train',
                     optimizer_state_bytes=0,reserve_optimizer=None):
    """Resolve a configured or automatic microbatch without mutating ``cfg``.

    ``phase='evaluation'`` also serves validation. Set ``reserve_optimizer=True``
    for validation calibrated before Adam states exist; standalone testing needs
    no such reserve. ``optimizer_state_bytes`` is the moment-state memory already
    included in current CUDA allocation, so it is not reserved twice. Resume must
    restore a saved plan instead of invoking this calibration again.
    """
    if phase not in ('train','evaluation'):
        raise ValueError('Batch calibration phase must be train or evaluation')
    training=phase=='train'
    if type(optimizer_state_bytes) is not int or optimizer_state_bytes<0:
        raise ValueError('optimizer_state_bytes must be a nonnegative integer')
    if reserve_optimizer is None:
        reserve_optimizer=training
    if type(reserve_optimizer) is not bool:
        raise ValueError('reserve_optimizer must be boolean')
    settings=cfg['training']
    selected=settings['batch_size'] if training else settings['eval_batch_size']
    if selected!='auto':
        batch_size=_positive_int(selected,f'training.{"batch_size" if training else "eval_batch_size"}')
        accumulation=_accumulation(settings,batch_size,automatic_batch=False) if training else None
        logging.info('Using configured %s microbatch=%d%s',phase,batch_size,
                     f' | accumulation={accumulation}' if training else '')
        return _selection_metadata(batch_size,accumulation,'configured')
    if device.type=='cpu':
        batch_size=_positive_int(settings['cpu_batch_size'],'training.cpu_batch_size')
        if training:
            target=_positive_int(settings['effective_batch_size'],'training.effective_batch_size')
            batch_size=max(value for value in range(1,min(batch_size,target)+1) if target%value==0)
        accumulation=_accumulation(settings,batch_size,automatic_batch=True) if training else None
        logging.info('CPU auto %s microbatch=%d%s; CUDA memory calibration not run',phase,batch_size,
                     f' | accumulation={accumulation} | effective batch={batch_size*accumulation}' if training else '')
        return _selection_metadata(batch_size,accumulation,'cpu_fallback')
    raise ValueError('Automatic CUDA allocation is resolved by the study memory probe')
