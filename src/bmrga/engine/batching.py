"""Bounded startup microbatch calibration without learning or test selection.

CUDA auto mode measures real model forward/backward memory for a finite YAML
candidate set. It repeats one already processed example batch, never loads an
extra dataset or pretrained checkpoint, and never steps an optimizer. This is a
memory-fit probe, not a guarantee of maximal throughput or future OOM immunity.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import logging
import math
from numbers import Real

import torch
from torch.nn import functional as F

from ..utils.runtime import autocast_context, progress
from .checkpoint import capture_rng, restore_rng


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


def _run_model_probe(model,example,cfg,device,batch_size,training):
    """One real forward/backward; state restoration is the caller's responsibility."""
    inputs,labels=_repeat_inputs(example,cfg,batch_size,device)
    model.train(training)
    accumulation=_accumulation(cfg['training'],batch_size,automatic_batch=True) if training else None
    if training and accumulation>1:
        # Later microbatches in a real accumulation window retain all gradients
        # from earlier ones. Include those allocations before this forward;
        # otherwise a first-microbatch-only probe can understate peak memory.
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.grad=torch.zeros_like(parameter)
    context=torch.enable_grad() if training else torch.inference_mode()
    with context,autocast_context(cfg['training']['precision'],device):
        output=model(**inputs)
        logits=output['logits'].float()
        if tuple(logits.shape)!=(batch_size,cfg['model']['num_classes']) or not torch.isfinite(logits).all():
            raise FloatingPointError('Calibration requires finite correctly shaped class logits')
        if training:
            regularizer=output['relation_regularizer']
            if not isinstance(regularizer,torch.Tensor) or regularizer.ndim!=0:
                raise ValueError('Calibration relation_regularizer must be a scalar tensor')
            from .runner import _classification_numerator
            loss=(_classification_numerator(output,labels,cfg)/labels.numel()+regularizer)/accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite calibration loss; inspect model before training')
            loss.backward()
            gradients=[parameter.grad for parameter in model.parameters()
                       if parameter.requires_grad and parameter.grad is not None]
            if not gradients or any(not torch.isfinite(value).all() for value in gradients):
                raise FloatingPointError('Calibration produced missing/nonfinite train gradients')
        else:
            probabilities=logits.softmax(dim=-1)
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError('Nonfinite calibration probabilities')
            # Match the evaluation batch's host-copy lifetime, without returning
            # predictions or computing any scientific metric from probe targets.
            probabilities.cpu().numpy()


def _cuda_probe(model,example,cfg,device,batch_size,training):
    with _preserve_probe_state(model):
        torch.cuda.reset_peak_memory_stats(device)
        _run_model_probe(model,example,cfg,device,batch_size,training)
        torch.cuda.synchronize(device)
        return int(torch.cuda.max_memory_allocated(device))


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
    if device.type!='cuda':
        raise ValueError('Automatic batching supports CPU or CUDA only')
    candidates=settings['batch_size_candidates'] if training else settings['eval_batch_size_candidates']
    if not isinstance(candidates,list) or not candidates or any(type(value) is not int or value<1 for value in candidates):
        raise ValueError('Automatic batch candidates must be a nonempty positive-integer list')
    # Try the largest requested size first. Memory need not be strictly monotone
    # because kernels and accumulation-buffer lifetimes can differ by size.
    candidates=sorted(set(candidates),reverse=True)
    if training:
        target=_positive_int(settings['effective_batch_size'],'training.effective_batch_size')
        if any(value>target or target%value for value in candidates):
            raise ValueError('Every automatic train microbatch candidate must divide effective_batch_size')
    fraction=settings['auto_batch_memory_fraction'];reserve_gb=settings['auto_batch_reserve_gb']
    if isinstance(fraction,bool) or not isinstance(fraction,Real) or not math.isfinite(fraction) or not 0<fraction<1:
        raise ValueError('auto_batch_memory_fraction must be finite in (0,1)')
    if isinstance(reserve_gb,bool) or not isinstance(reserve_gb,Real) or not math.isfinite(reserve_gb) or reserve_gb<0:
        raise ValueError('auto_batch_reserve_gb must be finite and nonnegative')
    torch.cuda.empty_cache()
    free,total=torch.cuda.mem_get_info(device)
    allocated=torch.cuda.memory_allocated(device)
    budget=max(0,int(min(fraction*total,allocated+free-reserve_gb*1024**3)))
    reserve=_adam_reserve_bytes(model,optimizer_state_bytes) if reserve_optimizer else 0
    logging.info('Calibrating CUDA %s batches | budget=%.1f MiB | future Adam reserve=%.1f MiB | candidates=%s',
                 phase,budget/1024**2,reserve/1024**2,candidates)
    probes=[];chosen=None
    with progress(candidates,cfg,desc=f'Calibrate CUDA {phase} microbatch',unit='candidate') as bar:
        for candidate in bar:
            logging.info('CUDA %s calibration forward%s | microbatch=%d',phase,
                         '/backward' if training else '',candidate)
            oom=False
            try:
                peak=_cuda_probe(model,example_batch,cfg,device,candidate,training)
            except torch.cuda.OutOfMemoryError:
                oom=True
            # Leave the exception scope before freeing caches so traceback frames
            # cannot keep failed activation allocations alive during cleanup.
            gc.collect()
            torch.cuda.empty_cache()
            if oom:
                probes.append({'batch_size':candidate,'status':'cuda_oom','peak_allocated_bytes':None})
                logging.warning('CUDA startup calibration OOM at batch %d; trying the next smaller candidate',candidate)
                continue
            fits=peak+reserve<=budget
            probes.append({'batch_size':candidate,'status':'fits' if fits else 'headroom_exceeded',
                           'peak_allocated_bytes':peak})
            bar.set_postfix(batch=candidate,peak_MiB=f'{peak/1024**2:.1f}',fits=fits)
            logging.info('CUDA %s candidate=%d | peak=%.1f MiB | with future Adam=%.1f MiB | fits=%s',
                         phase,candidate,peak/1024**2,(peak+reserve)/1024**2,fits)
            if fits:
                chosen=candidate
                break
    if chosen is None:
        raise RuntimeError('No CUDA microbatch candidate fits the configured memory budget. '
                           'Free GPU memory or adjust the YAML candidate/headroom/model settings; no training update was run.')
    accumulation=_accumulation(settings,chosen,automatic_batch=True) if training else None
    torch.cuda.reset_peak_memory_stats(device)
    logging.info('Resolved CUDA %s microbatch=%d%s; largest fitting tested candidate, not a throughput/100%% VRAM guarantee',
                 phase,chosen,f' | accumulation={accumulation} | effective batch={chosen*accumulation}' if training else '')
    return _selection_metadata(chosen,accumulation,'cuda_calibration',probes=probes,
                               memory_budget=budget,optimizer_reserve=reserve)
