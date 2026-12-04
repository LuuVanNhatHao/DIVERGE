"""V2-loss memory probes using the existing v1 allocation/RNG conventions."""
from __future__ import annotations

import gc
import torch
from bmrga.engine.batching import (_preserve_probe_state,_repeat_inputs,_adam_reserve_bytes,
                                  _accumulation,_selection_metadata,resolve_batching)
from bmrga.utils.runtime import progress
from .loss import teacher_targets,main_numerator


def resolve(base,cfg,model,example,device,*,training,optimizer_state_bytes=0):
    if device.type!='cuda' or base['training']['batch_size' if training else 'eval_batch_size']!='auto':
        return resolve_batching(base,model,example,device,phase='train' if training else 'evaluation',
                                optimizer_state_bytes=optimizer_state_bytes)
    settings=base['training'];candidates=sorted(set(settings['batch_size_candidates' if training else 'eval_batch_size_candidates']),reverse=True)
    # Both probes occur before this stage's Adam state is allocated. Evaluation
    # must leave room for it too; otherwise an apparently fitting eval batch
    # can fail after the first optimizer update.
    reserve=_adam_reserve_bytes(model,optimizer_state_bytes)
    free,total=torch.cuda.mem_get_info(device)
    budget=int(min(total*settings['auto_batch_memory_fraction'],torch.cuda.memory_allocated(device)+free-settings['auto_batch_reserve_gb']*1024**3))
    probes=[]
    for size in progress(candidates,base,desc='V2 CUDA memory calibration',unit='candidate'):
        oom=False;peak=None
        try:
            with _preserve_probe_state(model):
                torch.cuda.reset_peak_memory_stats(device);model.train(training)
                inputs,labels=_repeat_inputs(example,base,size,device)
                if training:
                    batch={**inputs,'labels':labels}
                    teacher=teacher_targets(model,batch)
                    output=model(**inputs)
                    loss=main_numerator(output,labels,teacher,model.cfg,legacy_cfg=base)/size
                    accumulation=_accumulation(settings,size,automatic_batch=True)
                    if accumulation>1:
                        for parameter in model.parameters():
                            if parameter.requires_grad:parameter.grad=torch.zeros_like(parameter)
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError('V2 memory probe produced nonfinite gradients')
                else:
                    with torch.inference_mode():model(**inputs,adapt=model.stage!='base')
                torch.cuda.synchronize(device);peak=int(torch.cuda.max_memory_allocated(device))
        except torch.cuda.OutOfMemoryError:oom=True
        gc.collect();torch.cuda.empty_cache()
        fits=not oom and peak+reserve<=budget
        probes.append({'batch_size':size,'peak_allocated_bytes':peak,'status':'fits' if fits else 'cuda_oom' if oom else 'headroom_exceeded'})
        print(f'V2 CUDA candidate={size} | peak={peak} | future Adam reserve={reserve} | budget={budget} | fits={fits}',flush=True)
        if fits:
            accumulation=_accumulation(settings,size,automatic_batch=True) if training else None
            return _selection_metadata(size,accumulation,'v2_loss_cuda_calibration',probes=probes,memory_budget=budget,optimizer_reserve=reserve)
    raise RuntimeError('No v2 CUDA batch candidate fits; no optimizer update performed')
