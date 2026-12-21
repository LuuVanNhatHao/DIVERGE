"""Base/evidence/joint lifecycle with epoch-boundary assembled-state resume."""

from __future__ import annotations


import itertools


import torch


from diverge.execution import progress


from diverge.core.auxiliary import move


from diverge.core.loss import teacher_targets, main_numerator, sample_denominator


class UpdateBudget:
    def __init__(self,maximum=None,*,clip=1.):
        self.maximum,self.clip=maximum,clip;self.total=0;self.by_role={}

    def step(self,optimizer,role,scaler=None):
        if self.maximum is not None and self.total>=self.maximum:
            raise RuntimeError('Hard smoke optimizer-update budget exhausted before step')
        if scaler is not None:scaler.unscale_(optimizer)
        parameters=[p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        if not parameters:raise ValueError('No active gradient for '+role)
        torch.nn.utils.clip_grad_norm_(parameters,self.clip,error_if_nonfinite=True)
        if scaler is None:optimizer.step()
        else:
            previous=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()<previous:raise FloatingPointError('AMP skipped an update; no silent scientific continuation')
        self.total+=1;self.by_role[role]=self.by_role.get(role,0)+1

def _optimizer(model,base,stage):
    settings=model.cfg['training']['stages'][stage];backbone=[];head=[]
    for name,p in model.named_parameters():
        if p.requires_grad:
            (backbone if name.startswith(('encoders.text.','encoders.vision.')) else head).append(p)
    if not backbone and not head:raise ValueError('Stage has no trainable parameters')
    groups=[{'params':p,'lr':settings[key]} for p,key in ((backbone,'encoder_lr'),(head,'head_lr')) if p]
    options={'weight_decay':base['training']['weight_decay']}
    if base['training']['use_fused_adamw'] and next(model.parameters()).device.type=='cuda':options['fused']=True
    print(f'DIVERGE {stage} optimizer: backbone tensors={len(backbone)}, head tensors={len(head)}; auxiliary heads separate',flush=True)
    return torch.optim.AdamW(groups,**options)

def _aux_optimizers(model,base):
    return {name:torch.optim.AdamW(parameters,lr=model.cfg['training']['auxiliary_lr'],
                                 weight_decay=base['training']['weight_decay'])
            for name,parameters in model.auxiliary_parameters().items() if parameters}

def _train_epoch(model,loader,base,device,optimizer,scheduler,scaler,weights,stage,epoch,budget):
    model.train();iterator=iter(loader);loss_total=0.;samples=0;windows=0
    accumulation=base['training']['accumulation_steps']
    if type(accumulation) is not int or accumulation<1:raise ValueError('Resolve accumulation before training')
    with progress(None,base,total=len(loader),desc=f'DIVERGE {stage} epoch {epoch}',unit='batch') as bar:
        while True:
            window=list(itertools.islice(iterator,accumulation))
            if not window:break
            denominator=sum(float(sample_denominator(x['labels'],None if weights is None else weights.cpu())) for x in window)
            optimizer.zero_grad(set_to_none=True)
            for original in window:
                batch=move(original,device,base['training']['non_blocking_transfer'])
                teacher=teacher_targets(model,batch)
                output=model(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')})
                numerator=main_numerator(output,batch['labels'],teacher,model.cfg,weights)
                loss=numerator/denominator
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite fit-role loss before backward')
                scaler.scale(loss).backward()
                loss_total+=float(numerator.detach());samples+=len(batch['labels'])
                residual=float(output['solver']['residual'].detach().mean())
                bar.update(1);bar.set_postfix(loss=f'{float(loss.detach()):.5f}',lr=f'{optimizer.param_groups[0]["lr"]:.2e}',residual=f'{residual:.3g}')
            budget.step(optimizer,stage,scaler);scheduler.step();windows+=1
    model.zero_grad(set_to_none=True)
    return {'train_loss_per_sample':loss_total/samples,'samples':samples,'optimizer_updates':windows,
            'learning_rate':optimizer.param_groups[0]['lr']}
