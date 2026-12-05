"""Bounded gradient ownership audit without changing parameters or optimizers."""
from __future__ import annotations

import torch
import copy
from .provenance import digest
from .auxiliary import move
from .checkpoint import main_snapshot
from .data import role_loader
from .loss import teacher_targets,main_numerator,unchanged_eval


def audit(model,role,cfg,base,seed,device):
    if role.role!='fit' or role.split!='train':raise ValueError('Gradient diagnostics require the fit role')
    before=main_snapshot(model);flags=[(p,p.requires_grad) for p in model.parameters()]
    previous=model.stage;model.configure_stage('joint')
    # Deliberately enable estimator parameters to test structural detachment.
    if not model.legacy:
        for values in model.auxiliary_parameters().values():
            for parameter in values:parameter.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    try:
        selected_role=role;audit_base=base
        if 'phase_b' in cfg:
            from bmrga.data.partition import TrainingRole
            strata=[[i for i,row in enumerate(role.rows) if row['label']==c] for c in range(model.classes)]
            for values in strata:values.sort(key=lambda i:digest([seed,role.rows[i]['id']]))
            selected=[values[j] for j in range(2) for values in strata if len(values)>j][:4]
            selected_role=TrainingRole(role.dataset,[role.indices[i] for i in selected],role.role)
            audit_base=copy.deepcopy(base);audit_base['training']['eval_batch_size']=4
        original=next(iter(role_loader(selected_role,cfg,audit_base,seed,0,teacher=True)))
        bounded={k:v[:min(4,len(original['labels']))] for k,v in original.items()}
        batch=move(bounded,device)
        with unchanged_eval(model):
            teacher=teacher_targets(model,batch)
            output=model(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')})
            loss=main_numerator(output,batch['labels'],teacher,model.cfg,legacy_cfg=base)/len(batch['labels'])
            loss.backward()
        rows=[]
        for name,parameter in model.named_parameters():
            gradient=parameter.grad
            rows.append({'parameter':name,'active':parameter.requires_grad,'gradient_present':gradient is not None,
                'finite':bool(torch.isfinite(gradient).all()) if gradient is not None else True,
                'gradient_norm':float(gradient.norm()) if gradient is not None else 0.,
                'audit_samples':len(batch['labels']),'optimizer_updates':0})
        if any(not row['finite'] for row in rows):raise FloatingPointError('Nonfinite audit gradient')
        if not model.legacy and any(p.grad is not None for values in model.auxiliary_parameters().values() for p in values):
            raise ValueError('Auxiliary estimator receives a main-fit gradient')
    finally:
        model.zero_grad(set_to_none=True);model.configure_stage(previous)
        for parameter,flag in flags:parameter.requires_grad_(flag)
    if main_snapshot(model)!=before:raise ValueError('Gradient audit changed the model snapshot')
    teachers=[]
    if teacher is not None:
        for m in range(2):
            for c in range(model.classes):
                selected=batch['labels']==c
                if not selected.any():
                    teachers.append({'modality':m,'class':c,'samples':0,'status':'no_bounded_audit_class_support'});continue
                probabilities=teacher[selected,m,c];usage=probabilities.mean(0)
                teachers.append({'modality':m,'class':c,'samples':int(selected.sum()),
                    'entropy_mean':float(-(probabilities*probabilities.clamp_min(1e-12).log()).sum(-1).mean()),
                    'effective_prototype_usage':float((-(usage*usage.clamp_min(1e-12).log()).sum()).exp()),
                    'teacher_temperature':cfg['evidence']['teacher_temperature'],'teacher_detached':not teacher.requires_grad,
                    'role':'fit','status':'bounded_clean_teacher_audit'})
    return {'gradients':rows,'teacher':teachers or [{'status':'not_applicable_v1_teacher'}]}
