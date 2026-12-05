"""Base/evidence/joint lifecycle with epoch-boundary assembled-state resume."""
from __future__ import annotations

import copy
import itertools
import logging
import math
import time
import json
from pathlib import Path

import numpy as np
import torch

from bmrga.engine.runner import _scheduler,_grad_scaler
from bmrga.utils.runtime import init_runtime,resolve_device,progress
from . import checkpoint
from .auxiliary import move,refit
from .batching import resolve as resolve_batches
from .data import role_loader,sample_seed
from .loss import teacher_targets,main_numerator,sample_denominator,unchanged_eval
from .metrics import choose_threshold,score_records
from .model import DIVERGEv2
from .provenance import (source_manifest,config_identity,digest,file_hash,write_json,numerical_environment,
    read_sealed,sealed,write_csv,record_files,verify_files,write_immutable)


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
    print(f'V2 {stage} optimizer: backbone tensors={len(backbone)}, head tensors={len(head)}; auxiliary heads separate',flush=True)
    return torch.optim.AdamW(groups,**options)


def _aux_optimizers(model,base):
    return {name:torch.optim.AdamW(parameters,lr=model.cfg['training']['auxiliary_lr'],
                                 weight_decay=base['training']['weight_decay'])
            for name,parameters in model.auxiliary_parameters().items() if parameters}


def _train_epoch(model,loader,base,device,optimizer,scheduler,scaler,weights,stage,epoch,budget):
    model.train();iterator=iter(loader);loss_total=0.;samples=0;windows=0
    accumulation=base['training']['accumulation_steps']
    if type(accumulation) is not int or accumulation<1:raise ValueError('Resolve accumulation before training')
    with progress(None,base,total=len(loader),desc=f'V2 {stage} epoch {epoch}',unit='batch') as bar:
        while True:
            window=list(itertools.islice(iterator,accumulation))
            if not window:break
            denominator=sum(float(sample_denominator(x['labels'],None if weights is None else weights.cpu())) for x in window)
            optimizer.zero_grad(set_to_none=True)
            for original in window:
                batch=move(original,device,base['training']['non_blocking_transfer'])
                teacher=teacher_targets(model,batch)
                output=model(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')})
                numerator=main_numerator(output,batch['labels'],teacher,model.cfg,weights,legacy_cfg=base)
                loss=numerator/denominator
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite fit-role loss before backward')
                scaler.scale(loss).backward()
                loss_total+=float(numerator.detach());samples+=len(batch['labels'])
                residual=(float(output['solver']['residual'].detach().mean()) if not model.legacy else
                          float(output['diagnostics'].get('max_projected_residual',0.)))
                bar.update(1);bar.set_postfix(loss=f'{float(loss.detach()):.5f}',lr=f'{optimizer.param_groups[0]["lr"]:.2e}',residual=f'{residual:.3g}')
            budget.step(optimizer,stage,scaler);scheduler.step();windows+=1
    model.zero_grad(set_to_none=True)
    return {'train_loss_per_sample':loss_total/samples,'samples':samples,'optimizer_updates':windows,
            'learning_rate':optimizer.param_groups[0]['lr']}


def predict(model,loader,base,device,*,adapt,role,threshold=None,intervention='full'):
    if 'phase_b' in model.cfg:
        from .canonical import capture
        return capture(model,loader,base,device,adapt=adapt,role=role,threshold=threshold,intervention=intervention)
    records=[]
    with unchanged_eval(model),torch.no_grad():
        for original in progress(loader,base,desc='V2 predict '+role,unit='batch'):
            batch=move(original,device,base['training']['non_blocking_transfer'])
            output=model(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')},adapt=adapt,intervention=intervention)
            probabilities=output['logits'].softmax(-1).cpu().numpy()
            base_probability=output['base_logits'].softmax(-1).cpu().numpy()
            for i,identity in enumerate(batch['id']):
                record={'id':identity,'view':batch.get('view',['clean']*len(probabilities))[i],
                    'role':role,'target':int(batch['labels'][i]),'prob_0':float(probabilities[i,0]),
                    'prob_1':float(probabilities[i,1]),'base_prob_0':float(base_probability[i,0]),
                    'base_prob_1':float(base_probability[i,1])}
                if threshold is not None:record.update(prediction=int(probabilities[i,1]>=threshold),threshold=threshold)
                records.append(record)
    if len({(r['id'],r['view']) for r in records})!=len(records):raise ValueError('Predictions duplicate IDs/views')
    return records


def validate(model,role,cfg,base,seed,epoch,device):
    records=predict(model,role_loader(role,cfg,base,seed,epoch,views=cfg['selection']['views']),base,device,
                    adapt=model.stage!='base',role='development')
    threshold,_=choose_threshold(records,base['training']['threshold'],base)
    scores=[];metrics={}
    for view in cfg['selection']['views']:
        selected=[r for r in records if r['view']==view]
        score,predicted,_=score_records(selected,base['data']['labels'],threshold,print_report=True,
            title=f'V2 VALIDATION {model.stage} epoch {epoch} {view}')
        metrics[view]=score;scores.append(score['macro_f1'])
        for row,prediction in zip(selected,predicted):row.update(prediction=int(prediction),threshold=threshold,threshold_source='train_development_clean_stress')
    return records,threshold,{'mean_macro_f1':float(np.mean(scores)),'worst_view_macro_f1':min(scores),'views':metrics}


def train_run(cfg,base,item,plan,roles,role_record,run_root,*,model=None,resume=False,smoke=False,budget=None):
    from .provenance import bound_source
    started=time.perf_counter();root=Path(run_root);source=bound_source(cfg);seed=item['seed']
    if plan['config_sha256']!=config_identity(cfg,base):
        raise ValueError('Training source/config changed after immutable registration')
    from .provenance import source_continuation,root_of
    continuation=source_continuation(plan['numerical_sha256'],root_of(cfg),source)
    if smoke and (model is None or sum(len(role) for role in roles.values())>32):
        raise ValueError('Smoke requires a tiny injected encoder and at most 32 total role items')
    if smoke and 'phase_b' in cfg:
        if (sum(len(role) for role in roles.values())>8 or base['training']['batch_size']>2 or
            base['training']['eval_batch_size']>2 or budget is None or budget.maximum is None or budget.maximum>3):
            raise ValueError('Phase B smoke requires <=8 pairs, batch <=2 and an explicit <=3-update budget')
    binding={'mechanism':'diverge_v2','numerical_sha256':plan['numerical_sha256'],'config_sha256':config_identity(cfg,base),
             'numerical_environment':numerical_environment(),
             'plan_sha256':plan['sha256'],'roles_sha256':role_record['sha256'],'run_id':item['run_id'],
             'variant_sha256':item['numerical_recipe_sha256'],'seed':seed,'phase':item['phase'],'evidence_status':'smoke' if smoke else 'measured'}
    if 'phase_b' in cfg:binding['source_scope']='training'
    completed=checkpoint.verified_completion(root,binding)
    if completed is not None:
        print('Skip verified v2 training: '+item['run_id'],flush=True);return completed
    if not smoke and cfg['execution']['require_cuda'] and not torch.cuda.is_available():raise RuntimeError('Production v2 training requires researcher CUDA preflight')
    runtime=copy.deepcopy(base);runtime['project'].update(seed=seed,output_dir=str(root.parent),run_name=root.name)
    init_runtime(runtime,'DIVERGE V2 '+item['phase']);device=resolve_device(runtime)
    model=DIVERGEv2(cfg,runtime,item['variant']) if model is None else model
    model.to(device);counts=[sum(row['label']==c for row in roles['fit'].rows) for c in range(model.classes)]
    model.configure_support(counts)
    weights=None
    configured=runtime['training']['class_weights']
    if configured=='auto':weights=torch.tensor(sum(counts)/(np.array(counts)*len(counts)),dtype=torch.float32,device=device)
    elif isinstance(configured,list):weights=torch.tensor(configured,dtype=torch.float32,device=device)
    budget=budget or UpdateBudget(10 if smoke else None,clip=runtime['training']['max_grad_norm'])
    if smoke and (max(v['epochs'] for v in cfg['training']['stages'].values())>1 or len(roles['fit'])>4 or
                  runtime['training']['batch_size']>4 or budget.maximum is None or budget.maximum>10):
        raise ValueError('Hard smoke sample/epoch/batch/update limits violated')
    initial=checkpoint.main_snapshot(model);aux_optimizers=_aux_optimizers(model,runtime);auxiliary=None
    source_path=root/'source_manifest.json'
    if source_path.is_file():
        existing=json.loads(source_path.read_text(encoding='utf8'))
        if existing['numerical_sha256'] not in (plan['numerical_sha256'],source['numerical_sha256']):
            raise ValueError('Existing run numerical inventory differs')
        source_continuation(existing['numerical_sha256'],root_of(cfg),source)
    else:write_json(source_path,source)
    if continuation is not None:
        write_immutable(root/'execution_sources'/(source['numerical_sha256']+'.json'),
            {k:source[k] for k in ('mechanism','numerical_sha256','files','legacy_inventory_sha256')})
    effective={'v2':cfg,'reference':base,'arm':item,'binding':binding,
        'fresh_initial_base_sha256':initial,'encoder_revisions':{m:base['model'][m+'_revision'] for m in ('text','vision')}}
    if (root/'effective_config.json').is_file():
        if json.loads((root/'effective_config.json').read_text(encoding='utf8'))['binding']!=binding:raise ValueError('Existing configuration belongs to another run')
    else:write_json(root/'effective_config.json',effective)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    stage_records={};parent=None;resolved={}
    for stage in ('base','evidence','joint'):
        stage_root=root if stage=='joint' else root/'stages'/stage
        marker=stage_root/'stage_completion.json'
        if marker.is_file():
            saved=read_sealed(marker)
            if saved['binding']!=binding:raise ValueError('Stage receipt belongs to another v2 experiment')
            if not (stage_root/'best.pt').is_file() or file_hash(stage_root/'best.pt')!=saved['checkpoint_sha256']:
                raise ValueError('Stage checkpoint unavailable/corrupt before dependent handoff')
            parent=stage_root/'best.pt';stage_records[stage]=saved
            budget.total=saved['optimizer_updates']['total'];budget.by_role=dict(saved['optimizer_updates']['by_role'])
            continue
        model.configure_stage(stage)
        last=stage_root/'last.pt';history=[];start=0;early={'best':None,'patience_anchor':None,'bad_epochs':0,'best_epoch':None}
        if last.exists() and not resume:raise FileExistsError('Incomplete v2 run exists; use explicit --resume')
        if parent is not None and not last.exists():
            saved=checkpoint.load(parent,model,binding);model.configure_stage(stage);auxiliary=saved['auxiliary']
            for name,opt in aux_optimizers.items():
                if name in saved['aux_optimizers']:opt.load_state_dict(saved['aux_optimizers'][name])
        for key in ('batch_size','eval_batch_size','accumulation_steps'):runtime['training'][key]=base['training'][key]
        torch.manual_seed(sample_seed(seed,0,stage,'fit_rng','all')%(2**63-1))
        seed_loader=role_loader(roles['fit'],model.cfg,runtime,seed,1,training=True,teacher=True)
        inspection=None
        if last.exists():
            inspection=checkpoint.inspect(last,binding)
            resolved=inspection['resolved_runtime'];runtime['training'].update(resolved['training'])
        else:
            example=next(iter(seed_loader));model.zero_grad(set_to_none=True)
            train_plan=resolve_batches(runtime,cfg,model,example,device,training=True)
            eval_plan=resolve_batches(runtime,cfg,model,example,device,training=False)
            runtime['training'].update(batch_size=train_plan['batch_size'],eval_batch_size=eval_plan['batch_size'],accumulation_steps=train_plan['accumulation_steps'])
            resolved={'training':runtime['training'],'train_plan':train_plan,'eval_plan':eval_plan}
        optimizer=_optimizer(model,runtime,stage)
        n_updates=math.ceil(len(roles['fit'])/(runtime['training']['batch_size']*runtime['training']['accumulation_steps']))
        schedule_cfg=copy.deepcopy(runtime);schedule_cfg['training']['warmup_ratio']=base['training']['warmup_ratio']
        scheduler=_scheduler(optimizer,schedule_cfg,n_updates*cfg['training']['stages'][stage]['epochs'])
        scaler=_grad_scaler(runtime['training']['precision'],device)
        if last.exists():
            saved=checkpoint.load(last,model,binding,optimizer=optimizer,scheduler=scheduler,scaler=scaler,aux_optimizers=aux_optimizers,resume=True,payload=inspection)
            if saved['stage']!=stage:raise ValueError('Resume stage mismatch')
            history=saved['history'];start=saved['epoch'];early=saved['early_stopping'];auxiliary=saved['auxiliary']
            budget.total=saved['optimizer_updates']['total'];budget.by_role=dict(saved['optimizer_updates']['by_role'])
        stopping=base['training']['early_stopping']
        already_stopped=stopping['enabled'] and early['bad_epochs']>=stopping['patience']
        for epoch in ([] if already_stopped else range(start,cfg['training']['stages'][stage]['epochs'])):
            model.configure_stage(stage)
            loader=role_loader(roles['fit'],model.cfg,runtime,seed,epoch+1,training=True,teacher=True)
            trained=_train_epoch(model,loader,runtime,device,optimizer,scheduler,scaler,weights,stage,epoch+1,budget)
            if stage!='base':auxiliary=refit(model,roles,model.cfg,runtime,seed,epoch+1,device,aux_optimizers,budget)
            records,threshold,score=validate(model,roles['development'],model.cfg,runtime,seed,epoch+1,device)
            strict=early['best'] is None or score['mean_macro_f1']>early['best']
            if strict:early.update(best=score['mean_macro_f1'],best_epoch=epoch+1)
            delta=base['training']['early_stopping']['min_delta']
            if early['patience_anchor'] is None or score['mean_macro_f1']>early['patience_anchor']+delta:
                early.update(patience_anchor=score['mean_macro_f1'],bad_epochs=0)
            else:early['bad_epochs']+=1
            history.append({'epoch':epoch+1,'stage':stage,'threshold':threshold,**trained,**score,
                            'auxiliary_snapshot_sha256':auxiliary['main_snapshot_sha256'] if auxiliary else None})
            payload=checkpoint.state(model,optimizer,scheduler,scaler,aux_optimizers,binding=binding,stage=stage,epoch=epoch+1,
                history=history,early=early,threshold=threshold,auxiliary=auxiliary,updates={'total':budget.total,'by_role':budget.by_role})
            payload['resolved_runtime']=resolved
            checkpoint.save(last,payload)
            if strict:
                checkpoint.save(stage_root/'best.pt',payload)
                write_csv(stage_root/'development_predictions.csv',records)
                write_json(stage_root/'selected_development.json',{'threshold':threshold,'score':score,'epoch':epoch+1,
                    'source':'train_development_clean_stress','main_snapshot_sha256':payload['main_snapshot_sha256']})
                if auxiliary:write_json(stage_root/'auxiliary.json',auxiliary)
            write_json(stage_root/'history.json',history)
            print(f'V2 {item["run_id"]} {stage} epoch={epoch+1} | development MF1={score["mean_macro_f1"]:.6f} | '
                  f'worst={score["worst_view_macro_f1"]:.6f} | threshold={threshold:.4f} | best epoch={early["best_epoch"]} | '
                  f'updates={budget.total}',flush=True)
            stopping=base['training']['early_stopping']
            if stopping['enabled'] and early['bad_epochs']>=stopping['patience']:break
        selected=torch.load(stage_root/'best.pt',map_location='cpu',weights_only=False)
        record=sealed({'binding':binding,'stage':stage,'completed_epochs':len(history),'best_epoch':selected['epoch'],
            'checkpoint_sha256':file_hash(stage_root/'best.pt'),'parent_checkpoint_sha256':file_hash(parent) if parent else None,
            'score':selected['early_stopping']['best'],'threshold':selected['threshold'],
            'optimizer_updates':{'total':budget.total,'by_role':dict(budget.by_role)},
            'resumable':True,'handoff_is_optimizer_resume':False})
        write_json(marker,record);stage_records[stage]=record;parent=stage_root/'best.pt'
    selected=checkpoint.load(root/'best.pt',model,binding);model.configure_stage('joint')
    if 'phase_b' in cfg:
        # A crash after the final stage marker can resume directly into bundle
        # creation. Restore its resolved precision/batch settings even if no
        # epoch ran in this invocation (the YAML may still say "auto").
        runtime['training'].update(selected['resolved_runtime']['training'])
        from .canonical import write_bundle,load_bundle,parity
        from .provenance import read_csv
        selection=json.loads((root/'selected_development.json').read_text(encoding='utf8'))
        bundle=write_bundle(root,model,selected,selection,cfg,runtime,configuration_base=base)
        load_bundle(root,model,expected_binding=binding,cfg=cfg,base=base)
        replay=predict(model,role_loader(roles['development'],cfg,runtime,seed,selected['epoch'],views=cfg['selection']['views']),
                       runtime,device,adapt=True,role='development',threshold=selected['threshold'])
        parity_result=parity(read_csv(root/'development_predictions.csv'),replay,cfg['phase_b']['parity'],precision=runtime['training']['precision'])
        write_json(root/'prediction_parity.json',sealed({'bundle_sha256':bundle['sha256'],**parity_result}))
        if parity_result['status']!='passed':raise ValueError('Canonical selected checkpoint reload prediction parity failed')
    from .diagnostics import development_diagnostics
    diagnostic=development_diagnostics(model,roles,cfg,runtime,seed,device,selected['threshold'],root/'diagnostics',
        selected['auxiliary'],smoke=smoke,arm=item['arm'],checkpoint_sha256=file_hash(root/'best.pt'),
        selected_epoch=selected['epoch'] if 'phase_b' in cfg else 0)
    parameter_counts={'total':sum(p.numel() for p in model.parameters()),
        'trainable_joint':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'backbones':sum(p.numel() for n,p in model.named_parameters() if n.startswith(('encoders.text.','encoders.vision.'))),
        'auxiliary':sum(p.numel() for values in model.auxiliary_parameters().values() for p in values),
        'head':sum(p.numel() for n,p in model.named_parameters() if not n.startswith(('encoders.text.','encoders.vision.')))}
    from bmrga.engine.checkpoint import environment_identity
    write_json(root/'environment.json',environment_identity(device))
    write_json(root/'efficiency.json',{'elapsed_this_invocation_seconds':time.perf_counter()-started,
        'includes_encoding_auxiliary_and_diagnostics':True,'resumed_invocation':resume,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
        'cuda_measured':device.type=='cuda','flops_status':'pending_hardware_profiler_full_operator_coverage',
        'parameter_counts':parameter_counts})
    # A recovered failure is archived by its explicit continuation receipt.
    # The controller retires the transient failure marker after success.
    inputs=[p for p in root.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.npz') and p.name not in ('completion.json','failure.json')]
    return checkpoint.completion(root,binding,inputs,checkpoint_sha256=file_hash(root/'best.pt'),checkpoint_size_bytes=(root/'best.pt').stat().st_size,
        stages=stage_records,threshold=selected['threshold'],threshold_source='train_development_clean_stress',
        execution_source_sha256=source['numerical_sha256'],source_continuation_sha256=continuation['sha256'] if continuation else None,
        selected_epoch=selected['epoch'],selected_development=read_sealed(root/'stage_completion.json')['score'],
        parameter_counts=parameter_counts,qualified_transfer=selected['auxiliary']['qualified_transfer'] if selected['auxiliary'] else False,
        diagnostics=diagnostic,evidence_status='smoke' if smoke else 'measured',optimizer_updates={'total':budget.total,'by_role':budget.by_role})
