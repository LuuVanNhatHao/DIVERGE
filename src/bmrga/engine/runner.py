"""Training/validation with exact accumulation and epoch-boundary resume."""
from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import logging
import math
import json
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn import metrics as sklearn_metrics
from torch.utils.data import RandomSampler, SequentialSampler

from ..data.loader import make_loader
from ..models.encoders import load_processors
from ..models.network import BMRGANet
from ..utils.config import output_dir,validate_training_settings,validate_config
from ..utils.runtime import progress,autocast_context,init_runtime,resolve_device,resolve_precision,move_batch
from ..utils.environment import preflight
from ..utils.io import save_torch,write_csv,dump_yaml
from .metrics import tune_binary_threshold,report_and_metrics,validate_threshold_settings
from .checkpoint import (FORMAT_VERSION,validate_resume_config as _validate_resume_config,
    environment_identity,dataset_identities,capture_rng,restore_rng,
    checkpoint_payload as _checkpoint_payload,validate_resume,selection_rule,
    _retained_path,_validation_prediction_rows,_write_training_history,_write_validation_evidence,
    validate_checkpoint_finiteness)


def _safe_load(path:Path,device=None):
    # Full project state contains Python/NumPy RNG objects. Trusted local files only.
    # Keep RNG byte tensors on CPU; load_state_dict moves parameter/optimizer state.
    return torch.load(path,map_location='cpu',weights_only=False)


def _grad_scaler(precision,device):
    return torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and resolve_precision(precision,device)=='fp16')


def _optimizer(cfg,model):
    regular=[];heads=[];correctness=[]
    for name,param in model.named_parameters():
        scheduled_car=(getattr(model,'discriminative',False) and
            cfg['training']['curriculum']['stage'] in ('evidence','joint') and
            name.startswith('geometry.heads.correctness.'))
        if scheduled_car:
            correctness.append(param)
        elif param.requires_grad:
            (heads if name.startswith(('geometry.','encoders.text_proj.','encoders.vision_proj.')) else regular).append(param)
    if not regular and not heads:
        raise ValueError('No trainable parameters for the optimizer')
    groups=[{'params':regular,'lr':float(cfg['training']['learning_rate'])},
            {'params':heads,'lr':float(cfg['training']['head_learning_rate'])}]
    if correctness:
        groups.append({'params':correctness,'lr':float(cfg['training']['head_learning_rate']),'role':'correctness'})
    kwargs={'weight_decay':cfg['training']['weight_decay']}
    devices={parameter.device.type for group in groups for parameter in group['params']}
    if 'fused' in inspect.signature(torch.optim.AdamW).parameters and cfg['training']['use_fused_adamw'] and devices=={'cuda'}:
        kwargs['fused']=True
    logging.info('Optimizer backbone/main-head/CAR tensors=%d/%d/%d',len(regular),len(heads),len(correctness))
    return torch.optim.AdamW(groups,**kwargs)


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


def _device(cfg):
    return resolve_device(cfg)


def _class_weights(cfg,loader,device):
    selected=cfg['training']['class_weights']
    if selected is None:
        logging.info('Training class weighting disabled explicitly')
        return None
    if isinstance(selected,list):
        return torch.tensor(selected,device=device,dtype=torch.float32)
    if selected!='auto':
        raise ValueError('class_weights must be auto, null or explicit class weights')
    labels=np.asarray([row['label'] for row in loader.dataset.rows],dtype=np.int64)
    counts=np.bincount(labels,minlength=cfg['model']['num_classes'])
    if (counts==0).any():
        raise ValueError(f'Automatic training class weights require every class; counts={counts.tolist()}')
    weights=len(labels)/(len(counts)*counts.astype(float))
    logging.info('Training label counts=%s | class weights=%s',counts.tolist(),weights.tolist())
    return torch.tensor(weights,device=device,dtype=torch.float32)


def _finite(name,value):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'Nonfinite {name}; no optimizer/checkpoint update will be committed')


def _logits(out,labels,cfg):
    if labels.ndim!=1 or labels.numel()==0 or labels.dtype!=torch.long:
        raise ValueError('Batches require nonempty one-dimensional integer labels')
    classes=cfg['model']['num_classes']
    if ((labels<0)|(labels>=classes)).any():
        raise ValueError('Batch class index outside configured labels')
    value=out['logits'].float()
    if tuple(value.shape)!=(labels.numel(),classes):
        raise ValueError('Logits must have shape [samples,configured classes]')
    _finite('logits',value)
    return value


def _auxiliary_coefficients(cfg):
    """Optional supervision; omitted settings preserve the historical loss."""
    settings=cfg['training'].get('auxiliary_losses',{})
    names=('eta_base','eta_modality')
    if not isinstance(settings,dict) or set(settings)-set(names):
        raise ValueError('training.auxiliary_losses must contain only eta_base and eta_modality')
    result=[]
    for name in names:
        value=settings.get(name,0.)
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value<0:
            raise ValueError(f'training.auxiliary_losses.{name} must be finite and nonnegative')
        result.append(float(value))
    return tuple(result)


def _classification_numerator(out,labels,cfg,weights=None):
    """Sum the declared supervised terms using one common class-weight policy.

    The caller supplies the weighted-CE denominator for accumulation. Keeping
    that denominator separate also preserves short/unequal accumulation windows.
    Validation/test call with no weights and report classification terms only;
    the relation regularizer remains the historical separate training penalty.
    """
    if cfg.get('geometry',{}).get('objective')=='discriminative_utility':
        _logits(out,labels,cfg)
        from .discriminative_loss import discriminative_numerator
        return discriminative_numerator(out,labels,cfg,weights)
    eta_base,eta_modality=_auxiliary_coefficients(cfg)
    logits=_logits(out,labels,cfg)
    numerator=F.cross_entropy(logits,labels,weight=weights,reduction='sum')
    # Do not touch optional outputs when both coefficients are zero: legacy
    # fixtures and checkpoints need only their original logits/regularizer.
    terms=[]
    if eta_base:terms.append(('base_logits',eta_base))
    if eta_modality:terms.extend((('base_text_logits',eta_modality),('base_vision_logits',eta_modality)))
    for name,coefficient in terms:
        value=out.get(name)
        if (not isinstance(value,torch.Tensor) or value.shape!=logits.shape
                or value.device!=logits.device or not value.is_floating_point()):
            raise ValueError(f'Enabled auxiliary supervision requires paired floating {name}')
        _finite(name,value)
        numerator=numerator+coefficient*F.cross_entropy(value.float(),labels,weight=weights,reduction='sum')
    _finite('supervised objective numerator',numerator)
    return numerator


def _diagnostics(out):
    values=out.get('diagnostics',{})
    if not isinstance(values,dict):
        raise ValueError('Geometry diagnostics must be a scalar mapping')
    if not values:
        return {}
    tensors=[]
    for key,value in values.items():
        tensor=value if isinstance(value,torch.Tensor) else torch.as_tensor(value,device=out['logits'].device)
        if tensor.numel()!=1:
            raise ValueError(f'Geometry diagnostic {key} must be scalar')
        tensors.append(tensor.reshape(()).float())
    stacked=torch.stack(tensors)
    _finite('geometry diagnostics',stacked)
    return dict(zip(values,stacked.detach().cpu().tolist()))


def _accumulate_diagnostics(totals,values,samples):
    for key,value in values.items():
        if key.startswith('max_') or key.endswith('_max') or key=='constraint_violation':
            totals[key]=max(totals.get(key,-math.inf),value)
        elif key.startswith(('min_','basis_min_')) or key.endswith('_min'):
            totals[key]=min(totals.get(key,math.inf),value)
        else:
            totals[key]=totals.get(key,0.)+value*samples


def _diagnostic_summary(totals,samples,prefix):
    result={}
    for key,value in totals.items():
        extreme=key.startswith(('max_','min_','basis_min_')) or key.endswith(('_min','_max')) or key=='constraint_violation'
        result[f'{prefix}{key}']=value if extreme else value/samples
    return result


def _postfix(loss,optimizer=None,diagnostics=None,learning_rate=None):
    values={'loss':f'{loss:.5f}'}
    if optimizer is not None:
        learning_rate=next(group['lr'] for group in optimizer.param_groups if any(p.requires_grad for p in group['params']))
    if learning_rate is not None:
        values['lr']=f'{learning_rate:.2e}'
    for key,short in (('delta_t','dT'),('delta_v','dV'),('max_projected_residual','PG'),('constraint_violation','box')):
        if diagnostics is not None and key in diagnostics:
            values[short]=f'{diagnostics[key]:.3g}'
    return values


def _seed_loader_epoch(loader,seed,epoch):
    def generator(role):
        digest=hashlib.sha256(f'{seed}:{epoch}:{role}'.encode('ascii')).digest()
        return torch.Generator().manual_seed(int.from_bytes(digest[:8],'big'))
    loader.generator=generator('workers')
    if isinstance(loader.sampler,RandomSampler):
        loader.sampler.generator=generator('samples')
    elif not isinstance(loader.sampler,SequentialSampler):
        raise TypeError('Epoch-boundary resume supports RandomSampler or SequentialSampler')


def _optimizer_update(model,optimizer,scheduler,scaler,cfg,*,advance_scheduler=True):
    parameters=[parameter for parameter in model.parameters() if parameter.requires_grad and parameter.grad is not None]
    if not parameters:
        raise RuntimeError('No gradients were produced by the training objective')
    previous_scale=scaler.get_scale()
    scaler.unscale_(optimizer)
    norm_value=None
    try:
        norm=nn.utils.clip_grad_norm_(parameters,cfg['training']['max_grad_norm'],error_if_nonfinite=True)
        norm_value=float(norm.detach())
    except RuntimeError as exc:
        nonfinite=any(not torch.isfinite(parameter.grad).all() for parameter in parameters)
        if not scaler.is_enabled() or not nonfinite:
            raise FloatingPointError('Nonfinite/invalid gradient norm before optimizer update') from exc
        logging.warning('FP16 gradients nonfinite after unscale; native GradScaler will skip this optimizer update')
    scaler.step(optimizer)
    scaler.update()
    updated=not scaler.is_enabled() or scaler.get_scale()>=previous_scale
    if updated and advance_scheduler:
        scheduler.step()
    elif not updated:
        logging.warning('AMP optimizer update skipped; scheduler held at update %d',scheduler.last_epoch)
    optimizer.zero_grad(set_to_none=True)
    return updated,norm_value


def _train_epoch(model,loader,cfg,device,optimizer,scheduler,scaler,weights,epoch,*,advance_scheduler=True):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    cpu_weights=weights.detach().cpu() if weights is not None else None
    accumulation=cfg['training']['accumulation_steps']
    batches=iter(loader)
    ce_sum=ce_den=regularizer_sum=0.
    samples=seen_batches=updates=skips=0
    geometry={}
    with progress(None,cfg,total=len(loader),desc=f'Epoch {epoch}/{cfg["training"]["epochs"]} train',unit='batch') as bar:
        while True:
            # Buffer only CPU batches. This fixes partial windows and unequal
            # class-weight denominators without retaining multiple GPU graphs.
            window=list(itertools.islice(batches,accumulation))
            if not window:
                break
            window_samples=sum(batch['labels'].numel() for batch in window)
            denominator=sum(float(cpu_weights[batch['labels'].cpu()].sum()) if cpu_weights is not None
                            else batch['labels'].numel() for batch in window)
            if window_samples<=0 or not math.isfinite(denominator) or denominator<=0:
                raise ValueError('Accumulation window has no finite positive loss denominator')
            for original in window:
                batch=move_batch(original,cfg,device)
                y=batch['labels']
                count=y.numel()
                with autocast_context(cfg['training']['precision'],device):
                    out=model(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
                    numerator=_classification_numerator(out,y,cfg,weights)
                    regularizer=out['relation_regularizer']
                    if not isinstance(regularizer,torch.Tensor) or regularizer.ndim!=0:
                        raise ValueError('relation_regularizer must be a scalar tensor')
                    loss=numerator/denominator+regularizer*(count/window_samples)
                _finite(f'train loss at epoch {epoch}, samples {batch.get("id",[])}',loss)
                scaler.scale(loss).backward()
                ce_sum+=float(numerator.detach())
                ce_den+=float(cpu_weights[original['labels'].cpu()].sum()) if cpu_weights is not None else count
                regularizer_sum+=float(regularizer.detach())*count
                samples+=count;seen_batches+=1
                values=_diagnostics(out)
                _accumulate_diagnostics(geometry,values,count)
                bar.update(1)
                if seen_batches%cfg['logging']['log_every_steps']==0 or seen_batches==len(loader):
                    bar.set_postfix(**_postfix(ce_sum/ce_den+regularizer_sum/samples,optimizer,values))
            options={} if advance_scheduler else {'advance_scheduler':False}
            updated,_=_optimizer_update(model,optimizer,scheduler,scaler,cfg,**options)
            updates+=int(updated);skips+=int(not updated)
            bar.set_postfix(**_postfix(ce_sum/ce_den+regularizer_sum/samples,optimizer,values))
    if not samples or seen_batches!=len(loader):
        raise RuntimeError('Training loader empty or its length changed during the epoch')
    if not updates:
        raise RuntimeError('No optimizer update completed in this epoch; inspect AMP overflow before retrying')
    return {'train_loss':ce_sum/ce_den+regularizer_sum/samples,
            'train_classification_loss':ce_sum/ce_den,'train_relation_regularizer':regularizer_sum/samples,
            'train_samples':samples,'optimizer_steps':updates,'skipped_steps':skips,
            **_diagnostic_summary(geometry,samples,'train_geom_')}


def _batches(model,loader,cfg,device,name,*,stats=None,learning_rate=None,prediction_records=None):
    model.eval();ys=[];probabilities=[];ids=[];loss_sum=0.;geometry={}
    car_errors=None
    if prediction_records is not None:
        source=getattr(loader.dataset,'rows',None)
        if not isinstance(prediction_records,list) or prediction_records or not isinstance(source,list):
            raise ValueError('Validation capture requires an empty output list and normalized source rows')
        from ..data.schema import fingerprint
        sources={str(row['id']):row for row in source}
        if len(sources)!=len(source):raise ValueError('Validation capture source IDs are duplicated')
    with torch.inference_mode(),progress(loader,cfg,desc=name,unit='batch') as bar:
        for original in bar:
            batch=move_batch(original,cfg,device)
            y=batch['labels']
            with autocast_context(cfg['training']['precision'],device):
                out=model(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
            logits=_logits(out,y,cfg)
            loss=_classification_numerator(out,y,cfg)
            _finite(f'{name} classification loss',loss)
            proba=logits.softmax(-1)
            _finite(f'{name} probabilities',proba)
            loss_sum+=float(loss)
            targets=y.cpu().tolist();probability_values=proba.cpu().numpy()
            ys.extend(targets);probabilities.append(probability_values);ids.extend(batch['id'])
            if 'diverge' in cfg and out.get('correctness_logits') is not None:
                from .discriminative_loss import correctness_targets
                error=(out['correctness_logits'].sigmoid()-correctness_targets(out,y)).square().sum(0).double().cpu().numpy()
                car_errors=error if car_errors is None else car_errors+error
            if prediction_records is not None:
                displacement={}
                for label,suffix in (('text','t'),('vision','v')):
                    adapted,base=out.get('weights_'+suffix),out.get('base_weights_'+suffix)
                    if adapted is None and base is None:
                        displacement[label]=[None]*len(targets)
                    else:
                        if (not isinstance(adapted,torch.Tensor) or not isinstance(base,torch.Tensor) or
                                adapted.ndim!=2 or adapted.shape!=base.shape or adapted.shape[0]!=len(targets) or adapted.shape[1]<1):
                            raise ValueError('Validation displacement capture requires paired [batch,rank] weights')
                        value=(adapted.float()-base.float()).abs().mean(-1)
                        _finite('validation '+label+' displacement',value)
                        displacement[label]=value.cpu().tolist()
                for index,sample in enumerate(batch['id']):
                    if sample not in sources:raise ValueError('Validation capture returned an unknown sample ID')
                    prediction_records.append({'id':sample,'target':int(targets[index]),
                        'text_displacement':displacement['text'][index],
                        'vision_displacement':displacement['vision'][index],
                        'group_pair_sha256':fingerprint(sources[sample]),
                        **{f'prob_{c}':float(probability_values[index,c]) for c in range(cfg['model']['num_classes'])}})
            values=_diagnostics(out)
            _accumulate_diagnostics(geometry,values,y.numel())
            bar.set_postfix(**_postfix(loss_sum/len(ys),diagnostics=values,learning_rate=learning_rate))
    if not ys or len(ids)!=len(ys):
        raise ValueError(f'{name} requires nonempty correctly paired labels and sample IDs')
    if stats is not None:
        stats.update(_diagnostic_summary(geometry,len(ys),'val_geom_'))
        if car_errors is not None:
            stats.update(validation_car_brier=float(car_errors.mean()/len(ys)),
                         validation_car_text_brier=float(car_errors[0]/len(ys)),validation_car_vision_brier=float(car_errors[1]/len(ys)))
    return np.asarray(ys,dtype=np.int64),np.concatenate(probabilities),ids,loss_sum/len(ys)


def _selection_update(early,score,threshold,epoch,state):
    if not math.isfinite(score) or not math.isfinite(threshold) or not 0<=threshold<=1:
        raise FloatingPointError('Validation selection score/threshold must be finite')
    result=dict(state)
    if early['mode'] not in ('min','max') or type(epoch) is not int or epoch<1:
        raise ValueError('Validation selection requires min/max mode and a positive epoch')
    delta=early['min_delta']
    rule=selection_rule(early)
    if state.get('selection_rule',rule)!=rule:
        raise ValueError('Cannot change checkpoint selection semantics during a run')
    maximize=early['mode']=='max'
    if rule=='strict_best':
        improved=score>state['best_score'] if maximize else score<state['best_score']
        anchor=state.get('patience_anchor',state['best_score'])
        anchor_epoch=state.get('patience_epoch',state['best_epoch'])
        patience_improved=score>anchor+delta if maximize else score<anchor-delta
        result.update(selection_rule=rule,patience_anchor=float(score) if patience_improved else anchor,
                      patience_epoch=epoch if patience_improved else anchor_epoch,
                      patience_improved=patience_improved,
                      bad_epochs=0 if patience_improved else state['bad_epochs']+1)
    else:
        improved=score>state['best_score']+delta if maximize else score<state['best_score']-delta
        result['bad_epochs']=0 if improved else state['bad_epochs']+1
    result.update(threshold=float(threshold),improved=improved,is_best=improved)
    if improved:
        result.update(best_score=float(score),best_threshold=float(threshold),best_epoch=epoch)
    result['early_stopped']=bool(early['enabled'] and result['bad_epochs']>=early['patience'])
    return result


def _append_history(history,row):
    if [item.get('epoch') for item in history]!=list(range(1,len(history)+1)) or row.get('epoch')!=len(history)+1:
        raise ValueError('History append must preserve consecutive completed epoch numbering')
    return [*history,row]


def _save_checkpoint(path,payload):
    save_torch(path,payload)
    logging.info('Saved checkpoint %s | epoch=%d | validation threshold=%.6f',path,payload['epoch'],payload['threshold'])


def _recover_best(dest,checkpoint,cfg):
    if not cfg['training']['checkpoint']['save_best']:
        return None
    path=dest/'best.pt'
    expected=checkpoint['best_epoch']
    best=_safe_load(path) if path.is_file() else None
    if best is not None and best.get('epoch')==expected:
        validate_resume(best,cfg,checkpoint['data_fingerprints'],checkpoint['total_steps'],checkpoint['versions'])
        if best.get('threshold')!=checkpoint['best_threshold']:
            raise ValueError('Best checkpoint threshold differs from committed selection state')
        if best.get('best_score')!=checkpoint['best_score']:
            raise ValueError('Best checkpoint score differs from committed selection state')
        _validate_resume_config(cfg,best['config'])
        if best.get('data_fingerprints')!=checkpoint['data_fingerprints']:
            raise ValueError('Best checkpoint data identity differs from last checkpoint')
        return best
    if expected==checkpoint['epoch']:
        logging.warning('Recovering best checkpoint from committed last.pt at epoch %d',expected)
        _save_checkpoint(path,checkpoint)
        return checkpoint
    else:
        raise ValueError('Best checkpoint is missing/inconsistent and cannot be reconstructed from last.pt')


def train(cfg:dict):
    validate_config(cfg,purpose='training')
    validate_training_settings(cfg)
    validate_threshold_settings(cfg['training']['threshold'])
    dest=output_dir(cfg)
    validation_path=_retained_path(dest,cfg,'validation_predictions_file','.csv')
    history_path=_retained_path(dest,cfg,'history_file','.json')
    if validation_path is not None and not cfg['training']['checkpoint']['save_best']:
        raise ValueError('Retained validation evidence requires best-checkpoint saving')
    resume=cfg['training']['checkpoint']['resume']
    checkpoint=None
    if resume:
        if not (dest/'last.pt').is_file():
            raise FileNotFoundError(f'Resume requested but last checkpoint is missing: {dest/"last.pt"}')
        checkpoint=_safe_load(dest/'last.pt')
        if checkpoint.get('format_version')!=FORMAT_VERSION or not isinstance(checkpoint.get('config'),dict):
            raise ValueError('Resume requires the current complete checkpoint format; use explicit migration or a fresh run')
        _validate_resume_config(cfg,checkpoint['config'])
        if not {'model','optimizer','scheduler','scaler','history'}.issubset(checkpoint):
            raise ValueError('Resume checkpoint lacks required numerical training state')
        validate_checkpoint_finiteness(checkpoint)
    else:
        artifacts=('best.pt','last.pt','train_history.csv','resolved_config.yaml','runtime_config.yaml','data_fingerprints.yaml','environment_versions.yaml')
        evidence=[path for path in (validation_path,history_path) if path is not None]
        if validation_path is not None:evidence.append(validation_path.with_suffix('.manifest.yaml'))
        if any((dest/name).exists() for name in artifacts) or any(path.exists() for path in evidence):
            raise FileExistsError('Run artifacts already exist; use verified resume or a fresh YAML run_name/output_dir')
    init_runtime(cfg,'TRAIN')
    preflight(cfg)
    eta_base,eta_modality=_auxiliary_coefficients(cfg)
    if cfg['geometry'].get('objective')=='discriminative_utility':
        logging.info('Discriminative stage=%s | eta_base=%g | eta_modality=%g | evidence/CAR/utility=%s',
            cfg['training']['curriculum']['stage'],eta_base,eta_modality,cfg['training']['curriculum']['losses'])
    else:
        logging.info('Outer supervision | adapted CE + relation regularizer | eta_base=%g | eta_modality=%g',eta_base,eta_modality)
    device=_device(cfg)
    versions=environment_identity(device,cfg) if 'diverge' in cfg else environment_identity(device)
    logging.info('Loading configured pretrained processors/models; training will open train and validation only')
    tokenizer,processor=load_processors(cfg)
    from .execution import resolve_training_batches,effective_config
    automatic=any(cfg['training'][key]=='auto' for key in ('batch_size','eval_batch_size','accumulation_steps'))
    initial_cfg=copy.deepcopy(cfg)
    if checkpoint is not None and checkpoint.get('resolved_batching') is not None:
        initial_cfg=effective_config(cfg,checkpoint['resolved_batching'])
    elif automatic:
        initial_cfg['training'].update(batch_size=cfg['training']['cpu_batch_size'],
            eval_batch_size=cfg['training']['cpu_batch_size'],accumulation_steps=1,
            num_workers=0,persistent_workers=False)
    train_loader=make_loader(initial_cfg,'train',tokenizer,processor,train=True)
    val_loader=make_loader(initial_cfg,'validation',tokenizer,processor,train=False)
    fingerprints=dataset_identities(train_loader,val_loader,cfg)
    role_datasets=None
    if cfg['geometry'].get('objective')=='discriminative_utility':
        from ..data.partition import training_roles
        from ..data.loader import loader_from_dataset
        role_datasets,partition_sha=training_roles(train_loader.dataset,cfg)
        fingerprints['train_roles']={'sha256':partition_sha,'records':len(train_loader.dataset)}
        train_loader=loader_from_dataset(initial_cfg,role_datasets['fit'],train=True)
    if cfg['training'].get('data_lock_file'):
        from ..utils.io import lock_fingerprints
        from ..utils.config import path_of
        lock_fingerprints(path_of(cfg['training']['data_lock_file']),fingerprints,
            cfg['data']['dataset']+':'+cfg['data'].get('split_protocol','official')+':train_validation')
    logging.info('Train samples=%d | validation samples=%d | no test data opened',len(train_loader.dataset),len(val_loader.dataset))
    model=BMRGANet(cfg).to(device)
    if checkpoint is None and cfg['training'].get('curriculum',{}).get('initialization_checkpoint'):
        from .curriculum import initialize_stage
        initialize_stage(model,cfg,fingerprints,versions)
    runtime_cfg,batch_plan=resolve_training_batches(cfg,model,train_loader,device,checkpoint)
    if automatic and checkpoint is None:
        # Reuse already validated datasets; do not decode every image again.
        from ..data.loader import loader_from_dataset
        train_loader=loader_from_dataset(runtime_cfg,train_loader.dataset,train=True)
        val_loader=loader_from_dataset(runtime_cfg,val_loader.dataset,train=False)
    versions['resolved_precision']=batch_plan['resolved_precision']
    versions['train_microbatch']=batch_plan['train']['batch_size']
    versions['validation_microbatch']=batch_plan['validation']['batch_size']
    optimizer=_optimizer(cfg,model)
    scaler=_grad_scaler(cfg['training']['precision'],device)
    total_steps=math.ceil(len(train_loader)/runtime_cfg['training']['accumulation_steps'])*cfg['training']['epochs']
    main_total_steps=total_steps
    car_loader=None
    if role_datasets is not None and model.geometry.has_car and cfg['training']['curriculum']['stage']!='base':
        from ..data.loader import loader_from_dataset
        car_loader=loader_from_dataset(runtime_cfg,role_datasets['calibration'],train=True)
        total_steps+=math.ceil(len(car_loader)/runtime_cfg['training']['accumulation_steps'])*cfg['training']['epochs']
    scheduler=_scheduler(optimizer,cfg,main_total_steps)
    if getattr(model,'discriminative',False):versions['scheduler_total_steps']=main_total_steps
    weights=_class_weights(cfg,train_loader,device)
    early=cfg['training']['early_stopping']
    state={'best_score':-math.inf if early['mode']=='max' else math.inf,'best_threshold':.5,
           'best_epoch':0,'bad_epochs':0,'threshold':.5,'optimizer_steps':0,'early_stopped':False}
    if getattr(model,'discriminative',False):state.update(scheduler_updates=0,car_optimizer_steps=0)
    if selection_rule(early)=='strict_best':
        state.update(selection_rule='strict_best',patience_anchor=state['best_score'],patience_epoch=0)
    history=[];start=0;car_selection=None
    if checkpoint is not None:
        validate_resume(checkpoint,cfg,fingerprints,total_steps,versions)
        model.load_state_dict(checkpoint['model'])
        if 'validation_calibration' in checkpoint:
            if not hasattr(model,'geometry'):
                raise ValueError('Calibrated checkpoint requires its configured geometric head')
            model.geometry.validation_calibration=copy.deepcopy(checkpoint['validation_calibration'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        for key in state:
            state[key]=checkpoint[key]
        start=checkpoint['epoch'];history=copy.deepcopy(checkpoint['history'])
        car_selection=checkpoint.get('car_selection')
        selected=_recover_best(dest,checkpoint,cfg)
        if selected is not None and validation_path is not None:_write_validation_evidence(dest,cfg,selected)
        if not (dest/'resolved_config.yaml').exists():
            dump_yaml(dest/'resolved_config.yaml',checkpoint['config'])
        dump_yaml(dest/'resume_config.yaml',cfg)
        if cfg['logging']['save_history_csv']:
            logging.info('Restoring history CSV from authoritative checkpoint through epoch %d',start)
            write_csv(dest/'train_history.csv',history)
        _write_training_history(dest,cfg,history)
        restore_rng(checkpoint)  # LAST: reconstruction must not consume the resumed model RNG.
        logging.info('Resumed completed epoch %d | successful optimizer updates=%d',start,state['optimizer_steps'])
    else:
        dump_yaml(dest/'resolved_config.yaml',cfg)
        dump_yaml(dest/'runtime_config.yaml',{'requested':cfg,'resolved_training':runtime_cfg['training'],'batch_plan':batch_plan})
        dump_yaml(dest/'data_fingerprints.yaml',fingerprints)
        dump_yaml(dest/'environment_versions.yaml',versions)
    parameter_audit=None
    if cfg['training'].get('verify_frozen_encoders',False):
        from .parameter_audit import FrozenEncoderAudit
        parameter_audit=FrozenEncoderAudit(model,cfg,dest/'parameter_audit.yaml')
        parameter_audit.verify(start)
    from .displacement import TrainingDisplacement
    matching=TrainingDisplacement(model,val_loader,cfg,device)
    matching.initialize(checkpoint)
    if start>=cfg['training']['epochs'] or state['early_stopped']:
        logging.info('Checkpoint already completed or early-stopped; loaded state without executing another epoch')
        return {'completed_epochs':start,'resumed':resume,**state,'history':history}
    for epoch in range(start,cfg['training']['epochs']):
        _seed_loader_epoch(train_loader,cfg['project']['seed'],epoch)
        _seed_loader_epoch(val_loader,cfg['project']['seed'],epoch)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        matching_start=matching.before_epoch(epoch+1)
        training=_train_epoch(model,train_loader,runtime_cfg,device,optimizer,scheduler,scaler,weights,epoch+1)
        training.update(matching_start)
        main_updates=training['optimizer_steps']
        if car_loader is not None:
            saved_stage=cfg['training']['curriculum']['stage']
            model.configure_stage('car')
            _seed_loader_epoch(car_loader,cfg['project']['seed'],epoch)
            logging.info('CAR-only recalibration on held-out official-train role; base and JDE frozen')
            car=_train_epoch(model,car_loader,runtime_cfg,device,optimizer,scheduler,scaler,None,epoch+1,advance_scheduler=False)
            model.configure_stage(saved_stage)
            training['car_loss']=car['train_loss']
            training['car_learning_rate']=next(group['lr'] for group in optimizer.param_groups if group.get('role')=='correctness')
            training['car_optimizer_steps']=car['optimizer_steps']
            training['optimizer_steps']+=car['optimizer_steps']
            training['skipped_steps']+=car['skipped_steps']
        if parameter_audit is not None:parameter_audit.verify(epoch+1)
        state['optimizer_steps']+=training['optimizer_steps']
        if getattr(model,'discriminative',False):
            state['scheduler_updates']+=main_updates
            state['car_optimizer_steps']+=training.get('car_optimizer_steps',0)
        val_stats={}
        lr=next(group['lr'] for group in optimizer.param_groups if group['params'])
        if matching.enabled:
            training.update(matching.after_epoch(epoch+1))
        elif (getattr(model,'discriminative',False) and model.geometry.mode in ('displacement_matched_gating','direct_logit')
                and cfg['training']['curriculum']['stage']=='joint'):
            from .displacement import calibrate_discriminative_gate
            model.geometry.validation_calibration=calibrate_discriminative_gate(model,val_loader,cfg,device,epoch+1)
        if cfg['training'].get('displacement_matching',{}).get('enabled',False):
            from .calibration import calibrate_validation_displacement
            calibration_record=calibrate_validation_displacement(model,val_loader,cfg,device,epoch+1)
            if not isinstance(calibration_record,dict):
                raise ValueError('Validation displacement calibration must return its provenance mapping')
            model.geometry.validation_calibration=copy.deepcopy(calibration_record)
        captured=[] if validation_path is not None else None
        validation_options={'stats':val_stats,'learning_rate':lr}
        if captured is not None:validation_options['prediction_records']=captured
        true,proba,validation_ids,val_loss=_batches(model,val_loader,runtime_cfg,device,f'Epoch {epoch+1} validation',**validation_options)
        if cfg['model']['num_classes']==2:
            threshold,_=tune_binary_threshold(true,proba,cfg['training']['threshold'],
                progress=lambda sequence,**options:progress(sequence,cfg,**options))
        else:
            threshold=.5
        pred,_,metrics,_=report_and_metrics(true,proba,cfg['data']['labels'],threshold,cfg['evaluation']['classification_digits'])
        print(f'\n=== VALIDATION classification_report | epoch {epoch+1} | threshold={threshold:.6f} ===',flush=True)
        print(sklearn_metrics.classification_report(true,pred,labels=list(range(cfg['model']['num_classes'])),
              target_names=cfg['data']['labels'],digits=cfg['evaluation']['classification_digits'],zero_division=0),flush=True)
        score=val_loss if early['metric']=='val_loss' else metrics[early['metric']]
        if 'diverge' in cfg and cfg['training']['curriculum']['stage']=='evidence' and model.geometry.has_car:
            from .correctness_selection import update_selection
            car_selection=update_selection(car_selection,model,val_stats,epoch+1)
        state=_selection_update(early,float(score),float(threshold),epoch+1,state)
        row={**training,'epoch':epoch+1,'val_loss':val_loss,**metrics,**val_stats,
             'epoch_optimizer_steps':training['optimizer_steps'],'optimizer_steps':state['optimizer_steps'],
             'best_score':state['best_score'],'best_epoch':state['best_epoch'],
             'bad_epochs':state['bad_epochs'],'is_best':state['improved'],'learning_rate':lr}
        if getattr(model,'discriminative',False):
            row.update(scheduler_updates=state['scheduler_updates'],car_optimizer_steps_total=state['car_optimizer_steps'])
        if selection_rule(early)=='strict_best':
            row.update(selection_rule='strict_best',patience_anchor=state['patience_anchor'],
                       patience_epoch=state['patience_epoch'],patience_improved=state['patience_improved'])
        calibration=getattr(getattr(model,'geometry',None),'validation_calibration',None)
        if calibration is not None:
            row['validation_calibration_sha256']=hashlib.sha256(json.dumps(calibration,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()
        history=_append_history(history,row)
        payload=_checkpoint_payload(model,optimizer,scheduler,scaler,epoch+1,state,cfg,history,total_steps,fingerprints,versions,resolved_batching=batch_plan)
        if car_selection is not None:payload['car_selection']=car_selection
        if state['improved'] and validation_path is not None:
            payload['validation_predictions']=_validation_prediction_rows(true,proba,validation_ids,
                val_loader.dataset.rows,cfg,epoch+1,threshold,score,captured=captured)
        if device.type=='cuda':
            logging.info('Actual epoch CUDA peak allocated=%.3f GiB | reserved=%.3f GiB',
                torch.cuda.max_memory_allocated(device)/1024**3,torch.cuda.max_memory_reserved(device)/1024**3)
        # last.pt is the epoch commit. If interrupted before best.pt/CSV publication,
        # a validated resume can rebuild them from this authoritative payload.
        if cfg['training']['checkpoint']['save_last']:
            _save_checkpoint(dest/'last.pt',payload)
        if state['improved'] and cfg['training']['checkpoint']['save_best']:
            _save_checkpoint(dest/'best.pt',payload)
            _write_validation_evidence(dest,cfg,payload)
        _write_training_history(dest,cfg,history)
        if cfg['logging']['save_history_csv']:
            write_csv(dest/'train_history.csv',history)
        logging.info('Epoch %d | train loss %.6f | validation loss %.6f | %s %.6f | threshold %.6f | best epoch %d | updates %d | skipped %d',
                     epoch+1,training['train_loss'],val_loss,early['metric'],score,threshold,
                     state['best_epoch'],state['optimizer_steps'],training['skipped_steps'])
        if state['early_stopped']:
            logging.info('Early stopping committed at epoch %d | patience=%d',epoch+1,early['patience'])
            break
    logging.info('Training completed; selection and thresholds used validation only. Test evaluation is a separate command.')
    return {'completed_epochs':history[-1]['epoch'],'resumed':resume,**state,'history':history}


def evaluate(cfg:dict):
    """Keep the public engine API while isolating the test-result protocol."""
    from .evaluation import evaluate as evaluate_selected
    return evaluate_selected(cfg,batches=_batches,load_checkpoint=_safe_load)
