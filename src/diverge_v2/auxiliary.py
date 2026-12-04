"""Held-out estimator fitting: CAR -> calibration A -> utility -> calibration B."""
from __future__ import annotations

import torch
from torch.nn import functional as F
import numpy as np

from bmrga.utils.runtime import progress
from bmrga.models.evidence import evidence_features
from .data import role_loader
from .loss import unchanged_eval
from .evidence import utility_targets
from .calibration import temperature_fit,platt_fit,utility_fit
from .checkpoint import main_snapshot


def move(batch,device,nonblocking=False):
    return {k:v.to(device,non_blocking=nonblocking) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def _legacy_features(model,encoded,output):
    return output['observable_features']


def cache_role(model,role,cfg,base,seed,epoch,device,*,views):
    if role.split!='train' or role.role not in ('reliability_fit','calibration_A','calibration_B'):
        raise ValueError('Auxiliary fitting may only inspect authorized held-out official-train roles')
    records=[];seen=set()
    loader=role_loader(role,cfg,base,seed,epoch,views=views)
    with unchanged_eval(model),torch.no_grad():
        for raw in progress(loader,base,desc='Cache frozen '+role.role,unit='batch'):
            batch=move(raw,device,base['training']['non_blocking_transfer'])
            encoded=model.encode_modalities(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')})
            output=model.classify_embeddings(encoded,adapt=False)
            features=(_legacy_features(model,encoded,output) if model.legacy else
                      torch.stack([x['features'] for x in output['local']],1))
            record={'features':features.detach().cpu(),'labels':batch['labels'].cpu(),
                    'base_logits':output['base_modality_logits'].detach().cpu(),
                    'ids':list(batch['id']),'views':list(batch['view'])}
            if not model.legacy:record['local_logits']=torch.stack([x['class_logits'] for x in output['local']],1).detach().cpu()
            for identity,view in zip(record['ids'],record['views']):
                if (identity,view) in seen:raise ValueError('Duplicated calibration observation')
                seen.add((identity,view))
            records.append(record)
    expected={(row['id'],view) for row in role.rows for view in views}
    if seen!=expected:raise ValueError('Calibration cache changed source membership')
    return records


def _car(model,features):
    if model.legacy:return model.geometry.heads.correctness(features)
    return torch.cat([head(features[:,m]) for m,head in enumerate(model.estimators.car)],-1)


def _local(model,record,device):
    features=record['features'].to(device)
    local=[{'features':features[:,m]} for m in range(2)]
    logits=record['local_logits'].to(device)
    probabilities=[(logits[:,m]/model.calibration.class_temperature[m]).softmax(-1) for m in range(2)]
    reliability=model.calibration.reliability(_car(model,features)).detach()
    return local,probabilities,reliability


def refit(model,roles,cfg,base,seed,epoch,device,optimizers,budget):
    before=main_snapshot(model);parameters=model.auxiliary_parameters()
    views=cfg['roles']['auxiliary_views']
    caches={name:cache_role(model,roles[name],cfg,base,seed,epoch,device,views=views)
            for name in ('reliability_fit','calibration_A','calibration_B')}
    record={'main_snapshot_sha256':before,'sequence':['CAR_fit','calibration_A','utility_fit','calibration_B'],
        'role_ids':{name:sorted(row['id'] for row in roles[name].rows) for name in caches},
        'views':views,'snapshot_epoch':epoch,'car':[],'local_class':[],'utility':[],
        'loss_reduction':'mean over samples and two directions','optimizer_updates':{}}
    with unchanged_eval(model):
        for p in parameters['car']:p.requires_grad_(True)
        try:
            for _ in range(cfg['training']['auxiliary_epochs']):
                for batch in progress(caches['reliability_fit'],base,desc='Fit CAR on reliability role',unit='batch'):
                    features=batch['features'].to(device);labels=batch['labels'].to(device)
                    target=(batch['base_logits'].to(device).argmax(-1)==labels[:,None]).float()
                    logits=_car(model,features)
                    loss=F.binary_cross_entropy_with_logits(logits,target,reduction='mean')
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CAR loss')
                    optimizers['car'].zero_grad(set_to_none=True);loss.backward()
                    budget.step(optimizers['car'],'CAR')
        finally:
            for p in parameters['car']:p.requires_grad_(False)
        calibration=caches['calibration_A'];options=cfg['calibration']
        with torch.no_grad():
            car_logits=torch.cat([_car(model,x['features'].to(device)).cpu() for x in calibration]).numpy()
            labels=torch.cat([x['labels'] for x in calibration]).numpy()
            base_logits=torch.cat([x['base_logits'] for x in calibration]).numpy()
            if not model.legacy:local_logits=torch.cat([x['local_logits'] for x in calibration]).numpy()
            for m in range(2):
                fitted=platt_fit(car_logits[:,m],(base_logits[:,m].argmax(-1)==labels).astype(int),options)
                record['car'].append(fitted)
                model.calibration.car_slope[m]=fitted['slope'];model.calibration.car_intercept[m]=fitted['intercept']
                model.calibration.car_available[m]=fitted['qualified']
                if not model.legacy:
                    fitted=temperature_fit(local_logits[:,m],labels,options);record['local_class'].append(fitted)
                    model.calibration.class_temperature[m]=fitted['temperature'];model.calibration.class_available[m]=fitted['qualified']
        if not model.legacy:
            for p in parameters['utility']:p.requires_grad_(True)
            try:
                for _ in range(cfg['training']['auxiliary_epochs']):
                    for batch in progress(caches['reliability_fit'],base,desc='Fit directed utility on held-out role',unit='batch'):
                        local,probabilities,reliability=_local(model,batch,device)
                        gain=utility_targets(probabilities,batch['labels'].to(device),cfg['transfer']['utility_reference_gate'],cfg['transfer']['utility_clip'])
                        estimate=model.estimators.utility_logits(local,probabilities,reliability)
                        loss=F.huber_loss(estimate,gain,reduction='mean',delta=cfg['training']['utility_huber_delta'])
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite utility loss')
                        optimizers['utility'].zero_grad(set_to_none=True);loss.backward()
                        budget.step(optimizers['utility'],'utility')
            finally:
                for p in parameters['utility']:p.requires_grad_(False)
            estimates=[];gains=[]
            with torch.no_grad():
                for batch in caches['calibration_B']:
                    local,probabilities,reliability=_local(model,batch,device)
                    estimates.append(model.estimators.utility_logits(local,probabilities,reliability).cpu())
                    gains.append(utility_targets(probabilities,batch['labels'].to(device),cfg['transfer']['utility_reference_gate'],cfg['transfer']['utility_clip']).cpu())
                estimates=torch.cat(estimates).numpy();gains=torch.cat(gains).numpy()
                for m in range(2):
                    fitted=utility_fit(estimates[:,m],gains[:,m],options) if options['utility_enabled'] else {
                        'qualified':True,'status':'explicit_uncalibrated_utility_comparator','slope':1.,'intercept':0.,'samples':len(gains)}
                    record['utility'].append(fitted)
                    model.calibration.utility_slope[m]=fitted['slope'];model.calibration.utility_intercept[m]=fitted['intercept']
                    model.calibration.utility_available[m]=fitted['qualified']
        record['qualified_transfer']=bool(model.calibration.car_available.all() and model.calibration.class_available.all() and
                                          model.calibration.utility_available.all()) if not model.legacy else False
    if main_snapshot(model)!=before:raise ValueError('Auxiliary fitting changed the frozen base/local model')
    model.zero_grad(set_to_none=True)
    record['optimizer_updates']=dict(budget.by_role)
    return record
