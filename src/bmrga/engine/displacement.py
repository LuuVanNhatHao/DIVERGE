"""Validation-only matching for independently trained correction controls.

The bounded search fits one scalar, not a per-modality/per-sample oracle. A
two-component target may be unattainable; that outcome remains explicit.
"""
from __future__ import annotations
import csv
import copy
import hashlib
import json
import logging
import math
import numpy as np
import torch
import yaml

from ..utils.config import path_of
from ..utils.runtime import move_batch,progress
from .checkpoint import environment_identity


def match_scale(measure,target,relative_tolerance,settings):
    """Minimize the worst component's normalized error on a positive interval.

Mean absolute box displacement is nondecreasing along a fixed direction from
the feasible base. Centered logit L2 is nondecreasing in exact arithmetic.
Their decreasing under-shoot and increasing over-shoot envelopes intersect at
the scalar minimax solution. Geometric bisection resolves tiny positive scales
without encoder reruns. FP32 plateaus/roundoff are retained, not idealized away.
"""
    from ..utils.discriminative_config import validate_match_search
    validate_match_search(settings)
    target=np.asarray(target,dtype=np.float64)
    if target.ndim!=1 or not len(target) or not np.isfinite(target).all() or (target<0).any():
        raise ValueError('Matching targets must be a finite nonnegative vector')
    if not math.isfinite(relative_tolerance) or relative_tolerance<0:
        raise ValueError('Matching relative tolerance must be finite and nonnegative')
    absolute=settings['absolute_displacement_tolerance']
    allowance=relative_tolerance*target+absolute
    trace={}
    def evaluate(scale):
        scale=float(scale)
        if scale not in trace:
            values=np.asarray(measure(scale),dtype=np.float64)
            if values.ndim!=2 or values.shape[1]!=len(target) or not len(values) or not np.isfinite(values).all() or (values<0).any():
                raise ValueError('Displacement measurements must be nonempty finite nonnegative sample vectors')
            mean=values.mean(0);error=np.abs(mean-target)/allowance
            trace[scale]={'scale':scale,'achieved':mean.tolist(),'maximum_normalized_error':float(error.max()),
                'mean_normalized_error':float(error.mean()),
                'undershoot':float(((target-mean)/allowance).max()),
                'overshoot':float(((mean-target)/allowance).max())}
        return trace[scale]
    zero_target=bool((target<=absolute).all())
    if zero_target:
        evaluate(0.)
    else:
        lower,upper=settings['minimum_scale'],settings['maximum_scale']
        evaluate(1.)
        low,high=evaluate(lower),evaluate(upper)
        if low['undershoot']>low['overshoot'] and high['undershoot']<high['overshoot']:
            for _ in range(settings['max_iterations']):
                middle=math.exp((math.log(lower)+math.log(upper))/2)
                value=evaluate(middle)
                if value['undershoot']>value['overshoot']:lower=middle
                else:upper=middle
                if upper/lower-1<=settings['relative_scale_tolerance']:break
    best=min(trace.values(),key=lambda row:(row['maximum_normalized_error'],row['mean_normalized_error'],abs(row['scale']-1.),row['scale']))
    return {'scale':best['scale'],'status':'matched' if best['maximum_normalized_error']<=1. else 'outside_tolerance',
        'target':target.tolist(),'achieved':best['achieved'],'maximum_normalized_error':best['maximum_normalized_error'],
        'relative_tolerance':relative_tolerance,'absolute_displacement_tolerance':absolute,
        'component_absolute_tolerances':allowance.tolist(),'zero_target':zero_target,
        'objective':'minimize_maximum_component_absolute_error_over_relative_plus_absolute_allowance',
        'method':settings['method'],'settings':dict(settings),'candidate_trace':list(trace.values()),
        'guarantee':'bounded monotone-profile scalar search; FP32 roundoff and finite iterations, not an exact solver certificate'}


def _observed(output,direct):
    if direct:
        delta=output['logits']-output['base_logits'];delta=delta-delta.mean(-1,keepdim=True)
        return delta.norm(dim=-1)[:,None].cpu().numpy()
    return np.stack([(output[f'weights_{m}']-output[f'base_weights_{m}']).abs().mean(-1).cpu().numpy() for m in ('t','v')],-1)


def _bounded_match(model,loader,cfg,device,target,tolerance):
    """Cache validation directions once; verify the winner through the real head."""
    direct=model.geometry.mode=='direct_logit';cached=[];ids=[]
    logging.info('Cache validation-only correction directions; no labels or test predictions enter scale fitting')
    with torch.inference_mode():
        for original in progress(loader,cfg,desc='Cache validation matching directions',unit='batch'):
            batch=move_batch(original,cfg,device)
            encoded=model.encode_modalities(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
            output=model.classify_embeddings(encoded,displacement_scale=1.,return_research_state=True,return_solver_state=True)
            direction=output['research_state']['modulation_direction']
            if direction is None:raise ValueError('Displacement matching requires an active joint correction branch')
            problem=output['solver_state']['problem']
            cached.append({'encoded':{key:value.cpu() for key,value in encoded.items()},
                'direction':direction.cpu(),'base':output['base_logits'].cpu() if direct else problem['base'].cpu(),
                'lower':None if direct else problem['lower'].cpu(),'upper':None if direct else problem['upper'].cpu()})
            ids.extend(batch['id'])
        expected=[row['id'] for row in loader.dataset.rows]
        if len(ids)!=len(set(ids)) or sorted(ids)!=sorted(expected):
            raise ValueError('Validation loader must visit every matching reference sample exactly once')
        def measure(scale):
            observed=[]
            for item in cached:
                base=item['base'];adapted=base+scale*item['direction']
                if direct:
                    delta=adapted-base;delta=delta-delta.mean(-1,keepdim=True)
                    value=delta.norm(dim=-1)[:,None]
                else:
                    delta=model.geometry._project(adapted,item)-base
                    value=torch.stack([part.abs().mean(-1) for part in delta.split(model.geometry.rank,-1)],-1)
                observed.append(value.numpy())
            if not observed:raise ValueError('Cannot match displacement on empty validation data')
            return np.concatenate(observed)
        settings=cfg['evaluation']['discriminative']['settings']['match_search']
        logging.info('Fit bounded minimax validation scale | interval=[%g,%g] | iterations<=%d',
            settings['minimum_scale'],settings['maximum_scale'],settings['max_iterations'])
        search=match_scale(measure,target,tolerance,settings)
        model.geometry._displacement_scale.fill_(search['scale'])
        scale=float(model.geometry._displacement_scale.item())
        native=[]
        for item in progress(cached,cfg,desc='Verify selected validation scale through native head',unit='batch'):
            encoded=move_batch(item['encoded'],cfg,device)
            native.append(_observed(model.classify_embeddings(encoded,displacement_scale=scale),direct))
        actual=np.concatenate(native).astype(np.float64)
        if not np.isfinite(actual).all():raise FloatingPointError('Selected validation matching displacement is nonfinite')
        achieved=actual.mean(0);allowance=np.asarray(search['component_absolute_tolerances'])
        maximum=float((np.abs(achieved-target)/allowance).max())
        search.update(selected_scale_fp32=scale,native_achieved=achieved.tolist(),native_maximum_normalized_error=maximum,
            cached_native_maximum_absolute_discrepancy=float(np.abs(actual-measure(scale)).max()),
            verification='native FP32 head at selected scale on the same frozen validation representations')
        status='matched' if maximum<=1. else 'outside_tolerance'
        logging.log(logging.INFO if status=='matched' else logging.WARNING,
            'Validation displacement matching %s | scale=%.9g | target=%s | achieved=%s | normalized error=%.6g',
            status,scale,target.tolist(),achieved.tolist(),maximum)
    return scale,achieved,actual,status,search


def calibrate_discriminative_gate(model,loader,cfg,device,epoch):
    if getattr(loader.dataset,'split',None)!='validation':
        raise ValueError('Displacement calibration accepts validation data only')
    reference=path_of(cfg['training']['curriculum']['displacement_reference_run'])
    subdir=cfg['evaluation']['discriminative']['validation_output_subdir']
    root=reference/subdir
    record=yaml.safe_load((root/'reference.yaml').read_text(encoding='utf8'))
    manifest=yaml.safe_load((root/'manifest.yaml').read_text(encoding='utf8'))
    receipt=yaml.safe_load((reference/'stage_completion.yaml').read_text(encoding='utf8'))
    binding=record['binding']
    expected={'seed':cfg['project']['seed'],'dataset':cfg['data']['dataset'],
              'protocol_sha256':cfg['project']['protocol_sha256'],
              'source_sha256':environment_identity(device)['source_sha256']}
    if any(binding.get(key)!=value for key,value in expected.items()) or binding['checkpoint_sha256']!=receipt['checkpoint_sha256']:
        raise ValueError('Matched gate reference seed/dataset/source/protocol/selection differs')
    path=root/'geometry.csv'
    if manifest.get('status')!='complete' or hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['files']['geometry.csv']:
        raise ValueError('Full validation displacement evidence is incomplete or modified')
    with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
    if sorted(row['id'] for row in rows)!=sorted(row['id'] for row in loader.dataset.rows):
        raise ValueError('Matched gate reference validation sample IDs differ')
    direct=model.geometry.mode=='direct_logit'
    columns=('centered_logit_displacement',) if direct else ('text_displacement','vision_displacement')
    target_values=np.asarray([[float(row[column]) for column in columns] for row in rows])
    if target_values.ndim!=2 or not len(target_values) or not np.isfinite(target_values).all() or (target_values<0).any():
        raise ValueError('Full validation displacement target is empty, negative or nonfinite')
    target=np.mean(target_values,axis=0)
    options=cfg['evaluation']['discriminative']['settings']
    tolerance=cfg['diverge']['diagnostics']['logit_match_tolerance'] if direct else options['match_relative_tolerance']
    model.eval()
    if 'match_search' in options:
        scale,achieved,distribution,status,search=_bounded_match(model,loader,cfg,device,target,tolerance)
        relative=np.abs(achieved-target)/np.maximum(target,cfg['geometry']['qp_lipschitz_floor'])
        result=_receipt(epoch,scale,status,binding,manifest,reference,rows,target,achieved,relative,target_values,distribution,direct)
        result.update(selection_split='validation',search=search,
            zero_target_handling='Zero scale allowed only when every target component is within the configured absolute displacement tolerance',
            positive_target_zero_scale_forbidden=True)
        return result
    grid=cfg['diverge']['diagnostics']['logit_scales'] if direct else options['match_scales']
    measurements=np.zeros((len(grid),len(columns)));samples=0
    distributions=[[] for _ in grid]
    with torch.inference_mode():
        for original in progress(loader,cfg,desc='Match gate displacement on validation only',unit='batch'):
            batch=move_batch(original,cfg,device)
            encoded=model.encode_modalities(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
            for index,scale in enumerate(grid):
                output=model.classify_embeddings(encoded,displacement_scale=scale)
                if direct:
                    delta=output['logits']-output['base_logits'];delta=delta-delta.mean(-1,keepdim=True)
                    observed=delta.norm(dim=-1)[:,None].cpu().numpy()
                else:
                    observed=np.stack([(output[f'weights_{m}']-output[f'base_weights_{m}']).abs().mean(-1).cpu().numpy() for m in ('t','v')],-1)
                measurements[index]+=observed.sum(0);distributions[index].extend(observed.tolist())
            samples+=len(batch['id'])
    measurements/=samples
    relative=np.abs(measurements-target)/np.maximum(target,cfg['geometry']['qp_lipschitz_floor'])
    best=min(range(len(grid)),key=lambda index:(float(relative[index].mean()),abs(grid[index]-1.),grid[index]))
    scale=grid[best]
    model.geometry._displacement_scale.fill_(scale)
    return _receipt(epoch,scale,'matched' if float(relative[best].max())<=tolerance else 'outside_tolerance',
        binding,manifest,reference,rows,target,measurements[best],relative[best],target_values,np.asarray(distributions[best]),direct)


def _receipt(epoch,scale,status,binding,manifest,reference,rows,target,achieved,relative,target_values,distribution,direct):
    return {'kind':'validation_displacement_match','epoch':epoch,'scale':scale,'status':status,
        'reference_checkpoint_sha256':binding['checkpoint_sha256'],'reference_evidence_sha256':manifest['files']['geometry.csv'],
        'reference_run':str(reference),'target':target.tolist(),'achieved':achieved.tolist(),
        'relative_errors':relative.tolist(),'sample_ids_sha256':hashlib.sha256(json.dumps(sorted(row['id'] for row in rows)).encode()).hexdigest(),
        'statistic':'centered_logit_l2' if direct else 'mean_absolute_metric_weight',
        'quantile_levels':[0.,.25,.5,.75,1.],
        'target_quantiles':np.quantile(target_values,[0.,.25,.5,.75,1.],axis=0).tolist(),
        'achieved_quantiles':np.quantile(distribution,[0.,.25,.5,.75,1.],axis=0).tolist(),
        'zero_target_handling':'absolute error divided by max(target,configured_lipschitz_floor)',
        'threshold_fitting':'performed_after_this_calibration_on_validation_only'}


class TrainingDisplacement:
    """Epoch-boundary calibration with an explicit, resumable initial scale.

    Missing match_training selects the historical post-epoch behavior. Full
    geometry never uses this scalar; only the two matched correction arms do.
    """
    def __init__(self,model,loader,cfg,device):
        self.model,self.loader,self.cfg,self.device=model,loader,cfg,device
        options=cfg.get('evaluation',{}).get('discriminative',{}).get('settings',{})
        self.enabled=bool(options.get('match_training') and
            cfg.get('training',{}).get('curriculum',{}).get('stage')=='joint' and
            getattr(getattr(model,'geometry',None),'mode',None) in ('direct_logit','displacement_matched_gating'))
        self.active_epoch=None

    def _fit(self,epoch,phase):
        from .checkpoint import capture_rng,restore_rng
        rng=capture_rng();was_training=self.model.training
        generator=getattr(self.loader,'generator',None)
        loader_rng=generator.get_state() if generator is not None else None
        incoming=float(self.model.geometry._displacement_scale.item())
        try:
            record=calibrate_discriminative_gate(self.model,self.loader,self.cfg,self.device,epoch)
        finally:
            restore_rng(rng)
            if loader_rng is not None:generator.set_state(loader_rng)
            self.model.train(was_training)
        record.update(fit_phase=phase,scale_before_fit=incoming,
            timing='before_joint_and_epoch_boundary',training_rng_preserved=True,loader_rng_preserved=True)
        return record

    def initialize(self,checkpoint=None):
        if not self.enabled:return
        if checkpoint is not None:
            state=checkpoint.get('training_matching')
            validate_training_matching(state,self.model,checkpoint['epoch'])
            self.model.geometry.training_matching=copy.deepcopy(state)
            logging.info('Restored matching lifecycle at epoch %d | scale=%.9g; no startup refit',
                checkpoint['epoch'],float(self.model.geometry._displacement_scale.item()))
            return
        logging.info('Calibrate correction BEFORE the first joint optimizer update; validation only, RNG preserved')
        initial=self._fit(0,'before_joint')
        self.model.geometry.training_matching={'format_version':1,'timing':'before_joint_and_epoch_boundary',
            'initial':initial,'last':copy.deepcopy(initial),'last_training_epoch':0,'scale_during_epoch':None}

    def before_epoch(self,epoch):
        if not self.enabled:return {}
        state=self.model.geometry.training_matching
        validate_training_matching(state,self.model,epoch-1)
        self.active_epoch=epoch
        self.scale=float(self.model.geometry._displacement_scale.item())
        logging.info('Joint epoch %d matching scale used for training=%.9g | previous fit=%s',
            epoch,self.scale,state['last']['status'])
        return {'matching_timing':state['timing'],'matching_scale_start':self.scale,
                'matching_start_status':state['last']['status'],'matching_initial_scale':state['initial']['scale'],
                'matching_initial_status':state['initial']['status']}

    def after_epoch(self,epoch):
        if not self.enabled:return {}
        if self.active_epoch!=epoch:raise ValueError('Matching lifecycle must start before the epoch optimizer updates')
        if float(self.model.geometry._displacement_scale.item())!=self.scale:
            raise ValueError('Correction scale changed during the joint training epoch')
        record=self._fit(epoch,'after_epoch')
        record['scale_used_for_training']=self.scale
        state=self.model.geometry.training_matching
        state.update(last=copy.deepcopy(record),last_training_epoch=epoch,scale_during_epoch=self.scale)
        self.model.geometry.validation_calibration=record
        self.active_epoch=None
        return {'matching_scale_end':record['scale'],'matching_end_status':record['status'],
                'matching_scale_absolute_change':abs(record['scale']-self.scale)}


def validate_training_matching(state,model,epoch):
    """Reject incomplete/tampered lifecycle state instead of silently refitting."""
    if (not isinstance(state,dict) or state.get('format_version')!=1 or
            state.get('timing')!='before_joint_and_epoch_boundary' or state.get('last_training_epoch')!=epoch):
        raise ValueError('Checkpoint matching lifecycle is missing or has another epoch/timing')
    initial,last=state.get('initial',{}),state.get('last',{})
    if initial.get('epoch')!=0 or initial.get('fit_phase')!='before_joint' or last.get('epoch')!=epoch:
        raise ValueError('Checkpoint matching initialization/last fit epoch is inconsistent')
    if epoch and (last.get('fit_phase')!='after_epoch' or state.get('scale_during_epoch')!=last.get('scale_used_for_training')):
        raise ValueError('Checkpoint matching scale used during training is inconsistent')
    for field in ('reference_checkpoint_sha256','reference_evidence_sha256','sample_ids_sha256'):
        if not initial.get(field) or initial[field]!=last.get(field):
            raise ValueError('Checkpoint matching reference or validation sample lineage changed')
    if any(record.get('training_rng_preserved') is not True or record.get('loader_rng_preserved') is not True
           for record in (initial,last)):
        raise ValueError('Checkpoint matching must preserve training/loader RNG')
    if not math.isfinite(last.get('scale',float('nan'))) or last['scale']!=float(model.geometry._displacement_scale.item()):
        raise ValueError('Checkpoint model scale differs from its matching lifecycle')
