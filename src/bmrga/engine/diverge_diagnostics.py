"""Additional fixed-checkpoint DIVERGE diagnostics, not alternative model code."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import time
import numpy as np
import torch


def diagnostic_roster(ids,labels,limit,seed):
    """Class-stratified ID-hash order, independent of prediction success."""
    groups={}
    for sample,label in zip(ids,labels):groups.setdefault(int(label),[]).append(sample)
    for group in groups.values():group.sort(key=lambda s:hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest())
    result=[]
    while any(groups.values()) and len(result)<limit:
        for label in sorted(groups):
            if groups[label] and len(result)<limit:result.append(groups[label].pop(0))
    return result


def conditions(cfg):
    """S3 OFAT plus rho/lambda grid. Overlap/default cells are deduplicated."""
    settings=cfg['diverge']['sensitivity'];result=[];seen={}
    default={'radius':cfg['geometry']['trust_radius'],'proximal':cfg['geometry']['proximal_strength'],
             'preservation':cfg['geometry']['preservation_strength'],
             'evidence_temperature':cfg['geometry']['discriminative'].get('evidence_temperature',1.)}
    key=lambda values:tuple(values[k] for k in sorted(default))
    seen[key(default)]='full'
    if settings['enabled']:
        for name in default:
            for value in settings[name]:
                values={**default,name:value};identity=key(values)
                if identity not in seen:
                    label=f'sensitivity_{name}_{value:g}';seen[identity]=label
                    result.append((label,{'parameter_overrides':values}))
        for radius in settings['radius']:
            for proximal in settings['proximal']:
                values={**default,'radius':radius,'proximal':proximal};identity=key(values)
                if identity not in seen:
                    label=f'grid_radius_{radius:g}_proximal_{proximal:g}';seen[identity]=label
                    result.append((label,{'parameter_overrides':values}))
    return result,{'default':default,'configuration_to_condition':[
        {'configuration':dict(zip(sorted(default),values)),'condition':name} for values,name in seen.items()]}


@contextmanager
def conditional_parameters(head,values):
    before=(head.radius,head.lam,head.beta,head.evidence_temperature)
    if values:
        head.radius=values['radius'];head.lam=values['proximal'];head.beta=values['preservation']
        head.evidence_temperature=values['evidence_temperature']
    try:yield
    finally:head.radius,head.lam,head.beta,head.evidence_temperature=before


def centered_delta(final,base):
    delta=final-base
    return delta-delta.mean(-1,keepdim=True)


def logit_direction(base,evidence,epsilon):
    delta=evidence.clamp_min(epsilon).log()-base
    delta=delta-delta.mean(-1,keepdim=True)
    norm=delta.norm(dim=-1,keepdim=True)
    return torch.where(norm>epsilon,delta/norm.clamp_min(epsilon),torch.zeros_like(delta))


def logit_budget(base,evidence,final,cfg):
    target=float(np.linalg.norm((final-base)-(final-base).mean(-1,keepdims=True),axis=-1).mean())
    epsilon=cfg['geometry']['qp_lipschitz_floor']
    direction=logit_direction(torch.as_tensor(base),torch.as_tensor(evidence),epsilon).numpy()
    active=np.linalg.norm(direction,axis=-1)
    scales=cfg['diverge']['diagnostics']['logit_scales']
    candidates=[float((scale*target*active).mean()) for scale in scales]
    relative=[abs(value-target)/max(target,epsilon) for value in candidates]
    index=min(range(len(scales)),key=lambda i:(relative[i],abs(scales[i]-1),scales[i]))
    return {'selection_split':'validation','kind':'centered_logit_l2_distribution_budget',
        'target_mean':target,'scale':scales[index],'budget':target*scales[index],
        'achieved_mean':candidates[index],'relative_error':relative[index],
        'status':'matched' if relative[index]<=cfg['diverge']['diagnostics']['logit_match_tolerance'] else 'outside_tolerance',
        'zero_direction_samples':int((active<=epsilon).sum()),
        'direction':'unit_centered(log(clipped_q)-base_logits)',
        'solver_per_instance_displacement_used_at_test':False}


def evidence_binding(identity):
    """Require selected-checkpoint provenance before expensive diagnostics."""
    fields=('checkpoint_sha256','source_sha256','dataset','seed','validation_sha256')
    missing=[key for key in fields if identity.get(key) is None or identity.get(key)=='']
    if missing:raise ValueError('Evidence budget provenance is missing required fields: '+', '.join(missing))
    return {key:identity[key] for key in fields}


def budget_matched_evidence(records,cfg,identity,split,reference=None):
    """Validation-fit logit-magnitude controls on frozen geometric outputs.

    This is explicit post-geometry score interpolation, not another geometric
    solution or a retrained baseline. No labels enter magnitude fitting; test
    conditions reuse the saved validation scalar without per-example Full input.
    """
    import copy
    from .displacement import match_scale
    from ..utils.runtime import progress
    options=cfg['evaluation']['discriminative']['settings']
    policy=options.get('evidence_matching',{})
    if not policy.get('enabled',False):return [],[],reference
    binding=evidence_binding(identity)
    groups={name:[row for row in records if row['condition']==name] for name in ['full',*policy['conditions']]}
    full=groups['full']
    if not full:raise ValueError('Evidence budget controls need the actual Full prediction store')
    ids=[row['id'] for row in full]
    if len(ids)!=len(set(ids)):raise ValueError('Evidence controls repeat a sample identity')
    def arrays(rows):
        if [row['id'] for row in rows]!=ids:raise ValueError('Evidence controls must preserve paired sample order')
        base=torch.tensor([json.loads(row['logits_base']) for row in rows],dtype=torch.float32)
        final=torch.tensor([json.loads(row['logits_final']) for row in rows],dtype=torch.float32)
        if base.shape!=final.shape or not torch.isfinite(base).all() or not torch.isfinite(final).all():
            raise ValueError('Evidence controls require finite paired raw logits')
        return base,final
    def displacement(final,base):
        delta=final-base;delta=delta-delta.mean(-1,keepdim=True)
        return delta.norm(dim=-1)[:,None].numpy().astype(np.float64)
    base,final=arrays(full)
    data={name:arrays(rows) for name,rows in groups.items() if name!='full' and rows}
    if split=='validation':
        if reference is not None:raise ValueError('Validation evidence budget must be fit once for the selected checkpoint')
        target=displacement(final,base).mean(0)
        fitted={}
        for name,pair in progress(data.items(),cfg,desc='Fit evidence magnitude on validation only',unit='condition'):
            baseline,raw=pair
            result=match_scale(lambda scale:displacement(baseline+scale*(raw-baseline),baseline),target,
                cfg['diverge']['diagnostics']['logit_match_tolerance'],options['match_search'])
            scale=float(torch.tensor(result['scale'],dtype=torch.float32))
            achieved=displacement(baseline+scale*(raw-baseline),baseline).mean(0)
            normalized=float((np.abs(achieved-target)/np.asarray(result['component_absolute_tolerances'])).max())
            fitted[name]={**result,'scale':scale,'achieved':achieved.tolist(),
                'status':'matched' if normalized<=1 else 'outside_tolerance','selection_split':'validation',
                'sample_ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
        reference={'format_version':1,'binding':binding,'statistic':'centered_logit_l2',
                   'target':target.tolist(),'conditions':fitted}
    elif reference is None or reference.get('binding')!=binding or reference.get('statistic')!='centered_logit_l2':
        raise ValueError('Test evidence controls require the same checkpoint/source/seed/validation-bound budget')
    seal=hashlib.sha256(json.dumps(reference,sort_keys=True,allow_nan=False).encode()).hexdigest()
    derived=[];audit=[]
    for name in progress(policy['conditions'],cfg,desc=f'Apply fixed evidence magnitude: {split}',unit='condition'):
        receipt=reference['conditions'].get(name)
        if name not in data or receipt is None:
            audit.append({**identity,'split':split,'condition':name+'_budget_matched',
                'status':'unavailable_raw_condition_or_validation_reference','validation_reference_sha256':seal})
            continue
        baseline,raw=data[name];scale=receipt['scale'];scores=baseline+scale*(raw-baseline)
        probabilities=scores.softmax(-1).numpy();values=displacement(scores,baseline)
        condition=name+'_budget_matched'
        for index,row in enumerate(groups[name]):
            derived.append({**copy.deepcopy(row),'condition':condition,'diagnostic_only':True,
                'raw_condition':name,'postprocessing_kind':'validation_fit_post_geometry_logit_scaling',
                'score_origin':'validation_fit_post_geometry_logit_scaling',
                'geometry_weights_explain_final_logits':False,'native_geometry_logits':row['logits_final'],
                'post_geometry_logit_scale':scale,'evidence_matching_status':receipt['status'],
                'evidence_matching_informative':not receipt['zero_target'],
                'validation_reference_sha256':seal,'logits_final':json.dumps(scores[index].tolist(),separators=(',',':')),
                'prediction':int(probabilities[index,1]>=threshold_of(row)) if probabilities.shape[1]==2 else int(probabilities[index].argmax()),
                **{f'prob_{c}':float(value) for c,value in enumerate(probabilities[index])}})
        target=np.asarray(reference['target']);achieved=values.mean(0)
        audit.append({**identity,'split':split,'condition':condition,'raw_condition':name,
            'statistic':'centered_logit_l2','selection_split':'validation','scale':scale,
            'validation_status':receipt['status'],'target':json.dumps(target.tolist()),
            'zero_reference_target':receipt['zero_target'],
            'achieved_on_this_split':json.dumps(achieved.tolist()),
            'relative_error_on_this_split':json.dumps((np.abs(achieved-target)/np.maximum(target,cfg['geometry']['qp_lipschitz_floor'])).tolist()),
            'full_mean_displacement_on_this_split':float(displacement(final,base).mean()),
            'raw_mean_displacement_on_this_split':float(displacement(raw,baseline).mean()),
            'scaled_mean_displacement_on_this_split':float(achieved[0]),
            'displacement_quantiles':json.dumps(np.quantile(values,[0.,.25,.5,.75,1.],axis=0).tolist()),
            'validation_reference_sha256':seal,'test_refitting':False,
            'interpretation':'same-checkpoint score diagnostic; metric weights retain the raw intervention, not a retrained model'})
    return derived,audit,reference


def threshold_of(row):
    value=float(row['threshold'])
    if not 0<=value<=1 or not np.isfinite(value):raise ValueError('Evidence control threshold must be the fixed validation threshold')
    return value


def trace_records(head,state,ids,identity,split,condition,roster):
    selected=[index for index,sample in enumerate(ids) if sample in roster]
    if not selected:return []
    source=state['problem'];index=torch.as_tensor(selected,device=source['base'].device)
    problem={key:value[index] if isinstance(value,torch.Tensor) else value for key,value in source.items()}
    ids=[ids[i] for i in selected];records=[]
    for iteration,original_weights in enumerate(state['weight_trace']):
        weights=original_weights[index]
        objective,gradient=head.objective_and_grad(problem,weights)
        projected=weights-head._project(weights-gradient,problem)
        wt,wv=weights.split(head.rank,-1)
        exact=(head._class_logits(torch.einsum('bar,br->ba',problem['anchor_q_t'],wt)+problem['anchor_offset_t'])+
               head._class_logits(torch.einsum('bar,br->ba',problem['anchor_q_v'],wv)+problem['anchor_offset_v']))
        affine=problem['baseline']+torch.einsum('bcr,br->bc',problem['jacobian'],weights-problem['base'])
        steps=state.get('step_trace',[])
        reductions=state.get('backtrack_trace',[])
        bounds=state.get('local_bound_trace',[])
        for i,sample in enumerate(ids):
            records.append({**identity,'split':split,'sample_id':sample,'condition':condition,'iteration':iteration,
                'objective':float(objective[i]),'projected_residual':float(projected[i].norm()),'residual_step':1.,
                'step_size':float((steps[iteration] if steps else state['step_size'])[selected[i]]),
                'step_policy':state.get('step_policy','lipschitz'),
                'backtracks':int(reductions[iteration][selected[i]]) if reductions else 0,
                'gradient_norm':float(gradient[i].norm()),
                'local_lipschitz_bound':float(bounds[iteration][selected[i]]) if bounds else None,
                'global_lipschitz_bound':float(problem['lipschitz_bound'][i]),
                'weight_l2_displacement':float((weights[i]-problem['base'][i]).norm()),
                'centered_logit_l2_displacement':float(centered_delta(exact[i:i+1],problem['baseline'][i:i+1]).norm()),
                'exact_affine_mae':float((exact[i]-affine[i]).abs().mean()),
                'soft_anchor_drift_violation':float(torch.relu(problem['rhs'][i]-problem['constraints'][i]@weights[i]).max()),
                'hard_bound_violation':float(torch.maximum(torch.relu(problem['lower'][i]-weights[i]),torch.relu(weights[i]-problem['upper'][i])).max()),
                'converged':bool(projected[i].norm()<=head.stationarity_tolerance)})
    return records


def complete_trace_references(rows,references,epsilon):
    qualified={row['id']:row for row in references if row['condition']=='full'}
    initial={}
    for row in rows:
        if row['iteration']==0:initial[row['condition'],row['sample_id']]=row
    for row in rows:
        ref=qualified.get(row['sample_id']);base=initial[row['condition'],row['sample_id']]
        row.update(reference_objective=ref['objective'] if ref else None,reference_converged=ref['converged'] if ref else None,
            absolute_objective_gap=row['objective']-ref['objective'] if ref else None,
            normalized_objective_gap=None,normalized_residual=None,reference_status='missing' if ref is None else 'qualified' if ref['converged'] else 'unqualified')
        if row['condition'].startswith('sensitivity') or row['condition'].startswith('grid'):
            row['reference_status']='different_problem_no_default_reference';continue
        if ref is not None and ref['converged']:
            denominator=base['objective']-ref['objective']
            if abs(denominator)>epsilon:row['normalized_objective_gap']=row['absolute_objective_gap']/denominator
            if row['absolute_objective_gap'] < -epsilon:
                row['reference_status']='negative_gap_investigate_reference'
        if base['projected_residual']>epsilon:row['normalized_residual']=row['projected_residual']/base['projected_residual']
    return rows


def profile_solver(model,encoded,cfg,device,steps):
    """Fixed representations, synchronized repeated forwards; no synthetic costs."""
    settings=cfg['evaluation']['profile'];timings=[]
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    with torch.inference_mode():
        problem=model.classify_embeddings(encoded,return_solver_state=True)['solver_state']['problem']
        for _ in range(settings['warmup_batches']):model.geometry.solve(problem,steps)
        sync()
        before_allocated=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
        before_reserved=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        for _ in range(settings['measured_batches']):
            sync();start=time.perf_counter();model.geometry.solve(problem,steps);sync()
            timings.append((time.perf_counter()-start)*1000)
    return {'solver_steps':steps,'timing_scope':'frozen_DGO_solve_only_no_encoders_or_problem_construction',
        'batch_size':len(encoded['text']),'device':str(device),'geometry_precision':'fp32',
        'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        'torch_version':str(torch.__version__),'torch_cuda':torch.version.cuda,
        'warmup_batches':settings['warmup_batches'],'measured_batches':settings['measured_batches'],
        'median_ms':float(np.median(timings)),'mean_ms':float(np.mean(timings)),
        'sample_sd_ms':float(np.std(timings,ddof=1)) if len(timings)>1 else None,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,
        'pre_reset_peak_allocated_bytes':before_allocated,'pre_reset_peak_reserved_bytes':before_reserved,
        'batch_latencies_ms':json.dumps(timings)}
