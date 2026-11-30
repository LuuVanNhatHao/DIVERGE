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
