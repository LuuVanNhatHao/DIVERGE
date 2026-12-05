"""Fixed-snapshot diagnostics, independent FP64 evidence and train-only controls."""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

from bmrga.utils.runtime import progress
from bmrga.engine.metrics import correctness_calibration_metrics
from .data import role_loader,sample_seed
from .auxiliary import move
from .loss import unchanged_eval
from .metrics import score_records,transitions,choose_threshold
from .geometry import task_hessian,objective_gradient
from .reference import numpy_problem,solve_reference
from .provenance import (digest,write_json,read_sealed,sealed,write_csv,file_hash)
from .canonical import classify as cached_forward,input_hashes


def encode(model,loader,base,device,role):
    cached={'text':[],'vision':[]};rows=[]
    with unchanged_eval(model),torch.no_grad():
        for original in progress(loader,base,desc='Cache v2 fixed representations '+role,unit='batch'):
            hashes=input_hashes(original) if 'phase_b' in model.cfg else None
            batch=move(original,device,base['training']['non_blocking_transfer'])
            encoded=model.encode_modalities(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')})
            for key in cached:cached[key].append(encoded[key].detach().cpu())
            for i,identity in enumerate(batch['id']):
                rows.append({'id':identity,'view':batch.get('view',['clean']*len(batch['id']))[i],
                             'group_id':batch.get('group_id',batch['id'])[i],
                             'target':int(batch['labels'][i]),'role':role})
                if hashes is not None:rows[-1]['input_sha256']=hashes[i]
    if not rows:raise ValueError('Empty diagnostic role')
    if len(rows)>model.cfg['diagnostics']['max_cached_samples']:raise ValueError('Declared head-only diagnostic cache bound exceeded')
    return {key:torch.cat(value).to(device) for key,value in cached.items()},rows


def displacement(output):
    difference=output['logits']-output['base_logits'];difference=difference-difference.mean(-1,keepdim=True)
    if output['legacy']:
        weight=torch.stack([(output['weights_'+m]-output['base_weights_'+m]).abs().mean(-1) for m in ('t','v')],-1)
        anchor=None
    else:
        weight=output['delta'].abs().mean(-1)
        anchor=torch.stack([torch.einsum('bar,br->ba',x['q'],output['delta'][:,m]).norm(dim=-1) for m,x in enumerate(output['coefficients'])],-1)
    return {'logit_l2':difference.norm(dim=-1),'weight_mae':weight,'anchor_l2':anchor}


def _records(rows,logits,threshold,condition):
    p=logits.softmax(-1).detach().cpu().numpy()
    return [{**row,'condition':condition,'prob_0':float(value[0]),'prob_1':float(value[1]),
             'logit_0':float(logits[i,0]),'logit_1':float(logits[i,1]),
             'prediction':int(value[1]>=threshold),'threshold':threshold} for i,(row,value) in enumerate(zip(rows,p))]


def fit_bias_controls(model,fit_role,cfg,base,seed,device):
    if fit_role.role!='fit' or fit_role.split!='train':raise ValueError('Bias controls are fit on official-train fit only')
    values,rows=encode(model,role_loader(fit_role,cfg,base,seed,0,views=['clean']),base,device,'fit')
    with unchanged_eval(model),torch.no_grad():output=cached_forward(model,values,base,adapt=False)
    margin=(output['base_logits'][:,1]-output['base_logits'][:,0]).cpu().numpy()
    disagreement=(np.zeros(len(rows)) if model.legacy else
        (output['evidence']['p'][:,0]-output['evidence']['p'][:,1]).square().sum(-1).cpu().numpy())
    x=np.column_stack((margin,disagreement,np.ones(len(rows))))
    y=np.asarray([row['target'] for row in rows]);controls={}
    for name,indices in (('bias_only',[2]),('scalar_margin',[0,1,2])):
        features=x[:,indices]
        def value_grad(beta):
            score=margin+features@beta
            error=expit(score)-y
            return float(np.mean(np.logaddexp(0,score)-y*score)),features.T@error/len(y)
        fitted=minimize(value_grad,np.zeros(len(indices)),jac=True,method='L-BFGS-B',
                        options={'maxiter':cfg['calibration']['max_iterations'],'ftol':cfg['calibration']['fit_tolerance']})
        controls[name]={'status':'fitted' if fitted.success else 'failed_optimizer','qualified':bool(fitted.success),
            'coefficient':fitted.x.tolist(),'indices':indices,'fit_role':'fit','fit_ids_sha256':digest(sorted(r['id'] for r in rows)),
            'observable_inputs':['base_margin','local_probability_disagreement','intercept'],'message':str(fitted.message)}
    return controls


def _apply_bias(output,control):
    margin=output['base_logits'][:,1]-output['base_logits'][:,0]
    disagreement=(torch.zeros_like(margin) if output['legacy'] else
        (output['evidence']['p'][:,0]-output['evidence']['p'][:,1]).square().sum(-1))
    features=torch.stack((margin,disagreement,torch.ones_like(margin)),-1)[:,control['indices']]
    updated=margin+features@margin.new_tensor(control['coefficient'])
    return torch.stack((-updated,updated),-1)*.5


def _spectrum(output,limit,tolerance,indices=None):
    if output['legacy']:return [{'status':'not_applicable_v1_class_affine_objective'}]
    records=[];p=output['problem'];delta=output['delta']
    for m in range(2):
        hessian=task_hessian(p,delta,m).detach().cpu().double().numpy()
        for i in (range(min(limit,len(delta))) if indices is None else indices):
            eigen=np.linalg.eigvalsh(hessian[i]);positive=np.maximum(eigen,0.)
            scale=max(float(positive.max()),np.finfo(float).tiny)
            cutoff=max(tolerance,tolerance*scale)
            rank=int(np.sum(eigen>cutoff))
            effective=float(positive.sum()**2/(positive@positive)) if positive@positive else 0.
            j=p['j'][i,m].detach().cpu().double().numpy();centered=j-j.mean(0)
            _,gradient,_=objective_gradient(p,torch.zeros_like(delta))
            vector=gradient[i,m]-p['lam'][i,m]*0
            direction=p['class_j'][i,m,1]-p['class_j'][i,m,0]
            denominator=(direction@direction).clamp_min(1e-20)
            orthogonal=vector-direction*(vector@direction)/denominator
            records.append({'sample_index':i,'modality':('text','vision')[m],'task_rank':rank,
                'task_effective_rank':effective,'minimum_raw_eigenvalue':float(eigen.min()),'eigenvalues':eigen.tolist(),
                'rank_cutoff':cutoff,'rank_rule':'max(absolute_tolerance,relative_tolerance*largest_eigenvalue)',
                'centered_anchor_jacobian_rank':int(np.linalg.matrix_rank(centered,tol=tolerance*np.linalg.norm(centered,2))),
                'gradient_orthogonal_to_binary_class_direction':float(orthogonal.detach().norm()),
                'within_class_target_entropy':float(-(output['evidence']['h'][i,m]*output['evidence']['h'][i,m].clamp_min(1e-12).log()).sum(-1).mean()),
                'task_only_excludes_proximal_and_coupling':True,'status':'measured_diagnostic'})
    return records


def _reference(output,cfg,root,base,indices=None,rows=None):
    if output['legacy'] or not output['solver']['optimization_ran']:
        return [{'status':'not_applicable_no_PR_DGO_solve','global_optimum_claim':False}]
    records=[];arrays={};limit=min(cfg['diagnostics']['reference_samples'],len(output['delta']))
    for i in progress(range(limit) if indices is None else indices,base,desc='V2 independent FP64 references',unit='sample'):
        p=numpy_problem(output['problem'],i);reference=solve_reference(p,cfg['reference'])
        native=float(output['solver']['objective'][i]);gap=native-reference['objective']
        for key,value in p.items():arrays[f'sample_{i}__{key}']=np.asarray(value)
        arrays[f'sample_{i}__native_delta']=output['delta'][i].detach().cpu().numpy()
        records.append({'sample_index':i,**{k:v for k,v in reference.items() if k!='delta'},
            **({'id':rows[i]['id'],'view':rows[i]['view'],'target':rows[i]['target'],
                'sampling_policy':'label_blind_hash'} if rows is not None and indices is not None else {}),
            'reference_kind':'native_objective','native_comparable':True,
            'reference_delta':reference['delta'].tolist(),'native_objective':native,'signed_objective_gap':gap,
            'native_residual':float(output['solver']['residual'][i]),'native_steps':output['solver']['steps'],
            'gap_status':'negative_gap_investigate' if gap < -cfg['reference']['objective_relative_tolerance']*max(1.,abs(reference['objective'])) else 'recorded',
            'default_budget_is_not_convergence_guarantee':True})
        if p['objective']=='anchor':
            for kind in ('affine_class','exact_class'):
                alternative=solve_reference({**p,'objective':kind},cfg['reference'])
                a=p['a0']+np.einsum('mar,mr->ma',p['j'],alternative['delta'])
                from scipy.special import logsumexp
                logits=cfg['geometry']['temperature']*logsumexp(a.reshape(2,p['classes'],-1),axis=-1).sum(0)
                records.append({'sample_index':i,**{k:v for k,v in alternative.items() if k!='delta'},
                    'reference_kind':'frozen_target_class_only_diagnostic','native_comparable':False,
                    'reference_delta':alternative['delta'].tolist(),'reference_exact_readout_logits':logits.tolist(),
                    'status':alternative['status'],'cross_objective_gap_not_defined':True,
                    'convexity':'NONCONVEX; multistart stationary reference, no global guarantee' if kind=='exact_class' else 'convex affine class control'})
                arrays[f'sample_{i}__{kind}__delta']=alternative['delta']
    np.savez_compressed(root/'frozen_problems.npz',**arrays)
    return records


def diagnose(model,encoded,rows,cfg,base,threshold,root,*,reference=None,arm='B8',smoke=False,checkpoint_sha256=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if len(rows)!=len(encoded['text']):raise ValueError('Diagnostic membership mismatch')
    role=rows[0]['role'];development=role=='development'
    if not development and reference is None:raise ValueError('Test diagnostics require frozen development transforms')
    from .profiling import counted_forward
    profile_count=min(cfg['diagnostics']['reference_samples'],len(rows))
    print(f'Profile bounded v2 head forward: {profile_count} cached samples; counted operators only',flush=True)
    with unchanged_eval(model):
        profiled=counted_forward(lambda:model.classify_embeddings({k:v[:profile_count] for k,v in encoded.items()},adapt=True),profile_count)
    with unchanged_eval(model),torch.no_grad():
        if encoded['text'].is_cuda:torch.cuda.synchronize(encoded['text'].device)
        started=time.perf_counter()
        for _ in range(cfg.get('phase_b',{}).get('runtime_measurement',{}).get('head_warmup_forwards',0)):
            cached_forward(model,encoded,base,adapt=True)
        if encoded['text'].is_cuda:torch.cuda.synchronize(encoded['text'].device)
        started=time.perf_counter()
        full=cached_forward(model,encoded,base,adapt=True)
        if encoded['text'].is_cuda:torch.cuda.synchronize(encoded['text'].device)
        forward_seconds=time.perf_counter()-started
        base_output=cached_forward(model,encoded,base,adapt=False)
        conditions=[('base',{'adapt':False}),('full',{'adapt':True})]
        # Every development candidate completes its planned interventions
        # before retirement; selecting an extension later must not require a
        # checkpoint which the declared storage policy has already removed.
        detailed=(development or arm in cfg['diagnostics']['detailed_arms']) and not model.legacy
        permutation=torch.as_tensor(np.random.default_rng(cfg['diagnostics']['donor_shuffle_seed']).permutation(len(rows)),device=encoded['text'].device,dtype=torch.long)
        if detailed:
            conditions += [(name,{'adapt':True,'intervention':name}) for name in ('no_transfer','text_to_vision','vision_to_text',
                'uniform_reliability','entropy_reliability','uniform_evidence','base_anchors','uniform_anchors','zero_coupling',
                'text_side_only','vision_side_only')]
            conditions += [('shuffled_donor',{'adapt':True,'donor_indices':permutation}),
                ('shuffled_anchors',{'adapt':True,'h_override':full['evidence']['h'][permutation],'anchor_mix_override':1.}),
                ('shuffled_reliability',{'adapt':True,'reliability_override':full['evidence']['reliability'][permutation]})]
            if 'phase_b' in cfg:
                conditions += [('shuffled_anchors_fixed_q',{'adapt':True,'h_override':full['evidence']['h'][permutation],
                                  'q_override':full['evidence']['q'],'anchor_mix_override':1.}),
                    ('no_transfer_base_anchors',{'adapt':True,'intervention':'no_transfer','anchor_mix_override':0.})]
            if model.variant['dynamic']!='fixed':conditions.append(('fixed_budgets',{'adapt':True,'intervention':'fixed_budgets'}))
            if model.variant['kind']=='static':conditions.append(('solver_on_static',{'adapt':True,'solver_on_static':True}))
            conditions += [(f'solver_{n}',{'adapt':True,'solver_steps':n}) for n in cfg['diagnostics']['solver_steps']]
        base_records=_records(rows,base_output['logits'],threshold,'base')
        if development:
            controls={} if reference is None else reference.get('bias_controls',{})
            base_threshold,_=choose_threshold(base_records,base['training']['threshold'],base)
            full_delta=displacement(full)
            reference={'status':'development_fitted','role':'development','sample_keys_sha256':digest([(r['id'],r['view']) for r in rows]),
                'base_threshold':base_threshold,'full_threshold':threshold,'test_fitting':False,
                'logit_budget':float(full_delta['logit_l2'].mean()),'dose_scales':{},
                'mean_radius':full['radius'].mean(0).tolist() if not model.legacy else None,
                'mean_proximal':full['proximal'].mean(0).tolist() if not model.legacy else None,
                'reference_displacement':{k:v.mean(0).tolist() if v is not None else None for k,v in full_delta.items()}}
            from .matching import budgets
            reference['budget_distribution']=budgets(full)
            if 'phase_b' in cfg:reference['input_keys_sha256']=digest([(r['id'],r['view'],r['input_sha256']) for r in rows])
            reference['bias_controls']=controls
            if controls.get('_correctness_baselines') is not None:
                reference['correctness_baselines']=controls.pop('_correctness_baselines')
        summaries=[];predictions=[];outputs={};base_decision=np.asarray([r['prediction'] for r in base_records]);truth=np.asarray([r['target'] for r in rows])
        dose_names={'no_transfer','uniform_evidence','base_anchors','uniform_anchors','shuffled_donor','shuffled_anchors'}
        for name,kwargs in progress(conditions,base,desc='V2 fixed checkpoint interventions',unit='condition'):
            output=base_output if name=='base' else full if name=='full' else cached_forward(model,encoded,base,**kwargs)
            outputs[name]=output
            current=_records(rows,output['logits'],threshold,name)
            metric,decision,_=score_records(current,base['data']['labels'],threshold)
            d=displacement(output)
            summaries.append({'condition':name,'role':role,'view':'clean_stress' if development else 'clean',**metric,
                **transitions(base_decision,decision,truth),'centered_logit_l2_mean':float(d['logit_l2'].mean()),
                'weight_displacement_text':float(d['weight_mae'][:,0].mean()),'weight_displacement_vision':float(d['weight_mae'][:,1].mean()),
                'anchor_displacement_mean':float(d['anchor_l2'].mean()) if d['anchor_l2'] is not None else None,
                'geometry_explains_logits':output['geometry_explains_logits'],'evidence_status':'smoke' if smoke else 'measured',
                'inference_intervention_not_retraining':True,'train_inference_mismatch':output.get('train_inference_mismatch',False)})
            predictions.extend(current)
            if name in dose_names:
                budget=float(d['logit_l2'].mean())
                if development:
                    target=reference['logit_budget'];floor=cfg['diagnostics']['matching_absolute_floor']
                    scale=min(cfg['diagnostics']['matching_maximum_scale'],target/budget) if budget>floor else 0.
                    error=abs(scale*budget-target);allowed=max(floor,cfg['diagnostics']['matching_relative_tolerance']*abs(target))
                    reference['dose_scales'][name]={'scale':scale,'target':target,'achieved':scale*budget,
                        'status':'matched' if error<=allowed else 'outside_tolerance','fit_role':'development',
                        'kind':'post_geometry_score_space_only','geometry_rescaled':False}
                receipt=reference['dose_scales'].get(name)
                if receipt is not None:
                    logits=output['base_logits']+receipt['scale']*(output['logits']-output['base_logits'])
                    adjusted=_records(rows,logits,threshold,name+'_dose_matched')
                    metric,decision,_=score_records(adjusted,base['data']['labels'],threshold)
                    summaries.append({'condition':name+'_dose_matched',**metric,**transitions(base_decision,decision,truth),
                        'role':role,'evidence_status':'smoke' if smoke else 'measured','matching_status':receipt['status'],
                        'geometry_explains_logits':False,'post_geometry_score_space_only':True,'test_fitting':False})
                    predictions.extend(adjusted)
        if detailed and model.variant['dynamic']!='fixed' and reference['mean_radius'] is not None:
            output=cached_forward(model,encoded,base,adapt=True,radius_override=reference['mean_radius'],proximal_override=reference['mean_proximal'])
            extra=_records(rows,output['logits'],threshold,'equal_average_constant_budgets')
            metric,decision,_=score_records(extra,base['data']['labels'],threshold)
            summaries.append({'condition':'equal_average_constant_budgets',**metric,**transitions(base_decision,decision,truth),
                              'role':role,'evidence_status':'smoke' if smoke else 'measured','budget_source':'development_means'})
            predictions.extend(extra)
        for name,output,operating in [('base_fixed_05',base_output,.5),('full_fixed_05',full,.5),
                                      ('base_development_threshold',base_output,reference['base_threshold'])]:
            current=_records(rows,output['logits'],operating,name);metric,decision,_=score_records(current,base['data']['labels'],operating)
            comparison=base_decision
            if 'phase_b' in cfg:comparison=(base_output['logits'].softmax(-1)[:,1]>=operating).cpu().numpy()
            summaries.append({'condition':name,**metric,**transitions(comparison,decision,truth),
                              'role':role,'evidence_status':'smoke' if smoke else 'measured','threshold_control_not_fixed_operating_point':True})
            predictions.extend(current)
        if 'bias_controls' in reference:
            for name,control in reference['bias_controls'].items():
                if not control['qualified']:
                    summaries.append({'condition':name,'status':control['status'],'role':role});continue
                current=_records(rows,_apply_bias(full,control),threshold,name);metric,decision,_=score_records(current,base['data']['labels'],threshold)
                summaries.append({'condition':name,**metric,**transitions(base_decision,decision,truth),'role':role,
                                  'evidence_status':'smoke' if smoke else 'measured','fit_role':'official_train_fit'})
                predictions.extend(current)
        indices=None
        if 'phase_b' in cfg:
            sampling=cfg['phase_b']['numerical_sampling']
            indices=sorted(range(len(rows)),key=lambda i:digest([sampling['seed'],rows[i]['id'],rows[i]['view']]))[:cfg['diagnostics']['reference_samples']]
            write_csv(root/'numerical_sample_coverage.csv',[{**rows[i],'sample_index':i,'policy':sampling['policy'],
                'labels_used_for_selection':False} for i in indices])
        spectra=_spectrum(full,cfg['diagnostics']['reference_samples'],cfg['diagnostics']['spectrum_tolerance'],indices)
        references=_reference(full,cfg,root,base,indices,rows)
        solver_rows=[];prototype_rows=[]
        if not model.legacy:
            initial=objective_gradient(full['problem'],torch.zeros_like(full['delta']))[0]
            state=full['solver']
            for i,row in enumerate(rows):
                solver_rows.append({**row,'initial_objective':float(initial[i]),'final_objective':float(state['objective'][i]),
                    'projected_residual':float(state['residual'][i]),'hard_violation':float(state['hard_violation'][i]),
                    'gradient_norm':float(state['gradient_norm'][i]),'steps':state['steps'],
                    'converged':bool(state.get('converged',state['residual']<=cfg['solver']['tolerance'])[i]),
                    'minimum_step':float(state['minimum_step'][i]) if 'minimum_step' in state else None,
                    'backtracks':float(state['backtracks'][i]) if 'backtracks' in state else 0.,
                    'stalls':float(state['stalls'][i]) if 'stalls' in state else 0.,
                    'optimization_ran':state['optimization_ran'],'head_only_latency_ms_per_sample':1000*forward_seconds/len(rows)})
            for m,suffix in enumerate(('t','v')):
                prototype=F.normalize(getattr(model.geometry,'prototypes_'+suffix),dim=-1)
                similarity=prototype@prototype.transpose(-1,-2)
                for c in range(model.classes):
                    mask=~torch.eye(model.k,dtype=torch.bool,device=prototype.device)
                    usage=full['evidence']['h'][:,m,c].mean(0)
                    entropy=-(usage*usage.clamp_min(1e-12).log()).sum()
                    prototype_rows.append({'modality':suffix,'class':c,'samples':len(rows),'conditional_target_usage':usage.tolist(),
                        'raw_prototype_norm_min':float(getattr(model.geometry,'prototypes_'+suffix)[c].norm(dim=-1).min()),
                        'raw_basis_column_norm_min':float(getattr(model.geometry,'basis_'+suffix).norm(dim=0).min()),
                        'effective_prototype_usage':float(entropy.exp()),'target_entropy':float(entropy),
                        'maximum_within_class_cosine':float(similarity[c][mask].max()) if model.k>1 else None,
                        'learned_anchor_entropy_mean':float(-(full['evidence']['raw_h'][:,m,c]*full['evidence']['raw_h'][:,m,c].clamp_min(1e-12).log()).sum(-1).mean()),
                        'base_anchor_entropy_mean':float(-(full['coefficients'][m]['h0'][:,c]*full['coefficients'][m]['h0'][:,c].clamp_min(1e-12).log()).sum(-1).mean()),
                        'interpretation':'descriptive collapse/usage diagnostic; not evidence of classification utility'})
        action=[];samples=[];bins=[];baseline_rows=[];subgroups=[]
        if not model.legacy:
            evidence=full['evidence'];tiny=torch.finfo(evidence['p'].dtype).tiny
            without_transfer=outputs.get('no_transfer')
            if without_transfer is None:without_transfer=cached_forward(model,encoded,base,adapt=True,intervention='no_transfer')
            for m in range(2):
                local=evidence['p'][:,m];donor=evidence['p'][:,1-m]
                y=torch.as_tensor(truth,device=local.device)
                ref_gate=cfg['transfer']['utility_reference_gate'];proxy=(1-ref_gate)*local+ref_gate*donor
                gain=(proxy.gather(1,y[:,None]).clamp_min(tiny).log()-local.gather(1,y[:,None]).clamp_min(tiny).log()).squeeze(-1)
                predicted=evidence['utility'][:,m].cpu().numpy();observed=gain.cpu().numpy()
                adapted=full['adapted_modality_logits'][:,m].log_softmax(-1).gather(1,y[:,None]).squeeze(-1)
                base_nll=-full['base_modality_logits'][:,m].log_softmax(-1).gather(1,y[:,None]).squeeze(-1)
                actual=(base_nll+adapted).cpu().numpy()
                no_transfer_nll=-without_transfer['adapted_modality_logits'][:,m].log_softmax(-1).gather(1,y[:,None]).squeeze(-1)
                transfer_gain=(no_transfer_nll+adapted).cpu().numpy()
                correlation=float(spearmanr(predicted,observed).statistic) if np.std(predicted)>0 and np.std(observed)>0 else None
                correct=(full['base_modality_logits'][:,m].argmax(-1)==y).cpu().numpy().astype(int)
                car=correctness_calibration_metrics(correct,evidence['reliability'][:,m].cpu().numpy(),cfg['diagnostics']['probability_bins'])
                action.append({'modality':('text','vision')[m],'direction':('vision_to_text','text_to_vision')[m],
                    **{k:v for k,v in car.items() if k!='bins'},'utility_proxy_mae':float(np.mean(np.abs(predicted-observed))),
                    'utility_proxy_spearman':correlation,'utility_calibration_evaluation_role':role,
                    'positive_gate_fraction':float((evidence['gate'][:,m]>0).float().mean()),'mean_gate':float(evidence['gate'][:,m].mean()),
                    'qualified_transfer':bool(evidence['transfer_qualified'][:,m].all()),'actual_geometry_gain_is_not_proxy_target':True})
                action[-1].update(actual_modality_vs_base_nll_gain_mean=float(actual.mean()),
                    actual_directed_vs_no_transfer_nll_gain_mean=float(transfer_gain.mean()),
                    actual_directed_geometry_spearman=float(spearmanr(predicted,transfer_gain).statistic) if np.std(predicted)>0 and np.std(transfer_gain)>0 else None)
                for i,row in enumerate(rows):
                    samples.append({**row,'direction':('vision_to_text','text_to_vision')[m],
                        'predicted_utility':float(predicted[i]),'proxy_gain':float(observed[i]),'actual_modality_nll_gain':float(actual[i]),
                        'actual_directed_vs_no_transfer_nll_gain':float(transfer_gain[i]),
                        'gate':float(evidence['gate'][i,m]),'reliability':float(evidence['reliability'][i,m]),
                        'recipient_correct':bool(full['base_modality_logits'][i,m].argmax()==y[i]),
                        'donor_correct':bool(full['base_modality_logits'][i,1-m].argmax()==y[i]),
                        'disagreement':bool(local[i].argmax()!=donor[i].argmax()),'analysis_only_labels':True})
                edges=cfg['diagnostics']['utility_bins']
                intervals=[(None,edges[0]),*zip(edges[:-1],edges[1:]),(edges[-1],None)]
                for lo,hi in intervals:
                    selected=(predicted<hi if lo is None else predicted>lo if hi is None else
                              (predicted>=lo)&(predicted<hi if hi!=edges[-1] else predicted<=hi))
                    bins.append({'direction':('vision_to_text','text_to_vision')[m],'lower':lo,'upper':hi,'samples':int(selected.sum()),
                        'predicted_mean':float(predicted[selected].mean()) if selected.any() else None,
                        'proxy_mean':float(observed[selected].mean()) if selected.any() else None,
                        'actual_geometry_gain_mean':float(actual[selected].mean()) if selected.any() else None,
                        'actual_directed_gain_mean':float(transfer_gain[selected].mean()) if selected.any() else None,'role':role})
                own_correct=(full['base_modality_logits'][:,m].argmax(-1)==y).cpu().numpy()
                donor_correct=(full['base_modality_logits'][:,1-m].argmax(-1)==y).cpu().numpy()
                disagree=(local.argmax(-1)!=donor.argmax(-1)).cpu().numpy()
                masks={'all':np.ones(len(rows),dtype=bool),'class_0':truth==0,'class_1':truth==1,
                    'disagreement':disagree,'agreement':~disagree,
                    **{f'recipient_{a}_donor_{b}':(own_correct==a)&(donor_correct==b) for a in (False,True) for b in (False,True)}}
                for name,selected in masks.items():
                    subgroups.append({'direction':('vision_to_text','text_to_vision')[m],'subgroup':name,'samples':int(selected.sum()),
                        'predicted_utility_mean':float(predicted[selected].mean()) if selected.any() else None,
                        'evidence_proxy_gain_mean':float(observed[selected].mean()) if selected.any() else None,
                        'actual_directed_gain_mean':float(transfer_gain[selected].mean()) if selected.any() else None,
                        'role':role,'analysis_only_labels':True,'no_inference_correctness_oracle':True})
                from .probes import evaluate as evaluate_probe
                probes=reference.get('correctness_baselines',{}).get('models',[])
                probe=next((x for x in probes if x['modality']==m),None)
                estimates=evaluate_probe(full,probe) if probe is not None else None
                if estimates is None:baseline_rows.append({'modality':m,'status':'unqualified_or_missing_probe','role':role})
                else:
                    for name,estimate in estimates.items():
                        if estimate is None:baseline_rows.append({'modality':m,'baseline':name,'status':'unqualified_calibration','role':role});continue
                        measured=correctness_calibration_metrics(correct,estimate,cfg['diagnostics']['probability_bins'])
                        baseline_rows.append({'modality':m,'baseline':name,'role':role,
                            **{k:v for k,v in measured.items() if k!='bins'},'status':'measured_diagnostic'})
    write_csv(root/'utility.csv',summaries);write_csv(root/'predictions.csv',predictions)
    write_csv(root/'geometry.csv',spectra);write_csv(root/'reference.csv',references)
    write_csv(root/'calibration.csv',action or [{'status':'not_applicable_legacy_v1_reliability_readout'}])
    write_csv(root/'utility_samples.csv',samples or [{'status':'not_applicable_legacy'}])
    write_csv(root/'utility_bins.csv',bins or [{'status':'not_applicable_legacy'}])
    write_csv(root/'correctness_baselines.csv',baseline_rows or [{'status':'not_applicable_legacy'}])
    write_csv(root/'solver.csv',solver_rows or [{'status':'not_applicable_legacy_numerical_path'}])
    write_csv(root/'prototype_usage.csv',prototype_rows or [{'status':'not_applicable_legacy'}])
    write_csv(root/'subgroups.csv',subgroups or [{'status':'not_applicable_legacy'}])
    write_csv(root/'flops.csv',[profiled])
    write_json(root/'development_reference.json',reference)
    files={p.name:file_hash(p) for p in root.iterdir() if p.is_file() and p.name!='manifest.json'}
    manifest=sealed({'mechanism':'diverge_v2','role':role,'samples':len(rows),'source_ids_sha256':digest([(r['id'],r['view']) for r in rows]),
        'checkpoint_sha256':checkpoint_sha256,
        'head_only_forward_seconds':forward_seconds,'latency_scope':'local heads plus solver and readout; cached representations; excludes encoders',
        'evidence_status':'smoke' if smoke else 'measured','threshold':threshold,'files':files,
        'reference_qualified':sum(r.get('qualified',False) for r in references if r.get('native_comparable')),
        'reference_requested':sum(r.get('native_comparable',False) for r in references),
        'all_reference_qualified':all(r.get('qualified',False) for r in references if r.get('native_comparable')) if full.get('solver',{}).get('optimization_ran') else None})
    write_json(root/'manifest.json',manifest)
    return manifest


def development_diagnostics(model,roles,cfg,base,seed,device,threshold,root,auxiliary,*,smoke=False,arm='A6',checkpoint_sha256=None,selected_epoch=0):
    loader=role_loader(roles['development'],cfg,base,seed,selected_epoch,views=cfg['selection']['views'])
    encoded,rows=encode(model,loader,base,device,'development')
    # The fit-only controls are frozen before official evaluation. Their fit
    # labels never enter the principal model forward or the utility heads.
    controls=fit_bias_controls(model,roles['fit'],cfg,base,seed,device)
    from .probes import fit as fit_probes
    from .activation import audit as audit_gradients
    controls['_correctness_baselines']=fit_probes(model,roles,cfg,base,seed,device)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    audited=audit_gradients(model,roles['fit'],cfg,base,seed,device)
    write_csv(root/'gradient_ownership.csv',audited['gradients']);write_csv(root/'teacher_usage.csv',audited['teacher'])
    result=diagnose(model,encoded,rows,cfg,base,threshold,root,reference={'bias_controls':controls},
                    arm=arm,smoke=smoke,checkpoint_sha256=checkpoint_sha256)
    if 'phase_b' in cfg:
        from .canonical import parity
        from .provenance import read_csv
        selected=read_csv(root.parent/'development_predictions.csv')
        expected=[{k:v for k,v in row.items() if not k.startswith('base_')} for row in selected]
        actual=[r for r in read_csv(root/'predictions.csv') if r['condition']=='full']
        check=parity(expected,actual,cfg['phase_b']['parity'],precision=base['training']['precision'])
        write_json(root.parent/'diagnostic_prediction_parity.json',sealed({**check,'selected_epoch':selected_epoch}))
        if check['status']!='passed':raise ValueError('Diagnostic full differs from canonical selected predictions')
    return result
