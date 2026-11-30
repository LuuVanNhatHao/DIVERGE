"""Frozen-checkpoint utility, CAR quality and surrogate diagnostics.

Oracle conditions are allowed on validation only and are permanently marked as
diagnostic. They never select test thresholds, checkpoints or reported methods.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score

from ..utils.runtime import progress, move_batch
from ..utils.io import write_csv, dump_yaml
from ..utils.optimization import solve_discriminative_reference
from .metrics import report_and_metrics
from .discriminative_loss import correctness_targets
from .interventions import split_derangement,permutation_identity


def _array(value):
    return value.detach().float().cpu().numpy()


def decisions(probabilities,threshold):
    p=np.asarray(probabilities,dtype=np.float64)
    return (p[:,1]>=float(threshold)).astype(int) if p.shape[1]==2 else p.argmax(-1)


def correctness_metrics(targets,reliability,entropy):
    rows=[]
    for column,modality in enumerate(('text','vision')):
        target=np.asarray(targets)[:,column]
        available=len(np.unique(target))==2
        r,e=np.asarray(reliability)[:,column],np.asarray(entropy)[:,column]
        rows.append({'modality':modality,'samples':len(target),'correct':int(target.sum()),
            'auroc_status':'measured' if available else 'unavailable_single_correctness_class',
            'car_auroc':float(roc_auc_score(target,r)) if available else None,
            'entropy_auroc':float(roc_auc_score(target,e)) if available else None,
            'car_brier':float(brier_score_loss(target,r)),'entropy_brier':float(brier_score_loss(target,e))})
    return rows


def _quality(output,labels):
    from ..models.evidence import entropy_reliability
    entropy=torch.stack([entropy_reliability(output[f'base_{modality}_logits']) for modality in ('text','vision')],-1)
    return _array(correctness_targets(output,labels)),_array(output['research_state']['reliability']),_array(entropy)


def capture_diagnostics(model,loader,cfg,device,threshold,destination,identity,*,oracle=False,mean_evidence=None,
                        estimator_bundle=None,logit_reference=None,evidence_reference=None):
    """Use official validation for roadmap gates and ordinary tests for analysis."""
    split=loader.dataset.split
    if oracle and split!='validation':raise ValueError('Oracle diagnostics are validation-only')
    settings=cfg['evaluation']['discriminative']['settings']
    extended='diverge' in cfg and cfg['diverge']['diagnostics']['enabled']
    if extended and settings.get('evidence_matching',{}).get('enabled',False):
        from .diverge_diagnostics import evidence_binding
        evidence_binding(identity)
    if split=='validation':
        from .evaluation import records_identity
        fingerprint=records_identity(loader.dataset.rows,cfg,split)
        if fingerprint['sha256']!=identity.get('validation_sha256') or fingerprint['samples']!=identity.get('validation_records'):
            raise ValueError('Validation diagnostic data differs from the selected checkpoint fingerprint')
    if extended:
        from .diverge_diagnostics import (diagnostic_roster,conditions as extra_conditions,conditional_parameters,
            centered_delta,logit_direction,logit_budget,trace_records,complete_trace_references,profile_solver)
    root=Path(destination)
    if root.exists():raise FileExistsError(f'Diagnostics are exclusive: {root}')
    root.mkdir(parents=True)
    definition={'identity':identity,'settings':settings,'threshold':threshold,'split':split,'oracle':oracle,
                'runtime':{'eval_batch_size':cfg['training']['eval_batch_size'],'device':str(device),'encoder_precision':cfg['training']['precision']}}
    checksum=hashlib.sha256(json.dumps(definition,sort_keys=True,allow_nan=False).encode()).hexdigest()
    config_checksum=hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    dump_yaml(root/'manifest.yaml',{'status':'incomplete','definition_sha256':checksum,**definition})
    cache=[]; targets=[]; ids=[]; base=[]; car_targets=[]; car_values=[]; entropy_values=[]; evidence=[]
    samples=[]; geometry=[]; solver=[]; loss_sum=0.;diagnostics={}
    frozen_scores=[];frozen_base_scores=[];frozen_features=[];frozen_confidence=[];frozen_predictions=[];traces=[];profiles=[];reconstruction={}
    sources={row['id']:row for row in loader.dataset.rows}
    if extended:
        from ..data.schema import fingerprint
        pairs={sample:fingerprint(row) for sample,row in sources.items()}
        roster=diagnostic_roster(list(sources),[row['label'] for row in sources.values()],
            cfg['diverge']['diagnostics']['reference_sample_limit'],cfg['project']['seed'])
        trace_roster=set(diagnostic_roster(list(sources),[row['label'] for row in sources.values()],
            cfg['diverge']['diagnostics']['trace_sample_limit'],cfg['project']['seed']))
    model.eval()
    with torch.inference_mode():
        for original in progress(loader,cfg,desc=f'Capture fixed representations: {split}',unit='batch'):
            batch=move_batch(original,cfg,device)
            encoded=model.encode_modalities(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
            output=model.classify_embeddings(encoded,return_research_state=True,return_solver_state=True)
            from .runner import _diagnostics,_accumulate_diagnostics
            _accumulate_diagnostics(diagnostics,_diagnostics(output),len(batch['id']))
            from .discriminative_loss import discriminative_numerator
            loss_sum+=float(discriminative_numerator(output,batch['labels'],cfg))
            cache.append({key:value.cpu() for key,value in encoded.items()})
            targets.extend(batch['labels'].cpu().tolist());ids.extend(batch['id']);base.extend(_array(output['base_logits'].softmax(-1)))
            if output['correctness_logits'] is not None:
                c,r,e=_quality(output,batch['labels'])
                car_targets.extend(c);car_values.extend(r);entropy_values.extend(e)
            evidence.extend(_array(output['research_state']['evidence']))
            if extended:
                frozen_scores.extend(_array(output['logits']));frozen_base_scores.extend(_array(output['base_logits']))
                frozen_features.extend(_array(output['observable_features']))
                frozen_confidence.extend(_array(torch.stack([output[f'base_{m}_logits'].softmax(-1).amax(-1) for m in ('text','vision')],-1)))
                frozen_predictions.extend(_array(torch.stack([output[f'base_{m}_logits'].argmax(-1) for m in ('text','vision')],-1)))
            measurements={
                'linearization_error':output['research_state']['linearization_error'],
                'text_displacement':(output['weights_t']-output['base_weights_t']).abs().mean(-1),
                'vision_displacement':(output['weights_v']-output['base_weights_v']).abs().mean(-1),
                'max_anchor_drift_violation':output['research_state']['max_anchor_drift_violation'],
                'base_argmax':output['base_logits'].argmax(-1),'adapted_argmax':output['logits'].argmax(-1)}
            coupling=output['research_state']['ce_cross_hessian_norm']
            if coupling is not None:measurements['ce_cross_hessian_norm']=coupling
            if extended:
                measurements.update(centered_logit_displacement=centered_delta(output['logits'],output['base_logits']).norm(dim=-1),
                    text_displacement_l2=(output['weights_t']-output['base_weights_t']).norm(dim=-1),
                    vision_displacement_l2=(output['weights_v']-output['base_weights_v']).norm(dim=-1))
            # One transfer per field/batch, never one CUDA synchronization per
            # sample/field. Numerical values are serialized on the CPU.
            measurements={key:_array(value) for key,value in measurements.items()}
            for index,sample in enumerate(batch['id']):
                geometry.append({**identity,'split':split,'id':sample,
                    'ce_cross_hessian_norm':None,
                    **{key:int(value[index]) if key.endswith('_argmax') else float(value[index]) for key,value in measurements.items()},
                    'optimization_ran':output['solver_state']['optimization_ran']})
    y=np.asarray(targets,dtype=np.int64);base=np.asarray(base,dtype=np.float64);evidence=np.asarray(evidence)
    order=split_derangement(ids,cfg['project']['seed'],split) if len(y)>1 else None
    permutation=(permutation_identity(ids,order,cfg['project']['seed'],split) if order is not None else None)
    conditions=[('full',{}),('base',{'intervention':'base'})]
    if cfg['model']['num_classes']==2:
        conditions.extend([('full_threshold_control',{}),('base_threshold_control',{'intervention':'base'})])
    if model.geometry.heads is not None and model.geometry.mode!='direct_logit':
        conditions.append(('jde_only',{'intervention':'base'}))
    solver_mode=model.geometry.mode in ('bmrga','no_car','no_preservation','independent','entropy_reliability','text_evidence','image_evidence','fixed_evidence','alignment')
    if solver_mode:
        conditions.extend((name,{'intervention':name}) for name in
            ('disable_preservation','uniform_evidence','uniform_reliability','entropy_reliability','independent','text_side_only','vision_side_only'))
        if order is not None:conditions.append(('shuffled_evidence',{}))
        conditions.append(('mean_evidence',{}))
        conditions.extend((f'pgd_{steps}',{'solver_steps':steps}) for steps in settings['solver_steps'])
    if oracle:
        conditions.extend([('oracle_evidence',{}),('oracle_evidence_and_reliability',{}),('oracle_expanded',{})])
        if extended:conditions.append(('oracle_reliability',{}))
    sensitivity_inventory=None;auxiliary_status={}
    if extended:
        full_scores=np.asarray(frozen_scores);base_scores=np.asarray(frozen_base_scores)
        # Retain actual logits: clipping saturated probabilities before taking
        # their logarithm would change the centered displacement budget.
        if split=='validation':logit_reference=logit_budget(base_scores,evidence,full_scores,cfg)
        if logit_reference is None or logit_reference['selection_split']!='validation':
            raise ValueError('Logit intervention needs a validation-bound budget')
        conditions.append(('matched_logit',{'intervention':'base'}))
        for modality in ('text','vision'):
            available=estimator_bundle is not None and estimator_bundle['auxiliary_evidence'][modality]['estimator']['status']=='complete'
            auxiliary_status[modality]='available' if available else 'pending_authorized_auxiliary_head'
            if available:conditions.append((modality+'_evidence',{}))
        extra,sensitivity_inventory=extra_conditions(cfg)
        conditions.extend(extra)
    summaries=[];reference_counts={'full':0,'oracle_expanded':0}
    for condition,options in progress(conditions,cfg,desc=f'Fixed-threshold utility: {split}',unit='condition'):
        probabilities=[];offset=0;objectives=[];residuals=[];errors=[];logits_store=[]
        with torch.inference_mode():
            for encoded in cache:
                count=len(encoded['text']);encoded={key:value.to(device) for key,value in encoded.items()}
                kwargs=dict(options)
                overrides=kwargs.pop('parameter_overrides',None)
                if condition=='shuffled_evidence':kwargs['evidence_override']=torch.as_tensor(evidence[order[offset:offset+count]],device=device)
                if condition=='mean_evidence':
                    if split!='validation' and mean_evidence is None:
                        raise ValueError('Mean evidence requires a validation-bound reference; not a test-derived mean')
                    mean=evidence.mean(0) if split=='validation' else np.asarray(mean_evidence,dtype=np.float32)
                    kwargs['evidence_override']=torch.as_tensor(mean,device=device).expand(count,-1)
                if condition in ('text_evidence','vision_evidence'):
                    from .correctness import auxiliary_evidence
                    modality=condition.split('_')[0]
                    features=np.asarray(frozen_features[offset:offset+count])
                    kwargs['evidence_override']=torch.as_tensor(auxiliary_evidence(estimator_bundle,modality,features),device=device,dtype=torch.float32)
                if condition.startswith('oracle'):
                    labels=torch.as_tensor(y[offset:offset+count],device=device,dtype=torch.long)
                    if condition!='oracle_reliability':kwargs['evidence_override']=torch.nn.functional.one_hot(labels,cfg['model']['num_classes']).float()
                    if condition!='oracle_evidence':
                        initial=model.classify_embeddings(encoded,intervention='base')
                        kwargs['reliability_override']=correctness_targets(initial,labels)
                    if condition=='oracle_expanded':kwargs['radius_scale']=settings['oracle_radius_scale']
                if extended:
                    with conditional_parameters(model.geometry,overrides):
                        output=model.classify_embeddings(encoded,return_research_state=True,return_solver_state=True,**kwargs)
                else:output=model.classify_embeddings(encoded,return_research_state=True,return_solver_state=True,**kwargs)
                scores=output['base_logits'] if condition in ('base','base_threshold_control') else output['evidence_logits'] if condition=='jde_only' else output['logits']
                if condition=='matched_logit':
                    direction=logit_direction(output['base_logits'],output['research_state']['evidence'],cfg['geometry']['qp_lipschitz_floor'])
                    scores=output['base_logits']+logit_reference['budget']*direction
                probabilities.extend(_array(scores.softmax(-1)))
                state=output['solver_state']
                if extended:
                    direct_scores=(condition=='jde_only' or output['training_stage']=='evidence' and output['evidence_logits'] is not None and
                        condition not in ('base','base_threshold_control'))
                    score_origin=('validation_budget_logit_direction' if condition=='matched_logit' else
                        'evidence_head_logits' if direct_scores else
                        'independent_direct_logit' if model.geometry.mode=='direct_logit' and output['training_stage']=='joint' and
                            condition not in ('base','base_threshold_control') else 'native_geometry')
                    export_values={key:_array(value) for key,value in (
                        ('logits_text_base',output['base_text_logits']),('logits_vision_base',output['base_vision_logits']),
                        ('logits_text_final',output['text_logits']),('logits_vision_final',output['vision_logits']),
                        ('logits_base',output['base_logits']),('logits_surrogate',output['research_state']['linearized_logits']),
                        ('logits_final',scores),('class_evidence',output['research_state']['evidence']),
                        ('correctness_probability',output['research_state']['reliability']),
                        ('weights_text',output['weights_t']),('weights_vision',output['weights_v']),
                        ('base_weights_text',output['base_weights_t']),('base_weights_vision',output['base_weights_v']))}
                    for i in range(count):
                        logits_store.append({key:json.dumps(value[i].tolist(),separators=(',',':')) for key,value in export_values.items()}|
                            {'solver_steps':state['iterations'],'optimization_ran':state['optimization_ran'],
                             'score_origin':score_origin,'geometry_weights_explain_final_logits':score_origin=='native_geometry',
                             'applied_trust_radius':(overrides['radius'] if overrides else model.geometry.radius)*kwargs.get('radius_scale',1.)})
                    if condition=='full' or condition.startswith('pgd_'):
                        traces.extend(trace_records(model.geometry,state,ids[offset:offset+count],identity,split,condition,trace_roster))
                        selected=[i for i,sample in enumerate(ids[offset:offset+count]) if sample in trace_roster]
                        if selected:
                            # Keep a small, outcome-independent weight trajectory
                            # so reporting can recompute the trace independently.
                            trajectory=torch.stack(state['weight_trace'])[:,selected].detach().cpu().numpy()
                            for column,index in enumerate(selected):
                                prefix='sample_'+hashlib.sha256(ids[offset+index].encode('utf8')).hexdigest()
                                reconstruction[prefix+'__trace__'+condition]=trajectory[:,column]
                    if condition=='full':
                        for i,sample in enumerate(ids[offset:offset+count]):
                            if sample in trace_roster or sample in roster:
                                prefix='sample_'+hashlib.sha256(sample.encode('utf8')).hexdigest()
                                for key,value in state['problem'].items():
                                    if isinstance(value,torch.Tensor):reconstruction[prefix+'__'+key]=value[i].detach().cpu().numpy()
                                reconstruction[prefix+'__weights']=state['weights'][i].detach().cpu().numpy()
                if solver_mode:
                    objectives.extend(_array(state['objective']));residuals.extend(_array(state['projected_residual']))
                errors.extend(_array(output['research_state']['linearization_error']))
                reference_limit=cfg['diverge']['diagnostics']['reference_sample_limit'] if extended else settings['reference_sample_limit']
                if condition in reference_counts and solver_mode and reference_counts[condition]<reference_limit:
                    eligible=(np.flatnonzero(decisions(base[offset:offset+count],threshold)!=y[offset:offset+count])
                              if condition=='oracle_expanded' else np.asarray([i for i,sample in enumerate(ids[offset:offset+count]) if not extended or sample in roster],dtype=int))
                    indices=eligible[:reference_limit-reference_counts[condition]]
                    n=len(indices)
                    if not n:
                        offset+=count
                        continue
                    subset=torch.as_tensor(indices,device=device)
                    problem={key:(value[subset] if isinstance(value,torch.Tensor) else value) for key,value in state['problem'].items()}
                    ref,records=solve_discriminative_reference(problem,model.geometry.lam,model.geometry.rank,
                        max_iterations=settings['reference_max_iterations'],tolerance=settings['reference_tolerance'])
                    rt,rv=ref.split(model.geometry.rank,-1)
                    exact=(model.geometry._class_logits(torch.einsum('bar,br->ba',problem['anchor_q_t'],rt)+problem['anchor_offset_t'])+
                           model.geometry._class_logits(torch.einsum('bar,br->ba',problem['anchor_q_v'],rv)+problem['anchor_offset_v']))
                    reference_predictions=decisions(_array(exact.softmax(-1)),threshold)
                    for i,record in enumerate(records):
                        j=int(indices[i])
                        reference_weights=record.pop('weights_fp64',None)
                        if extended and condition=='full' and reference_weights is not None:
                            prefix='sample_'+hashlib.sha256(ids[offset+j].encode('utf8')).hexdigest()
                            reconstruction[prefix+'__reference_weights']=np.asarray(reference_weights,dtype=np.float64)
                        solver.append({**identity,'split':split,'condition':condition,'id':ids[offset+j],**record,
                            'pgd_objective':float(state['objective'][j]),
                            'objective_gap':float(state['objective'][j])-record['objective'],
                            'weight_l2_gap':float((state['weights'][j]-ref[i]).norm()),'reference_kind':'numerical_box_CE_LBFGSB',
                            'exact_prediction':int(reference_predictions[i]),'exact_prediction_correct':bool(reference_predictions[i]==y[offset+j]),
                            'diagnostic_only':condition.startswith('oracle')})
                    reference_counts[condition]+=n
                offset+=count
        probabilities=np.asarray(probabilities,dtype=np.float64)
        applied_threshold=settings['threshold_control'] if condition.endswith('_threshold_control') else threshold
        pred=decisions(probabilities,applied_threshold);bp=decisions(base,threshold)
        if condition=='full':full_probabilities=probabilities
        _,_,metrics,_=report_and_metrics(y,probabilities,cfg['data']['labels'],applied_threshold,cfg['evaluation']['classification_digits'])
        wc=int(((bp!=y)&(pred==y)).sum());cw=int(((bp==y)&(pred!=y)).sum())
        summaries.append({**identity,'split':split,'condition':condition,'diagnostic_only':oracle or condition.startswith('oracle'),
            'samples':len(y),'macro_f1':metrics['macro_f1'],'accuracy':metrics['accuracy'],
            'wrong_to_correct':wc,'correct_to_wrong':cw,'decision_changes':int((bp!=pred).sum()),
            'beneficial_harmful_ratio':wc/cw if cw else None,
            'beneficial_without_harm':bool(wc>0 and cw==0),
            'oracle_corrected_fraction':wc/int((bp!=y).sum()) if (bp!=y).any() else None,
            'mean_objective':float(np.mean(objectives)) if objectives else None,
            'max_projected_residual':float(np.max(residuals)) if residuals else None,
            'mean_linearization_error':float(np.mean(errors)),'threshold':applied_threshold,
            'threshold_source':'fixed_threshold_control' if condition.endswith('_threshold_control') else 'validation'})
        references=[row for row in solver if row['condition']==condition and row['converged']]
        summaries[-1].update(reference_samples=len(references),
            reference_corrected_fraction=(float(np.mean([row['exact_prediction_correct'] for row in references]))
                if condition=='oracle_expanded' and references else None))
        for index,sample in enumerate(ids):
            samples.append({**identity,'split':split,'condition':condition,'diagnostic_only':oracle or condition.startswith('oracle'),
                'id':sample,'target':int(y[index]),'prediction':int(pred[index]),'base_prediction':int(bp[index]),
                'evidence_donor_id':ids[order[index]] if condition=='shuffled_evidence' else None,
                'threshold':applied_threshold,'threshold_source':'fixed_threshold_control' if condition.endswith('_threshold_control') else 'validation',
                **{f'prob_{c}':float(probabilities[index,c]) for c in range(probabilities.shape[1])}})
            if extended:
                samples[-1].update(run_id=identity.get('run_name',cfg['project']['run_name']),sample_id=sample,
                    protocol_id=cfg['data'].get('split_protocol','official'),pair_hash=pairs[sample],
                    source_group_id_or_unknown=sources[sample].get('source_id','unknown'),
                    class_order=json.dumps(cfg['data']['labels']),config_hash=config_checksum,
                    pred_text_base=int(frozen_predictions[index][0]),pred_vision_base=int(frozen_predictions[index][1]),
                    auxiliary_estimator_checkpoint_hash=estimator_bundle['estimator_checkpoint_sha256']
                        if estimator_bundle is not None and condition in ('text_evidence','vision_evidence') else None,
                    **logits_store[index])
    evidence_audit=[]
    if extended and solver_mode and settings.get('evidence_matching',{}).get('enabled',False):
        from .diverge_diagnostics import budget_matched_evidence
        derived,evidence_audit,evidence_reference=budget_matched_evidence(samples,cfg,identity,split,evidence_reference)
        names=list(dict.fromkeys(row['condition'] for row in derived))
        for condition in names:
            records=[row for row in derived if row['condition']==condition]
            probabilities=np.asarray([[row[f'prob_{c}'] for c in range(cfg['model']['num_classes'])] for row in records])
            pred=decisions(probabilities,threshold);bp=decisions(base,threshold)
            _,_,metrics,_=report_and_metrics(y,probabilities,cfg['data']['labels'],threshold,cfg['evaluation']['classification_digits'])
            summaries.append({**identity,'split':split,'condition':condition,'diagnostic_only':True,'samples':len(y),
                'macro_f1':metrics['macro_f1'],'accuracy':metrics['accuracy'],
                'wrong_to_correct':int(((bp!=y)&(pred==y)).sum()),'correct_to_wrong':int(((bp==y)&(pred!=y)).sum()),
                'decision_changes':int((bp!=pred).sum()),'threshold':threshold,'threshold_source':'validation',
                'postprocessing_kind':'validation_fit_post_geometry_logit_scaling',
                'interpretation':'logit-magnitude diagnostic; not a retrained control or a new geometric solution'})
        samples.extend(derived)
    quality=([{**identity,'split':split,**row} for row in correctness_metrics(car_targets,car_values,entropy_values)]
             if car_targets else [])
    tables={'utility.csv':summaries,'predictions.csv':samples,'geometry.csv':geometry,'solver_reference.csv':solver,'correctness.csv':quality}
    if extended:
        if evidence_audit:tables['evidence_matching.csv']=evidence_audit
        if traces:tables['solver_traces.csv']=complete_trace_references(traces,solver,settings['reference_tolerance'])
        if reconstruction:
            np.savez_compressed(root/'solver_reconstruction.npz',**reconstruction)
            dump_yaml(root/'solver_roster.yaml',{'reference_ids':roster,'trace_ids':sorted(trace_roster),
                'array_prefix_to_id':{'sample_'+hashlib.sha256(sample.encode('utf8')).hexdigest():sample for sample in sorted(trace_roster|set(roster))},
                'roster_policy':'class-stratified ID hash independent of outcomes','initial_problem_lam':model.geometry.lam,
                'preservation_power':model.geometry.options['preservation_power'],
                'independent_objective':model.geometry.mode=='independent','numerical_store_version':2,
                'solver_policy':{'policy':model.geometry.step_policy,'step_cap':model.geometry.step,
                    'safety':model.geometry.step_safety,'lipschitz_floor':model.geometry.lipschitz_floor,
                    'backtracking':model.geometry.backtracking},'arithmetic_dtype':'float32'})
        if estimator_bundle is not None and car_targets:
            from .correctness import correctness_records
            correctness_rows,estimator_metrics,availability=correctness_records(estimator_bundle,np.asarray(frozen_features),
                np.asarray(frozen_confidence),np.asarray(car_values),np.asarray(frozen_predictions,dtype=int),y,ids,identity,split)
            tables['correctness_probabilities.csv']=correctness_rows;tables['correctness_estimators.csv']=estimator_metrics
            dump_yaml(root/'estimator_availability.yaml',{'pending':availability})
        if cfg['diverge']['diagnostics']['profile_solver'] and cache:
            batch={key:value[:cfg['evaluation']['profile']['batch_size']].to(device) for key,value in cache[0].items()}
            for steps in progress(cfg['diverge']['diagnostics']['solver_steps'],cfg,desc='Profile DGO budgets',unit='budget'):
                profiles.append({**identity,'split':split,**profile_solver(model,batch,cfg,device,steps)})
            tables['solver_profile.csv']=profiles
        dump_yaml(root/'conditional_inference.yaml',{'sensitivity':sensitivity_inventory,'logit_reference':logit_reference,
            'evidence_reference':evidence_reference,
            'auxiliary_evidence':auxiliary_status,'same_checkpoint_threshold':threshold})
    files={}
    for name,rows in progress(tables.items(),cfg,desc='Serialize discriminative evidence',unit='file'):
        if rows:
            write_csv(root/name,progress(rows,cfg,desc=name,unit='row'))
            files[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    if extended:
        for path in root.iterdir():
            if path.is_file() and path.name!='manifest.yaml' and path.name not in files:
                files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={'status':'complete','definition_sha256':checksum,**definition,'files':files,
        'evidence_permutation':permutation,'shuffled_evidence_status':'defined' if permutation else 'unavailable_single_sample',
        'reference_samples':reference_counts,'correctness_status':'measured' if quality else 'not_applicable_no_car'}
    dump_yaml(root/'manifest.yaml',manifest)
    from .runner import _diagnostic_summary
    memory={}
    if extended and device.type=='cuda':
        for name,current in (('peak_allocated_bytes',torch.cuda.max_memory_allocated(device)),
                             ('peak_reserved_bytes',torch.cuda.max_memory_reserved(device))):
            memory[name]=max([current]+[value for profile in profiles for value in
                (profile[name],profile['pre_reset_'+name]) if value is not None])
    return {'utility':summaries,'correctness':quality,'manifest':manifest,'mean_evidence':evidence.mean(0).tolist(),'logit_reference':logit_reference,
            'evidence_reference':evidence_reference,
            'memory':memory,
            'geometry_summary':_diagnostic_summary(diagnostics,len(y),'val_geom_'),
            'true':y,'probabilities':full_probabilities,'ids':ids,'loss':loss_sum/len(y)}


class DiscriminativeEvaluator:
    """Evaluation adapter using the common checkpoint/threshold/CSV protocol."""
    def __init__(self,model,cfg,identity,destination,device,tokenizer,processor,*,runtime_cfg=None):
        self.model,self.cfg,self.identity,self.device=model,cfg,identity,device
        self.destination=Path(destination)
        self.root=self.destination/cfg['evaluation']['discriminative']['settings']['output_subdir']
        self.tokenizer,self.processor=tokenizer,processor
        self.runtime_cfg=runtime_cfg or cfg
        self.peak_allocated_bytes=self.peak_reserved_bytes=0
        self.manifests={}
        self.robustness={}

    def prepare(self):
        from .curriculum import selected_diagnostics
        self.estimator_bundle=None
        if self.cfg.get('diverge',{}).get('correctness',{}).get('enabled',False) and self.model.geometry.has_car:
            from .correctness import prepare_estimators
            self.estimator_bundle=prepare_estimators(self.model,self.cfg,self.identity,self.device,self.tokenizer,self.processor,
                loader_cfg=self.runtime_cfg)
        result=selected_diagnostics(self.model,self.cfg,self.identity,self.device,self.tokenizer,self.processor,
            estimator_bundle=self.estimator_bundle)
        self.mean_evidence=result['mean_evidence']
        self.logit_reference=result.get('logit_reference')
        self.evidence_reference=result.get('evidence_reference')
        self._memory(result)

    def _memory(self,result):
        for name in ('peak_allocated_bytes','peak_reserved_bytes'):
            setattr(self,name,max(getattr(self,name),result.get('memory',{}).get(name,0)))

    def clean(self,loader,effective,split,stats):
        result=capture_diagnostics(self.model,loader,effective,self.device,self.identity['threshold'],
            self.root/split,self.identity,mean_evidence=self.mean_evidence,
            estimator_bundle=self.estimator_bundle,logit_reference=self.logit_reference,evidence_reference=self.evidence_reference)
        self.manifests[split]=result['manifest']
        self._memory(result)
        stats.update(result['geometry_summary'])
        self._corruptions(loader,effective,split,result)
        if self.device.type=='cuda':
            self.peak_allocated_bytes=max(self.peak_allocated_bytes,torch.cuda.max_memory_allocated(self.device))
            self.peak_reserved_bytes=max(self.peak_reserved_bytes,torch.cuda.max_memory_reserved(self.device))
        return result['true'],result['probabilities'],result['ids'],result['loss']

    def _corruptions(self,loader,cfg,split,clean):
        from sklearn import metrics as sklearn_metrics
        from ..data.degradation import PerturbedDataset
        from ..data.loader import loader_from_dataset
        from ..data.schema import fingerprint
        from .runner import _batches
        settings=cfg['evaluation']['discriminative'].get('robustness',{'enabled':False})
        if not settings['enabled'] or cfg['project']['seed'] not in settings['seeds']:
            self.robustness[split]={'status':'disabled_or_seed_not_selected'}
            return
        rows=[];predictions=[];threshold=self.identity['threshold']
        source={row['id']:row for row in loader.dataset.rows}
        for condition in progress(settings['conditions'],cfg,desc=f'Raw corruption checks: {split}',unit='condition'):
            name=f'{condition["kind"]}:{condition["severity"]}'
            perturbed=PerturbedDataset(loader.dataset,condition,settings['seed'])
            batches=loader_from_dataset(cfg,perturbed,False)
            true,proba,ids,loss=_batches(self.model,batches,cfg,self.device,f'TEST {split} {name}')
            if ids!=clean['ids'] or not np.array_equal(true,clean['true']):
                raise ValueError('Corruption changed sample membership, pairing or labels')
            pred,_,metrics,_=report_and_metrics(true,proba,cfg['data']['labels'],threshold,cfg['evaluation']['classification_digits'])
            print(f'\n=== TEST classification_report | split {split} | corruption {name} | threshold={threshold:.6f} ===',flush=True)
            print(sklearn_metrics.classification_report(true,pred,labels=list(range(len(cfg['data']['labels']))),
                target_names=cfg['data']['labels'],digits=cfg['evaluation']['classification_digits'],zero_division=0),flush=True)
            rows.append({**self.identity,'split':split,'condition':name,'corruption_seed':settings['seed'],
                         'test_loss':loss,**metrics})
            for index,sample in enumerate(ids):
                predictions.append({**self.identity,'split':split,'condition':name,'corruption_seed':settings['seed'],
                    'id':sample,'target':int(true[index]),'prediction':int(pred[index]),
                    'group_pair_sha256':fingerprint(source[sample]),
                    **{f'prob_{c}':float(proba[index,c]) for c in range(proba.shape[1])}})
        root=self.root/split
        files={}
        for name,values in (('robustness.csv',rows),('robustness_predictions.csv',predictions)):
            write_csv(root/name,progress(values,cfg,desc=name,unit='row'))
            files[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
        self.robustness[split]={'status':'complete','settings':settings,'files':files}

    def finish(self,fingerprints):
        value={'status':'complete','identity':self.identity,'test_fingerprints':fingerprints,
               'split_manifests':self.manifests,'robustness':self.robustness,'oracle_conditions_on_test':False}
        value['definition_sha256']=hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
        dump_yaml(self.root/'manifest.yaml',value)
        return value
