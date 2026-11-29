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


def capture_diagnostics(model,loader,cfg,device,threshold,destination,identity,*,oracle=False,mean_evidence=None):
    """Use official validation for roadmap gates and ordinary tests for analysis."""
    split=loader.dataset.split
    if oracle and split!='validation':raise ValueError('Oracle diagnostics are validation-only')
    if split=='validation':
        from .evaluation import records_identity
        fingerprint=records_identity(loader.dataset.rows,cfg,split)
        if fingerprint['sha256']!=identity.get('validation_sha256') or fingerprint['samples']!=identity.get('validation_records'):
            raise ValueError('Validation diagnostic data differs from the selected checkpoint fingerprint')
    settings=cfg['evaluation']['discriminative']['settings']
    root=Path(destination)
    if root.exists():raise FileExistsError(f'Diagnostics are exclusive: {root}')
    root.mkdir(parents=True)
    definition={'identity':identity,'settings':settings,'threshold':threshold,'split':split,'oracle':oracle,
                'runtime':{'eval_batch_size':cfg['training']['eval_batch_size'],'device':str(device),'encoder_precision':cfg['training']['precision']}}
    checksum=hashlib.sha256(json.dumps(definition,sort_keys=True,allow_nan=False).encode()).hexdigest()
    dump_yaml(root/'manifest.yaml',{'status':'incomplete','definition_sha256':checksum,**definition})
    cache=[]; targets=[]; ids=[]; base=[]; car_targets=[]; car_values=[]; entropy_values=[]; evidence=[]
    samples=[]; geometry=[]; solver=[]; loss_sum=0.;diagnostics={}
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
            for index,sample in enumerate(batch['id']):
                geometry.append({**identity,'split':split,'id':sample,
                    'linearization_error':float(output['research_state']['linearization_error'][index]),
                    'text_displacement':float((output['weights_t']-output['base_weights_t'])[index].abs().mean()),
                    'vision_displacement':float((output['weights_v']-output['base_weights_v'])[index].abs().mean()),
                    'ce_cross_hessian_norm':float(output['research_state']['ce_cross_hessian_norm'][index])
                        if output['research_state']['ce_cross_hessian_norm'] is not None else None,
                    'max_anchor_drift_violation':float(output['research_state']['max_anchor_drift_violation'][index]),
                    'base_argmax':int(output['base_logits'][index].argmax()),'adapted_argmax':int(output['logits'][index].argmax()),
                    'optimization_ran':output['solver_state']['optimization_ran']})
    y=np.asarray(targets);base=np.asarray(base,dtype=np.float64);evidence=np.asarray(evidence)
    order=split_derangement(ids,cfg['project']['seed'],split) if len(y)>1 else None
    permutation=(permutation_identity(ids,order,cfg['project']['seed'],split) if order is not None else None)
    conditions=[('full',{}),('base',{})]
    if cfg['model']['num_classes']==2:
        conditions.extend([('full_threshold_control',{}),('base_threshold_control',{})])
    if model.geometry.heads is not None:
        conditions.append(('jde_only',{}))
    solver_mode=model.geometry.mode in ('bmrga','no_car','no_preservation','independent')
    if solver_mode:
        conditions.extend((name,{'intervention':name}) for name in
            ('disable_preservation','uniform_evidence','uniform_reliability','entropy_reliability','independent','text_side_only','vision_side_only'))
        if order is not None:conditions.append(('shuffled_evidence',{}))
        conditions.append(('mean_evidence',{}))
        conditions.extend((f'pgd_{steps}',{'solver_steps':steps}) for steps in settings['solver_steps'])
    if oracle:
        conditions.extend([('oracle_evidence',{}),('oracle_evidence_and_reliability',{}),('oracle_expanded',{})])
    summaries=[];reference_counts={'full':0,'oracle_expanded':0}
    for condition,options in progress(conditions,cfg,desc=f'Fixed-threshold utility: {split}',unit='condition'):
        probabilities=[];offset=0;objectives=[];residuals=[];errors=[]
        with torch.inference_mode():
            for encoded in cache:
                count=len(encoded['text']);encoded={key:value.to(device) for key,value in encoded.items()}
                kwargs=dict(options)
                if condition=='shuffled_evidence':kwargs['evidence_override']=torch.as_tensor(evidence[order[offset:offset+count]],device=device)
                if condition=='mean_evidence':
                    if split!='validation' and mean_evidence is None:
                        raise ValueError('Mean evidence requires a validation-bound reference; not a test-derived mean')
                    mean=evidence.mean(0) if split=='validation' else np.asarray(mean_evidence,dtype=np.float32)
                    kwargs['evidence_override']=torch.as_tensor(mean,device=device).expand(count,-1)
                if condition.startswith('oracle'):
                    labels=torch.as_tensor(y[offset:offset+count],device=device)
                    kwargs['evidence_override']=torch.nn.functional.one_hot(labels,cfg['model']['num_classes']).float()
                    if condition!='oracle_evidence':
                        initial=model.classify_embeddings(encoded,intervention='base')
                        kwargs['reliability_override']=correctness_targets(initial,labels)
                    if condition=='oracle_expanded':kwargs['radius_scale']=settings['oracle_radius_scale']
                output=model.classify_embeddings(encoded,return_research_state=True,return_solver_state=True,**kwargs)
                scores=output['base_logits'] if condition in ('base','base_threshold_control') else output['evidence_logits'] if condition=='jde_only' else output['logits']
                probabilities.extend(_array(scores.softmax(-1)))
                state=output['solver_state']
                if solver_mode:
                    objectives.extend(_array(state['objective']));residuals.extend(_array(state['projected_residual']))
                errors.extend(_array(output['research_state']['linearization_error']))
                if condition in reference_counts and solver_mode and reference_counts[condition]<settings['reference_sample_limit']:
                    eligible=(np.flatnonzero(decisions(base[offset:offset+count],threshold)!=y[offset:offset+count])
                              if condition=='oracle_expanded' else np.arange(count))
                    indices=eligible[:settings['reference_sample_limit']-reference_counts[condition]]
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
    quality=([{**identity,'split':split,**row} for row in correctness_metrics(car_targets,car_values,entropy_values)]
             if car_targets else [])
    tables={'utility.csv':summaries,'predictions.csv':samples,'geometry.csv':geometry,'solver_reference.csv':solver,'correctness.csv':quality}
    files={}
    for name,rows in progress(tables.items(),cfg,desc='Serialize discriminative evidence',unit='file'):
        if rows:
            write_csv(root/name,progress(rows,cfg,desc=name,unit='row'))
            files[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    manifest={'status':'complete','definition_sha256':checksum,**definition,'files':files,
        'evidence_permutation':permutation,'shuffled_evidence_status':'defined' if permutation else 'unavailable_single_sample',
        'reference_samples':reference_counts,'correctness_status':'measured' if quality else 'not_applicable_no_car'}
    dump_yaml(root/'manifest.yaml',manifest)
    from .runner import _diagnostic_summary
    return {'utility':summaries,'correctness':quality,'manifest':manifest,'mean_evidence':evidence.mean(0).tolist(),
            'geometry_summary':_diagnostic_summary(diagnostics,len(y),'val_geom_'),
            'true':y,'probabilities':full_probabilities,'ids':ids,'loss':loss_sum/len(y)}


class DiscriminativeEvaluator:
    """Evaluation adapter using the common checkpoint/threshold/CSV protocol."""
    def __init__(self,model,cfg,identity,destination,device,tokenizer,processor):
        self.model,self.cfg,self.identity,self.device=model,cfg,identity,device
        self.destination=Path(destination)
        self.root=self.destination/cfg['evaluation']['discriminative']['settings']['output_subdir']
        self.tokenizer,self.processor=tokenizer,processor
        self.peak_allocated_bytes=self.peak_reserved_bytes=0
        self.manifests={}
        self.robustness={}

    def prepare(self):
        from .curriculum import selected_diagnostics
        result=selected_diagnostics(self.model,self.cfg,self.identity,self.device,self.tokenizer,self.processor)
        self.mean_evidence=result['mean_evidence']

    def clean(self,loader,effective,split,stats):
        result=capture_diagnostics(self.model,loader,effective,self.device,self.identity['threshold'],
            self.root/split,self.identity,mean_evidence=self.mean_evidence)
        self.manifests[split]=result['manifest']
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
