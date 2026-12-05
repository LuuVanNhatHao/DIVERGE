"""Post-training development-only matching; native control training is unscaled."""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize

from .diagnostics import displacement, _records
from .loss import unchanged_eval
from .metrics import score_records
from .provenance import digest, sealed, write_json, write_csv,source_manifest
from .canonical import classify as cached_forward


def budgets(output):
    measured=displacement(output)
    result={}
    for name,value in measured.items():
        if value is not None:
            array=value.detach().cpu().numpy()
            result[name]={'mean':np.atleast_1d(array.mean(0)).tolist(),
                'quantiles':np.quantile(array,[0.,.25,.5,.75,1.],axis=0).tolist()}
    return result


def fit_scales(evaluate,target,options,*,role,dimensions):
    if role!='development':raise ValueError('Control scale fitting is development-only')
    if dimensions not in (1,2):raise ValueError('Only declared logit or modality-specific gate scales are supported')
    names=['logit_l2'] if dimensions==1 else ['weight_mae','anchor_l2','logit_l2']
    reference=np.concatenate([np.asarray(target[k]['mean'],dtype=float) for k in names])
    if not np.isfinite(reference).all() or (reference<0).any():raise ValueError('Invalid reference displacement')
    allowed=np.maximum(options['matching_absolute_floor'],options['matching_relative_tolerance']*reference)
    def measure(scales):
        values=evaluate(np.asarray(scales,dtype=float))
        return np.concatenate([np.asarray(values[k]['mean'],dtype=float) for k in names])
    def error(scales):return float(np.max(np.abs(measure(scales)-reference)/allowed))
    maximum=options['matching_maximum_scale'];candidates=[np.zeros(dimensions),np.ones(dimensions),np.full(dimensions,maximum)]
    # Multiple deterministic starts retain failures. No fitting labels are used.
    messages=[]
    for start in candidates[1:]:
        solved=minimize(error,start,method='Powell',bounds=[(0.,maximum)]*dimensions,
            options={'maxiter':options['matching_iterations'],'xtol':1e-8,'ftol':1e-8})
        candidates.append(np.clip(solved.x,0,maximum));messages.append(str(solved.message))
    selected=min(candidates,key=lambda value:(error(value),float(np.linalg.norm(value-np.ones(dimensions)))))
    achieved=measure(selected);normalized=np.abs(achieved-reference)/allowed
    return {'status':'matched' if np.max(normalized)<=1 else 'outside_tolerance',
        'scales':selected.tolist(),'dimensions':dimensions,'criteria':names,'target':reference.tolist(),
        'achieved':achieved.tolist(),'allowed_absolute_errors':allowed.tolist(),'normalized_errors':normalized.tolist(),
        'qualified':bool(np.max(normalized)<=1),'fit_role':'development','test_fitting':False,
        'uses_labels':False,'native_training_scale':1.,'optimizer_messages':messages,
        'added_flexibility':'two independent modality scales' if dimensions==2 else 'one centered-logit scale'}


def match_control(model,encoded,rows,cfg,base,threshold,reference,root,*,completion_sha256,smoke=False):
    if {r['role'] for r in rows}!={'development'}:raise ValueError('Matching inputs must be the authorized development role')
    if model.variant['kind'] not in ('direct_logit','metric_gate'):raise ValueError('Magnitude matching is for the strong trained controls')
    keys=digest([(r['id'],r['view']) for r in rows])
    if keys!=reference['sample_keys_sha256']:raise ValueError('Reference/control development sample identity differs')
    if 'phase_b' in cfg and digest([(r['id'],r['view'],r.get('input_sha256')) for r in rows])!=reference.get('input_keys_sha256'):
        raise ValueError('Reference/control transformed development inputs differ')
    if reference['role']!='development' or reference.get('test_fitting'):raise ValueError('Invalid development reference')
    dimensions=1 if model.variant['kind']=='direct_logit' else 2
    print(f'Fit post-training development control scales | kind={model.variant["kind"]} | samples={len(rows)} | dimensions={dimensions}',flush=True)
    with unchanged_eval(model),torch.no_grad():
        native=cached_forward(model,encoded,base,adapt=True)
        def scaled(scales):
            scale=native['delta'].new_tensor(scales)
            if dimensions==1:
                return {**native,'logits':native['base_logits']+scale[0]*native['control_correction']}
            from .geometry import project
            delta=project(native['control_raw_delta']*scale[None,:,None],native['problem'])
            scores=model.geometry.readout(native['coefficients'],delta)
            logits=(torch.stack(scores,1)*native['present'][...,None]).sum(1)
            return {**native,'delta':delta,'weights':native['problem']['base']+delta,'logits':logits}
        def evaluate(scales):
            return budgets(scaled(scales))
        result=fit_scales(evaluate,reference['budget_distribution'],cfg['diagnostics'],role='development',dimensions=dimensions)
        output=scaled(result['scales'])
        # Verify cached scaling through the actual native head before sealing.
        scales=result['scales']*2 if dimensions==1 else result['scales']
        verified=cached_forward(model,encoded,base,adapt=True,control_scale=scales)
        torch.testing.assert_close(output['logits'],verified['logits'],rtol=1e-5,atol=1e-6)
        if 'phase_b' in cfg:
            actual=budgets(verified)
            achieved=np.concatenate([np.asarray(actual[k]['mean']) for k in result['criteria']])
            errors=np.abs(achieved-np.asarray(result['target']))/np.asarray(result['allowed_absolute_errors'])
            result.update(achieved=achieved.tolist(),normalized_errors=errors.tolist(),
                qualified=bool(errors.max()<=1),status='matched' if errors.max()<=1 else 'outside_tolerance',
                achieved_distribution=actual,native_distribution=budgets(native),reference_distribution=reference['budget_distribution'])
            output=verified
        records=_records(rows,output['logits'],threshold,'post_training_matched_control')
        metric,_,_=score_records(records,base['data']['labels'],threshold)
    record=sealed({**result,'mechanism':'diverge_v2','completion_sha256':completion_sha256,
        'evidence_status':'smoke' if smoke else 'measured','reference_sha256':digest(reference),
        'sample_keys_sha256':keys,'threshold':threshold,'metrics':metric,
        'geometry_rescaled':dimensions==2,'report_native_and_matched_separately':True})
    if 'phase_b' in cfg:record=sealed({**{k:v for k,v in record.items() if k!='sha256'},'matching_source_sha256':source_manifest()['evaluation_sha256']})
    write_csv(root/'development_predictions.csv',records);write_json(root/'matching.json',record)
    print(f'Development control matching {record["status"]} | scales={record["scales"]} | normalized_errors={record["normalized_errors"]}',flush=True)
    return record
