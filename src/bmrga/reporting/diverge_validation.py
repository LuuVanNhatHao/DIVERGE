"""Independent cross-store checks using saved logits/counts/solver coefficients."""
from __future__ import annotations
import json
import numpy as np
from scipy.special import softmax,logsumexp

from .diverge_metrics import OOD,keyed


def _frozen_evaluator(arrays,prefix,lam,power,independent):
    """NumPy derivative of saved coefficients; never calls the Torch solver."""
    get=lambda key:arrays[prefix+'__'+key].astype(np.float64)
    base,jacobian,target,baseline=(get(key) for key in ('base','jacobian','target','baseline'))
    constraints,rhs,penalty=(get(key) for key in ('constraints','rhs','penalty'))
    lower,upper=get('lower'),get('upper');rank=len(base)//2
    def evaluate(weights):
        delta=weights-base
        if prefix+'__alignment_matrix' in arrays:
            matrix=get('alignment_matrix');residual=matrix@weights+get('alignment_offset')
            primary=.5*(residual@residual);gradient=matrix.T@residual
        elif independent:
            scores=np.stack((baseline+jacobian[:,:rank]@delta[:rank],baseline+jacobian[:,rank:]@delta[rank:]))
            primary=-np.sum(target*(scores-logsumexp(scores,axis=-1,keepdims=True)))
            residual=softmax(scores,axis=-1)*target.sum()-target
            gradient=np.concatenate((jacobian[:,:rank].T@residual[0],jacobian[:,rank:].T@residual[1]))
        else:
            scores=baseline+jacobian@delta
            primary=-np.sum(target*(scores-logsumexp(scores)))
            gradient=jacobian.T@(softmax(scores)*target.sum()-target)
        violation=np.maximum(rhs-constraints@weights,0.)
        objective=primary+.5*lam*(delta@delta)+.5*np.sum(penalty*violation**power)
        gradient=gradient+lam*delta-constraints.T@((power/2)*penalty*violation**(power-1))
        return float(objective),gradient,float(np.max(violation))
    return evaluate,base,lower,upper


def _verify_step_policy(arrays,prefix,roster,row,prior,gradient,previous_value,value):
    """Independent accepted-step check; branch-boundary derivatives are not claimed."""
    settings=roster['solver_policy'];policy=settings['policy']
    if row.get('step_policy')!=policy:raise ValueError('Numerical trace step policy differs from its roster')
    get=lambda name:np.asarray(arrays[prefix+'__'+name],dtype=np.float64)
    if policy=='backtracking':
        a,penalty=get('constraints'),get('penalty')
        violation=np.maximum(get('rhs')-a@prior,0.)
        power=roster['preservation_power']
        curvature=power*(power-1)/2*penalty*violation**(power-2)
        if power==2:curvature*=violation>0
        primary=(np.sum(get('alignment_matrix')**2) if prefix+'__alignment_matrix' in arrays else
                 .5*get('target').sum()*np.sum(get('jacobian')**2))
        local=roster['initial_problem_lam']+primary+np.sum(curvature*np.sum(a*a,axis=-1))
        if abs(float(row['local_lipschitz_bound'])-local)/(1+abs(local))>2e-5:
            raise ValueError('Independent local-curvature estimate differs')
        search=settings['backtracking'];count=int(row['backtracks'])
        if str(count)!=str(row['backtracks']) or not 0<=count<search['max_trials']:
            raise ValueError('Invalid backtracking reduction count')
        expected=min(settings['step_cap'],settings['safety']/max(local,settings['lipschitz_floor']))*search['contraction']**count
        after=np.clip(prior-float(row['step_size'])*gradient,get('lower'),get('upper'))
        roundoff=search['roundoff_factor']*np.finfo(np.float32).eps*(1+abs(previous_value))
        limit=previous_value+search['armijo']*float(gradient@(after-prior))+roundoff
        if value>limit+2e-5*(1+abs(previous_value)):
            raise ValueError('Backtracking update fails independent sufficient-decrease check')
    elif policy=='lipschitz':
        expected=min(settings['step_cap'],settings['safety']/max(float(get('lipschitz_bound')),settings['lipschitz_floor']))
    else:raise ValueError('Unknown numerical-store solver policy')
    if not np.isclose(float(row['step_size']),expected,rtol=2e-5,atol=16*np.finfo(float).eps):
        raise ValueError('Accepted step differs from declared policy/contraction grid')


def verify_numerical_store(arrays,roster,diagnostic,cfg):
    """Check every saved PGD iterate and reference with an independent formula.

    The scaled FP32 tolerance covers arithmetic ordering, not unconverged
    numerical references. A failed reference remains a failed coverage item.
    """
    if roster.get('numerical_store_version') not in (1,2):
        return [{'check':'independent_PGD_trajectory_objective_residual_feasibility',
                 'status':'pending_historical_store_without_weight_trajectories'},
                {'check':'independent_FP64_reference_coverage','status':'pending_historical_numerical_schema'}]
    traces=diagnostic.get('solver_traces.csv',[]);references=diagnostic.get('solver_reference.csv',[])
    lookup={}
    for row in traces:
        key=row['sample_id'],row['condition'],int(row['iteration'])
        if key in lookup:raise ValueError('Duplicate numerical trace key')
        lookup[key]=row
    comparisons=0;reference_count=0;qualified=0;maximum=0.;tolerance=2e-5
    seen=set()
    for prefix,sample in roster['array_prefix_to_id'].items():
        if prefix+'__base' not in arrays:continue
        evaluate,base,lower,upper=_frozen_evaluator(arrays,prefix,roster['initial_problem_lam'],
            roster['preservation_power'],roster.get('independent_objective',False))
        for name in arrays.files:
            if not name.startswith(prefix+'__trace__'):continue
            condition=name.split('__trace__',1)[1];trajectory=arrays[name].astype(np.float64)
            if not np.isfinite(trajectory).all() or trajectory.ndim!=2 or trajectory.shape[1:]!=base.shape:
                raise ValueError('Invalid saved numerical trajectory')
            if not np.allclose(trajectory[0],base,atol=1e-7,rtol=0):raise ValueError('PGD trace does not start at base weights')
            prior=None
            for iteration,weights in enumerate(trajectory):
                key=sample,condition,iteration
                if key not in lookup:raise ValueError('Saved weights have no corresponding trace row')
                seen.add(key);row=lookup[key]
                value,gradient,soft=evaluate(weights)
                residual=float(np.linalg.norm(weights-np.clip(weights-gradient,lower,upper)))
                hard=float(np.maximum(np.maximum(lower-weights,weights-upper),0.).max())
                if hard>1e-6:raise ValueError('Saved PGD iterate violates a hard constraint')
                expected={'objective':value,'projected_residual':residual,
                    'soft_anchor_drift_violation':soft,'hard_bound_violation':hard}
                for field,actual in expected.items():
                    error=abs(float(row[field])-actual)/(1+abs(actual));maximum=max(maximum,error)
                    if not np.isfinite(actual) or error>tolerance:raise ValueError('Independent numerical trace mismatch: '+field)
                    comparisons+=1
                if float(row['residual_step'])!=1.:raise ValueError('Numerical residual must use the registered unit step')
                if prior is not None:
                    previous_value,previous_gradient,_=evaluate(prior)
                    if roster.get('numerical_store_version')==2:
                        _verify_step_policy(arrays,prefix,roster,row,prior,previous_gradient,previous_value,value)
                    expected_weights=np.clip(prior-float(row['step_size'])*previous_gradient,lower,upper)
                    error=float(np.max(np.abs(weights-expected_weights)/(1+np.abs(expected_weights))))
                    maximum=max(maximum,error)
                    if error>tolerance:raise ValueError('Saved trajectory differs from declared projected-gradient update')
                    if value-previous_value>tolerance*(1+abs(previous_value)):
                        raise ValueError('Saved PGD objective increases beyond FP32 tolerance')
                prior=weights
        selected=[r for r in references if r['condition']=='full' and r['id']==sample]
        if len(selected)>1:raise ValueError('Duplicate numerical reference sample')
        if selected:
            if prefix+'__reference_weights' not in arrays:raise ValueError('Reference row lacks independent FP64 weights')
            weights=arrays[prefix+'__reference_weights'].astype(np.float64);row=selected[0]
            value,gradient,_=evaluate(weights)
            residual=float(np.linalg.norm(weights-np.clip(weights-gradient,lower,upper)))
            if not np.isfinite(weights).all() or np.maximum(lower-weights,weights-upper).max()>1e-8:
                raise ValueError('Numerical reference violates finite box constraints')
            for field,actual in (('objective',value),('projected_residual',residual)):
                error=abs(float(row[field])-actual)/(1+abs(actual));maximum=max(maximum,error)
                if error>1e-9:raise ValueError('Independent FP64 reference mismatch: '+field)
            reference_count+=1
            declared=str(row['converged']).lower() in ('true','1')
            converged=residual<=cfg['evaluation']['discriminative']['settings']['reference_tolerance']*(1+1e-6)+1e-10
            if declared and not converged:raise ValueError('Reference is falsely marked converged')
            qualified+=int(converged)
    if lookup and seen!=set(lookup):raise ValueError('Numerical trace rows lack frozen weight trajectories')
    requested=len(roster['reference_ids'])
    return [
        {'check':'independent_PGD_trajectory_objective_residual_feasibility','status':'pass' if comparisons else 'pending_missing_weight_trajectories',
         'comparisons':comparisons,'trace_iterates':len(seen),'scaled_fp32_tolerance':tolerance,'max_discrepancy':maximum},
        {'check':'independent_FP64_reference_coverage','status':'pass' if requested and qualified==requested else 'pending_unqualified_or_missing_reference',
         'requested_samples':requested,'reference_samples':reference_count,'qualified_samples':qualified,
         'residual_step':1.,'convergence_tolerance':cfg['evaluation']['discriminative']['settings']['reference_tolerance']}]


def verify_evidence_controls(run,cfg,split,diagnostic):
    """NumPy reconstruction of the declared post-geometry score intervention."""
    import hashlib
    import yaml
    path=run['root']/cfg['evaluation']['output_subdir']/cfg['evaluation']['discriminative']['settings']['output_subdir']/split/'conditional_inference.yaml'
    audit=diagnostic.get('evidence_matching.csv')
    if not audit or not path.is_file():return [{'check':'validation_fit_evidence_magnitude','status':'pending_missing_evidence_budget_store'}]
    reference=yaml.safe_load(path.read_text(encoding='utf8')).get('evidence_reference')
    expected={key:run['identity'][key] for key in ('checkpoint_sha256','source_sha256','dataset','seed','validation_sha256')}
    if not reference or reference['binding']!=expected:raise ValueError('Evidence budget belongs to another checkpoint/validation/source')
    validation=(run.get('validation') or {}).get('predictions.csv')
    if validation is None:
        from .diverge_loading import read_csv
        validation_path=run['root']/cfg['evaluation']['discriminative']['validation_output_subdir']/'predictions.csv'
        if not validation_path.is_file():return [{'check':'validation_fit_evidence_magnitude','status':'pending_missing_validation_reference_predictions'}]
        validation=read_csv(validation_path)
    val_full=[row for row in validation if row['condition']=='full']
    if not val_full or any(row['split']!='validation' for row in val_full):raise ValueError('Evidence budget reference must contain actual validation Full predictions')
    val_base=np.asarray([json.loads(row['logits_base']) for row in val_full],dtype=np.float32)
    val_scores=np.asarray([json.loads(row['logits_final']) for row in val_full],dtype=np.float32)
    delta=val_scores-val_base;delta-=delta.mean(-1,keepdims=True)
    target_mean=np.linalg.norm(delta,axis=-1).mean(dtype=np.float64)
    if not np.allclose(reference['target'],target_mean,rtol=2e-6,atol=1e-12):
        raise ValueError('Evidence budget target differs from actual Full validation displacement')
    seal=hashlib.sha256(json.dumps(reference,sort_keys=True,allow_nan=False).encode()).hexdigest()
    records=diagnostic['predictions.csv'];checks=[]
    for item in audit:
        condition=item['condition']
        if item.get('status')=='unavailable_raw_condition_or_validation_reference':
            checks.append({'check':'validation_fit_evidence_magnitude','condition':condition,'status':'pending_missing_raw_evidence'});continue
        source=keyed(records,condition=item['raw_condition']);scaled=keyed(records,condition=condition)
        if not source or source.keys()!=scaled.keys():raise ValueError('Evidence budget changes paired sample membership')
        receipt=reference['conditions'][item['raw_condition']]
        scale=np.float32(item['scale'])
        if float(scale)!=receipt['scale'] or item['validation_reference_sha256']!=seal or item['selection_split']!='validation':
            raise ValueError('Evidence budget scale/reference was changed after validation')
        if item['test_refitting'] not in (False,'False','false','0'):raise ValueError('Evidence budget cannot refit on test')
        val_raw=[row for row in validation if row['condition']==item['raw_condition']]
        if [row['id'] for row in val_raw]!=[row['id'] for row in val_full]:raise ValueError('Validation evidence budget membership differs')
        raw_scores=np.asarray([json.loads(row['logits_final']) for row in val_raw],dtype=np.float32)
        val_delta=(val_base+scale*(raw_scores-val_base))-val_base;val_delta-=val_delta.mean(-1,keepdims=True)
        val_achieved=np.linalg.norm(val_delta,axis=-1).mean(dtype=np.float64)
        if not np.allclose(receipt['achieved'],val_achieved,rtol=2e-6,atol=1e-12):raise ValueError('Validation evidence achieved budget differs from saved logits')
        observed=[];maximum=0.
        for key,row in scaled.items():
            original=source[key]
            base=np.asarray(json.loads(original['logits_base']),dtype=np.float32)
            native=np.asarray(json.loads(original['logits_final']),dtype=np.float32)
            scores=np.asarray(json.loads(row['logits_final']),dtype=np.float32)
            expected_scores=base+scale*(native-base)
            error=float(np.max(np.abs(scores-expected_scores)));maximum=max(maximum,error)
            if error>1e-6:raise ValueError('Evidence budget output is not the declared raw-score interpolation')
            if row['postprocessing_kind']!='validation_fit_post_geometry_logit_scaling' or str(row['geometry_weights_explain_final_logits']).lower()!='false':
                raise ValueError('Postprocessed evidence cannot be presented as a new geometric solution')
            for field in ('weights_text','weights_vision','class_evidence','evidence_donor_id'):
                if row.get(field)!=original.get(field):raise ValueError('Evidence budget altered the declared raw intervention state')
            delta=scores-base;delta-=delta.mean()
            observed.append(float(np.linalg.norm(delta)))
        achieved=np.asarray(json.loads(item['achieved_on_this_split']))
        if not np.allclose(achieved,np.mean(observed),rtol=2e-6,atol=1e-12):raise ValueError('Evidence budget achieved displacement differs from raw scores')
        allowance=np.asarray(receipt['component_absolute_tolerances']);target=np.asarray(reference['target'])
        if receipt['status']=='matched' and np.any(np.abs(np.asarray(receipt['achieved'])-target)>allowance):
            raise ValueError('Successful validation evidence matching violates its tolerance')
        checks.append({'check':'validation_fit_evidence_magnitude','condition':condition,
            'status':('pending_uninformative_zero_reference' if receipt['zero_target'] else
                      'pass' if receipt['status']=='matched' else 'pending_outside_evidence_matching_tolerance'),
            'comparisons':len(scaled),'maximum_score_discrepancy':maximum,'matching_status':receipt['status'],
            'scope':'validation-fit score magnitude diagnostic, not a retrained control'})
    return checks


def validate_test_prediction_roles(diagnostic,cfg,split):
    """Separate label-free score diagnostics from validation-only oracles.

    This checks declared roles only. verify_evidence_controls independently
    reconstructs the validation budget, frozen logits and held-out scores.
    """
    records=diagnostic.get('predictions.csv',[])
    if any(row['condition'].startswith('oracle') for row in records):
        raise ValueError('Oracle condition present in test store')
    if split=='validation' or any(row.get('split')!=split for row in records):
        raise ValueError('Validation-only rows cannot enter ordinary per-seed test diagnostics')
    policy=cfg['evaluation']['discriminative']['settings'].get('evidence_matching',{})
    registered={name+'_budget_matched':name for name in policy.get('conditions',[]) if policy.get('enabled',False)}
    audits={row['condition']:row for row in diagnostic.get('evidence_matching.csv',[])}
    accepted=set()
    for row in records:
        condition=row['condition'];flag=str(row.get('diagnostic_only',False)).lower()
        if flag not in ('true','false','0','1'):raise ValueError('Invalid diagnostic_only flag in test store')
        flagged=flag in ('true','1')
        if condition.endswith('_budget_matched'):
            audit=audits.get(condition,{})
            if (condition not in registered or not flagged or row.get('raw_condition')!=registered[condition] or
                    row.get('postprocessing_kind')!='validation_fit_post_geometry_logit_scaling' or
                    audit.get('raw_condition')!=registered[condition] or audit.get('selection_split')!='validation' or
                    str(audit.get('test_refitting')).lower() not in ('false','0') or
                    not row.get('validation_reference_sha256') or
                    row['validation_reference_sha256']!=audit.get('validation_reference_sha256')):
                raise ValueError('Unregistered or inconsistent validation-fit evidence diagnostic in test store')
            accepted.add(condition)
        elif flagged:
            raise ValueError('Validation-only/oracle or unregistered diagnostic rows cannot enter test results')
    return accepted


def verify_diagnostics(runs,configurations):
    configurations={cfg['data']['dataset']:cfg for cfg in configurations};checks=[]
    for (dataset,variant,seed),run in runs.items():
        cfg=configurations[dataset]
        for split,diagnostic in run['diagnostics'].items():
            records=diagnostic.get('predictions.csv',[])
            validate_test_prediction_roles(diagnostic,cfg,split)
            if diagnostic.get('evidence_matching.csv'):
                for check in verify_evidence_controls(run,cfg,split,diagnostic):
                    checks.append({**check,'run_id':run['definition']['run_id'],'split':split})
            full=keyed(records,condition='full')
            conditions=sorted({row['condition'] for row in records})
            for condition in conditions:
                rows=keyed(records,condition=condition)
                if rows.keys()!=full.keys():raise ValueError('Intervention changes sample membership')
                for key,row in rows.items():
                    baseline=full[key]
                    if (row['checkpoint_sha256'],row['target'],row['base_prediction'])!=(baseline['checkpoint_sha256'],baseline['target'],baseline['base_prediction']):
                        raise ValueError('Intervention changes checkpoint, labels or initial predictions')
                    if not condition.endswith('_threshold_control') and float(row['threshold'])!=float(run['identity']['threshold']):
                        raise ValueError('Intervention has a separately fitted test threshold')
                    if row.get('logits_final'):
                        scores=np.asarray(json.loads(row['logits_final']),dtype=float)
                        observed=np.array([float(row[f'prob_{i}']) for i in range(len(scores))])
                        if not np.allclose(softmax(scores),observed,atol=2e-6,rtol=0):raise ValueError('Stored logits/probabilities disagree')
                        initial=np.asarray(json.loads(row['logits_base']),dtype=float)
                        before=int(softmax(initial)[1]>=float(run['identity']['threshold']))
                        if before!=int(row['base_prediction']):raise ValueError('Stored initial decision is not from same checkpoint threshold')
                        for modality in ('text','vision'):
                            pred=int(np.argmax(json.loads(row[f'logits_{modality}_base'])))
                            if pred!=int(row[f'pred_{modality}_base']):raise ValueError('Base unimodal decision differs from stored logits')
                        for modality in ('text','vision'):
                            w=np.asarray(json.loads(row['weights_'+modality]));base_w=np.asarray(json.loads(row['base_weights_'+modality]))
                            radius=float(row['applied_trust_radius'])
                            if (w<np.maximum(0,base_w-radius)-1e-6).any() or (w>base_w+radius+1e-6).any():raise ValueError('Exported metric violates hard positivity/trust box')
                        evidence=np.asarray(json.loads(row['class_evidence']));reliability=np.asarray(json.loads(row['correctness_probability']))
                        if abs(float(evidence.sum())-1)>1e-6 or (evidence<0).any() or (reliability<0).any() or (reliability>1).any():
                            raise ValueError('Invalid evidence/correctness probability record')
                        if condition=='uniform_evidence' and not np.allclose(evidence,1/len(evidence),atol=1e-6,rtol=0):raise ValueError('Uniform evidence intervention did not execute')
                        if condition=='uniform_reliability' and not np.array_equal(reliability,np.ones(2)):raise ValueError('Constant reliability intervention did not execute')
                        if condition=='shuffled_evidence':
                            donor=row['evidence_donor_id']
                            if donor==key[1] or (split,donor) not in full:raise ValueError('Invalid shuffled evidence donor')
                            expected=np.asarray(json.loads(full[split,donor]['class_evidence']))
                            if not np.array_equal(evidence,expected):raise ValueError('Shuffled evidence differs from actual donor distribution')
            for a,b in (('base','pgd_0'),('full','pgd_'+str(cfg['geometry']['qp_steps']))):
                if a not in conditions or b not in conditions:
                    checks.append({'check':'default_and_zero_step_identity','run_id':run['definition']['run_id'],'split':split,'status':'pending_missing_condition','conditions':[a,b]});continue
                left=keyed(records,condition=a);right=keyed(records,condition=b)
                for key in left:
                    if any(abs(float(left[key][f'prob_{c}'])-float(right[key][f'prob_{c}']))>1e-12 for c in (0,1)):
                        raise ValueError('Full/default or base/zero-step cross-table identity failed')
                checks.append({'check':'default_and_zero_step_identity','run_id':run['definition']['run_id'],'split':split,'status':'pass','comparisons':len(left),'conditions':[a,b]})
            path=run['root']/cfg['evaluation']['output_subdir']/cfg['evaluation']['discriminative']['settings']['output_subdir']/split/'solver_reconstruction.npz'
            roster_path=path.with_name('solver_roster.yaml')
            if path.is_file() and roster_path.is_file():
                import yaml
                roster=yaml.safe_load(roster_path.read_text(encoding='utf8'));maximum=0.
                with np.load(path,allow_pickle=False) as arrays:
                    for prefix,sample in roster['array_prefix_to_id'].items():
                        if prefix+'__weights' not in arrays:continue
                        get=lambda key:arrays[prefix+'__'+key].astype(np.float64)
                        w=get('weights');rank=len(w)//2;tau=cfg['geometry']['prototype_softmin_temperature'];classes=cfg['model']['num_classes'];k=cfg['model']['subprototypes_per_class']
                        logits=0.
                        for suffix,part in (('t',w[:rank]),('v',w[rank:])):
                            distance=get('anchor_q_'+suffix)@part+get('anchor_offset_'+suffix)
                            logits=logits+tau*logsumexp(-distance.reshape(classes,k)/tau,axis=-1)
                        observed=np.asarray(json.loads(full[split,sample]['logits_final']))
                        error=float(np.max(np.abs(observed-logits)));maximum=max(maximum,error)
                        if error>1e-5:raise ValueError('Saved metric weights do not reconstruct exact Full logits')
                    for check in verify_numerical_store(arrays,roster,diagnostic,cfg):
                        checks.append({**check,'run_id':run['definition']['run_id'],'split':split})
                checks.append({'check':'independent_exact_logit_reconstruction','run_id':run['definition']['run_id'],'split':split,
                    'status':'pass','max_discrepancy':maximum,'atol':1e-5})
            else:checks.append({'check':'independent_exact_logit_reconstruction','run_id':run['definition']['run_id'],'split':split,
                'status':'pending_missing_reconstruction_coefficients'})
    if not checks:checks.append({'check':'cross_store_consistency','status':'pending_no_measured_prediction_stores'})
    return checks


def verify_paired_table_identity(tables):
    ablations={row['variant']:row for row in tables['T5']};checks=[]
    for row in tables['S1']:
        control=ablations[row['control']];field=row['benchmark']+'_paired_seed_values'
        left=json.loads(control[field]);right=json.loads(row['paired_differences'])
        common=set(left)&set(right);maximum=max((abs(left[seed]+right[seed]) for seed in common),default=None)
        if maximum is not None and maximum>1e-12:raise ValueError('T5/S1 paired sign reversal failed')
        checks.append({'check':'T5_S1_exact_paired_sign_reversal','benchmark':row['benchmark'],'control':row['control'],
            'status':'pass' if common else 'pending_no_paired_seeds','comparisons':len(common),'max_discrepancy':maximum,'atol':1e-12})
    return checks
