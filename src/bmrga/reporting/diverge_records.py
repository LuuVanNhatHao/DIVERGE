"""Per-seed diagnostic records, kept separate from complete-cohort estimates.

Only saved, verified predictions are consumed. No thresholds, estimators or
models are fitted here, and no incomplete cohort is promoted to a seed mean.
"""
from __future__ import annotations
import json

import numpy as np
import yaml

from .diverge_metrics import OOD, scope_scores, transitions, keyed
from .diverge_loading import bound_path,file_hash
from .diverge_validation import validate_test_prediction_roles
from ..utils.runtime import progress


def curriculum_records(runs,inputs):
    """Expose existing validation selections/updates without loading weights.

    Stage receipts survive managed retirement. Their original source, epoch,
    membership and parent chain are checked; missing historical receipts stay
    pending rather than being inferred from the final test score.
    """
    rows=[]
    print('Read source-bound curriculum validation selections; no checkpoint loading',flush=True)
    for (dataset,variant,seed),run in runs.items():
        parent=None
        for stage in ('base','evidence','joint'):
            relative='stage_completion.yaml' if stage=='joint' else f'stages/{stage}/stage_completion.yaml'
            path=bound_path(run['root'],relative)
            row={'benchmark':dataset,'variant':variant,'seed':seed,'stage':stage,
                 'selection_split':'validation','status':'pending_missing_stage_receipt'}
            if path.is_file():
                record=yaml.safe_load(path.read_text(encoding='utf8'))
                if record.get('status')!='complete' or record.get('stage')!=stage or record.get('source_sha256')!=run['identity']['source_sha256']:
                    raise ValueError('Curriculum audit stage/source differs from evaluated run')
                if stage!='base' and parent is not None and record.get('initialization_sha256')!=parent['checkpoint_sha256']:
                    raise ValueError('Curriculum audit parent handoff differs')
                if stage=='joint' and record['checkpoint_sha256']!=run['identity']['checkpoint_sha256']:
                    raise ValueError('Curriculum audit selected joint checkpoint differs from test')
                if record['data_fingerprints']!=run['manifest']['train_validation_fingerprints']:
                    raise ValueError('Curriculum audit train/validation roles differ')
                selected=record.get('selected_validation')
                if selected is not None:
                    if int(selected['epoch'])!=int(record['best_epoch']):raise ValueError('Stage selection epoch differs from validation record')
                    row.update({key:value for key,value in selected.items() if key in
                        ('epoch','macro_f1','accuracy','train_loss','loss','val_loss','optimizer_steps','scheduler_updates',
                         'car_optimizer_steps_total','learning_rate') or key.startswith(('train_geom_','val_geom_','validation_car_','matching_'))})
                    row.update(status='available_stage_validation_selection',completed_epochs=record['completed_epochs'],
                        selected_epoch=record['best_epoch'],threshold=record['threshold'],
                        checkpoint_sha256=record['checkpoint_sha256'],initialization_sha256=record.get('initialization_sha256'),
                        source_sha256=record['source_sha256'],evidence_status=run['identity'].get('evidence_status','pending'))
                    if stage!='base' and parent is None:row['status']='available_selection_pending_parent_receipt'
                else:row['status']='pending_missing_selected_validation_record'
                inputs[str(path.resolve())]=file_hash(path);parent=record
            else:parent=None
            rows.append(row)
    return rows


def _geometry(rows):
    """Optional continuous diagnostics; historical missing fields stay NA."""
    result={}
    postprocessed=bool(rows) and any(row.get('postprocessing_kind') for row in rows)
    geometric=bool(rows) and all(str(row.get('geometry_weights_explain_final_logits',
        row.get('condition') not in ('jde_only','matched_logit','base_threshold_control'))).lower()=='true' for row in rows)
    origins=sorted({row['score_origin'] for row in rows if row.get('score_origin')})
    result.update(postprocessing_kind='validation_fit_post_geometry_logit_scaling' if postprocessed else
            origins[0] if len(origins)==1 else 'historical_or_mixed_score_definition',
        geometry_weights_explain_final_logits=geometric if rows else None,
        evidence_matching_statuses=sorted({row['evidence_matching_status'] for row in rows if row.get('evidence_matching_status')}))
    for modality in ('text','vision'):
        names=('weights_'+modality,'base_weights_'+modality)
        available=bool(rows) and all(all(row.get(name) for name in names) for row in rows)
        result[modality+'_weight_mae']=None
        if available:
            delta=np.asarray([np.asarray(json.loads(row[names[0]]))-np.asarray(json.loads(row[names[1]])) for row in rows])
            result[modality+'_weight_mae']=float(np.abs(delta).mean())
    result['centered_logit_l2_mean']=None
    result['initial_abs_logit_margin_mean']=None
    result['final_abs_logit_margin_mean']=None
    if rows and all(row.get('logits_base') and row.get('logits_final') for row in rows):
        before=np.asarray([json.loads(row['logits_base']) for row in rows],dtype=float)
        after=np.asarray([json.loads(row['logits_final']) for row in rows],dtype=float)
        delta=after-before;delta-=delta.mean(-1,keepdims=True)
        result['centered_logit_l2_mean']=float(np.linalg.norm(delta,axis=-1).mean())
        for name,values in (('initial',before),('final',after)):
            result[name+'_abs_logit_margin_mean']=float(np.abs(values[:,1]-values[:,0]).mean())
    return result


def diagnostic_seed_records(runs,configurations):
    """T4/T6/T7/S2 support at n=1; metrics use lossless proportions."""
    interventions=[];solvers=[]
    for cfg in configurations:
        dataset=cfg['data']['dataset'];primary=cfg['experiments']['diverge']['primary_estimand']
        splits=OOD if dataset=='mirage_news' else ('test',)
        scopes=list(dict.fromkeys([primary,*splits]))
        selected_runs=[(key,run) for key,run in runs.items() if key[0]==dataset and
            key[1] in ('full','original_frozen','alternative_ft','alternative_frozen')]
        for (benchmark,variant,seed),run in progress(selected_runs,cfg,desc=f'Per-seed diagnostics: {dataset}',unit='run'):
            stores=run['diagnostics']
            if not set(splits).issubset(stores):continue
            roles={split:validate_test_prediction_roles(store,cfg,split) for split,store in stores.items()}
            conditions=set.intersection(*[{row['condition'] for row in stores[split].get('predictions.csv',[])} for split in splits])
            if not {'base','full'}.issubset(conditions):continue
            identity={'benchmark':dataset,'variant':variant,'seed':seed,
                'checkpoint_sha256':run['identity']['checkpoint_sha256'],
                'threshold':run['identity'].get('threshold'),'threshold_source':'validation',
                'evidence_status':run['identity'].get('evidence_status','pending'),
                'uncertainty_unit':'single_fitted_seed_not_a_cohort_estimate',
                'metric_units':'scores in proportions; named _pp differences in percentage points'}
            predictions={condition:{split:[row for row in stores[split]['predictions.csv'] if row['condition']==condition]
                                   for split in splits} for condition in conditions}
            initial=predictions['base'];reference=predictions['full']
            initial_scores={scope:scope_scores(initial,scope) for scope in scopes}
            full_scores={scope:scope_scores(reference,scope) for scope in scopes}
            for condition in sorted(conditions):
                current=predictions[condition]
                for split in splits:
                    a,b=keyed(initial[split]),keyed(current[split])
                    if a.keys()!=b.keys() or any(int(a[k]['target'])!=int(b[k]['target']) or
                            int(a[k]['prediction'])!=int(b[k]['base_prediction']) for k in a):
                        raise ValueError('Per-seed intervention changes membership, targets or initial predictions')
                for scope in scopes:
                    selected=splits if scope in ('ood_mean','ood_split_mean') else (scope,)
                    values=[row for split in selected for row in current[split]]
                    before,full=initial_scores[scope],full_scores[scope]
                    scores=before if condition=='base' else full if condition=='full' else scope_scores(current,scope)
                    counts=transitions(values)
                    interventions.append({**identity,'condition':condition,'scope':scope,**scores,**counts,
                        'diagnostic_only':condition in roles[selected[0]],
                        'initial_accuracy':before['accuracy'],'initial_macro_f1':before['macro_f1'],
                        'delta_vs_base_pp':100*(scores['macro_f1']-before['macro_f1']),
                        'delta_vs_full_pp':100*(scores['macro_f1']-full['macro_f1']),
                        'changed_predictions':counts['WC']+counts['CW'],**_geometry(values),
                        'status':'available_single_seed_diagnostic'})
            for steps in cfg['diverge']['diagnostics']['solver_steps']:
                values=[row for split in splits for row in stores[split].get('solver_traces.csv',[])
                        if row['condition']==f'pgd_{steps}' and int(row['iteration'])==steps]
                condition=f'pgd_{steps}'
                if condition not in conditions:continue
                scores=scope_scores(predictions[condition],primary);zero=initial_scores[primary]
                row={**identity,'solver_steps':steps,'scope':primary,**scores,
                    'delta_vs_zero_pp':100*(scores['macro_f1']-zero['macro_f1']),
                    'diagnostic_samples':len(values),
                    'qualified_reference_samples':sum(r.get('reference_status')=='qualified' for r in values),
                    'status':'available_single_seed_diagnostic'}
                for name in ('objective','absolute_objective_gap','projected_residual','normalized_objective_gap',
                             'normalized_residual','step_size','gradient_norm','local_lipschitz_bound',
                             'global_lipschitz_bound','backtracks','weight_l2_displacement',
                             'centered_logit_l2_displacement','hard_bound_violation','soft_anchor_drift_violation'):
                    numbers=[float(r[name]) for r in values if r.get(name) not in (None,'') and
                        (name not in ('absolute_objective_gap','normalized_objective_gap') or r.get('reference_status')=='qualified')]
                    row[name+'_mean']=float(np.mean(numbers)) if numbers else None
                row['converged_fraction']=float(np.mean([str(r['converged']).lower() in ('true','1') for r in values])) if values else None
                solvers.append(row)
    return interventions,solvers
