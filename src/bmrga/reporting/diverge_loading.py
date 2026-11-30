"""Read-only verified DIVERGE artifact import; no source-check bypass for models.

Reporting may run under a newer source revision. Every imported run retains its
original source/config/checkpoint and byte-verified completion receipt. This
module never loads weights or alters the run's protocol/receipt.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from ..utils.config import path_of
from ..utils.runtime import progress
from .diverge_metrics import binary_scores,keyed


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk:=handle.read(1024*1024):h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))


def bound_path(root,name):
    path=root/name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):raise ValueError('Artifact escapes its declared run root')
    return path


def verify_inventory(root,files,inputs):
    if not isinstance(files,dict) or not files:raise ValueError('Completed evidence lacks a byte inventory')
    for name,checksum in files.items():
        path=bound_path(root,name)
        if not path.is_file() or file_hash(path)!=checksum:raise ValueError(f'Measured artifact changed or missing: {path}')
        inputs[str(path.resolve())]=checksum


def _diagnostics(root,inputs):
    marker=root/'manifest.yaml'
    if not marker.is_file():return None
    manifest=yaml.safe_load(marker.read_text(encoding='utf8'))
    if manifest.get('status')!='complete':raise ValueError('Completed evaluation references incomplete diagnostics')
    verify_inventory(root,manifest['files'],inputs)
    inputs[str(marker.resolve())]=file_hash(marker)
    return {name:read_csv(root/name) for name in manifest['files'] if name.endswith('.csv')}


def matching_qualification(run,variant,cfg=None):
    """Retain measured scores while auditing whether a matched claim is valid.

    Historical receipts remain readable, including failed/zero-scale matches.
    A missing receipt is unavailable evidence, never an assumed successful fit.
    """
    required=variant in ('direct_logit','displacement_matched_gating')
    result={'matching_required':required,'matching_status':'not_required',
        'matching_claim_eligible':not required,'matching_scale':None,'matching_zero_correction':None}
    if not required:return result
    manifest=run['manifest'];record=manifest.get('validation_calibration')
    if record is None:
        return {**result,'matching_status':'missing_validation_receipt','matching_reason':'No saved validation matching evidence'}
    if record.get('kind')!='validation_displacement_match' or record.get('selection_split','validation')!='validation':
        raise ValueError('Correction matching must be validation-bound displacement calibration')
    status=record.get('status')
    if status not in ('matched','outside_tolerance'):raise ValueError('Unknown validation matching status')
    identity=run['identity']
    if identity.get('validation_matching_status',status)!=status or identity.get(
            'validation_matching_reference_checkpoint_sha256',record['reference_checkpoint_sha256'])!=record['reference_checkpoint_sha256']:
        raise ValueError('Validation matching identity differs from its saved receipt')
    target=np.asarray(record['target'],dtype=float);achieved=np.asarray(record['achieved'],dtype=float)
    relative=np.asarray(record['relative_errors'],dtype=float);scale=record['scale']
    expected=(1,) if variant=='direct_logit' else (2,)
    if any(value.shape!=expected or not np.isfinite(value).all() or (value<0).any() for value in (target,achieved,relative)) or not np.isfinite(scale) or scale<0:
        raise ValueError('Invalid saved validation matching measurements')
    search=record.get('search');allowance=None
    if search is not None:
        if search.get('method')!='minimax_bisection':raise ValueError('Unknown saved validation search method')
        tolerance=search['relative_tolerance'];absolute=search['absolute_displacement_tolerance']
        if not np.isfinite([tolerance,absolute]).all() or tolerance<0 or absolute<=0:
            raise ValueError('Invalid saved validation matching tolerance')
        allowance=tolerance*target+absolute
        if not np.allclose(allowance,search['component_absolute_tolerances'],rtol=1e-12,atol=0):
            raise ValueError('Saved matching allowances differ from their definition')
        if search['zero_target']!=bool((target<=absolute).all()):
            raise ValueError('Saved matching zero-target decision differs from its absolute tolerance')
    elif cfg is not None:
        tolerance=(cfg['diverge']['diagnostics']['logit_match_tolerance'] if variant=='direct_logit' else
                   cfg['evaluation']['discriminative']['settings']['match_relative_tolerance'])
        allowance=tolerance*np.maximum(target,cfg['geometry']['qp_lipschitz_floor'])
    within=bool(np.all(np.abs(achieved-target)<=allowance)) if allowance is not None else None
    if status=='matched' and within is False:raise ValueError('Saved successful matching violates its declared tolerance')
    if search is not None and not search['zero_target'] and scale==0:
        raise ValueError('Positive-target bounded matching saved a zero correction scale')
    eligible=status=='matched' and within is not False
    result.update(matching_status=status,matching_claim_eligible=eligible,matching_scale=float(scale),
        matching_zero_correction=bool((achieved==0).all()),matching_target=target.tolist(),matching_achieved=achieved.tolist(),
        matching_relative_errors=relative.tolist(),matching_reference_checkpoint_sha256=record['reference_checkpoint_sha256'],
        matching_method=search['method'] if search is not None else 'historical_grid',
        matching_reason='Validation tolerance satisfied' if eligible else 'Measured control is not a successful displacement-matched control')
    lifecycle=manifest.get('training_matching')
    required_lifecycle=bool(cfg is not None and cfg['evaluation']['discriminative']['settings'].get('match_training'))
    if lifecycle is None:
        result.update(matching_training_status='missing' if required_lifecycle else 'historical_post_epoch_only',
                      matching_training_claim_eligible=not required_lifecycle)
        if required_lifecycle:result.update(matching_claim_eligible=False,matching_reason='Initial training-scale provenance is missing')
    else:
        initial,last=lifecycle['initial'],lifecycle['last']
        if (lifecycle.get('format_version')!=1 or lifecycle.get('timing')!='before_joint_and_epoch_boundary' or
                initial.get('epoch')!=0 or initial.get('fit_phase')!='before_joint' or
                last.get('epoch')!=record['epoch'] or lifecycle['last_training_epoch']!=record['epoch'] or
                last.get('fit_phase')!='after_epoch' or last!=record or
                lifecycle['scale_during_epoch']!=record.get('scale_used_for_training')):
            raise ValueError('Saved matching lifecycle/selected calibration is inconsistent')
        if identity.get('checkpoint_epoch') is not None and int(identity['checkpoint_epoch'])!=record['epoch']:
            raise ValueError('Matching lifecycle belongs to another selected checkpoint epoch')
        for key in ('reference_checkpoint_sha256','reference_evidence_sha256','sample_ids_sha256'):
            if initial[key]!=record[key] or last[key]!=record[key]:raise ValueError('Training matching reference/sample lineage differs')
        if any(item.get('training_rng_preserved') is not True or item.get('loader_rng_preserved') is not True for item in (initial,last)):
            raise ValueError('Training matching did not preserve global and loader RNG')
        initial_qualified=initial['status']=='matched'
        result.update(matching_training_status='initialized_before_joint',matching_initial_scale=initial['scale'],
            matching_initial_status=initial['status'],matching_scale_used_for_training=lifecycle['scale_during_epoch'],
            matching_training_claim_eligible=initial_qualified,matching_rng_preserved=True)
        if not initial_qualified:result.update(matching_claim_eligible=False,matching_reason='Initial scalar budget was outside tolerance; result retained')
        if record.get('search',{}).get('zero_target'):
            result.update(matching_claim_eligible=False,matching_reason='Numerically zero reference budget is not an informative matched-control test')
    return result


def matching_cohort(runs,cfg,variant):
    from ..utils.diverge_config import seeds_for_variant
    required=variant in ('direct_logit','displacement_matched_gating')
    if not required:return {'matching_required':False,'matching_status':'not_required','matching_claim_eligible':True}
    seeds=seeds_for_variant(cfg,variant)
    records={seed:matching_qualification(runs[cfg['data']['dataset'],variant,seed],variant,cfg)
        for seed in seeds if (cfg['data']['dataset'],variant,seed) in runs}
    eligible=len(records)==len(seeds) and all(item['matching_claim_eligible'] for item in records.values())
    return {'matching_required':True,'matching_status':'matched' if eligible else 'incomplete_or_unqualified',
        'matching_claim_eligible':eligible,'matching_seed_statuses':{seed:item['matching_status'] for seed,item in records.items()}}


def matching_checks(runs):
    checks=[]
    for (dataset,variant,seed),run in runs.items():
        qualification=run['matching']
        if not qualification['matching_required']:continue
        reference=runs.get((dataset,'full',seed))
        reference_hash=qualification.get('matching_reference_checkpoint_sha256')
        if reference is not None and reference_hash is not None and reference_hash!=reference['identity']['checkpoint_sha256']:
            raise ValueError('Matched control receipt refers to another Full checkpoint')
        geometry=(reference.get('validation') or {}).get('geometry.csv') if reference is not None else None
        if geometry is not None and reference_hash is not None:
            columns=('centered_logit_displacement',) if variant=='direct_logit' else ('text_displacement','vision_displacement')
            target=np.asarray([[float(row[column]) for column in columns] for row in geometry],dtype=float).mean(0)
            if not np.isfinite(target).all() or not np.allclose(target,qualification['matching_target'],rtol=1e-12,atol=0):
                raise ValueError('Matched control target differs from the selected Full validation evidence')
        status=('pending_failed_validation_matching' if not qualification['matching_claim_eligible'] else
                'pending_missing_full_reference' if reference is None or geometry is None else 'pass')
        checks.append({'check':'validation_correction_matching','benchmark':dataset,'run_id':run['definition']['run_id'],
                       'status':status,**qualification})
    return checks


def load_run(root,definition,cfg,inputs):
    receipt_path=root/'result_completion.yaml';evaluation=root/cfg['evaluation']['output_subdir']
    if not receipt_path.is_file():return None
    receipt=yaml.safe_load(receipt_path.read_text(encoding='utf8'))
    if receipt.get('status')!='complete':raise ValueError('Run completion receipt is not complete')
    verify_inventory(root,receipt['files'],inputs)
    inputs[str(receipt_path.resolve())]=file_hash(receipt_path)
    marker=evaluation/'evaluation_manifest.yaml'
    manifest=yaml.safe_load(marker.read_text(encoding='utf8'))
    identity=manifest['identity']
    excluded=identity.get('evidence_status')!='measured'
    if (manifest['status']!='complete' or identity['checkpoint_sha256']!=receipt['checkpoint_sha256'] or
        identity['variant']!=definition['training_variant'] or int(identity['seed'])!=definition['seed'] or
        identity['dataset']!=cfg['data']['dataset'] or identity['mechanism_version']!=cfg['project']['mechanism_version'] or
        identity['threshold_source']!='validation' or identity.get('source_sha256')!=manifest['training_versions']['source_sha256']):
        raise ValueError('Run dataset/seed/method/checkpoint/threshold/source identity differs')
    if receipt['config_sha256']!=definition['config_sha256']:raise ValueError('Run configuration differs from registered plan')
    summary=read_csv(evaluation/'summary.csv')
    if [row['split'] for row in summary]!=cfg['data']['test_splits']:raise ValueError('Official test inventory is incomplete')
    predictions={};diagnostics={}
    for row in summary:
        split=row['split'];records=read_csv(evaluation/f'predictions_{split}.csv')
        if len(records)!=manifest['test_fingerprints'][split]['samples']:raise ValueError('Prediction support differs from test fingerprint')
        keyed(records)
        for record in records:
            if any(record[field]!=str(identity[field]) for field in ('checkpoint_sha256','variant','seed','threshold','label_mapping')):
                raise ValueError('Prediction identity differs from selected checkpoint')
            p=np.asarray([float(record['prob_0']),float(record['prob_1'])])
            if not np.isfinite(p).all() or (p<0).any() or (p>1).any() or abs(float(p.sum())-1)>1e-5:
                raise ValueError('Invalid stored class probabilities')
            if int(record['prediction'])!=int(p[1]>=float(identity['threshold'])):raise ValueError('Stored decision differs from saved validation threshold')
            if not record.get('group_pair_sha256'):raise ValueError('Prediction lacks image-text pair identity')
        scores=binary_scores(records)
        for metric in ('accuracy','macro_f1','weighted_f1','positive_recall'):
            if not np.isclose(scores[metric],float(row[metric]),atol=1e-12,rtol=0):raise ValueError(f'Summary {metric} differs from canonical predictions')
        for index,metric in ((0,'negative_f1'),(1,'positive_f1')):
            if not np.isclose(scores[metric],float(row[f'class_{index}_f1_score']),atol=1e-12,rtol=0):raise ValueError('Class F1 identity failed')
        predictions[split]=records
        directory=evaluation/cfg['evaluation']['discriminative']['settings']['output_subdir']/split
        diagnostic=_diagnostics(directory,inputs)
        if diagnostic is not None:
            if 'predictions.csv' not in diagnostic:raise ValueError('Diagnostic prediction store missing')
            full=keyed(diagnostic['predictions.csv'],condition='full');ordinary=keyed(records)
            if full.keys()!=ordinary.keys():raise ValueError('Full diagnostic sample membership differs from test predictions')
            for key,normal in ordinary.items():
                counterpart=full[key]
                if counterpart.get('diagnostic_only') not in ('False','false','0'):raise ValueError('Oracle/diagnostic evidence cannot replace Full test predictions')
                if int(counterpart['prediction'])!=int(normal['prediction']) or any(
                    abs(float(counterpart[f'prob_{c}'])-float(normal[f'prob_{c}']))>1e-12 for c in (0,1)):
                    raise ValueError('Full test vs fixed-checkpoint probabilities differ')
                if counterpart.get('pair_hash') and counterpart['pair_hash']!=normal['group_pair_sha256']:raise ValueError('Diagnostic pair identity differs')
            diagnostics[split]=diagnostic
    validation=_diagnostics(root/cfg['evaluation']['discriminative']['validation_output_subdir'],inputs)
    estimator_path=root/cfg['diverge']['correctness']['output_subdir']/'estimators.yaml'
    if estimator_path.is_file():
        from ..engine.correctness import digest
        estimator=yaml.safe_load(estimator_path.read_text(encoding='utf8'))
        unsigned=dict(estimator);seal=unsigned.pop('estimator_checkpoint_sha256')
        if digest(unsigned)!=seal or estimator['binding']['checkpoint_sha256']!=identity['checkpoint_sha256']:
            raise ValueError('S4 estimator state belongs to another selected classifier')
        roster=read_csv(estimator_path.parent/'fitting_roster.csv');groups={}
        for row in roster:
            group=row['image_group_sha256']
            if group in groups and groups[group]!=row['role']:raise ValueError('S4 fit/calibration shares an exact image group')
            groups[group]=row['role']
        fitted=set(estimator['car_fit_ids'])|set(estimator['base_fit_ids'])
        if any(record['id'] in fitted for rows in predictions.values() for record in rows):
            raise ValueError('S4 fitting/test identity leakage')
        if estimator['train_roles_sha256']!=manifest['train_validation_fingerprints']['train_roles']['sha256']:
            raise ValueError('S4 fitting role differs from the classifier role lock')
    result={'definition':definition,'root':root,'identity':identity,'manifest':manifest,'summary':summary,
            'predictions':predictions,'diagnostics':diagnostics,'validation':validation}
    result['matching']=matching_qualification(result,definition['training_variant'],cfg)
    if excluded:result.update(excluded=True,reason='non_measured_evidence_status')
    return result


def load_sources(configurations):
    runs={};inventory=[];inputs={};checks=[];references={}
    for cfg in configurations:
        suite=cfg['experiments']['diverge'];root=path_of(suite['output_dir']);plan_path=root/'plan.yaml'
        if plan_path.is_file():
            plan=yaml.safe_load(plan_path.read_text(encoding='utf8'))['runs']
            inputs[str(plan_path.resolve())]=file_hash(plan_path)
        else:
            # No training artifacts are touched to render an honest pending report.
            from ..experiments.diverge import build_plan
            plan=build_plan(cfg)
        dataset=cfg['data']['dataset']
        for item in progress(plan,cfg,desc=f'Verify {dataset} scientific evidence',unit='run'):
            run=load_run(root/'runs'/item['run_id'],item,cfg,inputs)
            if run is None:
                inventory.append({**item,'status':'pending_missing_completed_artifact'});continue
            if run.get('excluded'):
                inventory.append({**item,'status':'excluded_non_measured','reason':run['reason']});continue
            key=dataset,item['training_variant'],item['seed']
            if key in runs:raise ValueError('Duplicate canonical run key')
            if dataset in references:assert_matched(run,references[dataset],cfg['data']['test_splits'])
            else:references[dataset]=run
            runs[key]=run;inventory.append({**item,'status':'measured','checkpoint_sha256':run['identity']['checkpoint_sha256'],
                'data_role_hash':run['manifest']['train_validation_fingerprints']['train_roles']['sha256'],
                'checkpoint_ref':str(run['root']/'best.pt'),
                'checkpoint_presence':'present' if (run['root']/'best.pt').is_file() else 'retired_or_unavailable',
                'training_source_sha256':run['identity']['source_sha256'],**run['matching']})
            checks.append({'check':'run_predictions_confusions_probabilities_provenance','run_id':item['run_id'],
                'benchmark':dataset,'status':'pass','samples':sum(len(rows) for rows in run['predictions'].values())})
    checks.extend(matching_checks(runs))
    return runs,inventory,inputs,checks


def assert_matched(left,right,splits):
    for field in ('dataset','data_protocol','label_mapping','source_sha256','comparison_id'):
        if left['identity'][field]!=right['identity'][field]:raise ValueError(f'Matched runs differ at {field}')
    if left['manifest']['train_validation_fingerprints']!=right['manifest']['train_validation_fingerprints']:
        raise ValueError('Matched runs use different fit/CAR/validation membership')
    for split in splits:
        a=keyed(left['predictions'][split]);b=keyed(right['predictions'][split])
        if a.keys()!=b.keys():raise ValueError('Matched test membership differs')
        for key,row in a.items():
            if (row['target'],row['group_pair_sha256'])!=(b[key]['target'],b[key]['group_pair_sha256']):
                raise ValueError('Matched test label or image-text pairing differs')
