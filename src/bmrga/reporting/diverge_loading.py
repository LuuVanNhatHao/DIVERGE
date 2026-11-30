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
                'training_source_sha256':run['identity']['source_sha256']})
            checks.append({'check':'run_predictions_confusions_probabilities_provenance','run_id':item['run_id'],
                'benchmark':dataset,'status':'pass','samples':sum(len(rows) for rows in run['predictions'].values())})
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
