"""Explicit post-freeze evaluation, frozen thresholds/transforms, raw-first reports."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from bmrga.utils.runtime import init_runtime,resolve_device,progress
from bmrga.data.schema import fingerprint
from . import checkpoint
from .data import official_dataset,role_loader,_image_signature
from .diagnostics import encode,diagnose,_records
from .loss import unchanged_eval
from .metrics import score_records
from .model import DIVERGEv2
from .provenance import (digest,sealed,read_sealed,write_json,write_immutable,write_csv,file_hash,verify_files,root_of,config_identity)


def evaluate_run(cfg,base,item,plan,run_root,tokenizer,processor,*,model=None,smoke=False):
    if 'phase_b' in cfg:
        from .phase_b_evaluation import evaluate_run as evaluate_canonical
        return evaluate_canonical(cfg,base,item,plan,run_root,tokenizer,processor,model=model,smoke=smoke)
    if smoke and model is None:raise ValueError('Smoke evaluation must use an explicitly injected tiny encoder')
    root=Path(run_root);training=read_sealed(root/'completion.json')
    if training['binding']['config_sha256']!=config_identity(cfg,base):raise ValueError('Evaluation configuration differs from the frozen training protocol')
    if plan['phase']=='development' or not plan.get('selection_lock_sha256'):
        raise ValueError('Official evaluation requires an explicitly frozen core/external plan')
    if training['binding']['plan_sha256']!=plan['sha256'] or training['binding']['run_id']!=item['run_id']:
        raise ValueError('Evaluation plan and training completion differ')
    verify_files(root,training['files'])
    if training['evidence_status']!=('smoke' if smoke else 'measured'):raise ValueError('Scientific and smoke evidence cannot be mixed')
    destination=root/'evaluation';marker=destination/'manifest.json'
    if marker.exists():
        receipt=read_sealed(marker)
        if receipt['training_sha256']!=training['sha256']:raise ValueError('Existing evaluation belongs to another training checkpoint')
        verify_files(destination,receipt['files']);return receipt
    path=root/'best.pt'
    if not path.is_file():raise FileNotFoundError('Retired checkpoint cannot be used for new evaluation/interventions; researcher rerun required')
    if file_hash(path)!=training['checkpoint_sha256']:raise ValueError('Selected checkpoint changed after development')
    runtime=copy.deepcopy(base);runtime['project'].update(seed=item['seed'],output_dir=str(root.parent),run_name=root.name)
    init_runtime(runtime,'DIVERGE V2 EXPLICIT TEST');device=resolve_device(runtime)
    if not smoke and cfg['execution']['require_cuda'] and device.type!='cuda':raise RuntimeError('Production evaluation requires CUDA preflight')
    saved=checkpoint.inspect(path,training['binding'])
    runtime['training'].update(saved['resolved_runtime']['training'])
    model=DIVERGEv2(cfg,runtime,item['variant']) if model is None else model
    model.to(device);saved=checkpoint.load(path,model,training['binding'],payload=saved);model.configure_stage('joint')
    threshold=float(saved['threshold'])
    reference=json.loads((root/'diagnostics/development_reference.json').read_text(encoding='utf8'))
    matching=read_sealed(root/'matching/matching.json') if (root/'matching/matching.json').exists() else None
    if matching is not None and matching['completion_sha256']!=training['sha256']:raise ValueError('Control scale belongs to another trained model')
    destination.mkdir(parents=True,exist_ok=True);summaries=[];fingerprints={}
    for split in progress(base['data']['test_splits'],base,desc='V2 explicit official test splits',unit='split'):
        dataset=official_dataset(base,split,tokenizer,processor)
        if smoke and len(dataset)>4:raise ValueError('Smoke evaluation split limit exceeded')
        fingerprints[split]=[{'id':row['id'],'label':row['label'],'pair_sha256':fingerprint(row)} for row in dataset.rows]
        test_lock=sealed({'mechanism':'diverge_v2','dataset':base['data']['dataset'],'split':split,
            'selection_lock_sha256':plan['selection_lock_sha256'],'members':fingerprints[split]})
        lock_root=root_of(cfg)/'official_test_locks'
        write_immutable(lock_root/(split+'.json'),test_lock)
        dataset.group_by_id={row['id']:_image_signature(Path(row['image_path']))[0] for row in dataset.rows}
        loader=role_loader(dataset,cfg,runtime,item['seed'],0,views=['clean'])
        values,rows=encode(model,loader,runtime,device,'test:'+split)
        with unchanged_eval(model),torch.no_grad():output=model.classify_embeddings(values,adapt=True)
        records=_records(rows,output['logits'],threshold,'native')
        metric,_,confusion=score_records(records,base['data']['labels'],threshold,print_report=True,title='V2 TEST '+split)
        summaries.append({'split':split,'condition':'native',**metric,'checkpoint_sha256':training['checkpoint_sha256'],
            'threshold_source':training['threshold_source'],'matching_status':'native_unmatched','evidence_status':'smoke' if smoke else 'measured'})
        for row in records:row.update(split=split,checkpoint_sha256=training['checkpoint_sha256'])
        write_csv(destination/('predictions_'+split+'.csv'),records)
        write_csv(destination/('confusion_'+split+'.csv'),[{'true_label':base['data']['labels'][i],
            **{name:int(confusion[i,j]) for j,name in enumerate(base['data']['labels'])}} for i in range(2)])
        if matching is not None:
            scale=matching['scales']*2 if matching['dimensions']==1 else matching['scales']
            with unchanged_eval(model),torch.no_grad():matched=model.classify_embeddings(values,adapt=True,control_scale=scale)
            matched_records=_records(rows,matched['logits'],threshold,'post_training_matched_control')
            metrics,_,_=score_records(matched_records,base['data']['labels'],threshold,print_report=True,title='V2 MATCHED TEST '+split)
            summaries.append({'split':split,'condition':'post_training_matched_control',**metrics,
                'checkpoint_sha256':training['checkpoint_sha256'],'matching_status':matching['status'],
                'matched_claim_qualified':matching['qualified'],'threshold_source':training['threshold_source'],
                'evidence_status':'smoke' if smoke else 'measured'})
            write_csv(destination/('matched_predictions_'+split+'.csv'),matched_records)
        diagnose(model,values,rows,cfg,runtime,threshold,destination/'diagnostics'/split,reference=reference,
                 arm=item['arm'],smoke=smoke,checkpoint_sha256=training['checkpoint_sha256'])
    # Every classification_report above precedes summary.csv creation.
    write_csv(destination/'summary.csv',summaries)
    inventory={p.relative_to(destination).as_posix():file_hash(p) for p in destination.rglob('*') if p.is_file() and p.name!='manifest.json'}
    # Include diagnostic manifests as well (same basename in child directories).
    inventory.update({p.relative_to(destination).as_posix():file_hash(p) for p in (destination/'diagnostics').glob('*/manifest.json')})
    receipt=sealed({'mechanism':'diverge_v2','status':'complete','evidence_status':'smoke' if smoke else 'measured',
        'training_sha256':training['sha256'],'checkpoint_sha256':training['checkpoint_sha256'],
        'selection_lock_sha256':plan['selection_lock_sha256'],'threshold':threshold,'threshold_source':training['threshold_source'],
        'test_fitting':False,'split_fingerprints':fingerprints,'files':inventory,
        'matching_status':matching['status'] if matching else 'native_unmatched',
        'grouping_status':'exact_processed_image_hash_only; source/article grouping may be incomplete'})
    write_json(marker,receipt);return receipt
