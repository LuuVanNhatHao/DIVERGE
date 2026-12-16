"""Authorized, split-resumable official evaluation of canonical V2 bundles."""
from __future__ import annotations
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch

from bmrga.utils.runtime import init_runtime,resolve_device,progress
from bmrga.data.schema import fingerprint
from diverge_v2.data import official_dataset,role_loader,_image_signature
from diverge_v2.diagnostics import encode,diagnose,_records
from diverge_v2.canonical import load_bundle,classify
from diverge_v2.loss import unchanged_eval
from diverge_v2.metrics import score_records
from .model import RecipientModel as DIVERGEv2
from diverge_v2.provenance import (root_of,read_sealed,sealed,write_json,write_immutable,write_csv,read_csv,
                         file_hash,verify_files,config_identity,source_manifest,digest)


def evaluate_run(cfg,base,item,plan,run_root,tokenizer,processor,*,model=None,smoke=False):
    from .protocol import require_evaluation,qualify_run
    authorization=require_evaluation(cfg,plan,item)  # Before datasets, labels or models.
    root=Path(run_root);training=qualify_run(root,plan,item,measured=not smoke)
    if training['binding']['config_sha256']!=config_identity(cfg,base):raise ValueError('Official evaluation configuration differs')
    destination=root/'evaluation';marker=destination/'manifest.json'
    if marker.exists():
        receipt=read_sealed(marker)
        if receipt['training_sha256']!=training['sha256'] or receipt['authorization_sha256']!=authorization['sha256']:
            raise ValueError('Evaluation source/approval changed')
        verify_files(destination,receipt['files']);return receipt
    if smoke and model is None:raise ValueError('Bounded official-schema smoke requires injected tiny encoders')
    metadata=read_sealed(root/'evaluation_bundle.json');runtime=copy.deepcopy(base)
    runtime['project'].update(seed=item['seed'],output_dir=str(root.parent),run_name=root.name)
    runtime['training'].update(eval_batch_size=metadata['eval_batch_size'],precision=metadata['precision'])
    init_runtime(runtime,'DIVERGE V2 PHASE B EXPLICIT TEST');device=resolve_device(runtime)
    if not smoke and cfg['execution']['require_cuda'] and device.type!='cuda':raise ValueError('Production official evaluation requires the researcher CUDA environment')
    model=DIVERGEv2(cfg,runtime,item['variant']) if model is None else model
    model.to(device);load_bundle(root,model,expected_binding=training['binding'],cfg=cfg,base=base)
    threshold=metadata['threshold'];reference=json.loads((root/'diagnostics/development_reference.json').read_text(encoding='utf8'))
    matching=read_sealed(root/'matching/matching.json') if (root/'matching/matching.json').is_file() else None
    if matching is not None and matching['completion_sha256']!=training['sha256']:raise ValueError('Matching uses another selected model')
    summaries=[];fingerprints={};split_receipts={};destination.mkdir(parents=True,exist_ok=True)
    for split in progress(base['data']['test_splits'],base,desc='Authorized Phase B official splits',unit='split'):
        split_marker=destination/'split_receipts'/(split+'.json')
        if split_marker.is_file():
            saved=read_sealed(split_marker)
            if saved['training_sha256']!=training['sha256'] or saved['authorization_sha256']!=authorization['sha256']:
                raise ValueError('Resumed split has another model or authorization')
            verify_files(destination,saved['files']);summaries.extend(saved['summaries'])
            fingerprints[split]=saved['members'];split_receipts[split]=saved['sha256'];continue
        dataset=official_dataset(base,split,tokenizer,processor)
        if smoke and (len(dataset)>8 or runtime['training']['eval_batch_size']>2):raise ValueError('Local smoke sample/batch cap exceeded')
        if not smoke:
            # The pre-freeze membership audit authorizes metadata inspection,
            # never inference or fitting. Detect a changed manifest before use.
            from bmrga.utils.config import path_of
            membership_pointer=json.loads((root_of(cfg)/'membership_audit/latest.json').read_text(encoding='utf8'))
            membership=read_sealed(root_of(cfg)/membership_pointer['path'])
            manifest_path=path_of(base['data']['prepared_dir'])/(split+'.jsonl')
            if membership['input_files'].get(str(manifest_path.resolve()))!=file_hash(manifest_path):
                raise ValueError('Official membership changed after the pre-freeze audit')
        members=[{'id':r['id'],'label':r['label'],'pair_sha256':fingerprint(r)} for r in dataset.rows]
        write_immutable(root_of(cfg)/'official_test_locks'/(split+'.json'),sealed({'mechanism':'diverge_v2',
            'dataset':base['data']['dataset'],'split':split,'selection_lock_sha256':plan['selection_lock_sha256'],'members':members}))
        dataset.group_by_id={r['id']:_image_signature(Path(r['image_path']))[0] for r in dataset.rows}
        if device.type=='cuda': torch.cuda.synchronize(device)
        inclusive_started=time.perf_counter()
        values,rows=encode(model,role_loader(dataset,cfg,runtime,item['seed'],0,views=['clean']),runtime,device,'test:'+split)
        domain=cfg['phase_b']['split_domains'][split]
        for row in rows:row.update(split=split,**domain)
        with unchanged_eval(model),torch.no_grad():output=classify(model,values,runtime,adapt=True)
        if device.type=='cuda': torch.cuda.synchronize(device)
        inclusive_elapsed=time.perf_counter()-inclusive_started
        write_json(destination/('latency_'+split+'.json'),{'seconds':inclusive_elapsed,'samples':len(rows),
            'encoder_inclusive_ms_per_sample':1000*inclusive_elapsed/len(rows),'includes_data_loading':True,
            'scope':'one canonical encoding plus native head; excludes metrics and diagnostic sweeps','cuda_synchronized':device.type=='cuda'})
        records=_records(rows,output['logits'],threshold,'native')
        metric,_,confusion=score_records(records,base['data']['labels'],threshold,print_report=True,title='V2 PHASE B TEST '+split)
        current=[{'split':split,'condition':'native',**domain,**metric,'checkpoint_sha256':training['checkpoint_sha256'],
            'bundle_sha256':metadata['sha256'],'threshold_source':training['threshold_source'],'matching_status':'native_unmatched',
            'evidence_status':'smoke' if smoke else 'measured'}]
        for i,row in enumerate(records):
            row.update(checkpoint_sha256=training['checkpoint_sha256'],bundle_sha256=metadata['sha256'],
                base_prob_1=float(output['base_logits'].softmax(-1)[i,1]))
        write_csv(destination/('predictions_'+split+'.csv'),records)
        write_csv(destination/('confusion_'+split+'.csv'),[{'true_label':base['data']['labels'][i],
            **{name:int(confusion[i,j]) for j,name in enumerate(base['data']['labels'])}} for i in range(2)])
        if matching is not None:
            scales=matching['scales']*2 if matching['dimensions']==1 else matching['scales']
            with unchanged_eval(model),torch.no_grad():matched=classify(model,values,runtime,adapt=True,control_scale=scales)
            matched_records=_records(rows,matched['logits'],threshold,'post_training_matched_control')
            measured,_,_=score_records(matched_records,base['data']['labels'],threshold,print_report=True,title='V2 PHASE B MATCHED '+split)
            current.append({'split':split,'condition':'post_training_matched_control',**domain,**measured,
                'checkpoint_sha256':training['checkpoint_sha256'],'matching_status':matching['status'],
                'matched_claim_qualified':matching['qualified'],'threshold_source':training['threshold_source'],
                'evidence_status':'smoke' if smoke else 'measured'})
            write_csv(destination/('matched_predictions_'+split+'.csv'),matched_records)
        secondary_path=root/'matching_D1/matching.json'
        if secondary_path.is_file():
            secondary=read_sealed(secondary_path)
            scales=secondary['scales']*2 if secondary['dimensions']==1 else secondary['scales']
            with unchanged_eval(model),torch.no_grad():
                secondary_output=classify(model,values,runtime,adapt=True,control_scale=scales)
            secondary_records=_records(rows,secondary_output['logits'],threshold,'matched_to_D1')
            secondary_metric,_,_=score_records(secondary_records,base['data']['labels'],threshold)
            current.append({'split':split,'condition':'matched_to_D1',**domain,**secondary_metric,
                'matched_claim_qualified':secondary['qualified'],'matching_status':secondary['status']})
            write_csv(destination/('matched_D1_predictions_'+split+'.csv'),secondary_records)
        # Fixed-checkpoint interventions reuse the same canonical cache; no
        # scale, threshold, estimator or prototype is fitted on test data.
        diagnose(model,values,rows,cfg,runtime,threshold,destination/'diagnostics'/split,reference=reference,
                 arm=item['arm'],smoke=smoke,checkpoint_sha256=training['checkpoint_sha256'])
        from .diagnostics import factorial,restricted_spectrum,stress_evaluate
        factorial(model,values,rows,runtime,threshold,destination/'diagnostics'/split/'recipient_factorial.csv')
        restricted_spectrum(model,values,rows,runtime,cfg['diagnostics']['spectrum_tolerance'],destination/'diagnostics'/split/'restricted_spectrum.csv')
        stress_evaluate(model,dataset,cfg,runtime,item['seed'],device,threshold,split,destination/'diagnostics'/split/'stress')
        paths=[destination/('predictions_'+split+'.csv'),destination/('confusion_'+split+'.csv'),destination/('latency_'+split+'.json')]
        if secondary_path.is_file(): paths.append(destination/('matched_D1_predictions_'+split+'.csv'))
        if matching is not None:paths.append(destination/('matched_predictions_'+split+'.csv'))
        paths+=list((destination/'diagnostics'/split).rglob('*'))
        files={str(p.relative_to(destination).as_posix()):file_hash(p) for p in paths if p.is_file()}
        saved=sealed({'training_sha256':training['sha256'],'authorization_sha256':authorization['sha256'],
            'bundle_sha256':metadata['sha256'],'split':split,'members':members,'summaries':current,'files':files})
        write_immutable(split_marker,saved);summaries.extend(current);fingerprints[split]=members;split_receipts[split]=saved['sha256']
    # All corresponding sklearn classification_report calls finish first.
    write_csv(destination/'summary.csv',summaries)
    files={str(p.relative_to(destination).as_posix()):file_hash(p) for p in destination.rglob('*') if p.is_file() and p!=marker}
    receipt=sealed({'mechanism':'diverge_v2','status':'complete','evidence_status':'smoke' if smoke else 'measured',
        'training_sha256':training['sha256'],'checkpoint_sha256':training['checkpoint_sha256'],
        'bundle_sha256':metadata['sha256'],'authorization_sha256':authorization['sha256'],
        'selection_lock_sha256':plan['selection_lock_sha256'],'threshold':threshold,'threshold_source':training['threshold_source'],
        'test_fitting':False,'split_fingerprints':fingerprints,'split_receipts':split_receipts,'files':files,
        'evaluation_source_sha256':source_manifest()['evaluation_sha256'],
        'parity_settings':cfg['phase_b']['parity'],'precision':metadata['precision'],
        'matching_status':matching['status'] if matching else 'native_unmatched',
        'grouping_status':'exact_processed_image_hash_only; incomplete original source/article grouping'})
    write_immutable(marker,receipt);return receipt
