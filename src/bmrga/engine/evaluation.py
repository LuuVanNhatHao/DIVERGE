"""Validation-locked test evaluation and exclusive, attributable result artifacts."""
from __future__ import annotations

import copy
import hashlib
import json
import inspect
import logging
import math
from pathlib import Path

from sklearn import metrics as sklearn_metrics

from ..data.loader import make_loader,loader_from_dataset
from ..data.schema import fingerprint
from ..models.encoders import load_processors
from ..models.network import BMRGANet
from ..utils.config import output_dir, validate_evaluation_settings, validate_data_paths
from ..utils.io import dump_yaml, write_csv
from ..utils.runtime import init_runtime, progress, resolve_device,resolve_precision
from ..utils.environment import preflight
from .checkpoint import _differences, environment_identity, validate_resume,capture_rng,restore_rng
from .batching import resolve_batching
from .metrics import report_and_metrics


def validate_evaluation_config(cfg, saved):
    """Lock all inference semantics, including geometry and data protocol."""
    def signature(value):
        model=copy.deepcopy(value['model'])
        for key in ('cache_dir','local_files_only','freeze_text','freeze_vision',
                    'gradient_checkpointing','checkpoint_use_reentrant'):
            model.pop(key,None)
        return {'project':value['project'],'data':value['data'],'model':model,
                'geometry':value['geometry'],
                'numerics':{key:value['training'][key] for key in ('precision','tf32')}}
    differences=_differences(signature(cfg),signature(saved))
    if differences:
        raise ValueError('Evaluation configuration differs from checkpoint at: '+', '.join(differences))


def _hash_checkpoint(path, cfg):
    digest=hashlib.sha256()
    with path.open('rb') as handle, progress(None,cfg,total=path.stat().st_size,
            desc='Hash selected checkpoint',unit='B',unit_scale=True) as bar:
        while chunk:=handle.read(cfg['evaluation']['hash_chunk_bytes']):
            digest.update(chunk)
            bar.update(len(chunk))
    return digest.hexdigest()


def _file_identity(path):
    value=path.stat()
    return (value.st_ino,value.st_size,value.st_mtime_ns)


def comparison_identity(cfg):
    """Equal IDs imply the same declared paired-seed ablation budget/protocol.

    This is a declaration check, not proof of matched measured FLOPs or data
    integrity. The evaluation manifest additionally records actual byte hashes.
    """
    value=copy.deepcopy(cfg)
    value.pop('logging',None);value.pop('environment',None);value.pop('evaluation',None)
    for key in ('run_name','output_dir'):
        value['project'].pop(key,None)
    if cfg['project'].get('protocol_sha256'):
        return cfg['project']['protocol_sha256']
    for key in ('geometry_mode','cache_dir','local_files_only'):
        value['model'].pop(key,None)
    value['training']['checkpoint'].pop('resume',None)
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()


def _split_identity(loader,cfg,split):
    return records_identity(loader.dataset.rows,cfg,split)


def records_identity(rows,cfg,split):
    digest=hashlib.sha256()
    for row in progress(rows,cfg,desc=f'Fingerprint {split} records/images',unit='row'):
        metadata=json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')
        digest.update(len(metadata).to_bytes(8,'big')+metadata)
        digest.update(fingerprint(row).encode('ascii'))
    return {'samples':len(rows),'sha256':digest.hexdigest()}


def _summary_metrics(metrics,labels):
    class_metrics=('precision','recall','f1_score','support')
    source_keys={f'{label}_{metric}' for label in labels for metric in class_metrics}
    result={key:value for key,value in metrics.items() if key not in source_keys}
    for index,label in enumerate(labels):
        result.update({f'class_{index}_{metric}':metrics[f'{label}_{metric}'] for metric in class_metrics})
    return result


def evaluate(cfg, *, batches, load_checkpoint):
    validate_evaluation_settings(cfg)
    validate_data_paths(cfg)
    run=output_dir(cfg).resolve()
    dest=(run/cfg['evaluation']['output_subdir']).resolve()
    if not dest.is_relative_to(run) or dest==run:
        raise ValueError('Evaluation output must remain inside the configured run directory')
    if dest.exists():
        raise FileExistsError(f'Evaluation output already exists; choose a fresh evaluation.output_subdir: {dest}')
    best_only=cfg['evaluation']['test_only_best_checkpoint']
    path=run/('best.pt' if best_only else 'last.pt')
    if not path.is_file():
        raise FileNotFoundError(f'Cannot evaluate without the configured checkpoint: {path}')
    print(f'Validating selected checkpoint: {path.name}; test thresholds will not be tuned',flush=True)
    before=_file_identity(path)
    checksum=_hash_checkpoint(path,cfg)
    checkpoint=load_checkpoint(path)
    if not isinstance(checkpoint,dict) or not isinstance(checkpoint.get('config'),dict):
        raise ValueError('Evaluation requires a complete project checkpoint with saved configuration')
    saved=checkpoint['config']
    validate_evaluation_config(cfg,saved)
    # Validate internal format/history/threshold/selection association without
    # reopening training data or requiring a GPU training environment for CPU test.
    validate_resume(checkpoint,saved,checkpoint.get('data_fingerprints'),
                    checkpoint.get('total_steps'),checkpoint.get('versions'))
    if best_only and checkpoint['epoch']!=checkpoint['best_epoch']:
        raise ValueError('best.pt is not the validation-selected best epoch')
    threshold=float(checkpoint['threshold'])
    if not math.isfinite(threshold) or checkpoint['threshold_source']!='validation':
        raise ValueError('Test threshold must be the saved finite validation threshold')
    if before!=_file_identity(path):
        raise RuntimeError('Selected checkpoint changed while it was being loaded')

    # Exclusive reservation prevents concurrent writers and any seed/checkpoint/
    # ablation mix. A failed run leaves an explicitly incomplete manifest.
    dest.mkdir(parents=True,exist_ok=False)
    runtime_cfg=copy.deepcopy(cfg)
    runtime_cfg['logging']['log_file']=str(Path(cfg['evaluation']['output_subdir'])/cfg['evaluation']['log_file'])
    init_runtime(runtime_cfg,'TEST')
    preflight(cfg)
    device=resolve_device(cfg)
    versions=environment_identity(device,cfg) if 'diverge' in cfg else environment_identity(device)
    if 'diverge' in cfg and checkpoint['versions']['source_sha256']!=versions['source_sha256']:
        raise ValueError('DIVERGE evaluation source differs from the selected checkpoint; use its preserved checkout')
    identity={'project':cfg['project']['name'],'dataset':cfg['data']['dataset'],
              'data_protocol':cfg['data'].get('split_protocol','official'),
              'data_image_overlap_policy':('documented_exact_image_content'
                  if cfg['data'].get('allowed_image_content_overlaps') else 'strict'),
              'configured_image_overlap_exceptions':len(cfg['data'].get('allowed_image_content_overlaps',[])),
              'run_name':cfg['project']['run_name'],'seed':cfg['project']['seed'],
              'variant':cfg['project'].get('variant',cfg['model'].get('fusion_mode','bmrga')),
              'regime':cfg['project'].get('encoder_regime','frozen' if cfg['model']['freeze_text'] and cfg['model']['freeze_vision'] else 'fine_tuned'),
              'seed_cohort':cfg['project'].get('seed_cohort','historical'),
              'mechanism_version':cfg['project'].get('mechanism_version',
                  'reliability_anchor_drift' if cfg['project'].get('scientific_framework') else
                  'symmetric_legacy' if not cfg['geometry'].get('reliability',{}).get('enabled',False) and cfg['geometry'].get('preservation_mode','legacy_mean')=='legacy_mean' else
                  'unregistered_reliability'),
              'comparison_id':comparison_identity(cfg),
              'geometry_mode':cfg['model']['geometry_mode'],'checkpoint':str(path),
              'fusion_mode':cfg['model'].get('fusion_mode','bmrga'),
              'checkpoint_kind':'best' if best_only else 'last','checkpoint_sha256':checksum,
              'checkpoint_epoch':checkpoint['epoch'],'checkpoint_best_epoch':checkpoint['best_epoch'],
              'selection_metric':saved['training']['early_stopping']['metric'],
              'validation_sha256':checkpoint['data_fingerprints']['validation']['sha256'],
              'validation_records':checkpoint['data_fingerprints']['validation']['records'],
              'selection_score':checkpoint['best_score'],'threshold':threshold,
              'checkpoint_validation_score':checkpoint['history'][-1][saved['training']['early_stopping']['metric']],
              'threshold_source':'validation',
              'decision_rule':'binary_threshold' if cfg['model']['num_classes']==2 else 'argmax',
              'threshold_applied':cfg['model']['num_classes']==2,
              'label_mapping':json.dumps(dict(enumerate(cfg['data']['labels'])),ensure_ascii=False)}
    if 'diverge' in cfg:
        status=cfg['project'].get('evidence_status','pending')
        if cfg['data'].get('max_samples_per_split') is not None and status=='measured':status='pending'
        identity.update(method_display_name=cfg['project'].get('method_display_name','DIVERGE'),
            source_sha256=checkpoint['versions']['source_sha256'],
            config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest(),
            protocol_id=cfg['project'].get('protocol_sha256'),
            evidence_status=status)
    calibration=checkpoint.get('validation_calibration')
    if calibration is not None:
        identity['validation_matching_reference_checkpoint_sha256']=(calibration['reference_checkpoint_sha256']
            if calibration.get('kind')=='validation_displacement_match' else calibration['bindings']['reference_checkpoint_sha256'])
        identity['validation_matching_status']=calibration['status']
    token=json.dumps(identity,sort_keys=True,ensure_ascii=False).encode('utf8')
    identity['evaluation_id']=hashlib.sha256(token).hexdigest()
    manifest={'format_version':1,'status':'running','identity':identity,
              'training_versions':checkpoint['versions'],'evaluation_versions':versions,
              'train_validation_fingerprints':checkpoint['data_fingerprints'],
              'test_fingerprints':{}}
    if calibration is not None:manifest['validation_calibration']=copy.deepcopy(calibration)
    if checkpoint.get('training_matching') is not None:manifest['training_matching']=copy.deepcopy(checkpoint['training_matching'])
    manifest['resolved_training_batching']=copy.deepcopy(checkpoint.get('resolved_batching'))
    manifest['training_reproducibility']={'seed':saved['project']['seed'],
        'deterministic_algorithms':saved['project']['deterministic'],
        'loader_seed_policy':checkpoint.get('loader_seed_policy'),
        'optimizer_steps':checkpoint.get('optimizer_steps'),'scheduler_updates':checkpoint.get('scheduler_updates'),
        'car_optimizer_steps':checkpoint.get('car_optimizer_steps')}
    dump_yaml(dest/'evaluation_config.yaml',cfg)
    dump_yaml(dest/'evaluation_manifest.yaml',manifest)
    logging.info('Loading exactly %s with its validation threshold %.8g; no test tuning',path,threshold)
    tokenizer,processor=load_processors(cfg)
    construction_cfg=copy.deepcopy(cfg)
    for key in ('freeze_text','freeze_vision'):
        construction_cfg['model'][key]=saved['model'][key]
    # Evaluation may change freezing for convenience, but reported trainable
    # parameter budgets must describe the checkpoint's training configuration.
    model=BMRGANet(construction_cfg).to(device)
    model.load_state_dict(checkpoint['model'],strict=True)
    model.eval()
    effective=copy.deepcopy(cfg)
    seed_loader=None
    sample=None
    if cfg['training']['eval_batch_size']=='auto' and device.type=='cuda':
        seed_cfg=copy.deepcopy(cfg)
        seed_cfg['training'].update(eval_batch_size=cfg['training']['cpu_batch_size'],num_workers=0,persistent_workers=False)
        seed_loader=make_loader(seed_cfg,cfg['data']['test_splits'][0],tokenizer,processor,False)
        rng=capture_rng()
        try:
            sample=next(iter(seed_loader))
        finally:
            restore_rng(rng)
    evaluation_plan=resolve_batching(cfg,model,sample,device,phase='evaluation')
    effective['training']['eval_batch_size']=evaluation_plan['batch_size']
    manifest['runtime']={'evaluation_batching':evaluation_plan,
                         'resolved_precision':resolve_precision(cfg['training']['precision'],device)}
    dump_yaml(dest/'evaluation_manifest.yaml',manifest)
    if device.type=='cuda':
        import torch
        torch.cuda.reset_peak_memory_stats(device)
    from .parameter_audit import parameter_counts
    counts=parameter_counts(model)
    summary=[]
    files=[]
    profile_result=None
    peak_allocated=peak_reserved=0
    labels=cfg['data']['labels']
    from .research_settings import research_settings
    research=None
    discriminative=cfg['geometry'].get('objective')=='discriminative_utility' and cfg['evaluation'].get('discriminative',{}).get('enabled',False)
    if discriminative:
        from .discriminative_diagnostics import DiscriminativeEvaluator
        research=DiscriminativeEvaluator(model,cfg,identity,dest,device,tokenizer,processor,runtime_cfg=effective)
        research.prepare()
    elif research_settings(cfg) is not None:
        from .research import ResearchEvaluator
        research=ResearchEvaluator(model,cfg,identity,dest,device,tokenizer,processor)
        research.prepare()
    for split in progress(cfg['data']['test_splits'],cfg,desc='Compute test metrics/reports',unit='split'):
        loader=(loader_from_dataset(effective,seed_loader.dataset,False)
                if seed_loader is not None and split==cfg['data']['test_splits'][0]
                else make_loader(effective,split,tokenizer,processor,False))
        manifest['test_fingerprints'][split]=_split_identity(loader,cfg,split)
        if cfg['evaluation'].get('data_lock_file'):
            from ..utils.io import lock_fingerprints
            from ..utils.config import path_of
            lock=path_of(cfg['evaluation']['data_lock_file'])
            lock=lock.with_name(lock.stem+'__'+split+lock.suffix)
            lock_fingerprints(lock,{split:manifest['test_fingerprints'][split]},
                cfg['data']['dataset']+':'+cfg['data'].get('split_protocol','official')+':'+split)
        stats={}
        signature=inspect.signature(batches)
        accepts_stats='stats' in signature.parameters or any(
            value.kind==inspect.Parameter.VAR_KEYWORD for value in signature.parameters.values())
        options={'stats':stats} if accepts_stats else {}
        if research is not None:
            true,proba,ids,loss=research.clean(loader,effective,split,stats)
        else:
            true,proba,ids,loss=batches(model,loader,effective,device,f'TEST {split}',**options)
        if device.type=='cuda':
            peak_allocated=max(peak_allocated,torch.cuda.max_memory_allocated(device))
            peak_reserved=max(peak_reserved,torch.cuda.max_memory_reserved(device))
        diagnostics={key.replace('val_geom_','test_geom_',1):value for key,value in stats.items()}
        if cfg['evaluation'].get('profile',{}).get('enabled',False) and profile_result is None:
            from .profiling import profile_inference
            profile_cfg=copy.deepcopy(effective)
            profile_cfg['training'].update(eval_batch_size=cfg['evaluation']['profile'].get('batch_size',8),
                                           num_workers=0,persistent_workers=False)
            profile_loader=loader_from_dataset(profile_cfg,loader.dataset,False)
            rng=capture_rng()
            try:
                profile_batch=next(iter(profile_loader))
                profile_result=profile_inference(model,profile_batch,cfg,device)
            finally:
                restore_rng(rng)
            profile_result.update(evaluation_id=identity['evaluation_id'],split=split)
            dump_yaml(dest/'inference_profile.yaml',profile_result)
            manifest['runtime']['inference_profile']=profile_result
        pred,_,metrics,cm=report_and_metrics(true,proba,labels,threshold,cfg['evaluation']['classification_digits'])
        source_rows={row['id']:row for row in loader.dataset.rows}
        paired_hashes={sample:fingerprint(source_rows[sample]) for sample in ids}
        dependent=(cfg['data']['dataset']=='snli_ve' or len(set(paired_hashes.values()))!=len(ids))
        if dependent:
            # Repeated premises/annotations are not independent Bernoulli trials.
            # Cluster bootstrap of exported predictions is the appropriate control.
            metrics['accuracy_wilson95_low']=metrics['accuracy_wilson95_high']=None
        print(f'\n=== TEST classification_report | split {split} | threshold={threshold:.6f} ===',flush=True)
        print(sklearn_metrics.classification_report(true,pred,labels=list(range(len(labels))),
              target_names=labels,digits=cfg['evaluation']['classification_digits'],zero_division=0),flush=True)
        logging.info('TEST %s | samples=%d | loss=%.6f | macro F1=%.6f',split,len(ids),loss,metrics['macro_f1'])
        profiling=({'profile_latency_ms_per_sample':profile_result['latency_ms_per_sample'],
                    'profile_peak_vram_gib':profile_result['peak_vram_gib'],
                    'profile_batch_size':profile_result['batch_size']} if profile_result else {})
        summary.append({**identity,'split':split,'test_loss':loss,**counts,
                        **_summary_metrics(metrics,labels),**diagnostics,**profiling})
        if cfg['evaluation']['save_predictions']:
            rows=[]
            for index,(sample,target,prediction) in enumerate(zip(ids,true,pred)):
                row={**identity,'id':sample,'split':split,'target':int(target),'target_label':labels[target],
                     'prediction':int(prediction),'prediction_label':labels[prediction]}
                row.update({f'prob_{value}':float(proba[index,value]) for value in range(len(labels))})
                row['group_pair_sha256']=paired_hashes[sample]
                row['group_image_id']=source_rows[sample].get('image_id','')
                rows.append(row)
            files.append((f'predictions_{split}.csv',rows))
        if cfg['evaluation']['save_confusion_matrix']:
            files.append((f'confusion_matrix_{split}.csv',[
                {**identity,'split':split,'target':index,'target_label':label,
                 **{f'pred_{column}':int(cm[index,column]) for column in range(len(labels))}}
                for index,label in enumerate(labels)]))
    if before!=_file_identity(path):
        raise RuntimeError('Selected checkpoint changed during evaluation; results are not committed')
    if cfg['project'].get('data_lock_file'):
        from ..utils.io import lock_fingerprints
        from ..utils.config import path_of
        lock_fingerprints(path_of(cfg['project']['data_lock_file']),
            {**checkpoint['data_fingerprints'],**manifest['test_fingerprints']},
            cfg['data']['dataset']+':'+cfg['data'].get('split_protocol','official')+':all_splits')
    fields=list(summary[0])
    if any(list(row)!=fields for row in summary):
        raise ValueError('Evaluation split summaries have inconsistent columns')
    # All direct sklearn reports above finish before any result table is saved.
    for filename,rows in progress(files,cfg,desc='Serialize test predictions/confusion',unit='file'):
        write_csv(dest/filename,progress(rows,cfg,desc=f'Write {filename}',unit='row'))
    write_csv(dest/'summary.csv',progress(summary,cfg,desc='Serialize summary.csv',unit='split'),fieldnames=fields)
    if research is not None:
        evidence=research.finish(manifest['test_fingerprints'])
        key='discriminative' if discriminative else 'research'
        subdir=(cfg['evaluation']['discriminative']['settings']['output_subdir'] if discriminative
                else cfg['evaluation']['research']['output_subdir'])
        manifest[key]={'status':'complete','definition_sha256':evidence['definition_sha256'],'output_subdir':subdir}
    manifest.update(status='complete',summary_rows=len(summary),parameter_counts=counts)
    if device.type=='cuda':
        manifest['runtime']['peak_allocated_bytes']=max(peak_allocated,torch.cuda.max_memory_allocated(device),
            research.peak_allocated_bytes if research else 0)
        manifest['runtime']['peak_reserved_bytes']=max(peak_reserved,torch.cuda.max_memory_reserved(device),
            research.peak_reserved_bytes if research else 0)
        logging.info('Actual evaluation CUDA peak allocated=%.3f GiB | reserved=%.3f GiB',
            manifest['runtime']['peak_allocated_bytes']/1024**3,manifest['runtime']['peak_reserved_bytes']/1024**3)
    dump_yaml(dest/'evaluation_manifest.yaml',manifest)
    logging.info('Completed exclusive evaluation artifacts: %s',dest)
    return {'output_dir':str(dest),'summary':summary,'manifest':manifest}
