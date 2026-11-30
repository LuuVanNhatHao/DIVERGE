"""Epoch-boundary checkpoint identity, history and RNG protocol.

Only normalized training/validation records are fingerprinted here. This module
never opens a test split. Checkpoints are trusted project artifacts, not inputs
from untrusted sources.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import platform
import random
import sys
import shutil
import subprocess
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from ..data.schema import fingerprint
from ..utils.config import ROOT,available_cpus
from ..utils.runtime import progress
from ..utils.io import _atomic_file,_plain,write_csv,dump_yaml

FORMAT_VERSION = 2


def selection_rule(early):
    """Omission preserves the historical min-delta-qualified best checkpoint."""
    rule=early.get('selection_rule','legacy_min_delta')
    if rule not in ('legacy_min_delta','strict_best'):
        raise ValueError('early_stopping.selection_rule must be strict_best or legacy_min_delta')
    return rule


def _strict_history_state(history,early):
    """Independently reconstruct best selection and the patience anchor."""
    maximize=early['mode']=='max'
    initial=-math.inf if maximize else math.inf
    best=anchor=initial;best_epoch=anchor_epoch=bad=0
    metric=early['metric']
    for row in history:
        value=row.get(metric)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Strict selection history requires every finite validation metric')
        if (value>best if maximize else value<best):
            best=float(value);best_epoch=row['epoch']
        if (value>anchor+early['min_delta'] if maximize else value<anchor-early['min_delta']):
            anchor=float(value);anchor_epoch=row['epoch'];bad=0
        else:bad+=1
    return {'best_score':best,'best_epoch':best_epoch,'patience_anchor':anchor,
            'patience_epoch':anchor_epoch,'bad_epochs':bad}


def _differences(current, saved, prefix=''):
    if isinstance(current, dict) and isinstance(saved, dict):
        result=[]
        for key in sorted(set(current)|set(saved)):
            location=f'{prefix}.{key}' if prefix else str(key)
            if key not in current or key not in saved:
                result.append(location)
            else:
                result.extend(_differences(current[key],saved[key],location))
        return result
    return [] if current==saved else [prefix]


def validate_resume_config(cfg, saved):
    def semantic(value):
        value=copy.deepcopy(value)
        value.pop('logging',None)
        value.pop('environment',None)
        value['training']['checkpoint'].pop('resume',None)
        return value
    changes=_differences(semantic(cfg),semantic(saved))
    if changes:
        raise ValueError('Resume configuration differs at: '+', '.join(changes))


def environment_identity(device,cfg=None):
    logging.info('Recording package/build/source identity for epoch-boundary resume')
    versions={'python':sys.version.split()[0],'platform':platform.platform(),
              'torch_build':str(torch.__version__),'torch_cuda':str(torch.version.cuda),
              'device':str(device),'cpu_threads':torch.get_num_threads(),
              'cpu_affinity_capacity':available_cpus()}
    # Include processor/serialization dependencies: identical manifests do not
    # guarantee identical tensors after a Pillow or tokenizer library upgrade.
    for name in ('numpy','pandas','scikit-learn','transformers','PyYAML','tqdm',
                 'Pillow','tokenizers','sentencepiece','safetensors',
                 'huggingface-hub','protobuf','accelerate','pyarrow','packaging'):
        versions[name]=importlib.metadata.version(name)
    if device.type=='cuda':
        versions['gpu']=torch.cuda.get_device_name(device)
        versions['capability']=str(torch.cuda.get_device_capability(device))
        if cfg is not None and 'diverge' in cfg:
            executable=shutil.which('nvidia-smi')
            driver={'status':'unavailable','reason':'nvidia-smi not on PATH'}
            if executable is not None:
                try:
                    result=subprocess.run([executable,'--query-gpu=driver_version','--format=csv,noheader'],
                        capture_output=True,text=True,check=True,timeout=cfg['environment']['driver_query_timeout_seconds'])
                    driver={'status':'recorded','scope':'host_nvidia_smi_unique_driver_versions',
                            'versions':sorted(set(line.strip() for line in result.stdout.splitlines() if line.strip()))}
                    if not driver['versions']:raise ValueError('nvidia-smi returned no driver versions')
                except (OSError,subprocess.SubprocessError) as error:
                    driver={'status':'unavailable','reason':str(error)}
            if driver['status']=='unavailable':logging.warning('GPU driver metadata unavailable: %s',driver['reason'])
            versions['nvidia_driver']=driver
    versions['source_sha256']=source_identity()
    return versions


def source_identity():
    """Identity of executable research code, shared by resume and suite guards."""
    digest=hashlib.sha256()
    files=sorted((ROOT/'src'/'bmrga').rglob('*.py'))+sorted((ROOT/'scripts').glob('*.py'))+[ROOT/'requirements.txt']
    for path in files:
        relative=str(path.relative_to(ROOT)).replace('\\','/').encode('utf8')
        digest.update(len(relative).to_bytes(8,'big')+relative)
        contents=path.read_bytes()
        digest.update(len(contents).to_bytes(8,'big')+contents)
    return digest.hexdigest()


def dataset_identities(train_loader, validation_loader, cfg):
    identities={}
    for split,loader in (('train',train_loader),('validation',validation_loader)):
        rows=getattr(loader.dataset,'rows',None)
        if not isinstance(rows,list) or not rows:
            raise ValueError('Reproducible training requires nonempty normalized dataset.rows')
        digest=hashlib.sha256()
        for row in progress(rows,cfg,desc=f'Fingerprint {split} records/images',unit='row'):
            metadata=json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')
            digest.update(len(metadata).to_bytes(8,'big')+metadata)
            digest.update(fingerprint(row).encode('ascii'))
        identities[split]={'records':len(rows),'sha256':digest.hexdigest()}
    return identities


def capture_rng():
    return {'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),
            'rng_torch':torch.get_rng_state(),
            'rng_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(checkpoint):
    random.setstate(checkpoint['rng_python'])
    np.random.set_state(checkpoint['rng_numpy'])
    torch.set_rng_state(checkpoint['rng_torch'].cpu())
    if checkpoint['rng_cuda'] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError('Checkpoint CUDA RNG cannot be restored without CUDA')
        if len(checkpoint['rng_cuda'])!=torch.cuda.device_count():
            raise ValueError('Visible CUDA device count differs from checkpoint RNG state')
        torch.cuda.set_rng_state_all([value.cpu() for value in checkpoint['rng_cuda']])


def validate_resolved_batching(cfg,plan):
    if not isinstance(plan,dict) or not {'train','validation','resolved_precision'}.issubset(plan):
        raise ValueError('Automatic batching requires a complete saved batch plan')
    training=cfg['training']
    for name,key in (('train','batch_size'),('validation','eval_batch_size')):
        batch=plan[name].get('batch_size')
        if type(batch) is not int or batch<1:
            raise ValueError('Saved batch plan requires positive integer microbatches')
        if training[key]!='auto' and batch!=training[key]:
            raise ValueError('Saved batch size differs from configured numeric batch size')
    count=plan['train'].get('accumulation_steps')
    if type(count) is not int or count<1:
        raise ValueError('Saved accumulation count must be a positive integer')
    if training['batch_size']=='auto' or training['accumulation_steps']=='auto':
        if plan['train']['batch_size']*count!=training['effective_batch_size']:
            raise ValueError('Saved auto plan changed the effective optimizer batch size')
    elif count!=training['accumulation_steps']:
        raise ValueError('Saved accumulation count differs from configuration')
    if plan['resolved_precision'] not in ('fp32','fp16','bf16'):
        raise ValueError('Invalid resolved precision in saved batch plan')


def checkpoint_payload(model,optimizer,scheduler,scaler,epoch,state,cfg,history,
                       total_steps,data_fingerprints,versions,*,resolved_batching=None):
    payload={'format_version':FORMAT_VERSION,'model':model.state_dict(),
             'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
             'scaler':scaler.state_dict(),'epoch':epoch,'config':copy.deepcopy(cfg),
             'threshold':float(state['threshold']),'threshold_source':'validation',
             'best_threshold':float(state['best_threshold']),'best_epoch':int(state['best_epoch']),
             'best_score':float(state['best_score']),'bad_epochs':int(state['bad_epochs']),
             'early_stopped':bool(state['early_stopped']),
             'optimizer_steps':int(state['optimizer_steps']),'total_steps':int(total_steps),
             'history':copy.deepcopy(history),'data_fingerprints':copy.deepcopy(data_fingerprints),
             'versions':copy.deepcopy(versions),'loader_seed_policy':'sha256(seed,epoch,role)',
             **capture_rng()}
    if cfg['geometry'].get('objective')=='discriminative_utility':
        payload.update(scheduler_updates=int(state['scheduler_updates']),car_optimizer_steps=int(state['car_optimizer_steps']))
    if selection_rule(cfg['training']['early_stopping'])=='strict_best':
        payload['selection_rule']='strict_best'
        # Actual training supplies these fields. Serialization-only callers may
        # omit them; validate_resume still reconstructs the authoritative history.
        anchor_state=state
        metric=cfg['training']['early_stopping']['metric']
        if 'patience_anchor' not in state and history and all(metric in row for row in history):
            anchor_state=_strict_history_state(history,cfg['training']['early_stopping'])
        payload['patience_anchor']=float(anchor_state.get('patience_anchor',state['best_score']))
        payload['patience_epoch']=int(anchor_state.get('patience_epoch',epoch-state['bad_epochs']))
    calibration=getattr(getattr(model,'geometry',None),'validation_calibration',None)
    if calibration is not None:
        if not isinstance(calibration,dict):raise ValueError('Validation calibration evidence must be a mapping')
        payload['validation_calibration']=copy.deepcopy(calibration)
    matching=getattr(getattr(model,'geometry',None),'training_matching',None)
    if matching is not None:
        from .displacement import validate_training_matching
        validate_training_matching(matching,model,epoch)
        payload['training_matching']=copy.deepcopy(matching)
    if resolved_batching is not None:
        validate_resolved_batching(cfg,resolved_batching)
        payload['resolved_batching']=copy.deepcopy(resolved_batching)
    if not math.isfinite(payload['best_score']):
        raise FloatingPointError('Refusing a checkpoint without a finite validation selection score')
    return payload


def validate_checkpoint_finiteness(checkpoint):
    """Reject corrupt numerical state before a resumed model can be accepted.

    Floating tensors are reduced on their own device; the successful path reads
    one Boolean per device rather than synchronizing once per parameter. Integer
    RNG/counter tensors cannot represent NaN/Inf and need no numerical scan.
    Disabled GradScaler's empty state is a valid state, not an omission.
    """
    logging.info('Validating checkpoint model, optimizer, scheduler, scaler and history numerical state')
    valid={};tensors=[]
    def visit(value,path):
        if isinstance(value,torch.Tensor):
            if value.is_floating_point() or value.is_complex():
                finite=torch.isfinite(value.detach()).all()
                valid[value.device]=finite if value.device not in valid else valid[value.device]&finite
                tensors.append((path,value))
        elif isinstance(value,np.ndarray):
            if value.dtype.kind in 'fc' and not np.isfinite(value).all():
                raise ValueError(f'Nonfinite checkpoint array at {path}')
        elif isinstance(value,Real) and not isinstance(value,(int,np.integer)):
            if not math.isfinite(value):raise ValueError(f'Nonfinite checkpoint scalar at {path}')
        elif isinstance(value,dict):
            for key,item in value.items():visit(item,f'{path}.{key}')
        elif isinstance(value,(tuple,list)):
            for index,item in enumerate(value):visit(item,f'{path}[{index}]')
    for field in ('model','optimizer','scheduler','scaler','history'):
        visit(checkpoint[field],field)
    if 'car_selection' in checkpoint:visit(checkpoint['car_selection'],'car_selection')
    for device,finite in valid.items():
        if not bool(finite):
            bad=next(path for path,value in tensors if value.device==device and not bool(torch.isfinite(value.detach()).all()))
            raise ValueError(f'Nonfinite checkpoint tensor at {bad}')


def validate_resume(checkpoint,cfg,data_fingerprints,total_steps,versions):
    if not isinstance(checkpoint,dict):raise ValueError('Checkpoint must be a complete mapping')
    required={'format_version','model','optimizer','scheduler','scaler','epoch','config',
              'threshold','threshold_source','best_threshold','best_epoch','best_score',
              'bad_epochs','early_stopped','optimizer_steps','total_steps','history',
              'data_fingerprints','versions','rng_python','rng_numpy','rng_torch','rng_cuda',
              'loader_seed_policy'}
    missing=required-set(checkpoint)
    if missing or checkpoint.get('format_version')!=FORMAT_VERSION:
        raise ValueError(f'Unsupported/incomplete checkpoint format; missing={sorted(missing)}. Explicit migration or a new run is required.')
    for field in ('model','optimizer','scheduler','scaler','config','versions','data_fingerprints'):
        if not isinstance(checkpoint[field],dict):raise ValueError(f'Checkpoint {field} must be a mapping')
    validate_checkpoint_finiteness(checkpoint)
    validate_resume_config(cfg,checkpoint['config'])
    if any(cfg['training'][key]=='auto' for key in ('batch_size','eval_batch_size','accumulation_steps')):
        validate_resolved_batching(cfg,checkpoint.get('resolved_batching'))
    if checkpoint['total_steps']!=total_steps:
        raise ValueError('Scheduler horizon differs; preserve planned epochs, loader length and accumulation')
    if checkpoint['data_fingerprints']!=data_fingerprints:
        raise ValueError('Train/validation records or image bytes differ from the checkpoint')
    if checkpoint['versions']!=versions:
        changes=_differences(versions,checkpoint['versions'])
        raise ValueError('Runtime/source identity differs at: '+', '.join(changes))
    if checkpoint['loader_seed_policy']!='sha256(seed,epoch,role)':
        raise ValueError('Unknown checkpoint loader seed policy')
    epoch=checkpoint['epoch']
    if type(epoch) is not int or not 1<=epoch<=cfg['training']['epochs']:
        raise ValueError('Checkpoint completed epoch is outside the configured horizon')
    history=checkpoint['history']
    if not isinstance(history,list) or [row.get('epoch') for row in history]!=list(range(1,epoch+1)):
        raise ValueError('Checkpoint history must contain every completed epoch exactly once')
    if checkpoint['threshold_source']!='validation':
        raise ValueError('Checkpoint threshold must originate from validation')
    for key in ('threshold','best_threshold'):
        value=checkpoint[key]
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError(f'Invalid checkpoint {key}')
    if history[-1].get('threshold')!=checkpoint['threshold']:
        raise ValueError('Current checkpoint threshold does not match its epoch history')
    if ('diverge' in cfg and cfg['training']['curriculum']['stage']=='evidence' and
            cfg['model'].get('fusion_mode','bmrga')=='bmrga' and
            cfg['model']['geometry_mode'] not in ('static','no_car','jde_only','entropy_reliability')):
        selected=checkpoint.get('car_selection')
        if not isinstance(selected,dict) or any('validation_car_brier' not in row for row in history):
            raise ValueError('Evidence checkpoint lacks independent CAR selection history')
        expected=min(history,key=lambda row:row['validation_car_brier'])
        if selected.get('epoch')!=expected['epoch'] or selected.get('score')!=expected['validation_car_brier']:
            raise ValueError('CAR checkpoint selection differs from minimum validation Brier history')
    best_epoch=checkpoint['best_epoch']
    if type(best_epoch) is not int or not 1<=best_epoch<=epoch:
        raise ValueError('Invalid best checkpoint epoch')
    metric=cfg['training']['early_stopping']['metric']
    best_value=history[best_epoch-1].get(metric)
    if best_value!=checkpoint['best_score'] or history[best_epoch-1].get('threshold')!=checkpoint['best_threshold']:
        raise ValueError('Best-selection state does not match authoritative history')
    if type(checkpoint['bad_epochs']) is not int or checkpoint['bad_epochs']<0:
        raise ValueError('Invalid early-stopping counter')
    rule=selection_rule(cfg['training']['early_stopping'])
    if checkpoint.get('selection_rule','legacy_min_delta')!=rule:
        raise ValueError('Checkpoint selection semantics differ from the saved configuration')
    if rule=='strict_best':
        if not {'patience_anchor','patience_epoch'}.issubset(checkpoint):
            raise ValueError('Strict selection checkpoint lacks its independent patience anchor')
        expected=_strict_history_state(history,cfg['training']['early_stopping'])
        if any(checkpoint.get(key)!=value for key,value in expected.items()):
            raise ValueError('Strict-best/patience state differs from authoritative validation history')
    elif checkpoint['bad_epochs']!=epoch-best_epoch:
        raise ValueError('Early-stopping counter differs from completed epochs since best selection')
    expected_stop=cfg['training']['early_stopping']['enabled'] and checkpoint['bad_epochs']>=cfg['training']['early_stopping']['patience']
    if checkpoint['early_stopped']!=expected_stop:
        raise ValueError('Early-stopping flag and patience counter disagree')
    steps=checkpoint['optimizer_steps']
    if type(steps) is not int or not 1<=steps<=total_steps or history[-1].get('optimizer_steps')!=steps:
        raise ValueError('Optimizer update count differs from authoritative history')
    scheduled=steps
    if cfg['geometry'].get('objective')=='discriminative_utility':
        scheduled=checkpoint.get('scheduler_updates')
        calibration=checkpoint.get('car_optimizer_steps')
        if (type(scheduled) is not int or type(calibration) is not int or scheduled<1 or calibration<0 or
                scheduled+calibration!=steps or history[-1].get('scheduler_updates')!=scheduled or
                history[-1].get('car_optimizer_steps_total')!=calibration or
                scheduled>checkpoint['versions'].get('scheduler_total_steps',0)):
            raise ValueError('Main/CAR optimizer counters or main-only scheduler horizon differ from history')
    if checkpoint['scheduler'].get('last_epoch')!=scheduled:
        raise ValueError('Scheduler and optimizer update counters disagree')

def _retained_path(dest,cfg,key,suffix):
    value=cfg['training'].get(key)
    if value is None:return None
    if (not isinstance(value,str) or Path(value).name!=value or not value or
            any(char in value for char in ('/','\\',':')) or Path(value).suffix.lower()!=suffix):
        raise ValueError(f'training.{key} must be a confined {suffix} filename')
    path=dest/value
    if path.is_symlink():raise ValueError('Retained training evidence cannot be a symlink')
    return path


def _hash_artifact(path,cfg):
    checksum=hashlib.sha256()
    with path.open('rb') as handle,progress(None,cfg,total=path.stat().st_size,
            desc=f'Hash {path.name} for retained evidence',unit='B',unit_scale=True) as bar:
        for block in iter(lambda:handle.read(cfg['evaluation']['hash_chunk_bytes']),b''):
            checksum.update(block);bar.update(len(block))
    return checksum.hexdigest()


def _validation_prediction_rows(true,proba,ids,source,cfg,epoch,threshold,score,*,captured=None):
    """Store the selected validation decisions, never test predictions."""
    classes=cfg['model']['num_classes'];true=np.asarray(true);proba=np.asarray(proba,dtype=np.float64)
    if (true.shape!=(len(ids),) or proba.shape!=(len(ids),classes) or not ids or
            len(set(ids))!=len(ids) or true.dtype.kind not in 'iu' or
            (true<0).any() or (true>=classes).any() or
            not np.isfinite(proba).all() or (proba<0).any() or (proba>1).any() or
            not np.allclose(proba.sum(1),1.,rtol=1e-5,atol=1e-7)):
        raise ValueError('Retained validation predictions must be nonempty, finite and paired')
    indexed={str(row['id']):row for row in source}
    if len(indexed)!=len(source) or set(ids)!=set(indexed):
        raise ValueError('Validation predictions changed normalized manifest identities')
    predicted=(proba[:,1]>=threshold).astype(np.int64) if classes==2 else proba.argmax(1)
    capture=None if captured is None else {row['id']:row for row in captured}
    if capture is not None and (len(capture)!=len(captured) or set(capture)!=set(ids)):
        raise ValueError('Captured validation diagnostics changed sample membership')
    rows=[]
    for index,sample in enumerate(ids):
        if int(true[index])!=indexed[sample]['label']:
            raise ValueError('Validation prediction target differs from normalized source')
        row={'run_id':cfg['project']['run_name'],'dataset':cfg['data']['dataset'],
             'data_protocol':cfg['data'].get('split_protocol','official'),'seed':cfg['project']['seed'],
             'split':'validation','sample_id':sample,'id':sample,'target':int(true[index]),
             'prediction':int(predicted[index]),'decision_threshold':float(threshold),
             'threshold':float(threshold),'decision_rule':'binary_threshold' if classes==2 else 'argmax',
             'threshold_source':'validation','checkpoint_epoch':epoch,'selection_score':float(score),
             'selection_metric':cfg['training']['early_stopping']['metric'],
             'group_pair_sha256':fingerprint(indexed[sample]),
             'label_mapping':json.dumps(dict(enumerate(cfg['data']['labels'])),sort_keys=True)}
        row.update({f'prob_{label}':float(proba[index,label]) for label in range(classes)})
        if capture is not None:
            extra=capture[sample]
            if (extra.get('target')!=row['target'] or extra.get('group_pair_sha256')!=row['group_pair_sha256'] or
                    any(extra.get(f'prob_{label}')!=row[f'prob_{label}'] for label in range(classes))):
                raise ValueError('Captured validation diagnostics differ from selected predictions or source pairs')
            row.update({key:extra.get(key) for key in ('text_displacement','vision_displacement')})
        rows.append(row)
    return rows


def _write_training_history(dest,cfg,history):
    path=_retained_path(dest,cfg,'history_file','.json')
    if path is None:return
    if not isinstance(history,list) or not history or [row.get('epoch') for row in history]!=list(range(1,len(history)+1)):
        raise ValueError('Retained training history requires consecutive completed epochs')
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf8'))
        old=previous.get('history') if isinstance(previous,dict) else None
        identity={'run_id':cfg['project']['run_name'],'dataset':cfg['data']['dataset'],'seed':cfg['project']['seed'],
                  'selection_rule':selection_rule(cfg['training']['early_stopping'])}
        if (not isinstance(old,list) or old!=history[:len(old)] or
                any(previous.get(key)!=value for key,value in identity.items())):
            raise ValueError('Retained training history conflicts with the authoritative checkpoint')
    document={'format_version':1,'run_id':cfg['project']['run_name'],'dataset':cfg['data']['dataset'],
        'seed':cfg['project']['seed'],'selection_rule':selection_rule(cfg['training']['early_stopping']),
        'history':history}
    logging.info('Saving retained training history through epoch %d: %s',len(history),path)
    with _atomic_file(path) as handle:json.dump(_plain(document),handle,ensure_ascii=False,allow_nan=False,indent=2)


def _write_validation_evidence(dest,cfg,best):
    path=_retained_path(dest,cfg,'validation_predictions_file','.csv')
    if path is None:return
    rows=best.get('validation_predictions')
    if not isinstance(rows,list) or not rows:
        raise ValueError('Selected checkpoint lacks retained validation predictions; cannot fabricate them')
    checkpoint=dest/'best.pt'
    checksum=_hash_artifact(checkpoint,cfg)
    config_checksum=hashlib.sha256(json.dumps(best['config'],sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()
    manifest_path=path.with_suffix('.manifest.yaml')
    if manifest_path.is_symlink():raise ValueError('Validation evidence manifest cannot be a symlink')
    if manifest_path.exists():
        import yaml
        manifest=yaml.safe_load(manifest_path.read_text(encoding='utf8'))
        if not isinstance(manifest,dict):raise ValueError('Validation evidence manifest must be a mapping')
        if manifest.get('checkpoint_sha256')==checksum:
            expected={'checkpoint_epoch':best['epoch'],'selected_threshold':best['threshold'],
                'selection_score':best['best_score'],'selection_metric':cfg['training']['early_stopping']['metric'],
                'run_id':cfg['project']['run_name'],'dataset':cfg['data']['dataset'],'seed':cfg['project']['seed'],
                'data_fingerprints':best['data_fingerprints'],'threshold_source':'validation',
                'status':'complete','split':'validation','samples':len(rows),'predictions_file':path.name,
                'config_sha256':config_checksum,'source_sha256':best['versions'].get('source_sha256'),
                'decision_rule':'binary_threshold' if cfg['model']['num_classes']==2 else 'argmax',
                'validation_calibration':best.get('validation_calibration')}
            if any(manifest.get(key)!=value for key,value in expected.items()):
                raise ValueError('Retained validation provenance differs from the selected checkpoint')
            if manifest.get('selected_config',best['config'])!=best['config']:
                raise ValueError('Retained selected configuration differs from best.pt')
            if not path.is_file() or _hash_artifact(path,cfg)!=manifest.get('predictions_sha256'):
                raise ValueError('Retained validation predictions changed after publication')
            with path.open(encoding='utf8',newline='') as handle:stored=list(csv.DictReader(handle))
            expected_rows=[{key:'' if value is None else str(value) for key,value in dict(row,checkpoint_sha256=checksum).items()} for row in rows]
            if stored!=expected_rows:
                raise ValueError('Retained validation decisions differ from checkpoint-bound predictions')
            if 'selected_config' not in manifest:
                # Enrich old, already-verified provenance from the authoritative
                # best payload without changing predictions or their checksum.
                manifest['selected_config']=copy.deepcopy(best['config'])
                dump_yaml(manifest_path,manifest)
            return
        if type(manifest.get('checkpoint_epoch')) is not int or manifest['checkpoint_epoch']>=best['epoch']:
            raise ValueError('Retained validation evidence belongs to an incompatible selected checkpoint')
        if not path.is_file() or _hash_artifact(path,cfg)!=manifest.get('predictions_sha256'):
            raise ValueError('Older validation evidence changed; refusing recovery over it')
        logging.info('Advancing retained validation evidence from epoch %d to %d',manifest['checkpoint_epoch'],best['epoch'])
    elif path.exists():
        logging.warning('Recovering incomplete validation evidence from authoritative best.pt')
    records=[{**row,'checkpoint_sha256':checksum} for row in rows]
    write_csv(path,progress(records,cfg,desc='Retain best validation predictions',unit='sample'))
    identity={'format_version':1,'status':'complete','split':'validation',
        'checkpoint_sha256':checksum,'checkpoint_epoch':best['epoch'],'selected_threshold':best['threshold'],
        'threshold_source':'validation','selection_metric':cfg['training']['early_stopping']['metric'],
        'selection_score':best['best_score'],'run_id':cfg['project']['run_name'],
        'dataset':cfg['data']['dataset'],'seed':cfg['project']['seed'],
        'decision_rule':'binary_threshold' if cfg['model']['num_classes']==2 else 'argmax',
        'predictions_file':path.name,'predictions_sha256':_hash_artifact(path,cfg),'samples':len(records),
        'data_fingerprints':best['data_fingerprints'],'source_sha256':best['versions'].get('source_sha256'),
        'config_sha256':config_checksum,'selected_config':copy.deepcopy(best['config'])}
    if 'validation_calibration' in best:identity['validation_calibration']=best['validation_calibration']
    dump_yaml(manifest_path,identity)
    logging.info('Retained validation evidence bound to best.pt: %s',path)
