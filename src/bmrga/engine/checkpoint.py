"""Epoch-boundary checkpoint identity, history and RNG protocol.

Only normalized training/validation records are fingerprinted here. This module
never opens a test split. Checkpoints are trusted project artifacts, not inputs
from untrusted sources.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import logging
import math
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch

from ..data.schema import fingerprint
from ..utils.config import ROOT,available_cpus
from ..utils.runtime import progress

FORMAT_VERSION = 2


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


def environment_identity(device):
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
    digest=hashlib.sha256()
    files=sorted((ROOT/'src'/'bmrga').rglob('*.py'))+sorted((ROOT/'scripts').glob('*.py'))+[ROOT/'requirements.txt']
    for path in files:
        relative=str(path.relative_to(ROOT)).replace('\\','/').encode('utf8')
        digest.update(len(relative).to_bytes(8,'big')+relative)
        contents=path.read_bytes()
        digest.update(len(contents).to_bytes(8,'big')+contents)
    versions['source_sha256']=digest.hexdigest()
    return versions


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
    if resolved_batching is not None:
        validate_resolved_batching(cfg,resolved_batching)
        payload['resolved_batching']=copy.deepcopy(resolved_batching)
    if not math.isfinite(payload['best_score']):
        raise FloatingPointError('Refusing a checkpoint without a finite validation selection score')
    return payload


def validate_resume(checkpoint,cfg,data_fingerprints,total_steps,versions):
    required={'format_version','model','optimizer','scheduler','scaler','epoch','config',
              'threshold','threshold_source','best_threshold','best_epoch','best_score',
              'bad_epochs','early_stopped','optimizer_steps','total_steps','history',
              'data_fingerprints','versions','rng_python','rng_numpy','rng_torch','rng_cuda',
              'loader_seed_policy'}
    missing=required-set(checkpoint)
    if missing or checkpoint.get('format_version')!=FORMAT_VERSION:
        raise ValueError(f'Unsupported/incomplete checkpoint format; missing={sorted(missing)}. Explicit migration or a new run is required.')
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
    best_epoch=checkpoint['best_epoch']
    if type(best_epoch) is not int or not 1<=best_epoch<=epoch:
        raise ValueError('Invalid best checkpoint epoch')
    metric=cfg['training']['early_stopping']['metric']
    best_value=history[best_epoch-1].get(metric)
    if best_value!=checkpoint['best_score'] or history[best_epoch-1].get('threshold')!=checkpoint['best_threshold']:
        raise ValueError('Best-selection state does not match authoritative history')
    if type(checkpoint['bad_epochs']) is not int or checkpoint['bad_epochs']<0:
        raise ValueError('Invalid early-stopping counter')
    if checkpoint['bad_epochs']!=epoch-best_epoch:
        raise ValueError('Early-stopping counter differs from completed epochs since best selection')
    expected_stop=cfg['training']['early_stopping']['enabled'] and checkpoint['bad_epochs']>=cfg['training']['early_stopping']['patience']
    if checkpoint['early_stopped']!=expected_stop:
        raise ValueError('Early-stopping flag and patience counter disagree')
    steps=checkpoint['optimizer_steps']
    if type(steps) is not int or not 1<=steps<=total_steps or history[-1].get('optimizer_steps')!=steps:
        raise ValueError('Optimizer update count differs from authoritative history')
    if checkpoint['scheduler'].get('last_epoch')!=steps:
        raise ValueError('Scheduler and optimizer update counters disagree')
