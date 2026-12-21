"""Atomic, strictly versioned resumable states and assembled-snapshot proofs."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import torch

from diverge.core.rng import capture_rng, restore_rng
CHECKPOINT_VERSION = 2
from diverge.core.provenance import source_manifest, require_source, verify_files, numerical_environment
from diverge.records import file_hash, write_json, sealed, read_sealed


def main_snapshot(model):
    auxiliary={id(p) for values in model.auxiliary_parameters().values() for p in values}
    h=hashlib.sha256()
    for name,param in model.named_parameters():
        if id(param) in auxiliary:continue
        payload=param.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
        h.update(name.encode());h.update(len(payload).to_bytes(8,'big'));h.update(payload)
    return h.hexdigest()


def save(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    print('Save atomic DIVERGE checkpoint: '+str(path),flush=True)
    temporary=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix='.'+path.name,suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name);torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        print(f'DIVERGE checkpoint saved: {path.name} | bytes={path.stat().st_size}',flush=True)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def state(model,optimizer,scheduler,scaler,aux_optimizers,*,binding,stage,epoch,history,early,threshold,auxiliary,updates):
    return {'format_version':CHECKPOINT_VERSION,'mechanism':'diverge','binding':binding,
        'execution_source_sha256':source_manifest()['training_sha256' if binding.get('source_scope')=='training' else 'numerical_sha256'],
        'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
        'scaler':scaler.state_dict(),'aux_optimizers':{k:v.state_dict() for k,v in aux_optimizers.items()},
        'stage':stage,'epoch':epoch,'history':history,'early_stopping':early,'threshold':threshold,
        'rng':capture_rng(),'auxiliary':auxiliary,'optimizer_updates':updates,
        'main_snapshot_sha256':main_snapshot(model),'resumable':True}


def inspect(path,binding):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if (saved.get('format_version')!=CHECKPOINT_VERSION or saved.get('mechanism')!='diverge' or
            saved.get('binding')!=binding or saved.get('resumable') is not True):
        raise ValueError('Checkpoint DIVERGE version/source/config/data/role/recipe binding mismatch')
    current=source_manifest()
    if binding.get('source_scope')=='training':current={**current,'numerical_sha256':current['training_sha256'],'files':current['training_files']}
    require_source(saved['binding']['numerical_sha256'],current)
    require_source(saved.get('execution_source_sha256',saved['binding']['numerical_sha256']),current)
    if 'numerical_environment' in saved['binding'] and saved['binding']['numerical_environment']!=numerical_environment():
        raise ValueError('Numerical package versions differ from this checkpoint')
    if any(not torch.isfinite(v).all() for v in saved['model'].values() if isinstance(v,torch.Tensor) and v.is_floating_point()):
        raise FloatingPointError('Nonfinite DIVERGE checkpoint weights')
    return saved


def load(path,model,binding,*,optimizer=None,scheduler=None,scaler=None,aux_optimizers=None,resume=False,payload=None):
    saved=inspect(path,binding) if payload is None else payload
    if saved.get('binding')!=binding or saved.get('format_version')!=CHECKPOINT_VERSION or saved.get('mechanism')!='diverge':
        raise ValueError('Checkpoint payload was not validated for this experiment')
    model.configure_stage(saved['stage']);model.load_state_dict(saved['model'],strict=True)
    if main_snapshot(model)!=saved['main_snapshot_sha256']:raise ValueError('Assembled base/local snapshot checksum differs')
    if saved['auxiliary'] is not None and saved['auxiliary']['main_snapshot_sha256']!=saved['main_snapshot_sha256']:
        raise ValueError('Calibration/utility heads belong to a different base/local snapshot')
    if resume:
        if optimizer is None or scheduler is None or scaler is None:raise ValueError('A model-only load is not an optimizer resume')
        optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        for name,opt in (aux_optimizers or {}).items():opt.load_state_dict(saved['aux_optimizers'][name])
        restore_rng(saved['rng'])
    return saved


def completion(root,binding,files,**metadata):
    inventory={str(Path(p).relative_to(root).as_posix()):file_hash(Path(p)) for p in files}
    record=sealed({'schema_version':2,'mechanism':'diverge','binding':binding,
                   'status':'complete','files':inventory,**metadata})
    write_json(root/'completion.json',record)
    return record


def verified_completion(root,binding):
    path=Path(root)/'completion.json'
    if not path.is_file():return None
    record=read_sealed(path)
    if record['binding']!=binding or record.get('mechanism')!='diverge' or record.get('status')!='complete':
        raise ValueError('Completed DIVERGE result belongs to another experiment')
    verify_files(Path(root),record['files'])
    return record
