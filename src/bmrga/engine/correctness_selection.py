"""Independent CAR selection with a model-only, explicitly composed handoff.

JDE keeps validation Macro-F1 selection. CAR minimizes mean validation Brier
while the evidence-stage base is fixed. The composed weights are never written
into a resumable optimizer checkpoint from another epoch.
"""
from __future__ import annotations
import hashlib
import torch

from ..utils.io import save_torch
from .checkpoint import source_identity


def update_selection(previous,model,stats,epoch):
    score=stats['validation_car_brier']
    if previous is not None and score>=previous['score']:return previous
    return {'epoch':epoch,'score':score,'metric':'mean_modality_brier','selection_split':'validation',
            'text_brier':stats['validation_car_text_brier'],'vision_brier':stats['validation_car_vision_brier'],
            'state_dict':{name:value.detach().cpu().clone() for name,value in model.geometry.heads.correctness.state_dict().items()}}


def write_handoff(path,best,last,checkpoint_sha256):
    selected=last.get('car_selection')
    if selected is None:raise ValueError('Evidence CAR selection evidence is missing')
    if best['config']['training']['curriculum']['stage']!='evidence':raise ValueError('CAR composition requires fixed-base evidence stage')
    # Both complete checkpoints are independently validated by curriculum before
    # this function; the initialization binds the same frozen base.
    from .checkpoint import validate_resume_config
    validate_resume_config(best['config'],last['config'])
    if best['data_fingerprints']!=last['data_fingerprints']:
        raise ValueError('CAR/JDE composition does not share one evidence-stage protocol')
    for name,value in best['model'].items():
        if not name.startswith('geometry.heads.') and not torch.equal(value,last['model'][name]):
            raise ValueError('CAR selection composition detected an updated base during the frozen evidence stage')
    artifact={'kind':'model_only_car_handoff','source_sha256':source_identity(),
        'jde_checkpoint_sha256':checkpoint_sha256,'base_checkpoint_sha256':best['config']['training']['curriculum']['initialization_sha256'],
        'selection':selected,'optimizer_state':None,'resumable':False}
    save_torch(path,artifact)
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'source_sha256':artifact['source_sha256'],'jde_checkpoint_sha256':checkpoint_sha256,
            'car_epoch':selected['epoch'],'car_validation_brier':selected['score']}


def load_handoff(model,binding,parent_checkpoint_sha256):
    from pathlib import Path
    path=Path(binding['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=binding['sha256']:raise ValueError('CAR handoff bytes changed')
    artifact=torch.load(path,map_location='cpu',weights_only=False)
    if (artifact.get('kind')!='model_only_car_handoff' or artifact.get('resumable') is not False or
        artifact['source_sha256']!=source_identity() or artifact['jde_checkpoint_sha256']!=parent_checkpoint_sha256 or
        binding['jde_checkpoint_sha256']!=parent_checkpoint_sha256):
        raise ValueError('CAR handoff source/parent/selection provenance differs')
    model.geometry.heads.correctness.load_state_dict(artifact['selection']['state_dict'],strict=True)
    if any(not torch.isfinite(value).all() for value in artifact['selection']['state_dict'].values()):
        raise ValueError('Nonfinite CAR handoff weights')
