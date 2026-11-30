"""Resumable base -> held-out CAR/JDE -> controlled joint training.

Every stage is a real run of the common engine, with a fresh stage optimizer.
Epoch-boundary resume is exact within a stage. Stage handoffs load model weights
only and record the source checkpoint hash; they are deliberately not resumes.
"""
from __future__ import annotations
import copy
import gc
import hashlib
import json
import logging
from pathlib import Path
import torch
import yaml

from ..utils.config import output_dir, path_of
from ..utils.io import dump_yaml
from .checkpoint import _hash_artifact, validate_checkpoint_finiteness, environment_identity,validate_resume


def config_digest(cfg):
    value=copy.deepcopy(cfg)
    value['training']['checkpoint']['resume']=False
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()


def initialize_stage(model,cfg,fingerprints,versions):
    from .runner import _safe_load
    settings=cfg['training']['curriculum']
    path=path_of(settings['initialization_checkpoint'])
    if _hash_artifact(path,cfg)!=settings['initialization_sha256']:
        raise ValueError('Stage initialization checkpoint bytes changed')
    saved=_safe_load(path)
    validate_checkpoint_finiteness(saved)
    previous=saved['config']
    validate_resume(saved,previous,saved['data_fingerprints'],saved['total_steps'],saved['versions'])
    order={'evidence':'base','joint':'evidence'}
    if previous['training']['curriculum']['stage']!=order.get(settings['stage']):
        raise ValueError('Stage handoff is not base -> evidence -> joint')
    if (previous['model']!=cfg['model'] or previous['geometry']!=cfg['geometry'] or
            previous['data']!=cfg['data'] or previous['project']['seed']!=cfg['project']['seed'] or
            saved['data_fingerprints']!=fingerprints or saved['versions']['source_sha256']!=versions['source_sha256'] or
            saved['epoch']!=saved['best_epoch']):
        raise ValueError('Stage handoff model/data/seed/source/validation selection differs')
    for key in ('calibration_fraction','partition_seed','partition_file','stages','losses','displacement_reference_run','correctness_schedule'):
        if previous['training']['curriculum'][key]!=settings[key]:raise ValueError(f'Stage handoff differs at curriculum.{key}')
    for key in ('threshold','class_weights','precision','auxiliary_losses'):
        if previous['training'][key]!=cfg['training'][key]:raise ValueError(f'Stage handoff differs at training.{key}')
    for key in ('variant','protocol_sha256','mechanism_version'):
        if previous['project'].get(key)!=cfg['project'].get(key):raise ValueError(f'Stage handoff differs at project.{key}')
    model.load_state_dict(saved['model'],strict=True)
    if cfg['training'].get('car_handoff'):
        from .correctness_selection import load_handoff
        load_handoff(model,cfg['training']['car_handoff'],settings['initialization_sha256'])
    logging.info('Initialized %s from validation-selected %s | sha256=%s',settings['stage'],path,settings['initialization_sha256'])


def stage_configuration(cfg,stage,parent=None):
    result=copy.deepcopy(cfg)
    result['experiments']={'enabled':False}
    result.pop('paper_reporting',None)
    result['training'].update(result['training']['curriculum']['stages'][stage])
    result['training']['curriculum']['stage']=stage
    result['training']['checkpoint']['resume']=False
    result['workflow']['evaluate_after_training']=False
    result['evaluation']['research']={'enabled':False}
    if stage!='joint':
        result['project'].update(output_dir=str(output_dir(cfg)/'stages'),run_name=stage)
    settings=result['training']['curriculum']
    settings['initialization_checkpoint']=parent['checkpoint'] if parent else None
    settings['initialization_sha256']=parent['checkpoint_sha256'] if parent else None
    if parent and parent.get('car_handoff'):result['training']['car_handoff']=copy.deepcopy(parent['car_handoff'])
    return result


def _receipt_path(cfg):
    return output_dir(cfg)/'stage_completion.yaml'


def _verify_retirement(record,root):
    next_stage=record.get('retired_after_stage')
    if next_stage=='verified_test_serialization':
        result=yaml.safe_load((root/'result_completion.yaml').read_text(encoding='utf8'))
        if result.get('status')!='complete' or result.get('checkpoint_sha256')!=record['checkpoint_sha256']:
            raise ValueError('Retired final stage lacks matching serialized test evidence')
        for name,checksum in result['files'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Retired checkpoint evidence changed')
        return
    child_root=(root.parent/next_stage if next_stage=='evidence' else root.parent.parent if next_stage=='joint' else None)
    if child_root is None:raise ValueError('Unknown checkpoint retirement dependency')
    child=yaml.safe_load((child_root/'stage_completion.yaml').read_text(encoding='utf8'))
    if (child.get('status')!='complete' or child.get('initialization_sha256')!=record['checkpoint_sha256'] or
            child.get('checkpoint_sha256')!=record.get('child_checkpoint_sha256') or
            child.get('source_sha256')!=record['source_sha256']):
        raise ValueError('Retired stage lacks its verified completed child')
    if not Path(child['checkpoint']).is_file():_verify_retirement(child,child_root)


def read_stage_receipt(cfg):
    path=_receipt_path(cfg)
    if not path.is_file():return None
    record=yaml.safe_load(path.read_text(encoding='utf8'))
    source=environment_identity(torch.device('cpu'))['source_sha256']
    if (not isinstance(record,dict) or record.get('status')!='complete' or
            record.get('config_sha256')!=config_digest(cfg) or record.get('source_sha256')!=source):
        raise ValueError(f'Stage receipt belongs to another configuration/source: {path}')
    checkpoint=Path(record['checkpoint'])
    if checkpoint.resolve()!=(path.parent/'best.pt').resolve():raise ValueError('Stage receipt checkpoint path escapes its run')
    if checkpoint.is_file():
        if _hash_artifact(checkpoint,cfg)!=record['checkpoint_sha256']:
            raise ValueError('Completed stage checkpoint changed')
        if record.get('car_handoff'):
            handoff=Path(record['car_handoff']['path'])
            if not handoff.is_relative_to(path.parent) or _hash_artifact(handoff,cfg)!=record['car_handoff']['sha256']:
                raise ValueError('Completed CAR model-only handoff changed')
    elif not record.get('retired_after_stage'):
        raise FileNotFoundError('Completed stage checkpoint is missing without a retirement receipt')
    else:
        _verify_retirement(record,path.parent)
    return record


def train_curriculum(cfg,*,through='joint'):
    if through not in ('base','evidence','joint'):raise ValueError('Unknown curriculum endpoint')
    from .runner import train,_safe_load
    records={}
    for stage in ('base','evidence','joint'):
        effective=stage_configuration(cfg,stage,records.get('base' if stage=='evidence' else 'evidence'))
        record=read_stage_receipt(effective)
        if record is None:
            destination=output_dir(effective)
            effective['training']['checkpoint']['resume']=(destination/'last.pt').is_file()
            logging.info('CURRICULUM stage=%s | epochs<=%d | test unopened',stage,effective['training']['epochs'])
            result=train(effective)
            best=_safe_load(destination/'best.pt')
            record={'status':'complete','stage':stage,'config_sha256':config_digest(effective),
                'checkpoint':str(destination/'best.pt'),'checkpoint_sha256':_hash_artifact(destination/'best.pt',effective),
                'source_sha256':best['versions']['source_sha256'],'best_epoch':best['epoch'],
                'completed_epochs':result['completed_epochs'],'threshold':best['threshold'],
                'data_fingerprints':best['data_fingerprints'],
                'initialization_sha256':effective['training']['curriculum']['initialization_sha256'],
                'selected_validation':best['history'][-1]}
            if 'diverge' in cfg and stage=='evidence' and 'car_selection' in best:
                from .correctness_selection import write_handoff
                last=_safe_load(destination/'last.pt')
                validate_resume(last,effective,last['data_fingerprints'],last['total_steps'],last['versions'])
                record['car_handoff']=write_handoff(destination/'car_handoff.pt',best,last,record['checkpoint_sha256'])
                del last
            dump_yaml(_receipt_path(effective),record)
            del best
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        records[stage]=record
        if stage==through:break
    return {'stages':records,'config':effective,'selected':records[through]}


def retire_stage_checkpoints(cfg,result):
    """Retire intermediate weights only after the final selected stage exists."""
    records=result['stages']
    if 'joint' not in records:raise ValueError('Cannot retire handoff weights before joint training completes')
    for stage,child in (('base','evidence'),('evidence','joint')):
        record=records[stage]
        if records[child]['initialization_sha256']!=record['checkpoint_sha256']:
            raise ValueError('Cannot prove the completed child consumed this stage')
        root=Path(record['checkpoint']).parent.resolve()
        expected=(output_dir(cfg)/'stages'/stage).resolve()
        if root!=expected or root.is_symlink():raise ValueError('Refusing retirement outside the stage directory')
        # Publish the durable retirement/child link before reversible-by-retrain
        # weight deletion, so an interruption cannot leave unexplained files.
        record={**record,'retired_after_stage':child,'child_checkpoint_sha256':records[child]['checkpoint_sha256']}
        dump_yaml(root/'stage_completion.yaml',record)
        for name in ('last.pt','best.pt'):
            path=root/name
            if path.is_symlink():raise ValueError('Checkpoint retirement refuses symlinks')
            if path.is_file():
                logging.info('Retire handed-off %s | bytes=%d',path,path.stat().st_size)
                path.unlink()


def selected_diagnostics(model,cfg,identity,device,tokenizer,processor,*,estimator_bundle=None):
    """Reuse only a byte-verified, checkpoint-bound validation analysis."""
    from .discriminative_diagnostics import capture_diagnostics
    settings=cfg['evaluation']['discriminative']
    root=(output_dir(cfg)/settings['validation_output_subdir']).resolve()
    if not root.is_relative_to(output_dir(cfg).resolve()):raise ValueError('Validation diagnostics must remain inside run')
    marker=root/'reference.yaml'
    binding={'checkpoint_sha256':identity['checkpoint_sha256'],'threshold':identity['threshold'],
             'source_sha256':environment_identity(device)['source_sha256'],
             'settings':settings['settings'],'split':'validation','dataset':cfg['data']['dataset'],
             'seed':cfg['project']['seed'],'protocol_sha256':cfg['project'].get('protocol_sha256'),
             'validation_sha256':identity['validation_sha256'],'validation_records':identity['validation_records']}
    if estimator_bundle is not None:binding['estimator_checkpoint_sha256']=estimator_bundle['estimator_checkpoint_sha256']
    if 'diverge' in cfg:binding['validation_oracles']=True
    if marker.is_file():
        record=yaml.safe_load(marker.read_text(encoding='utf8'))
        if record.get('binding')!=binding:raise ValueError('Validation diagnostic reference differs from selected checkpoint/protocol')
        manifest=yaml.safe_load((root/'manifest.yaml').read_text(encoding='utf8'))
        if manifest.get('status')!='complete':raise ValueError('Validation diagnostic capture is incomplete')
        for name,checksum in manifest['files'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=checksum:
                raise ValueError('Validation diagnostic artifact changed')
        return record
    loader,loader_cfg=validation_diagnostic_loader(model,cfg,device,tokenizer,processor)
    result=capture_diagnostics(model,loader,loader_cfg,device,identity['threshold'],root,identity,
        estimator_bundle=estimator_bundle,oracle='diverge' in cfg)
    record={'binding':binding,'mean_evidence':result['mean_evidence'],'utility':result['utility'],
            'correctness':result['correctness']}
    if 'diverge' in cfg:
        record['logit_reference']=result['logit_reference']
        record['evidence_reference']=result.get('evidence_reference')
    dump_yaml(marker,record)
    if 'diverge' in cfg:
        # Runtime peaks belong to this capture/process. Do not replay cached
        # validation profiling peaks as fresh evaluation measurements.
        return {**record,'memory':result.get('memory',{})}
    return record


def validation_diagnostic_loader(model,cfg,device,tokenizer,processor):
    """Reuse the common CUDA batch calibration, with bounded CPU fallback."""
    from ..data.loader import make_loader,loader_from_dataset
    from .batching import resolve_batching
    from .checkpoint import capture_rng,restore_rng
    seed=copy.deepcopy(cfg)
    seed['training'].update(eval_batch_size=cfg['training']['cpu_batch_size'] if cfg['training']['eval_batch_size']=='auto' else cfg['training']['eval_batch_size'],
                            num_workers=0,persistent_workers=False)
    loader=make_loader(seed,'validation',tokenizer,processor,False)
    effective=copy.deepcopy(cfg)
    if cfg['training']['eval_batch_size']=='auto':
        rng=capture_rng()
        try:
            example=next(iter(loader)) if device.type=='cuda' else None
            plan=resolve_batching(cfg,model,example,device,phase='evaluation',reserve_optimizer=False)
        finally:restore_rng(rng)
        effective['training']['eval_batch_size']=plan['batch_size']
    return loader_from_dataset(effective,loader.dataset,False),effective


def verified_completed_result(cfg):
    """Reuse committed CSVs after intentional weight retirement, without training."""
    run=output_dir(cfg)
    path=run/'result_completion.yaml'
    if not path.is_file():return None
    result=yaml.safe_load(path.read_text(encoding='utf8'))
    if result.get('status')!='complete' or result.get('config_sha256')!=config_digest(cfg):
        raise ValueError('Completed result belongs to another requested run configuration')
    stage=yaml.safe_load((run/'stage_completion.yaml').read_text(encoding='utf8'))
    if (stage.get('checkpoint_sha256')!=result['checkpoint_sha256'] or
            stage.get('source_sha256')!=environment_identity(torch.device('cpu'))['source_sha256']):
        raise ValueError('Completed result source/checkpoint differs from the current implementation')
    for name,checksum in result['files'].items():
        file=(run/name).resolve()
        if not file.is_relative_to(run.resolve()) or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=checksum:
            raise ValueError('Committed scientific result files changed or are missing')
    retired=result['checkpoint_retired']
    if 'diverge' in cfg:
        from ..experiments.diverge_retention import verify_retirement
        retirement=verify_retirement(run,cfg)
        if retirement is not None:retired='best.pt' in retirement['delete_targets'] and not (run/'best.pt').exists()
    logging.info('Verified completed test CSVs; checkpoint retired=%s; no training/evaluation repeated',retired)
    return {'status':'complete','checkpoint_retired':retired,
            'checkpoint_sha256':result['checkpoint_sha256'],'selected_threshold':stage['threshold'],
            'evaluation_dir':str(run/cfg['evaluation']['output_subdir'])}
