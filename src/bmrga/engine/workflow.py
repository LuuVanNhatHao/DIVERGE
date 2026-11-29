"""One YAML workflow on the existing machine; no installers or virtual servers."""
from __future__ import annotations
import copy
import logging
import csv

import yaml

from ..data.prepare import prepare_dataset
from ..utils.config import dataset_path,output_dir,CLEAN_MM_PROTOCOL
from ..utils.runtime import init_runtime
from ..utils.environment import preflight
from ..utils.io import read_jsonl
from ..data.schema import validate_records
from .runner import train,evaluate


def ensure_prepared(cfg):
    init_runtime(cfg,'WORKFLOW')
    preflight(cfg)
    prepared=dataset_path(cfg,cfg['data']['prepared_dir'])
    manifests=[prepared/f'{split}.jsonl' for split in cfg['data']['required_splits']]
    present=[path.is_file() for path in manifests]
    if any(present) and not all(present):
        raise ValueError('Preparation is incomplete. Preserve raw data and select a fresh prepared destination; partial splits are not silently reused.')
    if all(present):
        snapshot=prepared/'preparation_config.yaml'
        if not snapshot.is_file():
            raise ValueError('Existing preparation has no configuration provenance; audit it or select a fresh prepared destination.')
        saved=yaml.safe_load(snapshot.read_text(encoding='utf8'))
        if not isinstance(saved,dict) or saved.get('data')!=cfg['data']:
            raise ValueError('Prepared dataset configuration differs; a tiny preparation or different protocol cannot be reused as this run.')
        if cfg['data'].get('split_protocol','official')==CLEAN_MM_PROTOCOL:
            from ..data.cleaning import validate_clean_preparation
            validate_clean_preparation(cfg)
        logging.info('Reusing complete preparation with matching data protocol: %s',prepared)
    else:
        if not cfg['workflow']['prepare_if_missing']:
            raise FileNotFoundError('Prepared manifests are missing and workflow.prepare_if_missing is false')
        path=dataset_path(cfg,cfg['data']['prepare_log'])
        path.parent.mkdir(parents=True,exist_ok=True)
        handler=logging.FileHandler(path,encoding='utf8')
        handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
        logger=logging.getLogger();logger.addHandler(handler)
        try:
            logging.info('Preparing data protocol=%s from YAML paths',cfg['data'].get('split_protocol','official'))
            records=prepare_dataset(cfg)
            logging.info('Preprocessing COMPLETE: %s',{split:len(rows) for split,rows in records.items()})
            # Large benchmarks are reopened by the loaders; keeping this full
            # annotation tree alive would duplicate it throughout training.
            del records
        finally:
            logger.removeHandler(handler);handler.close()


def run(cfg):
    ensure_prepared(cfg)
    if cfg['geometry'].get('objective')=='discriminative_utility':
        from .curriculum import verified_completed_result
        committed=verified_completed_result(cfg)
        if committed is not None:return committed
    requested=copy.deepcopy(cfg)
    run_dir=output_dir(cfg)
    if (run_dir/'last.pt').is_file() and cfg['workflow']['resume_existing']:
        requested['training']['checkpoint']['resume']=True
        logging.info('Existing last.pt detected; requesting verified epoch-boundary resume')
    from .evaluation_recovery import prepare_terminal_evaluation_repair,terminal_training_result
    if prepare_terminal_evaluation_repair(requested):
        logging.info('Reusing verified completed baseline training for the approved evaluation repair')
        result=terminal_training_result(requested)
    else:
        if cfg['geometry'].get('objective')=='discriminative_utility':
            from .curriculum import train_curriculum
            result=train_curriculum(requested)
        else:
            result=train(requested)
    if cfg['workflow']['evaluate_after_training']:
        destination=run_dir/cfg['evaluation']['output_subdir']
        if destination.exists():
            # Evaluation's exclusive-output contract owns provenance checks;
            # never silently declare a foreign/incomplete result reusable.
            manifest=destination/'evaluation_manifest.yaml'
            saved=yaml.safe_load(manifest.read_text(encoding='utf8')) if manifest.is_file() else None
            if (not isinstance(saved,dict) or saved.get('status')!='complete'
                    or not (destination/'summary.csv').is_file()):
                raise FileExistsError('Evaluation destination is incomplete; select a fresh evaluation.output_subdir')
            from .profiling import validate_profile_reuse
            validate_profile_reuse(cfg,destination,saved)
            from .runner import _safe_load
            from .evaluation import validate_evaluation_config,_hash_checkpoint,records_identity
            choice='best.pt' if cfg['evaluation']['test_only_best_checkpoint'] else 'last.pt'
            checkpoint=_safe_load(run_dir/choice)
            validate_evaluation_config(cfg,checkpoint['config'])
            identity=saved.get('identity',{})
            from .research_artifacts import verify_research
            verify_research(destination,cfg,identity,saved.get('test_fingerprints',{}))
            if (identity.get('checkpoint_sha256')!=_hash_checkpoint(run_dir/choice,cfg)
                    or identity.get('seed')!=cfg['project']['seed']
                    or identity.get('data_protocol','official')!=cfg['data'].get('split_protocol','official')
                    or identity.get('fusion_mode','bmrga')!=cfg['model'].get('fusion_mode','bmrga')
                    or identity.get('geometry_mode')!=cfg['model']['geometry_mode']):
                raise FileExistsError('Existing evaluation belongs to another checkpoint/seed/mode; select a fresh output_subdir')
            for split in cfg['data']['test_splits']:
                prepared=dataset_path(cfg,cfg['data']['prepared_dir'])
                rows=read_jsonl(prepared/f'{split}.jsonl')
                validate_records(rows,cfg,split)
                if records_identity(rows,cfg,split)!=saved.get('test_fingerprints',{}).get(split):
                    raise FileExistsError('Test records/images changed since evaluation; choose a fresh evaluation.output_subdir')
                for enabled,prefix in ((cfg['evaluation']['save_predictions'],'predictions_'),
                                       (cfg['evaluation']['save_confusion_matrix'],'confusion_matrix_')):
                    if enabled and not (destination/f'{prefix}{split}.csv').is_file():
                        raise FileExistsError('Completed evaluation artifacts are missing; choose a fresh output_subdir')
            with (destination/'summary.csv').open(encoding='utf8',newline='') as handle:
                summary=list(csv.DictReader(handle))
            if ([row.get('split') for row in summary]!=cfg['data']['test_splits']
                    or any(row.get('checkpoint_sha256')!=identity['checkpoint_sha256']
                           or row.get('data_protocol','official')!=cfg['data'].get('split_protocol','official')
                           or float(row.get('threshold','nan'))!=checkpoint['threshold'] for row in summary)):
                raise FileExistsError('Existing summary provenance differs; select a fresh output_subdir')
            logging.info('Complete evaluation for the same checkpoint already exists: %s',destination/'summary.csv')
        else:
            result['evaluation']=evaluate(cfg)
    return result
