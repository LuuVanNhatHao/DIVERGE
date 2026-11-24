"""Retire completed suite checkpoints after verifiable result preservation.

Receipts make deletion recoverable after interruption and distinguish retired
weights from damaged or accidentally missing checkpoints. No recursive deletion
or model-cache cleanup occurs here.
"""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import stat

import numpy as np
import yaml

from ..utils.config import path_of, dataset_path
from ..utils.io import _atomic_file, read_jsonl
from ..utils.runtime import progress

RECEIPT = 'checkpoint_retention.json'
CHECKPOINTS = ('best.pt', 'last.pt')


def validate_execution_retention(policy, run_ids):
    """Validate a sealed dependency-based policy before any filesystem mutation."""
    fields={'mode','keep_best_run_ids','dependencies'}
    if not isinstance(policy,dict) or set(policy)!=fields or policy['mode']!='dependency_aware':
        raise ValueError('Retention policy requires dependency_aware mode and an explicit dependency inventory')
    keep=policy['keep_best_run_ids'];dependencies=policy['dependencies']
    if (not isinstance(keep,list) or any(not isinstance(name,str) for name in keep)
            or len(set(keep))!=len(keep) or not set(keep).issubset(run_ids)
            or not isinstance(dependencies,dict) or set(dependencies)!=set(keep)):
        raise ValueError('Retained checkpoint run IDs must be unique registered runs with dependency reasons')
    for reasons in dependencies.values():
        if (not isinstance(reasons,list) or not reasons
                or any(not isinstance(reason,str) or not reason.strip() for reason in reasons)
                or len(set(reasons))!=len(reasons)):
            raise ValueError('Checkpoint dependency reasons must be distinct nonempty strings')
    return policy


def scientific_retention_plan(cfg, settings, variants, regime):
    """Keep only best weights needed by configured checkpoint-based studies."""
    declared=cfg['experiments'].get('retention')
    if declared!={'mode':'dependency_aware'}:
        raise ValueError('Scientific cleanup requires experiments.retention.mode: dependency_aware')
    seeds=settings['protocol']['initial_seeds']
    dependencies={}
    def require(variant, seed, reason):
        dependencies.setdefault(f'{variant}__seed_{seed}',[]).append(reason)
    for family in ('interventions','solver','robustness'):
        spec=settings['families'][family]
        if not spec['enabled'] or spec['regime']!=regime:continue
        for variant in spec['variants']:
            for seed in spec.get('seeds',seeds):
                if seed in seeds:require(variant,seed,f'post:{family}')
    # Displacement calibration loads the paired Full checkpoint on validation.
    for variant,overrides in variants.items():
        if overrides.get('geometry.calibrate_displacement',cfg['geometry'].get('calibrate_displacement',False)):
            cohort=seeds if variant in cfg['experiments']['multiseed_variants'] else [settings['single_seed']]
            for seed in cohort:
                if seed in seeds:require('full',seed,f'training_reference:{variant}')
    return {'mode':declared['mode'],'keep_best_run_ids':sorted(dependencies),
            'dependencies':{name:sorted(reasons) for name,reasons in sorted(dependencies.items())}}


def retention_options(policy, run_id):
    """Translate the verified suite policy into this run's retirement operation."""
    settings=policy['settings'] if policy else {}
    declared=settings.get('retention')
    if declared is None:return {}
    return {'retention_policy':{'mode':declared['mode'],
        'keep_best':run_id in declared['keep_best_run_ids'],
        'dependencies':declared['dependencies'].get(run_id,[])}}


def retains_scientific_checkpoints(cfg):
    """Protect scientific weights unless an explicit dependency policy overrides."""
    training = cfg.get('training', {}).get('checkpoint', {})
    experiments = cfg.get('experiments', {})
    if not isinstance(training, dict) or not isinstance(experiments, dict):
        raise ValueError('Checkpoint retention settings must be mappings')
    policy = experiments.get('retention', {})
    if not isinstance(policy, dict):
        raise ValueError('experiments.retention must be a mapping')
    choices = ((training, 'retain_for_science'), (policy, 'retain_best'))
    for section, field in choices:
        if field in section and type(section[field]) is not bool:
            raise ValueError(f'Checkpoint retention {field} must be boolean')
    return any(section.get(field, False) for section, field in choices)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf8')).hexdigest()


def _run_directory(run_dir, cfg):
    run = Path(run_dir).absolute()
    expected = path_of(cfg['project']['output_dir'])/cfg['project']['run_name']
    if run.is_symlink() or run.resolve() != expected.resolve():
        raise ValueError('Checkpoint cleanup must target exactly the configured run directory')
    for parent in (run, *run.parents):
        if parent.is_symlink():
            raise ValueError('Checkpoint cleanup refuses symbolic-link directory components')
    return run.resolve()


def _file(run, relative):
    part = Path(relative)
    if part.is_absolute() or '..' in part.parts:
        raise ValueError('Retention artifact path escaped the run directory')
    path = run/part
    if path.is_symlink() or not path.resolve().is_relative_to(run):
        raise ValueError('Retention refuses symbolic links or escaped artifact paths')
    for parent in path.parents:
        if parent == run:
            break
        if parent.is_symlink():
            raise ValueError('Retention refuses symbolic-link artifact directories')
    if not path.exists() or not stat.S_ISREG(path.stat().st_mode):
        raise FileNotFoundError(f'Required completed-run artifact is missing or not regular: {path}')
    return path


def _hash(path, cfg, *, checkpoint=False):
    before = path.stat()
    result = hashlib.sha256()
    with path.open('rb') as handle:
        bar = progress(None, cfg, total=before.st_size,
                       desc=f'Verify checkpoint {path.name}', unit='B', unit_scale=True) if checkpoint else None
        try:
            for chunk in iter(lambda: handle.read(cfg['evaluation']['hash_chunk_bytes']), b''):
                result.update(chunk)
                if bar is not None:
                    bar.update(len(chunk))
        finally:
            if bar is not None:
                bar.close()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'Artifact changed during retention verification: {path}')
    return {'sha256': result.hexdigest(), 'size_bytes': before.st_size}


def _csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'Invalid CSV headers: {path}')
        rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Empty or malformed completed CSV: {path}')
    return rows


def _required_paths(cfg):
    if not cfg['evaluation']['save_predictions'] or not cfg['evaluation']['save_confusion_matrix']:
        raise ValueError('Checkpoint cleanup requires saved predictions and confusion matrices')
    subdir = Path(cfg['evaluation']['output_subdir'])
    if subdir.is_absolute() or '..' in subdir.parts or str(subdir) in ('', '.'):
        raise ValueError('Evaluation artifacts must be confined below this run')
    paths = [subdir/name for name in ('summary.csv', 'evaluation_manifest.yaml', 'evaluation_config.yaml')]
    for split in cfg['data']['test_splits']:
        paths.extend(subdir/f'{prefix}{split}.csv' for prefix in ('predictions_', 'confusion_matrix_'))
    if cfg['evaluation'].get('profile', {}).get('enabled', False):
        paths.append(subdir/'inference_profile.yaml')
    if cfg['logging']['save_history_csv']:
        paths.append(Path('train_history.csv'))
    if cfg['training'].get('verify_frozen_encoders',False):
        paths.append(Path('parameter_audit.yaml'))
    for field, suffix in (('history_file', '.json'), ('validation_predictions_file', '.csv')):
        value=cfg['training'].get(field)
        if value is None:
            continue  # Historical configurations never promised these artifacts.
        if (not isinstance(value,str) or not value or Path(value).name!=value
                or any(char in value for char in ('/','\\',':')) or Path(value).suffix.lower()!=suffix):
            raise ValueError(f'training.{field} must name a confined {suffix} file')
        paths.append(Path(value))
        if field=='validation_predictions_file':
            paths.append(Path(value).with_suffix('.manifest.yaml'))
    from ..engine.research_settings import artifact_names,research_settings
    settings=research_settings(cfg)
    if settings is not None:
        root=subdir/settings['output_subdir']
        paths.extend(root/name for name in (*artifact_names(settings),'research_manifest.yaml'))
    return paths


def _validate_validation_evidence(run,cfg,identity):
    """Bind optional newly retained evidence to the selected validation epoch."""
    history_name=cfg['training'].get('history_file')
    if history_name is not None:
        document=json.loads(_file(run,history_name).read_text(encoding='utf8'))
        history=document.get('history') if isinstance(document,dict) else None
        expected={'format_version':1,'run_id':cfg['project']['run_name'],
                  'dataset':cfg['data']['dataset'],'seed':cfg['project']['seed']}
        if (not isinstance(history,list) or not history
                or any(document.get(key)!=value for key,value in expected.items())
                or [row.get('epoch') for row in history]!=list(range(1,len(history)+1))):
            raise ValueError('Retained training history is malformed or belongs to another run')
        best_epoch=int(identity['checkpoint_best_epoch'])
        if not 1<=best_epoch<=len(history):
            raise ValueError('Selected validation epoch is absent from retained history')
        score=history[best_epoch-1].get(identity['selection_metric'])
        if score is None or not math.isclose(float(score),float(identity['selection_score']),rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError('Retained training history differs from the selected validation score')
    predictions_name=cfg['training'].get('validation_predictions_file')
    if predictions_name is None:
        return
    predictions=_file(run,predictions_name)
    manifest_path=Path(predictions_name).with_suffix('.manifest.yaml')
    manifest=yaml.safe_load(_file(run,manifest_path).read_text(encoding='utf8'))
    expected={'format_version':1,'status':'complete','split':'validation','threshold_source':'validation',
              'run_id':cfg['project']['run_name'],'dataset':cfg['data']['dataset'],'seed':cfg['project']['seed'],
              'checkpoint_epoch':identity['checkpoint_best_epoch'],'selection_metric':identity['selection_metric'],
              'selection_score':identity['selection_score'],'predictions_file':predictions.name}
    if not isinstance(manifest,dict) or any(manifest.get(key)!=value for key,value in expected.items()):
        raise ValueError('Retained validation manifest differs from the selected checkpoint/run')
    best_sha=_hash(_file(run,'best.pt'),cfg,checkpoint=True)['sha256']
    if manifest.get('checkpoint_sha256')!=best_sha or manifest.get('predictions_sha256')!=_hash(predictions,cfg)['sha256']:
        raise ValueError('Retained validation predictions/checkpoint checksums differ')
    records=_csv(predictions)
    if len(records)!=manifest.get('samples') or len({row.get('id') for row in records})!=len(records):
        raise ValueError('Retained validation predictions have missing or repeated sample identities')
    for row in records:
        if row.get('checkpoint_sha256')!=best_sha or row.get('split')!='validation':
            raise ValueError('Retained validation prediction provenance differs from best.pt')
    if identity['checkpoint_kind']=='best' and manifest.get('selected_threshold')!=identity['threshold']:
        raise ValueError('Retained validation threshold differs from the best checkpoint')


def _actual_test_records(run, cfg, result):
    cached = result.get('_verified_test_records')
    if cached is not None:
        return cached
    # Direct archive callers get the same live-data proof as suite execution.
    from ..data.schema import validate_records, fingerprint
    from ..engine.evaluation import records_identity
    prepared = dataset_path(cfg, cfg['data']['prepared_dir'])
    cached = {}
    for split in cfg['data']['test_splits']:
        rows = read_jsonl(prepared/f'{split}.jsonl')
        validate_records(rows, cfg, split)
        if records_identity(rows, cfg, split) != result['manifest']['test_fingerprints'].get(split):
            raise ValueError('Current test records/images differ from completed evaluation')
        cached[split] = {row['id']: {'target': row['label'], 'pair_sha256': fingerprint(row)} for row in rows}
    result['_verified_test_records'] = cached
    return cached


def _validate_results(run, cfg, result):
    from .significance import load_predictions
    from ..engine.metrics import report_and_metrics
    from ..engine.evaluation import _summary_metrics

    paths = _required_paths(cfg)
    for path in paths:
        _file(run, path)
    destination = run/cfg['evaluation']['output_subdir']
    manifest = yaml.safe_load((destination/'evaluation_manifest.yaml').read_text(encoding='utf8'))
    saved = yaml.safe_load((destination/'evaluation_config.yaml').read_text(encoding='utf8'))
    if not isinstance(manifest, dict) or manifest.get('status') != 'complete' or manifest != result['manifest']:
        raise ValueError('Checkpoint cleanup requires the matching completed evaluation manifest')
    if saved != cfg or result['config'] != cfg:
        raise ValueError('Evaluation configuration differs from the completed run')
    identity = manifest['identity']
    from ..engine.research_artifacts import verify_research
    research_manifest=verify_research(destination,cfg,identity,manifest['test_fingerprints'])
    if research_manifest is not None:
        research_root=Path(cfg['evaluation']['output_subdir'])/cfg['evaluation']['research']['output_subdir']
        paths.extend(research_root/name for name in research_manifest.get('supporting_files',{}))
    selected = 'best.pt' if cfg['evaluation']['test_only_best_checkpoint'] else 'last.pt'
    if (identity.get('checkpoint_kind') != selected[:-3] or identity.get('threshold_source') != 'validation'
            or not math.isfinite(float(identity['threshold'])) or not 0 <= float(identity['threshold']) <= 1):
        raise ValueError('Checkpoint selection/threshold provenance is invalid')
    expected = {'run_name': cfg['project']['run_name'], 'seed': cfg['project']['seed'],
        'dataset': cfg['data']['dataset'], 'data_protocol': cfg['data'].get('split_protocol', 'official'),
        'geometry_mode': cfg['model']['geometry_mode'], 'fusion_mode': cfg['model'].get('fusion_mode', 'bmrga')}
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError('Completed result identity disagrees with this run')
    _validate_validation_evidence(run,cfg,identity)
    if cfg['logging']['save_history_csv']:
        history = _csv(run/'train_history.csv')
        if [row.get('epoch') for row in history] != [str(i) for i in range(1, len(history)+1)]:
            raise ValueError('Training history epoch sequence is invalid')
        best_epoch, selected_epoch = int(identity['checkpoint_best_epoch']), int(identity['checkpoint_epoch'])
        metric = identity['selection_metric']
        if not 1 <= best_epoch <= len(history) or not 1 <= selected_epoch <= len(history):
            raise ValueError('Selected checkpoint epoch is absent from training history')
        if (metric not in history[best_epoch-1]
                or not math.isclose(float(history[best_epoch-1][metric]), float(identity['selection_score']), rel_tol=1e-10, abs_tol=1e-12)
                or float(history[selected_epoch-1].get('threshold', 'nan')) != float(identity['threshold'])):
            raise ValueError('Training history disagrees with validation-selected score/threshold')
        if selected == 'best.pt' and selected_epoch != best_epoch:
            raise ValueError('Best-checkpoint epoch differs from the validation-selected epoch')
    summaries = _csv(destination/'summary.csv')
    if summaries != result['rows'] or [row['split'] for row in summaries] != cfg['data']['test_splits']:
        raise ValueError('Summary coverage/content differs from the completed evaluation')
    prediction_paths = [destination/f'predictions_{split}.csv' for split in cfg['data']['test_splits']]
    loaded = load_predictions(prediction_paths)
    for key in (*expected, 'checkpoint_sha256', 'evaluation_id', 'threshold', 'threshold_source'):
        if loaded['identity'].get(key) != identity.get(key):
            raise ValueError(f'Prediction provenance differs from the evaluation: {key}')
    if loaded['identity']['label_mapping'] != {str(i): label for i, label in enumerate(cfg['data']['labels'])}:
        raise ValueError('Prediction label mapping differs from YAML')
    actual = _actual_test_records(run, cfg, result)
    if set(actual) != set(cfg['data']['test_splits']):
        raise ValueError('Live test-record verification lacks split coverage')
    for summary in progress(summaries, cfg, desc='Validate exported predictions and metrics', unit='split'):
        split = summary['split']
        records = _csv(destination/f'predictions_{split}.csv')
        expected_rows = actual[split]
        if len(records) != len(expected_rows) or {row['id'] for row in records} != set(expected_rows):
            raise ValueError(f'Prediction IDs do not match actual test records: {split}')
        for row in records:
            original = expected_rows[row['id']]
            if (int(row['target']) != original['target']
                    or ('group_pair_sha256' in row and row['group_pair_sha256'] != original['pair_sha256'])):
                raise ValueError(f'Prediction labels/input hashes differ from actual test records: {split}')
        truth = np.array([int(row['target']) for row in records])
        probabilities = np.array([[float(row[f'prob_{i}']) for i in range(cfg['model']['num_classes'])] for row in records])
        _, _, metrics, matrix = report_and_metrics(truth, probabilities, cfg['data']['labels'],
                                                  float(identity['threshold']), cfg['evaluation']['classification_digits'])
        calculated = _summary_metrics(metrics, cfg['data']['labels'])
        if int(summary['samples']) != len(records) or manifest['test_fingerprints'][split]['samples'] != len(records):
            raise ValueError('Prediction/summary/fingerprint sample counts differ')
        for key, value in calculated.items():
            if value is None or summary.get(key) in ('', None):
                if key in ('accuracy', 'macro_f1', 'weighted_f1'):
                    raise ValueError(f'Required summary metric missing: {key}')
                continue
            observed = float(summary[key])
            if not math.isfinite(observed) or not math.isclose(observed, float(value), rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f'Summary metric differs from exported probabilities: {split}/{key}')
        for key in (*expected, 'checkpoint_sha256', 'evaluation_id', 'threshold_source', 'checkpoint_kind'):
            if summary.get(key) != str(identity[key]):
                raise ValueError('Summary provenance differs from exported predictions')
        if float(summary['threshold']) != float(identity['threshold']):
            raise ValueError('Summary threshold differs from exported predictions')
        confusion = _csv(destination/f'confusion_matrix_{split}.csv')
        classes = cfg['model']['num_classes']
        if [row.get('target') for row in confusion] != [str(i) for i in range(classes)]:
            raise ValueError('Confusion matrix row identities are invalid')
        for index, row in enumerate(confusion):
            if row.get('split') != split or float(row.get('threshold', 'nan')) != float(identity['threshold']):
                raise ValueError('Confusion matrix split/threshold provenance differs')
            if row.get('target_label') != cfg['data']['labels'][index]:
                raise ValueError('Confusion matrix label mapping differs')
            for column in range(classes):
                text = row.get(f'pred_{column}', '')
                if not text.isdigit() or int(text) != int(matrix[index, column]):
                    raise ValueError('Confusion matrix differs from exported probabilities')
            for key in (*expected, 'checkpoint_sha256', 'evaluation_id', 'threshold_source', 'checkpoint_kind'):
                if row.get(key) != str(identity[key]):
                    raise ValueError('Confusion matrix provenance differs')
    # Logs can still receive status messages after evaluation. Preserve them,
    # but bind only immutable research artifacts and configuration snapshots.
    for name in ('resolved_config.yaml', 'runtime_config.yaml', 'environment_versions.yaml', 'data_fingerprints.yaml'):
        if (run/name).exists() or (run/name).is_symlink():
            paths.append(Path(name))
    return {path.as_posix(): _hash(_file(run, path), cfg) for path in paths}


def _write_receipt(run, receipt):
    receipt = dict(receipt)
    receipt.pop('receipt_sha256', None)
    receipt['receipt_sha256'] = _digest(receipt)
    with _atomic_file(run/RECEIPT) as handle:
        json.dump(receipt, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    return receipt


def verify_archived_result(run_dir, cfg, result):
    """Return a validated retirement receipt, or None if none exists.

    This verifies retained evidence only; current test bytes are separately
    checked by suite reuse. Missing weights without a receipt are never approved.
    """
    run = _run_directory(run_dir, cfg)
    receipt_path = run/RECEIPT
    if not receipt_path.exists() and not receipt_path.is_symlink():
        return None
    receipt_path = _file(run, RECEIPT)
    receipt = json.loads(receipt_path.read_text(encoding='utf8'))
    if not isinstance(receipt, dict):
        raise ValueError('Invalid checkpoint retirement receipt')
    unsealed = dict(receipt);seal = unsealed.pop('receipt_sha256', None)
    version=receipt.get('format_version')
    if (seal != _digest(unsealed) or version not in (1,2)
            or receipt.get('status') not in ('deleting','deleted','retained_best')
            or version==1 and receipt.get('status')=='retained_best'):
        raise ValueError('Checkpoint retirement receipt integrity/status is invalid')
    if (receipt.get('run_dir') != str(run) or receipt.get('config_sha256') != _digest(cfg)
            or receipt.get('evaluation_identity_sha256') != _digest(result['manifest']['identity'])):
        raise ValueError('Checkpoint retirement receipt belongs to different results/configuration')
    from ..engine.research_artifacts import verify_research
    verify_research(run/cfg['evaluation']['output_subdir'],cfg,result['manifest']['identity'],result['manifest']['test_fingerprints'])
    files, checkpoints = receipt.get('retained_files'), receipt.get('checkpoints')
    if not isinstance(files, dict) or not isinstance(checkpoints, dict) or not checkpoints or set(checkpoints)-set(CHECKPOINTS):
        raise ValueError('Checkpoint retirement inventory is invalid')
    kept=receipt.get('retained_checkpoints',{}) if version==2 else {}
    if (not isinstance(kept,dict) or set(kept)-{'best.pt'} or not set(kept).issubset(checkpoints)
            or any(checkpoints[name]!=value for name,value in kept.items())
            or receipt['status']=='retained_best' and set(kept)!={'best.pt'}
            or receipt['status']=='deleted' and kept):
        raise ValueError('Retained best-checkpoint inventory/status is invalid')
    if version==2:
        decision=receipt.get('retention_policy')
        if (not isinstance(decision,dict) or set(decision)!={'mode','keep_best','dependencies'}
                or decision['mode']!='dependency_aware' or type(decision['keep_best']) is not bool
                or decision['keep_best']!=bool(kept) or not isinstance(decision['dependencies'],list)
                or bool(decision['dependencies'])!=bool(kept)
                or any(not isinstance(reason,str) or not reason.strip() for reason in decision['dependencies'])):
            raise ValueError('Checkpoint retirement decision differs from its kept-weight inventory')
    if not {path.as_posix() for path in _required_paths(cfg)}.issubset(files):
        raise ValueError('Checkpoint retirement receipt omits required research artifacts')
    for relative, expected in files.items():
        if _hash(_file(run, relative), cfg) != expected:
            raise ValueError(f'Archived research artifact checksum changed: {relative}')
    selected = 'best.pt' if cfg['evaluation']['test_only_best_checkpoint'] else 'last.pt'
    if (selected not in checkpoints
            or checkpoints[selected]['sha256'] != result['manifest']['identity']['checkpoint_sha256']):
        raise ValueError('Retirement receipt lost the selected checkpoint identity')
    for name in set(CHECKPOINTS)-set(checkpoints):
        if (run/name).exists() or (run/name).is_symlink():
            raise ValueError('Unexpected checkpoint appeared outside the retirement inventory')
    for relative, expected in checkpoints.items():
        path = run/relative
        if relative in kept:
            if _hash(_file(run,relative),cfg,checkpoint=True)!=expected:
                raise ValueError('Retained best checkpoint changed')
            continue
        if path.exists() or path.is_symlink():
            if receipt['status'] != 'deleting':
                raise ValueError('Checkpoint reappeared after completed retirement')
            if _hash(_file(run, relative), cfg, checkpoint=True) != expected:
                raise ValueError('Checkpoint changed during interrupted retirement')
    return receipt


def archive_checkpoints(run_dir, cfg, result, *, retention_policy=None):
    """Delete completed weights after evidence verification; retain needed best."""
    selective=retention_policy is not None
    if selective and (not isinstance(retention_policy,dict)
            or set(retention_policy)!={'mode','keep_best','dependencies'}
            or retention_policy['mode']!='dependency_aware'
            or type(retention_policy['keep_best']) is not bool
            or not isinstance(retention_policy['dependencies'],list)
            or retention_policy['keep_best']!=bool(retention_policy['dependencies'])
            or any(not isinstance(reason,str) or not reason.strip() for reason in retention_policy['dependencies'])):
        raise ValueError('Selective checkpoint retirement requires an explicit dependency policy')
    keep_best=bool(selective and retention_policy['keep_best'])
    if keep_best and (not cfg['training']['checkpoint']['save_best'] or not cfg['evaluation']['test_only_best_checkpoint']):
        raise ValueError('Retained weights must be the saved validation-selected best checkpoint')
    if retains_scientific_checkpoints(cfg) and not selective:
        raise ValueError('Scientific checkpoint retention prohibits automatic deletion of best.pt and last.pt')
    run = _run_directory(run_dir, cfg)
    prior = verify_archived_result(run, cfg, result)
    if prior and prior['status'] == 'deleted':
        if keep_best:raise FileNotFoundError('A newly requested dependency has already retired weights; preserved CSVs cannot reconstruct best.pt')
        return prior
    if prior:
        receipt = prior
        if prior['status']=='retained_best' and keep_best and prior.get('retention_policy')==retention_policy:return prior
        if selective:
            receipt=dict(prior,format_version=2,status='deleting',
                retained_checkpoints={'best.pt':prior['checkpoints']['best.pt']} if keep_best else {},
                retention_policy=retention_policy)
            receipt=_write_receipt(run,receipt)
    else:
        retained = _validate_results(run, cfg, result)
        if selective:
            _require_terminal_history(run,cfg)
        checkpoints = {}
        for name in CHECKPOINTS:
            path = run/name
            required = (cfg['training']['checkpoint']['save_best'] if name == 'best.pt'
                        else cfg['training']['checkpoint']['save_last'])
            if path.exists() or path.is_symlink() or required:
                checkpoints[name] = _hash(_file(run, name), cfg, checkpoint=True)
        selected = 'best.pt' if cfg['evaluation']['test_only_best_checkpoint'] else 'last.pt'
        if checkpoints.get(selected, {}).get('sha256') != result['manifest']['identity']['checkpoint_sha256']:
            raise ValueError('Current selected checkpoint differs from completed evaluation')
        receipt = _write_receipt(run, {'format_version': 2 if selective else 1, 'status': 'deleting',
            'run_dir': str(run), 'created_at': datetime.now(timezone.utc).isoformat(),
            'config_sha256': _digest(cfg), 'evaluation_identity_sha256': _digest(result['manifest']['identity']),
            'checkpoint_sha256': result['manifest']['identity']['checkpoint_sha256'],
            'selected_threshold': float(result['manifest']['identity']['threshold']),
            'retained_files': retained, 'checkpoints': checkpoints,
            **({'retained_checkpoints':{'best.pt':checkpoints['best.pt']} if keep_best else {},
                'retention_policy':retention_policy} if selective else {})})
    # Recheck all preserved evidence immediately before any authorized unlink.
    verify_archived_result(run, cfg, result)
    reclaimed=0
    kept=receipt.get('retained_checkpoints',{})
    for name, expected in receipt['checkpoints'].items():
        if name in kept:continue
        path = run/name
        if path.exists() or path.is_symlink():
            current = _hash(_file(run, name), cfg, checkpoint=True)
            if current != expected:
                raise ValueError('Checkpoint changed before retirement; no further deletion allowed')
            path.unlink()
            reclaimed+=expected['size_bytes']
            logging.info('Retired completed-run checkpoint %s | bytes=%d', path, expected['size_bytes'])
    receipt = dict(receipt)
    receipt.update(status='retained_best' if kept else 'deleted', completed_at=datetime.now(timezone.utc).isoformat(),
                   deleted_bytes=sum(item['size_bytes'] for name,item in receipt['checkpoints'].items() if name not in kept))
    receipt = _write_receipt(run, receipt)
    print(f'Checkpoint cleanup complete: {run.name} | reclaimed {reclaimed:,} bytes | '
          f'keep best={bool(kept)}; result CSVs preserved', flush=True)
    return receipt


def _require_terminal_history(run,cfg):
    """Never remove resume state from a run whose recorded training is unfinished."""
    filename=cfg['training'].get('history_file')
    if filename:
        payload=json.loads(_file(run,filename).read_text(encoding='utf8'))
        history=payload.get('history') if isinstance(payload,dict) else None
    elif cfg['logging']['save_history_csv']:
        history=_csv(_file(run,'train_history.csv'))
    else:
        raise ValueError('Selective retirement requires retained terminal training history')
    if (not isinstance(history,list) or not history
            or [int(row['epoch']) for row in history]!=list(range(1,len(history)+1))):
        raise ValueError('Selective retirement requires a complete contiguous training history')
    early=cfg['training']['early_stopping']
    terminal=len(history)==cfg['training']['epochs'] or (
        early['enabled'] and int(history[-1].get('bad_epochs',0))>=early['patience'])
    if not terminal:raise ValueError('Training is unfinished; keep best.pt and last.pt for resume')
