"""Numerical-job adapter. Imported only after installing the pinned bmrga tree.

No alternative objective, optimizer, threshold rule or training implementation
is defined here. This adapter calls the preserved production primitives.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from .common import (file_hash, read_yaml, read_sealed, regular_path,
                     orchestration_identity)


def _data_preflight(cfg, settings):
    from bmrga.data.loader import ImageTextDataset
    from bmrga.data.schema import cross_split_check, fingerprint
    from bmrga.data.partition import training_roles
    from bmrga.engine.checkpoint import dataset_identities, environment_identity
    from bmrga.engine.evaluation import records_identity
    from bmrga.utils.config import path_of
    from bmrga.utils.io import lock_fingerprints
    from bmrga.utils.environment import inspect_environment
    from bmrga.utils.runtime import init_runtime
    import torch

    init_runtime(cfg, 'CORE PREFLIGHT -- NO MODELS OR TRAINING')
    environment = inspect_environment(cfg, probe=True)
    if settings['execution']['require_cuda'] and not torch.cuda.is_available():
        environment['problems'].append('Core production execution requires CUDA')
    if environment['problems']:
        return {'status': 'BLOCKED', 'environment': environment, 'data': None}
    prepared = path_of(cfg['data']['prepared_dir'])
    snapshot = read_yaml(regular_path(prepared / 'preparation_config.yaml', prepared))
    if snapshot.get('data') != cfg['data']:
        raise ValueError('Existing preparation differs; prepare official data on Vast with the reference YAML')
    datasets = {split: ImageTextDataset(cfg, split, None, None) for split in cfg['data']['required_splits']}
    actual = {split: len(dataset) for split, dataset in datasets.items()}
    if actual != settings['expected_samples']:
        raise ValueError(f'Official prepared split counts differ: {actual}')
    overlap = cross_split_check({split: dataset.rows for split, dataset in datasets.items()}, cfg)
    train_validation = dataset_identities(SimpleNamespace(dataset=datasets['train']),
        SimpleNamespace(dataset=datasets['validation']), cfg)
    _, role_sha = training_roles(datasets['train'], cfg)
    train_validation['train_roles'] = {'sha256': role_sha, 'records': len(datasets['train'])}
    tests = {split: records_identity(datasets[split].rows, cfg, split) for split in cfg['data']['test_splits']}
    memberships = {split: {row['id']: {'target': row['label'], 'group_pair_sha256': fingerprint(row)}
                   for row in datasets[split].rows} for split in ['validation', *cfg['data']['test_splits']]}
    prefix = cfg['data']['dataset'] + ':' + cfg['data'].get('split_protocol', 'official') + ':'
    locks = []
    locks.append(path_of(cfg['training']['data_lock_file']))
    lock_fingerprints(locks[-1], train_validation, prefix + 'train_validation')
    for split, fingerprint in tests.items():
        path = path_of(cfg['evaluation']['data_lock_file'])
        path = path.with_name(path.stem + '__' + split + path.suffix)
        lock_fingerprints(path, {split: fingerprint}, prefix + split)
        locks.append(path)
    locks.append(path_of(cfg['project']['data_lock_file']))
    lock_fingerprints(locks[-1], {**train_validation, **tests}, prefix + 'all_splits')
    locks.append(path_of(cfg['training']['curriculum']['partition_file']))
    return {'status': 'verified', 'environment': environment,
            'runtime_identity': environment_identity(torch.device('cuda' if torch.cuda.is_available() else 'cpu'), cfg),
            'data': {'train_validation': train_validation, 'test': tests, 'counts': actual,
                     'memberships': memberships,
                     'overlap_audit': overlap, 'source_level_isolation_certified': False,
                     'locks': {str(path): file_hash(path) for path in locks}}}


def _authorization(payload, cfg):
    from bmrga.engine.curriculum import config_digest
    root = Path(payload['cohort_root'])
    preflight = read_sealed(root / 'preflight.json')
    plan = read_sealed(root / 'core_plan.json')
    selection = read_sealed(root / 'evidence_origins.json')
    storage_policy = read_sealed(root / 'storage_policy.json')
    name = cfg['project']['run_name']
    definitions = [row for row in plan['runs'] if row['run_id'] == name]
    if (preflight.get('status') != 'PRODUCTION_PREFLIGHT_PASSED' or
            preflight['cohort_sha256'] != plan['sha256'] or
            preflight['selection_sha256'] != selection['sha256'] or
            preflight['orchestration_identity'] != orchestration_identity() or
            preflight.get('storage_policy_sha256') != storage_policy['sha256'] or
            storage_policy['cohort_sha256'] != plan['sha256'] or
            storage_policy['active_storage'] != payload['settings']['storage'] or
            storage_policy['numerical_source_sha256'] != payload['numerical_source_sha256'] or
            preflight['numerical_source']['sha256'] != payload['numerical_source_sha256'] or
            len(definitions) != 1 or definitions[0]['config_sha256'] != config_digest(cfg) or
            selection['origins'][name]['kind'] != 'new' or
            cfg['project'].get('evidence_status') != 'measured' or
            cfg['data']['max_samples_per_split'] is not None):
        raise ValueError('Explicit source-bound production preflight authorization is required')
    for path, expected in preflight['data']['locks'].items():
        if file_hash(regular_path(Path(path), root)) != expected:
            raise ValueError('Cohort data/role lock changed after preflight')
    return plan, preflight


def _train(payload, cfg):
    from bmrga.engine.curriculum import train_curriculum, verified_completed_result
    from bmrga.experiments.diverge import _evaluate_or_resume
    from bmrga.experiments.roadmap import _commit_results, _validation_diagnostic, _gates
    from bmrga.utils.io import dump_yaml
    from bmrga.utils.runtime import init_runtime
    import torch
    plan, _ = _authorization(payload, cfg)
    if payload['settings']['execution']['require_cuda'] and not torch.cuda.is_available():
        raise RuntimeError('Production execute cannot fall back to a local CPU smoke')
    existing = verified_completed_result(cfg)
    if existing is not None:
        return {'status': 'completed_verified', 'run_id': cfg['project']['run_name'], 'already_committed': True}
    init_runtime(cfg, 'SCOPED DIVERGE CORE TRAINING')
    if cfg['project']['variant'] == 'full' and cfg['project']['seed'] == 42:
        for phase, stage in (('oracle', 'base'), ('reliability', 'evidence'), ('utility', 'evidence')):
            pilot = train_curriculum(cfg, through=stage)
            result = _validation_diagnostic(cfg, pilot['selected'], phase, oracle=phase == 'oracle',
                                          locked_threshold=pilot['stages']['base']['threshold'])
            gate = _gates(phase, result, {'gates': cfg['diverge']['pilot_gates']})
            gate.update(policy='report_only', scientific_acceptance=False)
            dump_yaml(Path(payload['cohort_root']) / (phase + '_gate.yaml'), gate)
    trained = train_curriculum(cfg)
    _evaluate_or_resume(cfg, trained)
    _commit_results(cfg, trained['selected'], cleanup=False)
    return {'status': 'completed_verified', 'run_id': cfg['project']['run_name'],
            'checkpoint_sha256': trained['selected']['checkpoint_sha256'],
            'committed': True, 'training_runs_in_cohort': len(plan['runs'])}


def _retire(payload, cfg):
    from bmrga.experiments.diverge_retention import CheckpointRetirement
    from bmrga.utils.config import read_config
    # The manager sees the COMPLETE active scope, never a 57-entry catalog or
    # the historical run directories. It only retires committed NEW runs.
    _authorization(payload, cfg)
    root = Path(payload['cohort_root'])
    plan = read_sealed(root / 'core_plan.json')
    scoped = read_config(payload['catalog_path'])
    suite = scoped['experiments']['diverge']
    if suite['retention']['keep_best_variants'] != payload['settings']['storage']['keep_best_variants']:
        raise ValueError('Retirement catalog differs from the authorized active storage policy')
    names = payload['settings']['variants']
    suite['variants'] = {name: suite['variants'][name] for name in names}
    suite['multiseed_variants'] = names
    completed = {}
    for item in plan['runs']:
        run = root / 'runs' / item['run_id']
        completion = run / 'result_completion.yaml'
        if completion.is_file():
            verification = read_sealed(run / 'core_verification.json')
            if (verification['cohort_sha256'] != plan['sha256'] or
                    verification['completion_receipt_sha256'] != file_hash(completion)):
                raise ValueError('Managed retirement requires committed core scientific verification')
            completed[item['run_id']] = verification['completion_receipt_sha256']
    manager = CheckpointRetirement(scoped, plan['runs'], payload['numerical_source_sha256'])
    action = payload.get('retention_action', 'sweep')
    if action == 'sweep':
        return {'status': 'retention_verified', **manager.sweep()}
    if action != 'after_run':
        raise ValueError('Unknown scoped checkpoint retirement action')
    # The original after_run primitive verifies only this run and its Full
    # dependency. Rehashing every retained multi-GB best after every curriculum
    # would make checkpoint I/O quadratic in cohort size. Startup still sweeps.
    manager.completed.update(completed)
    item = next(row for row in plan['runs'] if row['run_id'] == cfg['project']['run_name'])
    manager.after_run(item)
    return {'status': 'retention_verified', 'completed_runs': len(manager.completed),
            'reclaimed_bytes': manager.reclaimed_bytes}


def work(payload):
    from bmrga.engine.checkpoint import source_identity
    from bmrga.engine.curriculum import config_digest
    from bmrga.experiments.diverge import run_configuration
    from bmrga.utils.config import read_config

    cfg = read_config(payload['catalog_path'])
    operation = payload['operation']
    if operation == 'describe':
        configurations = []
        for item in payload['runs']:
            effective = run_configuration(cfg, item['training_variant'], item['seed'], payload['protocol_sha256'])
            if config_digest(effective) != item['config_sha256']:
                raise ValueError('Pinned and current generators disagree on a core configuration')
            configurations.append({'run_id': item['run_id'], 'config_sha256': config_digest(effective),
                                   'mode': effective['model']['geometry_mode']})
        return {'status': 'verified', 'source_sha256': source_identity(),
                'import_root': str(Path(__import__('bmrga').__file__).resolve().parents[1]),
                'configurations': configurations, 'training_dispatched': 0}
    if operation == 'preflight':
        return _data_preflight(cfg, payload['settings'])
    if operation in ('train', 'retire'):
        effective = read_config(payload['configuration_path'])
        return _train(payload, effective) if operation == 'train' else _retire(payload, effective)
    raise ValueError('Unregistered scoped numerical job')
