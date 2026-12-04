"""Exactly 35 active keys from the preserved twelve-table variant catalog."""
from __future__ import annotations

import copy
import math
import re

from bmrga.engine.curriculum import config_digest
from bmrga.experiments.diverge import run_configuration
from bmrga.experiments.source_execution import canonical_protocol
from bmrga.utils.config import read_config, validate_config
from bmrga.utils.io import dump_yaml, lock_fingerprints
from bmrga.utils.runtime import progress

from .common import (ROOT, digest, protocol_digest, file_hash, project_path, read_yaml, regular_path,
                     read_sealed, sealed, write_immutable, write_json)

SEEDS = [7, 13, 42, 44, 46]
VARIANTS = ['static', 'full', 'independent', 'jde_only', 'direct_logit',
            'displacement_matched_gating', 'conditional_gating']
MATCHED = ('direct_logit', 'displacement_matched_gating')
EXECUTION_ORDER = ['full', 'static', 'independent', 'jde_only', 'direct_logit',
                   'displacement_matched_gating', 'conditional_gating']


def load_settings(path):
    path = project_path(path)
    value = read_yaml(path)
    required = {'schema_version', 'cohort_id', 'reference_config', 'output_dir',
                'report_dir', 'historical_root', 'source', 'seeds', 'variants',
                'reuse', 'execution', 'storage', 'expected_samples'}
    if set(value) != required or value['schema_version'] != 1:
        raise ValueError('Incomplete or unknown core-cohort configuration')
    if value['seeds'] != SEEDS or value['variants'] != VARIANTS:
        raise ValueError('Core roster must be exactly seven configurations x [7,13,42,44,46]')
    if not re.fullmatch('[a-z][a-z0-9_]*', value['cohort_id']):
        raise ValueError('Unsafe cohort identity')
    source = value['source']
    if set(source) != {'source_revision', 'expected_sha256', 'cache_dir', 'audit_subdir'} or not re.fullmatch('[0-9a-f]{64}', source['expected_sha256']):
        raise ValueError('Declare immutable source and expected independently verified digest')
    from bmrga.experiments.source_execution import validate_execution
    validate_execution({key: source[key] for key in source if key != 'expected_sha256'})
    roots = [project_path(value[key]) for key in ('output_dir', 'report_dir', 'historical_root')]
    for root in roots:
        regular_path(root, ROOT / 'outputs', exists=False)
        if root.resolve() == (ROOT / 'outputs').resolve():
            raise ValueError('A dedicated output namespace is required')
    if any(a.resolve().is_relative_to(b.resolve()) or b.resolve().is_relative_to(a.resolve())
           for index, a in enumerate(roots) for b in roots[index + 1:]):
        raise ValueError('Core, historical and report roots must be separate')
    reuse = value['reuse']
    if (set(reuse) != {'enabled', 'candidate_seeds', 'policy', 'reference_group_fallback'} or
            type(reuse['enabled']) is not bool or reuse['candidate_seeds'] != [42] or
            reuse['policy'] != 'verified_historical_first' or
            reuse['reference_group_fallback'] != 'rerun_coherent_group'):
        raise ValueError('Use deterministic seed-42 reuse with coherent Full/control fallback')
    execution = value['execution']
    if set(execution) != {'continue_on_error', 'require_cuda'} or any(type(v) is not bool for v in execution.values()):
        raise ValueError('Explicit execution safeguards are required')
    storage = value['storage']
    if (set(storage) != {'minimum_free_gib', 'keep_best_variants'} or
            not isinstance(storage['minimum_free_gib'], (int, float)) or
            not math.isfinite(storage['minimum_free_gib']) or storage['minimum_free_gib'] <= 0 or
            len(set(storage['keep_best_variants'])) != len(storage['keep_best_variants']) or
            not set(storage['keep_best_variants']).issubset(VARIANTS) or
            'full' not in storage['keep_best_variants']):
        raise ValueError('Explicit positive storage floor and dependency-safe Full retention required')
    reference = read_config(value['reference_config'])
    if (reference['data']['dataset'] != 'mirage_news' or
            reference['project']['mechanism_version'] != 'diverge_controlled' or
            reference['project'].get('evidence_status') != 'measured' or
            reference['data']['max_samples_per_split'] is not None):
        raise ValueError('Core cohort requires unbounded official measured MiRAGeNews configuration')
    if set(value['expected_samples']) != set(reference['data']['required_splits']) or any(type(v) is not int or v <= 0 for v in value['expected_samples'].values()):
        raise ValueError('Declare all official production split counts')
    if (value['expected_samples']['train'] != 10000 or value['expected_samples']['validation'] != 2500 or
            any(value['expected_samples'][split] != 500 for split in reference['data']['test_splits'])):
        raise ValueError('Core production counts must match the official MiRAGeNews benchmark, never fixtures')
    for variant in VARIANTS:
        definition = reference['experiments']['diverge']['variants'][variant]
        overrides = {} if variant == 'full' else {'model.geometry_mode': variant}
        if definition['overrides'] != overrides or definition['depends_on'] != (['full'] if variant in MATCHED else []):
            raise ValueError(f'Existing core variant contract changed: {variant}')
    return value, reference


def catalog(settings, reference):
    value = copy.deepcopy(reference)
    root = project_path(settings['output_dir'])
    value['project'].update(output_dir=str(root / 'manual'), data_lock_file=str(root / 'all_splits_lock.yaml'))
    value['training']['data_lock_file'] = str(root / 'train_validation_lock.yaml')
    value['training']['curriculum']['partition_file'] = str(root / 'train_partition.yaml')
    value['evaluation']['data_lock_file'] = str(root / 'test_lock.yaml')
    suite = value['experiments']['diverge']
    suite.update(action='plan', output_dir=str(root), seeds=list(SEEDS), multiseed_variants=list(VARIANTS),
                 cleanup_checkpoints=True,
                 retention={'mode': 'dependency_aware', 'keep_best_variants': settings['storage']['keep_best_variants']})
    suite['execution'] = {key: val for key, val in settings['source'].items() if key != 'expected_sha256'}
    suite['reporting']['output_dir'] = str(project_path(settings['report_dir']))
    validate_config(value, purpose='training')
    return value


def configuration(settings, reference, variant, seed, protocol_sha256):
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError('Unregistered core training key')
    return run_configuration(catalog(settings, reference), variant, seed, protocol_sha256)


def build_registry(settings, reference):
    cfg = catalog(settings, reference)
    protocol = {'format_version': 1, 'purpose': 'diverge_completion_protocol',
                'fingerprints': {'configuration': canonical_protocol(cfg),
                                 'source_sha256': settings['source']['expected_sha256']}}
    protocol_sha = protocol_digest(protocol)
    rows = []
    for seed in SEEDS:
        for variant in EXECUTION_ORDER:
            effective = configuration(settings, reference, variant, seed, protocol_sha)
            rows.append({'dataset': 'mirage_news', 'mechanism_version': 'diverge_controlled',
                         'training_variant': variant, 'seed': seed, 'run_id': f'{variant}__seed_{seed}',
                         'dependencies': [f'full__seed_{seed}'] if variant in MATCHED else [],
                         'config_sha256': config_digest(effective), 'status': 'pending',
                         'metric_estimand': 'ood_split_mean'})
    if len(rows) != 35 or len({row['run_id'] for row in rows}) != 35:
        raise ValueError('Core registry is not exactly 35 unique training keys')
    return cfg, protocol_sha, rows


def _registered_plan(root, requested):
    """Allow audited storage changes without rewriting scientific registration."""
    path = root / 'core_plan.json'
    if not path.exists():
        write_immutable(path, requested)
        return requested
    previous = read_sealed(path)
    comparable = []
    for value in (previous, requested):
        document = copy.deepcopy(value)
        document.pop('sha256')
        # Retention and free space do not enter canonical_protocol or any
        # effective run config. All other registered fields remain immutable.
        document['settings'].pop('storage')
        comparable.append(document)
    if comparable[0] != comparable[1]:
        raise ValueError('Immutable core plan differs outside operational storage policy')
    return previous


def _commit_storage_policy(root, settings, plan):
    policy = sealed({'schema_version': 1, 'cohort_sha256': plan['sha256'],
        'numerical_source_sha256': plan['source_requirement_sha256'],
        'registered_storage': plan['settings']['storage'],
        'active_storage': settings['storage'],
        'scope': 'checkpoint_retention_and_free_space_only',
        'scientific_protocol_and_effective_configs_unchanged': True})
    write_immutable(root / 'storage_policy_revisions' / (policy['sha256'] + '.json'), policy)
    path = root / 'storage_policy.json'
    if not path.exists() or read_sealed(path) != policy:
        write_json(path, policy)
        print('Core storage policy: keep best for ' +
              ', '.join(settings['storage']['keep_best_variants']) +
              '; verified other checkpoints retire after completion; scientific registration unchanged', flush=True)
    return policy


def register(settings, reference):
    cfg, protocol_sha, rows = build_registry(settings, reference)
    root = project_path(settings['output_dir'])
    lock = lock_fingerprints(root / 'protocol.yaml',
        {'configuration': canonical_protocol(cfg), 'source_sha256': settings['source']['expected_sha256']},
        'diverge_completion_protocol')
    if lock['sha256'] != protocol_sha:
        raise ValueError('Derived and committed protocol identities differ')
    source = project_path(settings['reference_config'])
    from .reporting import statistical_plan
    statistics = statistical_plan(reference)
    plan = sealed({'schema_version': 1, 'cohort_id': settings['cohort_id'], 'settings': copy.deepcopy(settings),
                   'reference_config_sha256': file_hash(source), 'protocol_sha256': protocol_sha,
                   'statistical_plan_sha256': digest(statistics),
                   'source_requirement_sha256': settings['source']['expected_sha256'],
                   'source_status': 'declared_pending_preflight', 'training_runs': 35,
                   'inactive_catalog_entries': 22, 'runs': rows,
                   'scientific_status': 'exploratory_follow_up_on_previously_inspected_test'})
    plan = _registered_plan(root, plan)
    write_immutable(root / 'core_statistical_plan.json', statistics)
    for row in progress(rows, reference, desc='Register immutable core configurations', unit='run'):
        path = root / 'configs' / (row['run_id'] + '.yaml')
        effective = configuration(settings, reference, row['training_variant'], row['seed'], protocol_sha)
        if path.exists():
            if read_yaml(regular_path(path, root)) != effective:
                raise ValueError('Immutable effective core configuration differs')
        else:
            dump_yaml(path, effective)
    _commit_storage_policy(root, settings, plan)
    print('Core plan: exactly 35 active keys; 22 catalog entries inactive; no training dispatched', flush=True)
    return plan
