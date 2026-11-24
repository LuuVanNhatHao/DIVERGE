"""Sealed execution choices layered over an immutable scientific run plan."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


SETTINGS = {'seeds', 'single_seed', 'multiseed_variants', 'cleanup_checkpoints'}
FIELDS = {'format_version', 'created_at', 'plan_definition_sha256', 'settings',
          'variant_seeds', 'active_ids', 'source_config', 'definition_sha256'}


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _definition(value):
    return _sha(json.dumps({key: item for key, item in value.items()
                           if key != 'definition_sha256'}, sort_keys=True,
                          ensure_ascii=False, allow_nan=False).encode('utf8'))


def _checksum(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def variant_seed_selection(variants, seeds, single_seed, multiseed_variants, *, variant_seeds=None):
    """Allocate paired seeds to declared controls and one fixed seed elsewhere."""
    if (not isinstance(variants, (list, tuple)) or not variants
            or any(not isinstance(name, str) or not name.strip() for name in variants)
            or len(set(variants)) != len(variants) or 'full' not in variants):
        raise ValueError('Variants must be unique nonempty names including full')
    if (not isinstance(seeds, (list, tuple)) or not seeds
            or any(type(seed) is not int or not 0 <= seed <= 2**32-1 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Seeds must be distinct uint32 integers')
    if type(single_seed) is not int or single_seed not in seeds:
        raise ValueError('single_seed must be one of the declared seeds')
    if (not isinstance(multiseed_variants, (list, tuple)) or not multiseed_variants
            or any(not isinstance(name, str) or name not in variants for name in multiseed_variants)
            or len(set(multiseed_variants)) != len(multiseed_variants)
            or 'full' not in multiseed_variants):
        raise ValueError('multiseed_variants must be unique known names including full')
    allocation={name: list(seeds) if name in multiseed_variants else [single_seed] for name in variants}
    if variant_seeds is not None:
        if not isinstance(variant_seeds,dict) or set(variant_seeds)!=set(variants):
            raise ValueError('Explicit variant_seeds must cover exactly the registered architectures')
        for name,values in variant_seeds.items():
            if (not isinstance(values,list) or not values or len(set(values))!=len(values)
                    or any(type(value) is not int or value not in seeds for value in values)):
                raise ValueError(f'Invalid explicit seed cohort for {name}')
        allocation=copy.deepcopy(variant_seeds)
        if any(not set(values).issubset(allocation['full']) for values in allocation.values()):
            raise ValueError('Full must cover every explicitly paired seed')
    return allocation


def _selection(plan, settings):
    if (not isinstance(settings,dict) or not SETTINGS.issubset(settings)
            or set(settings)-SETTINGS-{'save_history_csv','variant_seeds','retention'}):
        raise ValueError('Policy settings require seeds, single_seed, multiseed_variants and cleanup_checkpoints')
    if type(settings['cleanup_checkpoints']) is not bool:
        raise ValueError('cleanup_checkpoints must be a boolean')
    if 'save_history_csv' in settings and type(settings['save_history_csv']) is not bool:
        raise ValueError('save_history_csv must be a boolean')
    if not isinstance(plan, dict) or not _checksum(plan.get('definition_sha256')):
        raise ValueError('Policy requires a sealed plan definition')
    runs = plan.get('runs')
    if not isinstance(runs, list) or not runs:
        raise ValueError('Policy requires nonempty original plan runs')
    variants, identifiers, available = [], set(), set()
    for run in runs:
        if (not isinstance(run, dict) or not isinstance(run.get('id'), str) or not run['id']
                or not isinstance(run.get('variant'), str) or not run['variant']
                or type(run.get('seed')) is not int or not 0 <= run['seed'] <= 2**32-1):
            raise ValueError('Invalid original run identity')
        pair = run['variant'], run['seed']
        if run['id'] in identifiers or pair in available:
            raise ValueError('Original plan repeats run IDs or variant/seed pairs')
        identifiers.add(run['id']); available.add(pair)
        if run['variant'] not in variants:
            variants.append(run['variant'])
    allocation = variant_seed_selection(variants, settings['seeds'], settings['single_seed'],
                                        settings['multiseed_variants'],variant_seeds=settings.get('variant_seeds'))
    if 'retention' in settings:
        from .retention import validate_execution_retention
        validate_execution_retention(settings['retention'],identifiers)
        if not settings['cleanup_checkpoints']:
            raise ValueError('A dependency-aware retention policy requires checkpoint cleanup enabled')
    wanted = {(name, seed) for name, seeds in allocation.items() for seed in seeds}
    if not wanted.issubset(available):
        raise ValueError('Requested variant/seed pairs are absent from the original plan')
    active = [run['id'] for run in runs if (run['variant'], run['seed']) in wanted]
    return allocation, active


def _location(root):
    root = Path(root)
    if root.is_symlink():
        raise ValueError('Suite root cannot be a symlink')
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Existing suite directory is required: {root}')
    path = root/'execution_policy.json'
    if path.is_symlink():
        raise ValueError('Execution policy cannot be a symlink')
    return root, path


def _verify(policy, plan):
    version = policy.get('format_version') if isinstance(policy, dict) else None
    fields = FIELDS if version == 1 else FIELDS | {'plan_extension_sha256'}
    if (not isinstance(policy, dict) or set(policy) != fields
            or version not in (1, 2) or not isinstance(policy.get('created_at'), str)
            or not policy['created_at'] or not _checksum(policy.get('definition_sha256'))
            or _definition(policy) != policy['definition_sha256']):
        raise ValueError('Execution policy definition changed or is incomplete')
    if policy['plan_definition_sha256'] != plan.get('definition_sha256'):
        raise ValueError('Execution policy belongs to a different plan')
    if version == 2 and (not _checksum(policy['plan_extension_sha256'])
            or policy['plan_extension_sha256'] not in
            [plan.get('plan_extension_sha256'), *plan.get('plan_extension_ancestors', [])]):
        raise ValueError('Execution policy belongs to a different plan extension')
    allocation, active = _selection(plan, policy['settings'])
    if policy['variant_seeds'] != allocation or policy['active_ids'] != active:
        raise ValueError('Execution policy seed allocation or active IDs disagree with the original plan')
    source = policy['source_config']
    if source is not None and (not isinstance(source, dict)
            or set(source) != {'path', 'sha256', 'snapshot_utf8'}
            or not isinstance(source.get('path'), str) or not source['path']
            or not isinstance(source.get('snapshot_utf8'), str)
            or not _checksum(source.get('sha256'))
            or _sha(source['snapshot_utf8'].encode('utf8')) != source['sha256']):
        raise ValueError('Execution policy source snapshot/checksum is invalid')
    return policy


def load_execution_policy(root, plan):
    """Verify saved policy and snapshot without reopening its former source YAML."""
    _, path = _location(root)
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError('Execution policy must be a regular JSON file')
    return _verify(json.loads(path.read_text(encoding='utf8')), plan)


def selected_run_ids(plan, policy=None):
    if policy is None:
        return [run['id'] for run in plan['runs']]
    return list(_verify(policy, plan)['active_ids'])


def _atomic_json(path, value):
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf8', newline='\n', dir=path.parent,
                                prefix=f'.{path.name}.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def apply_execution_policy(root, plan, settings, source_config_path=None):
    """Apply under the caller's suite lock; never alter original run files."""
    root, path = _location(root)
    allocation, active = _selection(plan, settings)
    previous = load_execution_policy(root, plan)
    if (previous is not None and previous['settings'] == settings
            and previous.get('plan_extension_sha256') == plan.get('plan_extension_sha256')):
        logging.info('Reusing sealed execution policy: %d active runs', len(active))
        return previous
    source = None
    if source_config_path is not None:
        original = Path(source_config_path).resolve()
        raw = original.read_bytes()
        source = {'path': str(original), 'sha256': _sha(raw), 'snapshot_utf8': raw.decode('utf8')}
    policy = {'format_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
              'plan_definition_sha256': plan['definition_sha256'], 'settings': copy.deepcopy(settings),
              'variant_seeds': allocation, 'active_ids': active, 'source_config': source}
    if 'plan_extension_sha256' in plan:
        policy.update(format_version=2, plan_extension_sha256=plan['plan_extension_sha256'])
    policy['definition_sha256'] = _definition(policy)
    _verify(policy, plan)
    if previous is not None:
        history = root/'execution_policy_revisions'
        if history.is_symlink():
            raise ValueError('Policy revision directory cannot be a symlink')
        history.mkdir(exist_ok=True)
        if not history.resolve().is_relative_to(root):
            raise ValueError('Policy revision directory escaped its suite')
        revision = history/f'{previous["definition_sha256"]}.json'
        if revision.is_symlink():
            raise ValueError('Policy revision cannot be a symlink')
        if revision.exists():
            if not revision.is_file() or json.loads(revision.read_text(encoding='utf8')) != previous:
                raise ValueError('Existing immutable policy revision differs from its definition')
        else:
            # A disk error must not leave a truncated immutable revision that
            # would prevent the same controller YAML from recovering later.
            _atomic_json(revision, previous)
    _atomic_json(path, policy)
    logging.info('Applied execution policy: %d/%d active runs; checkpoint cleanup=%s',
                 len(active), len(plan['runs']), settings['cleanup_checkpoints'])
    return policy
