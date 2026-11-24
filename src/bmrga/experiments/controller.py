"""YAML experiment continuation and explicit preservation of old partial attempts."""
from __future__ import annotations
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import yaml
from ..utils.config import path_of, read_config
from .suite import (create_plan, load_plan, variants, summarize_plan,
                    execute_plan, _suite_lock, _archive_completed,
                    _digest, _atomic_json, _now)


def configure_experiments(config_path, *, verify_function=None,settings_override=None):
    """Apply a YAML execution policy without rewriting existing scientific runs."""
    from .policy import apply_execution_policy, variant_seed_selection
    from .extension import recover_pending_extension, extend_seed_plan
    path = path_of(str(config_path))
    settings = yaml.safe_load(path.read_text(encoding='utf8')) if settings_override is None else copy.deepcopy(settings_override)
    fields = {'action', 'base_config', 'suite_dir', 'preset', 'seeds', 'single_seed',
              'multiseed_variants', 'cleanup_checkpoints', 'continue_on_error',
              'restart_incomplete_after_code_update'}
    optional = {'variants', 'sensitivity_grid', 'sensitivity_interactions','base_overrides','variant_seeds','retention'}
    if not isinstance(settings, dict) or not fields.issubset(settings) or set(settings)-fields-optional:
        raise ValueError('Experiment YAML must declare required fields: '+', '.join(sorted(fields)))
    if settings['action'] not in ('configure', 'execute', 'summarize'):
        raise ValueError('Experiment action must be configure, execute or summarize')
    for key in ('continue_on_error', 'restart_incomplete_after_code_update', 'cleanup_checkpoints'):
        if type(settings[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    base = read_config(str(settings['base_config']))
    from .design import apply_base_overrides
    base=apply_base_overrides(base,settings.get('base_overrides'))
    base.pop('experiments',None)
    design_options = {'custom_variants': settings.get('variants'),
                      'sensitivity_grid': settings.get('sensitivity_grid'),
                      'sensitivity_interactions': settings.get('sensitivity_interactions')}
    choices = variants(base, settings['preset'], **design_options)
    selection = variant_seed_selection([name for name, _ in choices], settings['seeds'],
                                       settings['single_seed'], settings['multiseed_variants'],
                                       variant_seeds=settings.get('variant_seeds'))
    root = path_of(str(settings['suite_dir'])).resolve()
    if settings['action'] == 'summarize':
        return {'settings': settings, 'root': root, 'report': summarize_plan(root)}
    if not (root/'plan.json').exists():
        create_plan(settings['base_config'], root, preset=settings['preset'],
                    seeds=settings['seeds'], variant_seeds=selection,
                    base_overrides=settings.get('base_overrides'), recover_incomplete=True,
                    **design_options)
    root, plan = load_plan(root, allow_pending_extension=True)
    if plan['dataset'] != base['data']['dataset'] or plan['preset'] != settings['preset']:
        raise ValueError('Existing suite dataset/preset differs from the experiment YAML')
    from .design import declared_design
    if plan.get('declared_design', {}) != declared_design(**design_options,base_overrides=settings.get('base_overrides')):
        raise ValueError('Existing suite declared scientific design differs; select a fresh suite directory')
    normalized = copy.deepcopy(base)
    normalized['model'].update(fusion_mode='bmrga', geometry_mode='bmrga')
    normalized['training']['checkpoint']['resume'] = False
    normalized['workflow'].update(resume_existing=True, evaluate_after_training=True)
    if settings['preset'] == 'solver':
        profile = normalized['evaluation'].setdefault('profile', {})
        profile['enabled'] = True
        for key, value in (('batch_size', 8), ('warmup_batches', 5), ('measured_batches', 20)):
            profile.setdefault(key, value)
    if _digest(normalized) != plan['base_config_sha256']:
        legacy = copy.deepcopy(normalized)
        legacy['logging']['save_history_csv'] = True
        if (normalized['logging']['save_history_csv'] is not False
                or _digest(legacy) != plan['base_config_sha256']):
            raise ValueError('Existing suite scientific base configuration differs; old results/configs are never rewritten')
        print('Applying test-only CSV export to future runs; original plan/result configurations remain unchanged', flush=True)
    # Do not change any old generated YAML: its exact bytes bind checkpoints/results.
    policy_settings = {key: settings[key] for key in
                       ('seeds', 'single_seed', 'multiseed_variants', 'cleanup_checkpoints')}
    policy_settings['save_history_csv'] = base['logging']['save_history_csv']
    if 'variant_seeds' in settings:policy_settings['variant_seeds']=copy.deepcopy(settings['variant_seeds'])
    if 'retention' in settings:policy_settings['retention']=copy.deepcopy(settings['retention'])
    with _suite_lock(root):
        # Resolve any interrupted append before loading/validating the effective
        # catalog. Base plan/config bytes and execution ledger identity stay fixed.
        _, locked_plan = load_plan(root, allow_pending_extension=True)
        if locked_plan['definition_sha256'] != plan['definition_sha256']:
            raise RuntimeError('Base plan changed while acquiring the suite lock; retry')
        base_plan = json.loads((root/'plan.json').read_text(encoding='utf8'))
        recover_pending_extension(root, base_plan)
        root, plan = load_plan(root)
        if extend_seed_plan(root, plan, selection):
            root, plan = load_plan(root)
        policy = apply_execution_policy(root, plan, policy_settings, source_config_path=path)
        active_count = len(selection['full']) + sum(len(value) for key, value in selection.items() if key != 'full')
        print(f'Experiment policy: {active_count} active runs / {len(plan["runs"])} available runs; '
              f'multiseed={settings["multiseed_variants"]}; checkpoint cleanup={settings["cleanup_checkpoints"]}', flush=True)
        # Existing extra-seed evaluations remain available and their weights can
        # be reclaimed too. Partial/unselected training states are left untouched.
        report = summarize_plan(root)
        if settings['cleanup_checkpoints']:
            _archive_completed(root, plan, verify_function=verify_function)
            report = summarize_plan(root)
    return {'settings': settings, 'root': root, 'plan': plan, 'policy': policy, 'report': report}


def run_experiment_config(config_path,*,settings_override=None):
    configured = configure_experiments(config_path,settings_override=settings_override)
    settings, root = configured['settings'], configured['root']
    if settings['action'] == 'execute':
        execute_plan(root, continue_on_error=settings['continue_on_error'],
                     restart_incomplete_after_code_update=settings['restart_incomplete_after_code_update'],
                     expected_policy_sha256=configured['policy']['definition_sha256'])
        return summarize_plan(root)
    return configured['report']


def _current_source_identity():
    """Same byte identity as checkpoint.py, without changing resume validation."""
    from ..utils.config import ROOT
    digest = hashlib.sha256()
    files = sorted((ROOT/'src'/'bmrga').rglob('*.py'))+sorted((ROOT/'scripts').glob('*.py'))+[ROOT/'requirements.txt']
    for path in files:
        relative = str(path.relative_to(ROOT)).replace('\\', '/').encode('utf8')
        contents = path.read_bytes()
        digest.update(len(relative).to_bytes(8, 'big')+relative)
        digest.update(len(contents).to_bytes(8, 'big')+contents)
    return digest.hexdigest()


def _preserve_changed_source_attempt(root, entry):
    """Keep an interrupted old-source attempt intact and start a fresh run.

    This is an explicit restart, never an exception to exact checkpoint resume.
    Only a named incomplete run inside this locked suite can be relocated.
    """
    run = Path(entry['run_dir'])
    if not run.exists():
        return None
    if run.is_symlink():
        raise ValueError('Interrupted run cannot be a symlink')
    if (run/'checkpoint_retention.json').exists() or (run/'checkpoint_retention.json').is_symlink():
        raise ValueError('Archived result artifacts are incomplete; never restart over retired weights')
    marker = run/'environment_versions.yaml'
    if marker.is_symlink():
        raise ValueError('Incomplete-run source identity cannot be a symlink')
    if not marker.is_file():
        return None
    saved = yaml.safe_load(marker.read_text(encoding='utf8'))
    old_source = saved.get('source_sha256') if isinstance(saved, dict) else None
    if (not isinstance(old_source, str) or len(old_source) != 64
            or any(character not in '0123456789abcdef' for character in old_source)):
        raise ValueError('Incomplete run has no valid recorded source identity')
    current = _current_source_identity()
    if old_source == current:
        return None
    root = root.resolve()
    if (run.is_symlink() or not run.resolve().is_relative_to(root/'runs')
            or run.resolve() == root/'runs'):
        raise ValueError('Interrupted run must be confined to this suite/runs')
    destination_root = root/'interrupted_runs'
    if destination_root.is_symlink():
        raise ValueError('Interrupted-run archive cannot be a symlink')
    destination_root.mkdir(exist_ok=True)
    if not destination_root.resolve().is_relative_to(root):
        raise ValueError('Interrupted-run archive escaped the suite')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target = destination_root/f'{entry["id"]}__{stamp}'
    if target.exists() or not target.resolve().is_relative_to(destination_root.resolve()):
        raise ValueError('Unsafe interrupted-run destination')
    receipt = {'status': 'preserving', 'run_id': entry['id'], 'source': str(run),
               'destination': str(target), 'old_source_sha256': old_source,
               'new_source_sha256': current, 'created_at': _now(),
               'reason': 'explicit fresh restart after source change; original attempt preserved, no checkpoints deleted'}
    path = destination_root/f'{target.name}.json'
    _atomic_json(path, receipt)
    run.rename(target)
    receipt['status'] = 'preserved'
    _atomic_json(path, receipt)
    print(f'Preserved interrupted old-source attempt at {target}; restarting {entry["id"]} from initialization', flush=True)
    return str(target)
