"""Materialize independent training runs, execute them and audit their results.

Planning never loads pretrained models or raw data. Execution delegates to the
same preparation/training/evaluation workflow as a single YAML run. A suite is
an immutable base definition; sealed append-only extensions can add seed runs.
Execution ledgers and measured reports track progress without rewriting runs.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile

import yaml

from ..utils.config import dataset_path, path_of, read_config, validate_config

DEFAULT_SEEDS = (42, 123, 2026)
FUSION_CONTROLS = ('text_only', 'image_only', 'concat_mlp', 'late_fusion', 'cross_attention')
MECHANISM_CONTROLS = ('static', 'independent', 'text_to_vision', 'image_to_text',
                      'no_preservation', 'no_relation', 'conditional_gating')
SENSITIVITY_GRID = {
    'model.metric_rank': (8, 16, 32),
    'model.subprototypes_per_class': (2, 3, 5),
    'geometry.trust_radius': (.20, .45, .80),
    'geometry.preservation_strength': (0., .10, .30, .60),
    'geometry.proximal_strength': (.25, .50, 1., 2.),
    'geometry.prototype_softmin_temperature': (.07, .15, .30),
    'geometry.qp_steps': (5, 10, 20, 30, 50),
    'geometry.relational_scale': (.05, .10, .20),
    'geometry.relation_regularizer': (0., .02, .05),
}
METRICS = ('accuracy', 'macro_f1', 'positive_f1', 'positive_precision', 'positive_recall',
           'balanced_accuracy', 'roc_auc',
           'roc_auc_ovr', 'test_loss', 'parameters_total', 'parameters_trainable',
           'parameters_geometry', 'parameters_head', 'argmax_ece_15',
           'multiclass_brier', 'binary_brier', 'test_geom_mean_projected_residual',
           'profile_latency_ms_per_sample', 'profile_peak_vram_gib', 'profile_batch_size')


def _metric_names(cfg):
    inapplicable = ({'roc_auc_ovr'} if cfg['model']['num_classes'] == 2 else
                    {'roc_auc', 'positive_f1', 'positive_precision', 'positive_recall', 'binary_brier'})
    class_metrics = [f'class_{index}_{metric}' for index in range(cfg['model']['num_classes'])
                     for metric in ('precision', 'recall', 'f1_score', 'support')]
    return [metric for metric in METRICS if metric not in inapplicable]+class_metrics


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _digest(value):
    return _digest_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf8'))


def _atomic_json(path, value):
    """Commit a complete ledger/report in one replace, including on Windows."""
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf8', newline='\n',
                                dir=path.parent, prefix=f'.{path.name}.',
                                suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _set(cfg, dotted, value):
    keys=dotted.split('.');section=cfg
    for key in keys[:-1]:section=section[key]
    section[keys[-1]]=value


def _name(value):
    return str(value).replace('.', 'p').replace('-', 'm')


def stamp_scientific_run(cfg, root, variant, seed):
    """Resolve seed-dependent references for explicitly registered new suites.

    Historical plans never contain this marker and retain their exact bytes.
    The matched gate consumes the Full run of the same seed and encoder regime.
    """
    if not cfg['project'].get('scientific_framework', False):
        return cfg
    cfg['project'].update(variant=variant, seed=seed)
    additional=cfg['project']['confirmatory_seed_roster']
    cfg['project']['seed_cohort']='confirmatory' if seed in additional else 'initial'
    matching=cfg['training']['displacement_matching']
    matching['enabled']=bool(cfg['geometry'].get('calibrate_displacement',False))
    matching['reference_run']=str(Path(root)/'runs'/f'full__seed_{seed}')
    return cfg


def variants(cfg, preset, *, custom_variants=None, sensitivity_grid=None,
             sensitivity_interactions=None):
    """Return unique scientifically distinct controls, including a full reference.

    Sensitivity is one-at-a-time plus the two interactions prioritized in the
    report. Default values are deduplicated against the full reference.
    """
    result = [('full', {})]
    if custom_variants is not None and preset != 'custom':
        raise ValueError('Declared variants require preset: custom')
    if (sensitivity_grid is not None or sensitivity_interactions is not None) and preset != 'sensitivity':
        raise ValueError('Declared sensitivity settings require preset: sensitivity')
    if preset == 'custom':
        from .design import custom_design
        result = custom_design(cfg, custom_variants)
    elif preset == 'main':
        result.extend((mode, {'model.fusion_mode': mode}) for mode in FUSION_CONTROLS)
        result.extend((mode, {'model.geometry_mode': mode}) for mode in MECHANISM_CONTROLS)
    elif preset == 'mechanism':
        result.extend((mode, {'model.geometry_mode': mode}) for mode in MECHANISM_CONTROLS)
    elif preset == 'solver':
        result.append(('static_0', {'model.geometry_mode': 'static'}))
        result.extend((f'steps_{step}', {'geometry.qp_steps': step})
                      for step in (5, 10, 20, 30, 50))
    elif preset == 'sensitivity':
        if sensitivity_grid is not None:
            from .design import sensitivity_design
            result = sensitivity_design(cfg, sensitivity_grid,
                                        [] if sensitivity_interactions is None else sensitivity_interactions)
        elif sensitivity_interactions is not None:
            raise ValueError('Declared interactions require sensitivity_grid')
        for key, values in ({} if sensitivity_grid is not None else SENSITIVITY_GRID).items():
            result.extend((f'{key.split(".")[1]}_{_name(value)}', {key: value}) for value in values)
        for radius in (() if sensitivity_grid is not None else SENSITIVITY_GRID['geometry.trust_radius']):
            for strength in SENSITIVITY_GRID['geometry.preservation_strength']:
                result.append((f'trust_{_name(radius)}_preserve_{_name(strength)}',
                               {'geometry.trust_radius': radius, 'geometry.preservation_strength': strength}))
        for rank in (() if sensitivity_grid is not None else SENSITIVITY_GRID['model.metric_rank']):
            for count in SENSITIVITY_GRID['model.subprototypes_per_class']:
                result.append((f'rank_{rank}_prototypes_{count}',
                               {'model.metric_rank': rank, 'model.subprototypes_per_class': count}))
    else:
        raise ValueError('preset must be main, mechanism, solver, sensitivity or custom')
    unique, seen = [], set()
    for name, overrides in result:
        candidate = copy.deepcopy(cfg)
        for key, value in overrides.items():
            _set(candidate, key, value)
        signature = _digest(candidate)
        if signature not in seen:
            seen.add(signature)
            unique.append((name, overrides))
    return unique


def create_plan(config_path, destination, *, preset='main', seeds=DEFAULT_SEEDS,
                only=None, variant_seeds=None, custom_variants=None,
                sensitivity_grid=None, sensitivity_interactions=None,base_overrides=None,
                recover_incomplete=False):
    """Validate all YAMLs, then publish a fresh plan or finish matching configs.

    Each variant is retrained for every seed. The solver preset never disables
    adaptation on a checkpoint that was trained with it.
    Recovery is opt-in for the controller and refuses existing run artifacts.
    """
    cfg = read_config(str(config_path))
    from .design import apply_base_overrides
    cfg=apply_base_overrides(cfg,base_overrides)
    cfg.pop('experiments',None)
    cfg['model']['fusion_mode'] = 'bmrga'
    cfg['model']['geometry_mode'] = 'bmrga'
    cfg['training']['checkpoint']['resume'] = False
    cfg['workflow']['resume_existing'] = True
    cfg['workflow']['evaluate_after_training'] = True
    if preset == 'solver':
        profile = cfg['evaluation'].setdefault('profile', {})
        profile['enabled'] = True
        for key, value in (('batch_size', 8), ('warmup_batches', 5), ('measured_batches', 20)):
            profile.setdefault(key, value)
    if not cfg['training']['checkpoint']['save_best'] or not cfg['evaluation']['test_only_best_checkpoint']:
        raise ValueError('Experiment suites require validation-selected best checkpoints')
    seeds = list(seeds)
    if (not seeds or any(type(seed) is not int or not 0 <= seed <= 2**32-1 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('seeds must be distinct integers in [0,2**32-1]')
    choices = variants(cfg, preset, custom_variants=custom_variants,
                       sensitivity_grid=sensitivity_grid,
                       sensitivity_interactions=sensitivity_interactions)
    if only is not None:
        selected = set(only)
        unknown = selected - {name for name, _ in choices}
        if unknown or not selected:
            raise ValueError(f'Unknown or empty variant selection: {sorted(unknown)}')
        choices = [entry for entry in choices if entry[0] in selected]
    if variant_seeds is not None:
        if not isinstance(variant_seeds, dict) or set(variant_seeds) != {name for name, _ in choices}:
            raise ValueError('variant_seeds must cover exactly the selected variants')
        for name, selected_seeds in variant_seeds.items():
            if (not isinstance(selected_seeds, list) or not selected_seeds
                    or any(type(seed) is not int or seed not in seeds for seed in selected_seeds)
                    or len(set(selected_seeds)) != len(selected_seeds)):
                raise ValueError(f'Invalid seed selection for variant {name}')
        if 'full' in variant_seeds and any(
                not set(selected_seeds).issubset(variant_seeds['full'])
                for selected_seeds in variant_seeds.values()):
            raise ValueError('Full reference must cover every paired ablation seed')
    destination = Path(destination).expanduser()
    if destination.is_symlink():
        raise ValueError('Suite destination cannot be a symlink')
    root = destination.resolve()
    if root.exists() and not recover_incomplete:
        raise FileExistsError(f'Suite destination already exists: {root}')
    plan = {'format_version': 1, 'created_at': _now(), 'preset': preset,
            'dataset': cfg['data']['dataset'], 'seeds': seeds,
            'base_config': str(path_of(str(config_path))), 'base_config_sha256': _digest(cfg),
            'reference_variant': 'full', 'runs': []}
    from .design import declared_design
    design = declared_design(custom_variants, sensitivity_grid, sensitivity_interactions,base_overrides)
    if design:
        plan['declared_design'] = design
    if variant_seeds is not None:
        plan['variant_seeds'] = copy.deepcopy(variant_seeds)
    # Validate the exact serialized YAMLs before creating a suite. A bad later
    # variant must not leave a directory which blocks the next invocation.
    print(f'Validating experiment configurations before publication: {root}', flush=True)
    encoded_configs = {}
    for variant, overrides in choices:
        for seed in (seeds if variant_seeds is None else variant_seeds[variant]):
            identity = f'{variant}__seed_{seed}'
            resolved = copy.deepcopy(cfg)
            for key, value in overrides.items():
                _set(resolved, key, value)
            resolved['project'].update(seed=seed, output_dir=str(root/'runs'), run_name=identity)
            stamp_scientific_run(resolved,root,variant,seed)
            relative = f'configs/{identity}.yaml'
            path = root/relative
            encoded = yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True).encode('utf8')
            loader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
            verified = validate_config(yaml.load(encoded, Loader=loader), source=str(path))
            encoded_configs[path.name] = encoded
            run_dir = path_of(verified['project']['output_dir'])/verified['project']['run_name']
            plan['runs'].append({'id': identity, 'variant': variant, 'seed': seed,
                                 'overrides': overrides, 'config': relative,
                                 'config_sha256': _digest_bytes(encoded),
                                 'run_dir': str(run_dir), 'status': 'pending'})
    plan['definition_sha256'] = _digest({key: value for key, value in plan.items()
                                        if key != 'definition_sha256'})
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.parent/f'.{root.name}.plan.lock'
    try:
        handle = lock.open('x', encoding='utf8')
    except FileExistsError as exc:
        raise FileExistsError(f'Suite initialization lock exists: {lock}; check the other process before retrying') from exc
    try:
        with handle:
            handle.write(json.dumps({'pid': os.getpid(), 'started_at': _now(), 'suite': str(root)}))
            handle.flush()
        if (root/'plan.json').exists():
            if recover_incomplete:
                return load_plan(root)[1]
            raise FileExistsError(f'Suite destination already exists: {root}')
        if root.exists():
            if not recover_incomplete:
                raise FileExistsError(f'Suite destination already exists: {root}')
            _verify_partial_plan(root, encoded_configs)
            print(f'Recovering interrupted suite initialization: {root}; existing matching configs are preserved', flush=True)
        else:
            root.mkdir()
        (root/'configs').mkdir(exist_ok=True)
        for name, encoded in encoded_configs.items():
            path = root/'configs'/name
            if path.exists():
                continue  # Already compared byte-for-byte under this initialization lock.
            temporary = None
            try:
                with NamedTemporaryFile(dir=root.parent, prefix=f'.{root.name}.',
                                        suffix='.yaml.tmp', delete=False) as config_file:
                    temporary = Path(config_file.name)
                    config_file.write(encoded)
                    config_file.flush()
                    os.fsync(config_file.fileno())
                # Publish complete bytes without replacing any existing file.
                os.link(temporary, path)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
        _atomic_json(root/'plan.json', plan)
        print(f'Experiment plan ready: {root/"plan.json"} | {len(plan["runs"])} registered runs; no training executed', flush=True)
        return plan
    finally:
        lock.unlink()


def _verify_partial_plan(root, encoded_configs):
    """Accept only an empty suite or unchanged generated configs, never runs."""
    def refuse(path, reason):
        raise FileExistsError(f'Cannot recover suite without plan.json: {reason}: {path}. '
                              'Existing files are preserved; restore the original plan if runs/results exist')

    if root.is_symlink() or not root.is_dir():
        refuse(root, 'destination is not an ordinary directory')
    for path in root.iterdir():
        if path.name != 'configs' or path.is_symlink() or not path.is_dir():
            refuse(path, 'unexpected artifact (only generated configs are recoverable)')
        for config_file in path.iterdir():
            if (config_file.is_symlink() or not config_file.is_file()
                    or config_file.name not in encoded_configs):
                refuse(config_file, 'unrecognized generated config')
            if config_file.read_bytes() != encoded_configs[config_file.name]:
                refuse(config_file, 'generated config differs from the current YAML design')


def load_plan(directory, *, allow_pending_extension=False):
    root = Path(directory).expanduser().resolve()
    pending = root/'plan_extension.pending.json'
    if (pending.exists() or pending.is_symlink()) and not allow_pending_extension:
        raise ValueError('Pending plan extension: rerun scripts/experiments.py with its controller YAML to recover')
    plan = json.loads((root/'plan.json').read_text(encoding='utf8'))
    if plan.get('format_version') != 1 or not isinstance(plan.get('runs'), list) or not plan['runs']:
        raise ValueError('Unsupported or empty experiment plan')
    if plan.get('definition_sha256') != _digest({key: value for key, value in plan.items()
                                               if key != 'definition_sha256'}):
        raise ValueError('Experiment definition changed after materialization')
    from .extension import load_extension, extension_ancestors
    extension = load_extension(root, plan)
    if extension is not None:
        ancestors = extension_ancestors(root, extension, plan)
        plan['base_run_count'] = len(plan['runs'])
        plan['runs'] = plan['runs']+extension['runs']
        plan['plan_extension_sha256'] = extension['definition_sha256']
        plan['plan_extension_ancestors'] = ancestors
        plan['seeds'] = list(dict.fromkeys(entry['seed'] for entry in plan['runs']))
        plan['variant_seeds'] = {name: [r['seed'] for r in plan['runs'] if r['variant'] == name]
                                 for name in dict.fromkeys(r['variant'] for r in plan['runs'])}
    identifiers, destinations = set(), set()
    for entry in plan['runs']:
        if entry['id'] in identifiers:
            raise ValueError('Duplicate experiment run ID')
        identifiers.add(entry['id'])
        path = (root/entry['config']).resolve()
        if not path.is_relative_to(root/'configs') or not path.is_file():
            raise ValueError('Experiment config must be a file inside this suite/configs')
        if _digest_bytes(path.read_bytes()) != entry['config_sha256']:
            raise ValueError(f'Generated configuration changed: {entry["id"]}')
        cfg = read_config(str(path))
        destination = (path_of(cfg['project']['output_dir'])/cfg['project']['run_name']).resolve()
        if (not destination.is_relative_to(root/'runs') or destination == root/'runs'
                or destination != Path(entry['run_dir']).resolve() or destination in destinations):
            raise ValueError('Run destinations must be unique and confined to suite/runs')
        if cfg['project']['seed'] != entry['seed']:
            raise ValueError('Run seed disagrees with plan')
        destinations.add(destination)
    return root, plan


def _evaluation(root, entry, *, save_history_csv=None):
    """Read only complete, attributable results; partial artifacts are never scores."""
    run = Path(entry['run_dir'])
    if not run.exists() and not run.is_symlink():return None
    cfg = read_config(str(root/entry['config']))
    dest = run/cfg['evaluation']['output_subdir']
    receipt = run/'checkpoint_retention.json'
    archived = receipt.exists() or receipt.is_symlink()
    manifest_path = dest/'evaluation_manifest.yaml'
    if not manifest_path.exists():
        if archived:
            raise ValueError('Archived result is missing its completed evaluation manifest; never retrain retired weights')
        return None
    manifest = yaml.safe_load(manifest_path.read_text(encoding='utf8'))
    if not isinstance(manifest, dict) or manifest.get('status') != 'complete':
        if archived:
            raise ValueError('Archived evaluation is incomplete or damaged; never retrain retired weights')
        return None
    saved = yaml.safe_load((dest/'evaluation_config.yaml').read_text(encoding='utf8'))
    if saved != cfg:
        effective = copy.deepcopy(cfg)
        if save_history_csv is not None:
            effective['logging']['save_history_csv'] = save_history_csv
        if saved != effective:
            raise ValueError(f'Evaluation configuration differs from plan: {entry["id"]}')
        # Only the explicit policy's reporting flag may differ. Retention checks
        # use the actual saved config, preserving old receipts/history evidence.
        cfg = saved
    identity = manifest['identity']
    from ..engine.research_artifacts import verify_research
    verify_research(dest,cfg,identity,manifest.get('test_fingerprints',{}))
    expected = {'dataset': cfg['data']['dataset'], 'run_name': cfg['project']['run_name'],
                'seed': entry['seed'], 'geometry_mode': cfg['model']['geometry_mode'],
                'fusion_mode': cfg['model']['fusion_mode'],
                'data_protocol': cfg['data'].get('split_protocol', 'official'),
                'checkpoint_kind': 'best', 'threshold_source': 'validation'}
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Evaluation provenance differs from plan: {entry["id"]}')
    checksum = identity.get('checkpoint_sha256', '')
    if len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
        raise ValueError('Evaluation checkpoint must have a SHA-256 identity')
    with (dest/'summary.csv').open(encoding='utf8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if [row.get('split') for row in rows] != cfg['data']['test_splits']:
        raise ValueError('Evaluation summary must contain exactly the declared test splits')
    fingerprints = manifest.get('test_fingerprints', {})
    if set(fingerprints) != set(cfg['data']['test_splits']):
        raise ValueError('Evaluation lacks exact test fingerprint coverage')
    for row in rows:
        if (row.get('checkpoint_sha256') != checksum or int(row.get('seed', -1)) != entry['seed']
                or row.get('run_name') != entry['id'] or row.get('dataset') != cfg['data']['dataset']
                or row.get('geometry_mode') != cfg['model']['geometry_mode']
                or row.get('fusion_mode') != cfg['model']['fusion_mode']
                or row.get('data_protocol') != cfg['data'].get('split_protocol', 'official')
                or row.get('threshold_source') != 'validation'
                or float(row.get('threshold', 'nan')) != identity['threshold']):
            raise ValueError('Summary row provenance disagrees with evaluation manifest')
        for metric in ('accuracy', 'macro_f1'):
            try:
                value = float(row[metric])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Evaluation lacks required measured metric: {metric}') from exc
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Evaluation metric {metric} must be finite and in [0,1]')
        finger = fingerprints[row['split']]
        if (not isinstance(finger, dict) or not finger.get('sha256')
                or int(row['samples']) != finger.get('samples')):
            raise ValueError('Test fingerprint sample count differs from summary')
        for metric in _metric_names(cfg):
            if row.get(metric) not in (None, '') and not math.isfinite(float(row[metric])):
                raise ValueError(f'Nonfinite measured metric: {metric}')
    profile = None
    if cfg['evaluation'].get('profile', {}).get('enabled', False):
        profile_path = dest/'inference_profile.yaml'
        if not profile_path.is_file():
            raise ValueError('Configured profiling lacks its measured inference_profile.yaml')
        profile = yaml.safe_load(profile_path.read_text(encoding='utf8'))
        if (not isinstance(profile, dict) or profile.get('timing_scope') != 'model_forward_only_fixed_preprocessed_device_batch'
                or not isinstance(profile.get('latency_ms_per_sample'), (int, float))
                or not math.isfinite(profile['latency_ms_per_sample']) or profile['latency_ms_per_sample'] <= 0):
            raise ValueError('Measured inference profile is incomplete or invalid')
        for row in rows:
            if (float(row.get('profile_latency_ms_per_sample', 'nan')) != profile['latency_ms_per_sample']
                    or int(row.get('profile_batch_size', 0)) != profile['batch_size']):
                raise ValueError('Summary profile metrics disagree with their measured artifact')
    result = {'config': cfg, 'manifest': manifest, 'rows': rows, 'profile': profile}
    # A receipt preserves attributable results after user-authorized weight deletion.
    from .retention import verify_archived_result
    verify_archived_result(Path(entry['run_dir']), cfg, result)
    return result


def _verify_live_evaluation(cfg, result):
    """Require the current checkpoint and prepared test bytes to match evaluation.

    This check is intentionally execution-only: archived result aggregation can
    remain usable after moving raw data or checkpoints off the current machine.
    """
    from ..data.schema import validate_records, fingerprint
    from ..engine.evaluation import records_identity
    from ..utils.io import read_jsonl

    run = path_of(cfg['project']['output_dir'])/cfg['project']['run_name']
    from .retention import verify_archived_result
    receipt = verify_archived_result(run, cfg, result)
    checkpoint = run/('best.pt' if cfg['evaluation']['test_only_best_checkpoint'] else 'last.pt')
    if receipt is None and not checkpoint.is_file():
        raise FileNotFoundError(f'Completed evaluation lacks its current selected checkpoint: {checkpoint}')
    if receipt is None:
        before = checkpoint.stat()
        checksum = hashlib.sha256()
        with checkpoint.open('rb') as handle:
            for chunk in iter(lambda: handle.read(cfg['evaluation']['hash_chunk_bytes']), b''):
                checksum.update(chunk)
        if checksum.hexdigest() != result['manifest']['identity']['checkpoint_sha256']:
            raise ValueError('Current selected checkpoint differs from completed evaluation')
    prepared = dataset_path(cfg, cfg['data']['prepared_dir'])
    verified_records = {}
    for split in cfg['data']['test_splits']:
        rows = read_jsonl(prepared/f'{split}.jsonl')
        validate_records(rows, cfg, split)
        current = records_identity(rows, cfg, split)
        if current != result['manifest']['test_fingerprints'].get(split):
            raise ValueError(f'Current test records/images differ from completed evaluation: {split}')
        verified_records[split] = {row['id']: {'target': row['label'], 'pair_sha256': fingerprint(row)}
                                   for row in rows}
    if receipt is None:
        after = checkpoint.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise RuntimeError('Selected checkpoint changed during live reuse verification')
    result['_verified_test_records'] = verified_records


@contextmanager
def _suite_lock(root):
    lock = root/'.execution.lock'
    with lock.open('x', encoding='utf8') as handle:
        handle.write(json.dumps({'pid': os.getpid(), 'started_at': _now()}))
    try:
        yield
    finally:
        lock.unlink()


def _active_entries(root, plan):
    from .policy import load_execution_policy, selected_run_ids
    policy = load_execution_policy(root, plan)
    active_ids = set(selected_run_ids(plan, policy))
    return policy, [entry for entry in plan['runs'] if entry['id'] in active_ids]


def _archive_completed(root, plan, *, verify_function=None):
    """Free only validated completed-run weights, including inactive old seeds."""
    from tqdm.auto import tqdm
    from .retention import archive_checkpoints,retention_options
    verifier = _verify_live_evaluation if verify_function is None else verify_function
    policy, _ = _active_entries(root, plan)
    history_csv = policy['settings'].get('save_history_csv') if policy else None
    completed = []
    for entry in tqdm(plan['runs'], desc='Verify completed runs and reclaim checkpoints', unit='run'):
        result = _evaluation(root, entry, save_history_csv=history_csv)
        if result is None:
            continue
        if result['config']['project'].get('scientific_framework',False):
            from .scientific import _check_completed_source
            _check_completed_source(entry,result['config']['evaluation']['output_subdir'])
        verifier(result['config'], result)
        receipt = archive_checkpoints(Path(entry['run_dir']), result['config'], result,
                                      **retention_options(policy,entry['id']))
        completed.append({'run_id': entry['id'], 'receipt': receipt})
    return completed


def execute_plan(directory, *, only=None, continue_on_error=False, run_function=None,
                 verify_function=None, restart_incomplete_after_code_update=False,
                 expected_policy_sha256=None):
    """Run sequentially on the current machine, preserving verified resume state.

    A completed run is skipped only after auditing its actual evaluation. An
    interrupted/failed run is retried through production epoch-boundary resume.
    A lock refuses concurrent writers; stale locks require deliberate removal.
    Injected test workflows must explicitly inject a verifier when using synthetic
    checkpoint/data artifacts; production always uses live byte verification.
    """
    root, plan = load_plan(directory)
    policy, active = _active_entries(root, plan)
    active_ids = {entry['id'] for entry in active}
    selected = set(only) if only is not None else active_ids
    if not selected or selected - active_ids:
        raise ValueError('only must select existing nonempty active run IDs')
    cleanup = bool(policy and policy['settings']['cleanup_checkpoints'])
    history_csv = policy['settings'].get('save_history_csv') if policy else None
    if run_function is None:
        from ..engine.workflow import run as run_function
    if verify_function is None:
        verify_function = _verify_live_evaluation
    lock = root/'.execution.lock'
    with lock.open('x', encoding='utf8') as handle:
        handle.write(json.dumps({'pid': os.getpid(), 'started_at': _now()}))
    ledger_path = root/'execution.json'
    try:
        locked_policy, _ = _active_entries(root, plan)
        if locked_policy != policy:
            raise RuntimeError('Execution policy changed while acquiring the suite lock; retry')
        if expected_policy_sha256 is not None and (
                policy is None or policy['definition_sha256'] != expected_policy_sha256):
            raise ValueError('Execution policy differs from the YAML configuration just applied')
        ledger = (json.loads(ledger_path.read_text(encoding='utf8')) if ledger_path.exists()
                  else {'definition_sha256': plan['definition_sha256'], 'runs': {}})
        if ledger.get('definition_sha256') != plan['definition_sha256']:
            raise ValueError('Execution ledger belongs to a different experiment definition')
        for entry in plan['runs']:
            if entry['id'] not in selected:
                continue
            completed = _evaluation(root, entry, save_history_csv=history_csv)
            if completed is not None:
                verify_function(completed['config'], completed)
                if cleanup:
                    from .retention import archive_checkpoints,retention_options
                    receipt = archive_checkpoints(Path(entry['run_dir']), completed['config'], completed,
                                                  **retention_options(policy,entry['id']))
                existing = ledger['runs'].setdefault(entry['id'], {})
                existing.update(status='complete', verified_at=_now())
                if cleanup:
                    existing['checkpoint_retention'] = receipt['status']
                _atomic_json(ledger_path, ledger)
                if policy:
                    summarize_plan(root)
                continue
            record = {'status': 'running', 'started_at': _now(),
                      'attempt': ledger['runs'].get(entry['id'], {}).get('attempt', 0)+1}
            ledger['runs'][entry['id']] = record
            _atomic_json(ledger_path, ledger)
            try:
                effective = read_config(str(root/entry['config']))
                if history_csv is not None:
                    effective['logging']['save_history_csv'] = history_csv
                from ..engine.evaluation_recovery import prepare_terminal_evaluation_repair
                evaluation_repair = prepare_terminal_evaluation_repair(effective)
                if evaluation_repair:
                    record['evaluation_only_recovery'] = True
                    _atomic_json(ledger_path, ledger)
                if restart_incomplete_after_code_update and not evaluation_repair:
                    from .controller import _preserve_changed_source_attempt
                    preserved = _preserve_changed_source_attempt(root, entry)
                    if preserved:
                        record['preserved_interrupted_attempt'] = preserved
                        _atomic_json(ledger_path, ledger)
                run_function(effective)
                completed = _evaluation(root, entry, save_history_csv=history_csv)
                if completed is None:
                    raise RuntimeError('Workflow returned without complete evaluation artifacts')
                verify_function(completed['config'], completed)
                # Serialize measured summaries before releasing the weights.
                if policy:
                    summarize_plan(root)
                if cleanup:
                    from .retention import archive_checkpoints,retention_options
                    receipt = archive_checkpoints(Path(entry['run_dir']), completed['config'], completed,
                                                  **retention_options(policy,entry['id']))
                    record['checkpoint_retention'] = receipt['status']
                record.update(status='complete', finished_at=_now())
            except Exception as exc:
                record.update(status='failed', finished_at=_now(), error=f'{type(exc).__name__}: {exc}')
                _atomic_json(ledger_path, ledger)
                if not continue_on_error:
                    raise
            _atomic_json(ledger_path, ledger)
        return ledger
    finally:
        lock.unlink()


def _mean_sd(values):
    return (statistics.mean(values) if values else 'TBD',
            statistics.stdev(values) if len(values) >= 2 else 'TBD')


def _write_suite_table(path, rows, fields):
    """An explicit header represents zero completed runs, never fabricated scores."""
    from ..utils.io import write_csv, _atomic_file
    if rows:
        write_csv(path, rows, fieldnames=fields)
    else:
        with _atomic_file(path) as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()


def summarize_plan(directory):
    """Aggregate real measurements with matched-seed deltas and honest missingness.

    OOD statistics average split scores within a seed first, then compute SD
    across training seeds. Repeated real articles across OOD splits are never
    treated as independent Bernoulli observations.
    """
    root, plan = load_plan(directory)
    policy, entries = _active_entries(root, plan)
    history_csv = policy['settings'].get('save_history_csv') if policy else None
    records, measured, fingerprint_reference, profile_reference = [], {}, None, None
    flat_results = []
    variants_order = list(dict.fromkeys(entry['variant'] for entry in entries))
    for entry in entries:
        result = _evaluation(root, entry, save_history_csv=history_csv)
        status = 'pending'
        if result is not None:
            profile = result['profile']
            if profile is not None:
                fields = ('device_name', 'torch_version', 'cpu_threads', 'precision', 'tf32',
                          'batch_size', 'input_shapes', 'warmup_batches', 'measured_batches', 'timing_scope')
                if any(key not in profile for key in fields):
                    raise ValueError('Profile lacks hardware/numerical comparison provenance')
                if (not isinstance(profile['device_name'], str)
                        or profile['device_name'].strip().casefold() in ('', 'cpu', 'unknown_cpu')):
                    raise ValueError('Profile requires an identifiable hardware device, not a generic CPU name')
                profile_signature = {key: profile[key] for key in fields}
                if profile_reference is None:
                    profile_reference = profile_signature
                elif profile_signature != profile_reference:
                    raise ValueError('Cannot aggregate profiles from different hardware, numerics or input budgets')
            fingerprints = result['manifest']['test_fingerprints']
            if fingerprint_reference is None:
                fingerprint_reference = fingerprints
            elif fingerprints != fingerprint_reference:
                raise ValueError('Cannot compare experiments with different test records/images')
            status = 'complete'
            flat_results.extend({'variant': entry['variant'], **row} for row in result['rows'])
            groups = {row['split']: [row] for row in result['rows']}
            if plan['dataset'] == 'mirage_news':
                groups['ood_mean'] = [row for row in result['rows'] if row['split'].startswith(('test2_', 'test3_', 'test4_', 'test5_'))]
                if len(groups['ood_mean']) != 4:
                    raise ValueError('MiRAGeNews OOD mean requires exactly Test2–Test5')
            for scope, rows in groups.items():
                for metric in _metric_names(result['config']):
                    values = [float(row[metric]) for row in rows if row.get(metric) not in (None, '')]
                    if len(values) == len(rows):
                        measured[(entry['variant'], entry['seed'], scope, metric)] = statistics.mean(values)
        records.append({'run_id': entry['id'], 'variant': entry['variant'], 'seed': entry['seed'], 'status': status})
    cfg = read_config(str(root/plan['runs'][0]['config']))
    scopes = list(cfg['data']['test_splits'])+(['ood_mean'] if plan['dataset'] == 'mirage_news' else [])
    metrics = _metric_names(cfg)
    aggregate = []
    for variant in variants_order:
        expected = [entry['seed'] for entry in entries if entry['variant'] == variant]
        for scope in scopes:
            for metric in metrics:
                scores = [measured[(variant, seed, scope, metric)] for seed in expected
                          if (variant, seed, scope, metric) in measured]
                paired = [measured[(variant, seed, scope, metric)]-measured[('full', seed, scope, metric)]
                          for seed in expected if (variant, seed, scope, metric) in measured
                          and ('full', seed, scope, metric) in measured]
                mean, sd = _mean_sd(scores)
                delta, delta_sd = _mean_sd(paired)
                aggregate.append({'variant': variant, 'scope': scope, 'metric': metric,
                                  'completed_seeds': len(scores), 'expected_seeds': len(expected),
                                  'mean': mean, 'sample_sd': sd, 'paired_seeds': len(paired),
                                  'delta_vs_full': delta, 'delta_sample_sd': delta_sd})
    from ..utils.io import write_csv
    write_csv(root/'aggregate.csv', aggregate, fieldnames=list(aggregate[0]))
    flat_fields = list(dict.fromkeys(key for row in flat_results for key in row)) or [
        'variant', 'run_name', 'seed', 'split', 'checkpoint_sha256', 'threshold', 'samples', 'accuracy', 'macro_f1']
    _write_suite_table(root/'summary.csv', flat_results, flat_fields)
    inactive = []
    inactive_results = []
    active_ids = {entry['id'] for entry in entries}
    for entry in plan['runs']:
        if entry['id'] not in active_ids:
            result = _evaluation(root, entry, save_history_csv=history_csv)
            if result:
                inactive_results.extend({'variant': entry['variant'], **row} for row in result['rows'])
            inactive.append({'run_id': entry['id'], 'variant': entry['variant'], 'seed': entry['seed'],
                             'status': 'complete' if result else 'not_evaluated',
                             'reason': 'outside active seed policy; existing artifacts preserved'})
    if policy:
        _write_suite_table(root/'inactive_runs.csv', inactive,
                           ['run_id', 'variant', 'seed', 'status', 'reason'])
        inactive_fields = list(dict.fromkeys(key for row in inactive_results for key in row)) or flat_fields
        _write_suite_table(root/'inactive_summary.csv', inactive_results, inactive_fields)
    report = {'definition_sha256': plan['definition_sha256'], 'generated_at': _now(),
              'runs': records, 'aggregate': aggregate,
              'inactive_runs': inactive,
              'original_run_count': plan.get('base_run_count', len(plan['runs'])),
              'available_run_count': len(plan['runs']), 'active_run_count': len(entries),
              'notes': ['Scores retain original units (classification scores 0–1; losses unscaled).',
                        'SD uses n-1 and is TBD for fewer than two measured training seeds.',
                        'Delta is variant minus full over paired available seeds only.',
                        'OOD mean averages four split scores per seed, without pooled independent-article intervals.',
                        'Missing or incomplete runs remain TBD; literature/old document scores are never imported.',
                        'Single-seed controls have no measured seed SD and only one paired delta.',
                        'Inactive old extra-seed runs are preserved separately and not counted as planned replications.']}
    if policy:
        report['execution_policy_sha256'] = policy['definition_sha256']
    if 'plan_extension_sha256' in plan:
        report['plan_extension_sha256'] = plan['plan_extension_sha256']
    if cfg['evaluation'].get('research',{}).get('enabled',False):
        from .research_results import write_research_tables
        report['research']=write_research_tables(root,plan,entries,flat_results,
            [row['run_id'] for row in records if row['status']=='complete'],cfg)
    _atomic_json(root/'report.json', report)
    visible = [row for row in aggregate if row['metric'] in ('accuracy', 'macro_f1', 'positive_f1')]
    lines = ['# Measured experiment results', '', *report['notes'], '',
             '| Variant | Split | Metric | Seeds | Mean | SD | Paired seeds | Delta vs full |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in visible:
        display = lambda value: f'{value:.6f}' if isinstance(value, float) else str(value)
        lines.append(f'| {row["variant"]} | {row["scope"]} | {row["metric"]} | '
                     f'{row["completed_seeds"]}/{row["expected_seeds"]} | {display(row["mean"])} | '
                     f'{display(row["sample_sd"])} | {row["paired_seeds"]} | {display(row["delta_vs_full"])} |')
    (root/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    return report
