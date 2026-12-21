"""Paired supplementary evaluation using the registered DIVERGE recipe."""
from __future__ import annotations

from copy import deepcopy
import shutil
from statistics import mean, stdev
from types import SimpleNamespace

from diverge import protocol
from diverge.artifacts import approval_details, receipt, save_receipt, seed_directory, write_approval_yaml, write_results_zip
from diverge.config import read_config
from diverge.datasets import mami
from diverge.records import ROOT, digest, file_hash, project_path, read_sealed, regular_path, sealed, write_immutable, write_json


DATASET = 'mami'
ARMS = ['PR', 'AFFINE', 'EVIDENCE_ONLY']
READOUTS = {arm: ('native', 'base', 'evidence') if arm == 'PR' else ('native',) for arm in ARMS}


def load(path):
    profile = regular_path(project_path(path), ROOT)
    base = read_config(profile)
    settings = base.get('external')
    if (base['data']['dataset'] != DATASET or not isinstance(settings, dict)
            or set(settings) != {'protocol_id', 'study_config', 'bundle', 'arms', 'seeds'}
            or settings['protocol_id'] != 'mami_task_a' or settings['arms'] != ARMS
            or settings['seeds'] != [7, 13, 42, 44, 46]):
        raise ValueError('Use the MAMI Task A benchmark profile and registered paired roster')
    bundle = settings['bundle']
    if (not isinstance(bundle, dict) or set(bundle) != {'google_drive_file_id', 'archive_path'}
            or any(not isinstance(value, str) or not value.strip() for value in bundle.values())):
        raise ValueError('Specify the MAMI bundle ID and cache archive')
    parent = protocol.load(settings['study_config'])
    spec = {**parent, 'protocol_id': settings['protocol_id'], 'arms': settings['arms'],
            'seeds': settings['seeds'], 'datasets': {DATASET: {'test_splits': ['test']}},
            'profile': profile.relative_to(ROOT).as_posix(), 'scope': 'external_supplementary_task_a'}
    spec['execution']['test_exposure'] = 'supplementary_official_test'
    protocol.validate_output(spec)
    cfg = deepcopy(spec['model'])
    cfg['roles'].update(seed=spec['role_seed'], source_ids_authoritative=False)
    base['training'].update(max_workers=spec['execution']['max_workers'],
                            max_cpu_threads=spec['execution']['max_cpu_threads'])
    from diverge.model_config import validate
    validate(cfg, base)
    base['model']['local_files_only'] = True
    base['project']['output_dir'] = str(protocol.root(spec)/DATASET)
    return spec, cfg, base


def plan(spec, cfg, base):
    return {'dataset': DATASET, 'task': 'SemEval-2022 Task 5 Sub-task A', 'scope': spec['scope'],
            'training': 'fresh paired branches from one common base/evidence warm-up per seed',
            'arms': spec['arms'], 'seeds': spec['seeds'], 'official_sample_counts': mami.COUNTS,
            'shared_warmups': len(spec['seeds']), 'final_models': len(spec['seeds'])*len(spec['arms']),
            'primary_metric': 'macro_f1', 'test_views': ['clean'],
            'geometry_certificate_cases_per_seed': 2*spec['execution']['numerical_samples'],
            'output_root': str(protocol.root(spec)), 'official_test_authorized': False}


def _cohort(spec, seed):
    return seed_directory(protocol.root(spec), DATASET, seed)


def _inputs(base):
    root = mami.raw_root(base)
    return {split: file_hash(regular_path(root/path, root)) for split, path in mami.SOURCE_TABLES.items()}


def _source_inventory(cfg, base):
    from diverge.datasets.membership import input_records
    root = mami.raw_root(base)
    rows = {split: mami.source_rows(root, split) for split in mami.COUNTS}
    signatures = input_records({s: SimpleNamespace(rows=r) for s, r in rows.items()}, cfg, base)
    return rows, [{k: v for k, v in item.items() if k not in ('normalized_text', 'phash')}
                  for item in signatures]


def _roles(spec, cfg, base, rows, membership, *, processors=False):
    from diverge.datasets.loader import ImageTextDataset
    from diverge.datasets.roles import build_roles, cached_roles
    dropped = {r['train_id'] for r in membership['training_exclusions']}
    if processors:
        from diverge.encoders import load_processors
        tokenizer, processor = load_processors(base)
    else:
        tokenizer = processor = None
    kept = [r for r in rows['train'] if r['id'] not in dropped]
    dataset = ImageTextDataset.from_reviewed_rows(base, 'train', kept, tokenizer, processor)
    target = protocol.root(spec)/'train_roles.json'
    allocate = cached_roles if target.exists() else build_roles
    roles, proof = allocate(dataset, cfg, base, target)
    return roles, proof


def _training_template(spec, reg):
    return write_approval_yaml(protocol.root(spec)/'approve_training.yaml', action='approve_external_training',
        specification=spec['profile'], request_sha256=reg['sha256'],
        rationale='Approve the paired MAMI Task A models and the reviewed exact-pair exclusions from official train.')


def _renew_preflight_registration(root, reg, source):
    """Register a preflight repair before training produces any run artifacts."""
    previous = reg['source']
    old_files, new_files = previous['parent_files'], source['parent_files']
    changed = {name for name in old_files.keys() | new_files.keys()
               if old_files.get(name) != new_files.get(name)}
    preflight_files = {'src/diverge/environment.py', 'src/diverge/external.py'}
    if (previous['files'] != source['files'] or 'src/diverge/environment.py' not in changed
            or not changed <= preflight_files):
        raise ValueError('Source changes exceed the MAMI preflight repair scope')
    if any((root/name).exists() for name in (DATASET+'/runs', DATASET+'/seeds',
            'access_request.json', 'access_approval.json', 'approve_evaluation.yaml', 'exports')):
        raise ValueError('An existing MAMI run requires its registered source revision')

    archive = root/'registration_history'/reg['sha256']
    archived_reg = regular_path(archive/'registration.json', root, exists=False)
    write_immutable(archived_reg, reg)
    for name in ('approve_training.yaml', 'training_approval.json', 'preflight.json'):
        active = regular_path(root/name, root, exists=False)
        if not active.exists():
            continue
        saved = regular_path(archive/name, root, exists=False)
        if saved.exists():
            if file_hash(saved) != file_hash(active):
                raise ValueError(f'Archived MAMI record differs: {saved}')
            active.unlink()
        else:
            active.rename(saved)
    renewed = sealed({**{key: value for key, value in reg.items() if key != 'sha256'},
        'source': source, 'previous_registration_sha256': reg['sha256']})
    write_json(root/'registration.json', renewed)
    return renewed


def prepare(spec, cfg, base):
    from diverge.core.provenance import config_identity, numerical_environment
    root = protocol.root(spec)
    if (root/'registration.json').exists():
        reg = read_sealed(root/'registration.json')
        _verify_registered_inputs(spec, cfg, base, reg)
        source = protocol.source_identity()
        if reg['source'] != source:
            reg = _renew_preflight_registration(root, reg, source)
    else:
        tables = _inputs(base)
        rows, signatures = _source_inventory(cfg, base)
        if _inputs(base) != tables:
            raise ValueError('MAMI source annotations changed during preparation')
        gold = mami.gold_artifact(mami.raw_root(base))
        membership = sealed({**mami.exact_overlap(signatures), 'records': signatures,
                             'original_counts': mami.COUNTS})
        write_immutable(root/'membership.json', membership)
        counts = membership['cross_split_matches']
        print(f'MAMI membership | reused numeric IDs: {counts["id"]} | exact image-text pairs: {counts["pair"]}',
              flush=True)
        _, roles = _roles(spec, cfg, base, rows, membership)
        reg = sealed({**plan(spec, cfg, base), 'specification_sha256': digest(spec),
            'source': protocol.source_identity(), 'numerical_environment': numerical_environment(),
            'model_context_sha256': config_identity(cfg, base), 'annotations': tables, 'test_answers': gold,
            'cross_split_matches': counts,
            'membership_sha256': membership['sha256'], 'excluded_training_pairs': len(membership['training_exclusions']),
            'datasets': {DATASET: {'roles_sha256': roles['sha256'], 'role_counts': roles['counts']}},
            'test_labels_used_for_registration': False})
        write_immutable(root/'registration.json', reg)
    return {'registration_sha256': reg['sha256'], 'models': reg['final_models'],
            'previous_registration_sha256': reg.get('previous_registration_sha256'),
            'cross_split_matches': reg['cross_split_matches'],
            'excluded_training_pairs': reg['excluded_training_pairs'], 'test_answers': reg['test_answers']['source'],
            'approval_yaml': _training_template(spec, reg), 'official_test_opened': False}


def _verify_registered_inputs(spec, cfg, base, reg):
    from diverge.core.provenance import config_identity, numerical_environment
    root = protocol.root(spec)
    if (reg['specification_sha256'] != digest(spec) or reg['model_context_sha256'] != config_identity(cfg, base)
            or reg['numerical_environment'] != numerical_environment() or reg['annotations'] != _inputs(base)
            or reg['membership_sha256'] != read_sealed(root/'membership.json')['sha256']
            or reg['datasets'][DATASET]['roles_sha256'] != read_sealed(root/'train_roles.json')['sha256']):
        raise ValueError('MAMI registration, environment, membership or training roles changed')


def _registered(spec, cfg, base):
    reg = read_sealed(protocol.root(spec)/'registration.json')
    protocol.require_execution_source(reg['source'])
    _verify_registered_inputs(spec, cfg, base, reg)
    return reg


def _request(spec, reg, kind):
    if kind == 'training':
        return reg
    request = read_sealed(protocol.root(spec)/'access_request.json')
    if (request['registration_sha256'] != reg['sha256'] or request['test_fitting'] is not False
            or request['test_answers'] != reg['test_answers']
            or set(request['seed_locks']) != {str(seed) for seed in spec['seeds']}):
        raise ValueError('MAMI test request does not match the current registration')
    return request


def _approval_path(spec, kind):
    return protocol.root(spec)/(kind+'_approval.json')


def approve(spec, cfg, base, job, kind):
    reg = _registered(spec, cfg, base)
    request = _request(spec, reg, kind)
    details = approval_details(job, 'request_sha256', request['sha256'])
    value = sealed({'kind': kind, 'registration_sha256': reg['sha256'],
        'request_sha256': request['sha256'], 'approved': True, **details})
    write_immutable(_approval_path(spec, kind), value)
    return {'approval_sha256': value['sha256'], 'kind': kind, 'official_test_opened': False}


def _approval(spec, reg, kind):
    request = _request(spec, reg, kind)
    value = read_sealed(_approval_path(spec, kind))
    if (value['kind'] != kind or value['registration_sha256'] != reg['sha256']
            or value['request_sha256'] != request['sha256'] or value['approved'] is not True):
        raise ValueError(f'Explicit MAMI {kind} approval for the current request is required')
    return value


def _verified_sources(spec, cfg, base, reg):
    rows, signatures = _source_inventory(cfg, base)
    membership = read_sealed(protocol.root(spec)/'membership.json')
    if (signatures != membership['records'] or _inputs(base) != reg['annotations']
            or mami.gold_artifact(mami.raw_root(base)) != reg['test_answers']):
        raise ValueError('MAMI images, text or registered answer file differ from preparation')
    return rows, membership


def preflight(spec, cfg, base):
    from diverge.cache import cached_encoders
    from diverge.core.storage import estimate_storage_layout
    from diverge.environment import inspect_environment
    from diverge.runtime import import_deberta
    from diverge.training import run_root
    reg = _registered(spec, cfg, base)
    _approval(spec, reg, 'training')
    import_deberta()
    checks = inspect_environment(base, probe=True)
    if checks['problems']:
        raise RuntimeError('Resolve dependency/CUDA problems before MAMI execution: '+str(checks['problems']))
    cache = cached_encoders(base)
    variants = protocol.variants(cfg)
    layout = estimate_storage_layout(cfg, base, {'arms': {arm: variants[arm] for arm in spec['arms']}})
    if layout['status'] != 'estimated_from_cached_meta_shapes':
        raise RuntimeError('Cannot estimate MAMI storage from the pinned cache: '+str(layout))
    stage = layout['stage_bytes']
    working = max(2*stage['base']+2*stage['evidence']+max(stage.values()), 3*stage['joint'])
    pending = sum(not (run_root(spec, DATASET, seed, arm)/'completion.json').exists()
                  for seed in spec['seeds'] for arm in ['WARMUP', *spec['arms']])
    reserve = (spec['execution']['minimum_free_gib']+spec['execution']['raw_artifact_budget_gib'])*2**30
    required = int(reserve+working+(pending+1)*layout['bundle_bytes'])
    root = protocol.root(spec)
    free = shutil.disk_usage(root).free
    result = sealed({'registration_sha256': reg['sha256'], 'status': 'passed' if free >= required else 'blocked_storage',
        'working_set_bytes': working, 'required_free_bytes': required, 'free_bytes': free,
        'pending_bundles': pending, 'layout': layout, 'cached_encoders': cache})
    write_json(root/'preflight.json', result)
    if result['status'] != 'passed':
        raise RuntimeError(f'MAMI requires {required/2**30:.1f} GiB free. Available {free/2**30:.1f} GiB.')
    return result


def _seed_lock(spec, reg, cfg, base, seed, *, allow_retired=False):
    from diverge import training
    folder = _cohort(spec, seed)
    numerical = receipt(folder/'numerics', reg)
    expected = 2*spec['execution']['numerical_samples']
    if (numerical['test_used'] or numerical['cases'] != expected or numerical['required_cases'] != expected
            or any(numerical[k] for k in ('derivative_failures', 'negative_objective_gaps', 'rank_bound_failures'))):
        raise ValueError('Required numerical checks have not passed for MAMI')
    models = {}
    for arm in spec['arms']:
        done = training.completed(spec, reg, DATASET, cfg, base, seed, arm, allow_retired=allow_retired)
        if done is None:
            raise ValueError(f'Missing trained model for MAMI {arm} seed {seed}')
        run = training.run_root(spec, DATASET, seed, arm)
        meta = read_sealed(run/'evaluation_bundle.json')
        parity = read_sealed(run/'prediction_parity.json')
        if parity['status'] != 'passed' or meta['state_sha256'] != done['state_sha256']:
            raise ValueError('MAMI checkpoint parity or state changed before test access')
        training.qualify(meta, arm, native_only=True)
        models[arm] = {'completion_sha256': done['sha256'], 'bundle_sha256': meta['sha256'],
                       'threshold': meta['threshold']}
    return {'seed': seed, 'numerical_sha256': numerical['sha256'], 'models': models,
            'unqualified_references_preserved': numerical['unqualified_references_preserved']}


def run_training(spec, cfg, base):
    from diverge import numerics, training
    from diverge.execution import progress
    from diverge.runtime import import_deberta
    reg = _registered(spec, cfg, base)
    _approval(spec, reg, 'training')
    root = protocol.root(spec)
    pre = read_sealed(root/'preflight.json')
    if pre['registration_sha256'] != reg['sha256'] or pre['status'] != 'passed':
        raise ValueError('A current passed MAMI preflight is required before training')
    if not (root/'access_request.json').exists():
        import_deberta()
        rows, membership = _verified_sources(spec, cfg, base, reg)
        roles, _ = _roles(spec, cfg, base, rows, membership, processors=True)
        for seed in progress(spec['seeds'], base, desc='MAMI paired seeds', unit='seed'):
            remaining = any(not (training.run_root(spec, DATASET, seed, arm)/'completion.json').exists()
                            for arm in ['WARMUP', *spec['arms']])
            if remaining and shutil.disk_usage(root).free < pre['working_set_bytes']+spec['execution']['minimum_free_gib']*2**30:
                raise RuntimeError('MAMI reached its registered disk reserve before dispatching the next seed')
            training.warmup(spec, reg, DATASET, cfg, base, roles, seed)
            for arm in spec['arms']:
                training.train_branch(spec, reg, DATASET, cfg, base, roles, seed, arm)
            numerics.check_seed(spec, reg, DATASET, cfg, base, roles, seed, _cohort(spec, seed)/'numerics',
                policies={arm: {'native': {'readout': 'native'}} for arm in ('PR', 'AFFINE')})
        locks = {str(seed): _seed_lock(spec, reg, cfg, base, seed) for seed in spec['seeds']}
        request = sealed({'registration_sha256': reg['sha256'], 'seed_locks': locks,
                          'test_answers': reg['test_answers'], 'test_fitting': False})
        write_immutable(root/'access_request.json', request)
    request = _request(spec, reg, 'access')
    yaml = write_approval_yaml(root/'approve_evaluation.yaml', action='approve_external_access',
        specification=spec['profile'], request_sha256=request['sha256'],
        rationale='Approve MAMI Task A test inference with the locked checkpoints and thresholds.')
    return {'models': reg['final_models'], 'evaluation_request_sha256': request['sha256'],
            'approval_yaml': yaml,
            'unqualified_references_preserved': sum(r['unqualified_references_preserved']
                                                    for r in request['seed_locks'].values())}


def _evaluate_seed(spec, reg, cfg, base, seed, role, lock, approval):
    from diverge import data, metrics, panels, training
    from diverge.core.metrics import score_records
    from diverge.core.provenance import write_csv
    from diverge.evaluation import export_seed
    folder = _cohort(spec, seed)
    write_immutable(folder/'test_access.json', sealed({
        'registration_sha256': reg['sha256'], 'approval_sha256': approval['sha256'],
        'locked_seed': lock, 'test_fitting': False}))
    summary = []
    for arm, readouts in READOUTS.items():
        with training.loaded(spec, reg, DATASET, cfg, base, seed, arm, folder, native_only=True) as state:
            model, runtime, device, meta = state
            panel = panels.encode(model, data.shift_loader(role, spec, runtime), runtime, device, role='test')
            for name in readouts:
                rows, _ = panels.predict(panel, model, runtime, device, {'readout': name})
                identity = {'registration_sha256': reg['sha256'], 'dataset': DATASET, 'seed': seed,
                            'arm': arm, 'readout': name, 'checkpoint_metadata_sha256': meta['sha256']}
                panels.write_predictions(folder/'predictions'/arm/(name+'.parquet'), rows, identity=identity)
                threshold = lock['models'][arm]['threshold']
                scores = metrics.summarize(rows, base['data']['labels'], threshold)
                summary.append({'seed': seed, 'arm': arm, 'readout': name, **scores})
                if name == 'native':
                    score_records(rows, base['data']['labels'], threshold, print_report=True,
                                  title=f'MAMI {arm} seed {seed} test')
    write_csv(folder/'metrics.csv', summary)
    export = export_seed(folder, reg)
    return save_receipt(folder, reg, locked_seed=lock, approval_sha256=approval['sha256'],
        scores=summary, results_archive=export, test_fitting=False, all_seed_jobs_complete=True,
        results_only_export_verified=True)


def run_evaluation(spec, cfg, base):
    from diverge import data, training
    from diverge.datasets.loader import ImageTextDataset
    from diverge.encoders import load_processors
    from diverge.execution import progress
    from diverge.runtime import import_deberta
    reg = _registered(spec, cfg, base)
    _approval(spec, reg, 'training')
    approval = _approval(spec, reg, 'access')
    request = _request(spec, reg, 'access')
    locks = request['seed_locks']
    for seed in spec['seeds']:
        if locks[str(seed)] != _seed_lock(spec, reg, cfg, base, seed, allow_retired=True):
            raise ValueError('MAMI test access requires every locked checkpoint and numerical receipt')
    pending = [seed for seed in spec['seeds'] if not (_cohort(spec, seed)/'receipt.json').exists()]
    if pending:
        import_deberta()
        rows, membership = _verified_sources(spec, cfg, base, reg)
        tokenizer, processor = load_processors(base)
        test = mami.test_labels(mami.raw_root(base), rows['test'], request['test_answers'])
        role = ImageTextDataset.from_reviewed_rows(base, 'test', test, tokenizer, processor)
        signatures = [r for r in membership['records'] if r['split'] == 'test']
        role.group_by_id = data.exact_groups(signatures)
        role.registered_image_hashes = {r['id']: r['image_sha256'] for r in signatures}
        for seed in progress(pending, base, desc='MAMI official test', unit='seed'):
            _evaluate_seed(spec, reg, cfg, base, seed, role, locks[str(seed)], approval)
    for seed in spec['seeds']:
        done = receipt(_cohort(spec, seed), reg)
        training.retire_seed(spec, reg, DATASET, cfg, base, seed, done)
    return report(spec, cfg, base)


def _verified_results(spec, cfg, base):
    reg = _registered(spec, cfg, base)
    approval = _approval(spec, reg, 'access')
    request = _request(spec, reg, 'access')
    scores = []
    for seed in spec['seeds']:
        done = receipt(_cohort(spec, seed), reg)
        lock = request['seed_locks'][str(seed)]
        expected = {(arm, name) for arm, names in READOUTS.items() for name in names}
        if (done['locked_seed'] != lock or done['approval_sha256'] != approval['sha256'] or done['test_fitting']
                or done['all_seed_jobs_complete'] is not True or done['results_only_export_verified'] is not True
                or {(r['arm'], r['readout']) for r in done['scores']} != expected or len(done['scores']) != len(expected)
                or any(r['seed'] != seed or r['samples'] != mami.COUNTS['test'] for r in done['scores'])):
            raise ValueError('MAMI results differ from the approved seed or complete test coverage')
        scores.extend(done['scores'])
    unqualified = sum(lock['unqualified_references_preserved'] for lock in request['seed_locks'].values())
    return reg, scores, {'official_test_models': reg['final_models'], 'test_samples_per_model': mami.COUNTS['test'],
        'test_fitting': False, 'unqualified_references_preserved': unqualified,
        'REMOTE_EXECUTION_COMPLETE': True, 'REMOTE_EXPERIMENT_VERIFIED': unqualified == 0}


def verify(spec, cfg, base):
    return _verified_results(spec, cfg, base)[2]


def report(spec, cfg, base):
    from diverge.core.provenance import write_csv
    from diverge.metrics import formatted_percent
    reg, scores, verification = _verified_results(spec, cfg, base)
    root = protocol.root(spec)
    target = root/'report'
    by_key = {(r['seed'], r['arm'], r['readout']): r for r in scores}
    native = []
    for arm, readout in [(arm, name) for arm, names in READOUTS.items() for name in names]:
        group = [by_key[seed, arm, readout] for seed in spec['seeds']]
        native.append({'arm': arm, 'readout': readout,
            **{key+'_'+stat: fn(r[key] for r in group) for key in ('macro_f1', 'roc_auc', 'accuracy')
               for stat, fn in (('mean', mean), ('sd', stdev))}})
    pairs = []
    for arm, readout in [('AFFINE', 'native'), ('EVIDENCE_ONLY', 'native'), ('PR', 'base'), ('PR', 'evidence')]:
        differences = [by_key[seed, 'PR', 'native']['macro_f1']-by_key[seed, arm, readout]['macro_f1']
                       for seed in spec['seeds']]
        pairs.append({'comparison': f'PR/native minus {arm}/{readout}', 'paired_seeds': spec['seeds'],
            'macro_f1_mean_delta': mean(differences), 'macro_f1_delta_sd': stdev(differences),
            'per_seed_delta': differences, 'scope': 'descriptive_external_comparison'})
    write_csv(target/'metrics.csv', scores)
    write_csv(target/'summary.csv', native)
    write_csv(target/'paired_macro_f1.csv', pairs)
    lines = ['# MAMI Task A', '', 'Official test results across five paired seeds.', '',
             '| Arm | Readout | Macro-F1 | AUROC | Accuracy |', '| --- | --- | ---: | ---: | ---: |']
    for row in native:
        values = [formatted_percent(row[k+'_mean'])+' ± '+formatted_percent(row[k+'_sd'])
                  for k in ('macro_f1', 'roc_auc', 'accuracy')]
        lines.append('| '+' | '.join([row['arm'], row['readout'], *values])+' |')
    (target/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    summary = sealed({'registration_sha256': reg['sha256'], 'scope': spec['scope'],
        'test_answer_source': reg['test_answers'], 'scores': native, 'paired': pairs, **verification})
    write_immutable(target/'summary.json', summary)
    files = [target/name for name in ('metrics.csv', 'summary.csv', 'paired_macro_f1.csv', 'report.md', 'summary.json')]
    files += [root/'registration.json', root/'access_request.json',
        root/'training_approval.json', root/'access_approval.json', root/'membership.json', root/'train_roles.json']
    for seed in spec['seeds']:
        folder = _cohort(spec, seed)
        done = receipt(folder, reg)
        files.append(folder/'receipt.json')
        files.extend(folder/name for name in done['files'] if name != 'results_only.zip')
    archive = root/'exports/mami_task_a_results_only.zip'
    write_results_zip(archive, {f: f.relative_to(root).as_posix() for f in files}, root)
    return {**verification, 'report_sha256': summary['sha256'], 'results_zip': str(archive),
            'zip_sha256': file_hash(archive), 'checkpoints_included': False}


def status(spec, cfg, base):
    root = protocol.root(spec)
    return {'scope': spec['scope'], 'registered': (root/'registration.json').exists(),
            'training_approved': (root/'training_approval.json').exists(),
            'test_approved': (root/'access_approval.json').exists(),
            'training_completed': sum((root/DATASET/'runs'/f'{arm}__seed_{seed}'/'completion.json').is_file()
                                      for arm in spec['arms'] for seed in spec['seeds']),
            'models': len(spec['arms'])*len(spec['seeds']),
            'test_seeds_completed': sum((_cohort(spec, seed)/'receipt.json').is_file() for seed in spec['seeds']),
            'results_available': (root/'exports/mami_task_a_results_only.zip').is_file()}
