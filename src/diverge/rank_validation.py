"""E3 registration, validation-only dose fitting and retrospective evaluation."""

from contextlib import contextmanager
import copy
import os
import re
import shutil

from diverge import protocol
from diverge.artifacts import approval_details, receipt, save_receipt, seed_directory, write_approval_yaml
from diverge.records import ROOT, digest, file_hash, project_path, read_sealed, regular_path, sealed, write_immutable


EXPORT_REPAIR_MANIFEST = ROOT/'docs/verification/e3_source_repair.json'
EXPORT_REPAIR_FILES = {'src/diverge/rank_reporting.py', 'src/diverge/rank_validation.py'}


def load(path):
    spec = protocol.study_settings(path, 'rank_validation')
    parent = protocol.load(path)
    other_roots = {protocol.root(protocol.study_settings(path, section))
                   for section in ('correction', 'final_validation')}
    other_roots.add(protocol.root(parent))
    if (set(spec) != {'schema_version', 'protocol_id', 'output_root'}
            or not re.fullmatch(r'[a-z][a-z0-9_]*', spec['protocol_id'])
            or protocol.root(spec) in other_roots
            or parent['model']['solver']['steps'] != 10 or parent['model']['checks']['spectrum_tolerance'] != 1e-7):
        raise ValueError('E3 requires its own output namespace and the registered 10-step/FP64 rank settings')
    if (protocol.root(spec)/'registration.json').exists():
        reg = read_sealed(protocol.root(spec)/'registration.json')
        if reg.get('kind') != 'rank_conditioned_efficacy':
            raise ValueError('The E3 directory belongs to a different study')
    protocol.validate_output(spec)
    return spec, parent


def source_directory(spec, parent):
    registration = protocol.root(spec)/'registration.json'
    recorded = read_sealed(registration)['parent_root'] if registration.is_file() else None
    explicit = os.environ.get('DIVERGE_E3_CHECKPOINT_ROOT')
    if recorded and explicit and project_path(recorded) != project_path(explicit):
        raise ValueError('The E3 registration already fixes a checkpoint cohort')
    source = project_path(recorded or explicit or protocol.root(parent))
    regular_path(source/'registration.json', ROOT/'outputs', exists=False)
    return source


def run_directory(source, dataset, seed):
    return source/dataset/'runs'/f'PR__seed_{seed}'


def test_splits(parent):
    return {dataset: details['ood_splits'] for dataset, details in parent['datasets'].items()}


def plan(spec, parent):
    source = source_directory(spec, parent)
    units = protocol.seed_units(parent)
    missing = [unit for unit in units if not (run_directory(source, **unit)/'evaluation_bundle.pt').is_file()]
    return {'protocol_id': spec['protocol_id'], 'output_root': str(protocol.root(spec)), 'checkpoint_root': str(source),
            'datasets': test_splits(parent), 'paired_seeds': parent['seeds'], 'pr_checkpoints_required': len(units),
            'pr_bundle_files_found': len(units)-len(missing), 'missing_pr_bundles': missing,
            'readouts': ['base', 'affine', 'rank1', 'full'], 'new_training_runs': 0,
            'test_scope': 'retrospective_previously_inspected_benchmarks'}


def status(spec, parent):
    root = protocol.root(spec)
    units = protocol.seed_units(parent)
    counts = {stage: sum((seed_directory(root, **unit)/stage/'receipt.json').is_file() for unit in units)
              for stage in ('selection', 'test')}
    return {**plan(spec, parent), 'selection_receipts': counts['selection'], 'test_receipts': counts['test'],
            'test_approval_present': (root/'evaluation_approval.json').is_file(),
            'REMOTE_EXECUTION_COMPLETE': (root/'exports/export.json').is_file()}


def source_proof(source, parent):
    from diverge.rank_recovery import KIND, specification

    reg = read_sealed(source/'registration.json')
    if reg['kind'] == KIND:
        verification = read_sealed(source/'recovery_complete.json')
        approval = read_sealed(source/'training_approval.json')
        qualified = (reg['specification'] == specification(parent) and reg['runs'] == protocol.roster(specification(parent))
                     and approval['registration_sha256'] == reg['sha256'] and approval['approved'] is True
                     and approval['official_test_authorized'] is False
                     and verification['training_approval_sha256'] == approval['sha256']
                     and verification['official_test_opened'] is False
                     and verification['pr_checkpoints_completed'] == len(protocol.seed_units(parent)))
    else:
        verification = read_sealed(source/'verification.json')
        summary = read_sealed(source/'report/summary.json')
        qualified = (summary['registration_sha256'] == reg['sha256'] and summary['verification_sha256'] == verification['sha256']
                     and verification['REMOTE_EXECUTION_COMPLETE'] is True and verification['native_outputs_verified'] is True
                     and verification['native_models'] == len(protocol.roster(parent)))
    expected = protocol.seed_units(parent)
    actual = [{'dataset': row['dataset'], 'seed': row['seed']} for row in verification['seeds']]
    if (reg['specification']['seeds'] != parent['seeds'] or actual != expected
            or verification['registration_sha256'] != reg['sha256'] or not qualified
            or reg['specification']['dose'] != parent['dose'] or reg['specification']['statistics'] != parent['statistics']):
        raise ValueError('Use the verified two-benchmark parent cohort with its original seeds, dose and statistics')
    return reg, verification


def checkpoint_binding(source, original, unit, expected):
    from diverge.rank_recovery import KIND
    from diverge.training import qualify

    dataset, seed = unit['dataset'], unit['seed']
    seed_path = seed_directory(source, dataset, seed)
    run = run_directory(source, dataset, seed)
    complete = read_sealed(run/'completion.json')
    meta = read_sealed(run/'evaluation_bundle.json')
    parity = read_sealed(run/'prediction_parity.json')
    bundle = regular_path(run/'evaluation_bundle.pt', run)
    binding = meta['binding']
    parent_config = original['datasets'][dataset]
    if original['kind'] == KIND:
        parent_receipt = read_sealed(seed_path/'rank_recovery.json')
        lineage = (parent_receipt['checkpoint_sha256'] == meta['sha256']
                   and parent_receipt['completion_sha256'] == complete['sha256']
                   and parent_receipt['official_test_opened'] is False)
    else:
        parent_receipt = read_sealed(seed_path/'receipt.json')
        policy = read_sealed(seed_path/'policy_lock.json')
        native = policy['arms']['PR']
        lineage = (parent_receipt['all_seed_jobs_complete'] is True and policy['sha256'] == parent_receipt['policy_lock_sha256']
                   and policy['test_used'] is False and native['bundle_metadata_sha256'] == meta['sha256']
                   and native['native_threshold'] == meta['threshold'])
    registration_links = [value for key, value in binding.items() if key.endswith('_registration_sha256')]
    if (parent_receipt['sha256'] != expected or parent_receipt['registration_sha256'] != original['sha256']
            or not lineage or parity['status'] != 'passed'
            or meta['state_sha256'] != complete['state_sha256'] or complete['status'] != 'complete'
            or meta['official_test_used_for_selection'] is not False or meta['resumable'] is not False
            or complete['binding'] != binding or registration_links != [original['sha256']]
            or binding['seed'] != seed or binding['run_id'] != f'PR__seed_{seed}'
            or binding['roles_sha256'] != parent_config['roles_sha256']
            or binding['config_sha256'] != parent_config['model_context_sha256']
            or binding['variant_sha256'] != digest(parent_config['variants']['PR'])
            or binding['numerical_environment'] != original['numerical_environment']
            or complete['files']['evaluation_bundle.pt'] != meta['bundle_file_sha256']
            or complete['files']['evaluation_bundle.json'] != file_hash(run/'evaluation_bundle.json')
            or complete['files']['prediction_parity.json'] != file_hash(run/'prediction_parity.json')):
        raise ValueError(f'PR checkpoint provenance differs for {dataset} seed {seed}')
    qualify(meta, 'PR')
    return {'dataset': dataset, 'seed': seed, 'seed_receipt_sha256': parent_receipt['sha256'], 'checkpoint_sha256': meta['sha256'],
            'completion_sha256': complete['sha256'], 'bundle_file_sha256': meta['bundle_file_sha256'],
            'bundle_bytes': bundle.stat().st_size, 'threshold': meta['threshold']}


def dataset_context(parent, original, dataset):
    from diverge.core.provenance import config_identity

    current, base = protocol.model_context(parent, dataset)
    record = original['datasets'][dataset]
    cfg = copy.deepcopy(record['expanded_model_config'])
    for key in ('data', 'model', 'training'):
        base[key] = copy.deepcopy(record[f'reference_{key}_config'])
    expected = record['model_context_sha256']
    if config_identity(cfg, base) != expected:
        # Retain the serialized key used by archived parent configuration receipts.
        archived = digest({'v2': cfg, 'reference_data': base['data'], 'reference_model': base['model'],
                           'runtime': base['training'], 'project_rng': {'deterministic': base['project']['deterministic']}})
        if archived != expected or 'checks' in cfg:
            raise ValueError('Registered checkpoint configuration digest differs')
        saved = cfg['phase_b']
        cfg['checks'] = {key: saved.get(key, current['checks'][key]) for key in current['checks']}
    if (cfg['geometry']['classes'] != 2 or cfg['geometry']['prototypes'] != 3
            or cfg['checks']['spectrum_tolerance'] != 1e-7 or cfg['checks']['literal_target_mass'] is not True
            or cfg['solver'] != current['solver'] or cfg['reference'] != current['reference']
            or cfg['checks'] != current['checks'] or base['model']['local_files_only'] is not True
            or base['data']['test_splits'] != parent['datasets'][dataset]['test_splits']
            or record['variants']['PR'] != protocol.variants(cfg)['PR']):
        raise ValueError('E3 requires the registered binary, vision-recipient PR recipe and numerical tolerances')
    return cfg, base


def verify_inputs(source, original):
    locator = original['specification']
    old_root = project_path(locator['output_root'])/locator['protocol_id']
    for name, expected in original['input_files'].items():
        path = project_path(name)
        if path.is_relative_to(old_root):
            path = source/path.relative_to(old_root)
        if file_hash(regular_path(path, ROOT)) != expected:
            raise ValueError(f'Registered E3 parent input differs: {path}')


def prepare(spec, parent):
    from diverge.rank_geometry import COMPARATORS, GROUPS
    from diverge.rank_reporting import CONTRASTS, ENDPOINTS

    source = source_directory(spec, parent)
    result = plan(spec, parent)
    if result['missing_pr_bundles']:
        raise FileNotFoundError(f'Restore the original PR bundles or point DIVERGE_E3_CHECKPOINT_ROOT at the retained cohort: '
                                f'{result["missing_pr_bundles"]}')
    if (protocol.root(spec)/'registration.json').is_file():
        reg, source, original = registered(spec, parent)
        verify_inputs(source, original)
        return {**result, 'registration_sha256': reg['sha256'], 'official_test_opened': False}
    original, verification = source_proof(source, parent)
    verify_inputs(source, original)
    for dataset in parent['datasets']:
        dataset_context(parent, original, dataset)
    units = [checkpoint_binding(source, original, unit, row['receipt_sha256'])
             for unit, row in zip(protocol.seed_units(parent), verification['seeds'], strict=True)]
    split_counts = {dataset: {split: original['datasets'][dataset]['retained_counts'][split] for split in splits}
                    for dataset, splits in test_splits(parent).items()}
    reg = sealed({'kind': 'rank_conditioned_efficacy', 'specification': spec, 'source': protocol.source_identity(),
                  'parent_root': source.relative_to(ROOT).as_posix(), 'parent_registration_sha256': original['sha256'],
                  'parent_kind': original['kind'],
                  'parent_verification_sha256': verification['sha256'], 'units': units, 'test_splits': test_splits(parent),
                  'test_counts': split_counts, 'rank1_constraint': 'one_dimensional_feasible_top_eigenvector',
                  'spectrum_point': 'before_adaptation',
                  'domain_aggregation': 'pool_declared_clean_test_domains_within_each_seed_and_rank_stratum',
                  'readout_view': 'clean', 'policy_fit_role': 'policy_selection', 'audit_role': 'validation_audit',
                  'numerical_cases_per_seed': 3*parent['execution']['numerical_samples'],
                  'rank_strata': dict(zip(GROUPS, ('rank = 0', 'rank = 1', 'rank > 1'), strict=True)),
                  'dose_matching': {'comparators': list(COMPARATORS), **parent['dose']},
                  'paired_family': {dataset: [f'{metric}:{contrast}' for metric in ENDPOINTS for contrast in CONTRASTS]
                                    for dataset in parent['datasets']},
                  'solver_steps': 10, 'spectrum_tolerance': 1e-7, 'test_fitting': False,
                  'test_scope': result['test_scope'], 'independent_test_authorized': False})
    write_immutable(protocol.root(spec)/'registration.json', reg)
    return {**result, 'registration_sha256': reg['sha256'], 'official_test_opened': False}


def require_execution_source(root, reg):
    current = protocol.source_identity()
    original = reg['source']
    if current == original:
        return
    before, after = original['parent_files'], current['parent_files']
    changed = {name: {'registered': before.get(name), 'execution': after.get(name)}
               for name in sorted(before.keys() | after.keys()) if before.get(name) != after.get(name)}
    transition = {'kind': 'e3_missing_amplitude_export_repair', 'registered_source_sha256': original['sha256'],
                  'execution_source_sha256': current['sha256'], 'changed_files': changed}
    if (set(changed) != EXPORT_REPAIR_FILES or original['files'] != current['files'] or before.keys() != after.keys()
            or original['parent_training_sha256'] != digest(before)
            or original['sha256'] != digest([original['files'], before])
            or not EXPORT_REPAIR_MANIFEST.is_file()
            or read_sealed(EXPORT_REPAIR_MANIFEST) != sealed(transition)):
        raise ValueError('E3 execution source differs from the registration and its verified export repair')
    write_immutable(root/'source_repair.json', sealed({**transition, 'registration_sha256': reg['sha256']}))


def registered(spec, parent):
    reg = read_sealed(protocol.root(spec)/'registration.json')
    source = project_path(reg['parent_root'])
    regular_path(source/'registration.json', ROOT/'outputs')
    original, verification = source_proof(source, parent)
    if (reg['specification'] != spec or reg['parent_registration_sha256'] != original['sha256']
            or reg['parent_verification_sha256'] != verification['sha256'] or reg['test_splits'] != test_splits(parent)):
        raise ValueError('E3 registration or parent proofs changed')
    require_execution_source(protocol.root(spec), reg)
    return reg, source, original


@contextmanager
def loaded(source, original, unit, cfg, base, folder):
    import torch
    from diverge.core.canonical import load_bundle, state_hash
    from diverge.execution import init_runtime, resolve_device
    from diverge.model import Model
    from diverge.runtime import import_deberta

    expected = checkpoint_binding(source, original, unit, unit['seed_receipt_sha256'])
    if expected != unit:
        raise ValueError('PR checkpoint changed after E3 registration')
    run = run_directory(source, unit['dataset'], unit['seed'])
    meta = read_sealed(run/'evaluation_bundle.json')
    if meta['preprocessing_sha256'] != digest({'data': base['data'], 'model': base['model']}):
        raise ValueError('The original checkpoint preprocessing differs')
    runtime = copy.deepcopy(base)
    runtime['training'].update(precision=meta['precision'], eval_batch_size=meta['eval_batch_size'])
    runtime['project'].update(seed=unit['seed'], output_dir=str(folder/'runtime'), run_name='PR')
    init_runtime(runtime, 'E3 rank-conditioned inference')
    device = resolve_device(runtime)
    if device.type != 'cuda':
        raise RuntimeError('Run E3 full inference on Vast with CUDA')
    import_deberta()
    model = Model(cfg, runtime, original['datasets'][unit['dataset']]['variants']['PR']).to(device)
    # Parent config, provenance and byte digests have been checked above. The
    # read-only loader checks the embedded state against the original binding.
    load_bundle(run, model, expected_binding=meta['binding'])
    try:
        yield model, runtime, device, meta
    finally:
        if state_hash(model.state_dict()) != meta['state_sha256']:
            raise ValueError('E3 inference changed the source checkpoint state')
        del model
        torch.cuda.empty_cache()


def check_runtime(root, parent, original):
    import torch
    from diverge.core.provenance import numerical_environment

    if original['numerical_environment'] != numerical_environment():
        raise ValueError('Use the parent numerical package versions recorded in registration.json')
    if not torch.cuda.is_available():
        raise RuntimeError('E3 checkpoint inference requires CUDA on Vast')
    if shutil.disk_usage(root).free < parent['execution']['minimum_free_gib']*2**30:
        raise RuntimeError('E3 reached the registered disk reserve')


def inputs(source, original, dataset, cfg, base, splits):
    from diverge import data
    from diverge.datasets.membership import input_records
    from diverge.encoders import load_processors

    locator = {'output_root': str(source.parent), 'protocol_id': source.name}
    view = read_sealed(source/dataset/'membership/proposal.json')
    if view['sha256'] != original['datasets'][dataset]['membership_view_sha256']:
        raise ValueError('Reviewed parent membership view differs')
    tokenizer, processor = load_processors(base)
    roles = {split: data.view_dataset(locator, dataset, base, split, tokenizer, processor) for split in splits}
    measured = input_records(roles, cfg, base)
    retained = {split: set(view['retained_ids'][split]) for split in splits}
    records = [r for r in view['input_records'] if r['split'] in roles and r['id'] in retained[r['split']]]
    actual = [{k: v for k, v in row.items() if k not in ('normalized_text', 'phash')} for row in measured]
    if sorted(actual, key=lambda r: (r['split'], r['id'])) != sorted(records, key=lambda r: (r['split'], r['id'])):
        raise ValueError('Current E3 text, source or decoded pixels differ from the registered view')
    return roles, records


def selection_roles(source, original, dataset, cfg, base):
    from diverge.datasets.partition import TrainingRole

    files, _ = inputs(source, original, dataset, cfg, base, ['train'])
    train = files['train']
    archive = read_sealed(source/dataset/'data_roles.json')
    if archive['sha256'] != original['datasets'][dataset]['roles_sha256']:
        raise ValueError('Original PR data-role allocation differs')
    indices = {row['id']: i for i, row in enumerate(train.rows)}
    groups = {row['id']: row['group_id'] for row in archive['samples']}
    names = ('policy_selection', 'validation_audit')
    roles = {name: TrainingRole(train, [indices[i] for i in archive['roles'][name]], name) for name in names}
    for role in roles.values():
        role.group_by_id = {row['id']: groups[row['id']] for row in role.rows}
    if set(roles['policy_selection'].group_by_id.values()) & set(roles['validation_audit'].group_by_id.values()):
        raise ValueError('Selection and audit share a registered group')
    return roles


def prepare_evaluation(spec, parent, path):
    from diverge import rank_reporting as report
    from diverge.execution import progress
    from diverge.rank_geometry import COMPARATORS, GROUPS
    from diverge.runtime import import_deberta

    root = protocol.root(spec)
    reg, source, original = registered(spec, parent)
    verify_inputs(source, original)
    check_runtime(root, parent, original)
    import_deberta()
    locks = []
    qualifications = {}
    unqualified = 0
    for dataset in parent['datasets']:
        cfg, base = dataset_context(parent, original, dataset)
        qualifications[dataset] = {group: {arm: 0 for arm in COMPARATORS} for group in GROUPS[1:]}
        done_roles = None
        units = [unit for unit in reg['units'] if unit['dataset'] == dataset]
        for unit in progress(units, base, desc=f'E3 {dataset} policy selection and audit', unit='seed'):
            folder = seed_directory(root, **{k: unit[k] for k in ('dataset', 'seed')})/'selection'
            if not (folder/'receipt.json').is_file():
                if done_roles is None:
                    done_roles = selection_roles(source, original, dataset, cfg, base)
                with loaded(source, original, unit, cfg, base, folder) as state:
                    report.select(parent, reg, source, unit, done_roles, state, folder)
            proof = receipt(folder, reg)
            policy = read_sealed(folder/'policy_lock.json')
            if policy['sha256'] != proof['policy_lock_sha256']:
                raise ValueError('Locked E3 selection policy differs from the validation receipt')
            for group, arms in qualifications[dataset].items():
                for arm in arms:
                    arms[arm] += int(policy['points'][group][arm]['qualified'] and policy['audit'][group][arm]['qualified'])
            unqualified += proof['unqualified_references_preserved']
            locks.append({'dataset': dataset, 'seed': unit['seed'], 'selection_sha256': proof['sha256']})
    request = sealed({'registration_sha256': reg['sha256'], 'test_splits': reg['test_splits'], 'seed_locks': locks,
                      'test_scope': reg['test_scope'], 'independent_test_authorized': False, 'test_fitting': False})
    write_immutable(root/'evaluation_request.json', request)
    template = write_approval_yaml(root/'approve_evaluation.yaml', action='approve_rank_evaluation', specification=path,
        request_sha256=request['sha256'], rationale='Approve the locked rank-conditioned readouts on the registered historical test panels.')
    return {'request_sha256': request['sha256'], 'approval_yaml': template, 'locked_units': len(locks),
            'qualified_seed_counts_on_development': qualifications, 'unqualified_references_preserved': unqualified,
            'official_test_opened': False}


def approval_request(root, reg):
    request = read_sealed(root/'evaluation_request.json')
    if (request['registration_sha256'] != reg['sha256'] or request['test_splits'] != reg['test_splits']
            or request['test_fitting'] is not False or request['independent_test_authorized'] is not False):
        raise ValueError('E3 evaluation request differs from the declared scope')
    for unit, lock in zip(reg['units'], request['seed_locks'], strict=True):
        dataset, seed = unit['dataset'], unit['seed']
        cell = receipt(seed_directory(root, dataset, seed)/'selection', reg)
        if (lock != {'dataset': dataset, 'seed': seed, 'selection_sha256': cell['sha256']}
                or cell['checkpoint_sha256'] != unit['checkpoint_sha256'] or cell['test_used'] is not False
                or cell['numerical_cases'] != reg['numerical_cases_per_seed']):
            raise ValueError('E3 authorization requires unchanged selection, audit and numerical receipts')
    return request


def approve(spec, parent, job):
    root = protocol.root(spec)
    reg, _, _ = registered(spec, parent)
    request = approval_request(root, reg)
    details = approval_details(job, 'request_sha256', request['sha256'])
    consent = sealed({'registration_sha256': reg['sha256'], 'request_sha256': request['sha256'],
                      'approved': True, 'test_fitting': False, **details})
    write_immutable(root/'evaluation_approval.json', consent)
    return {'approval_sha256': consent['sha256'], 'official_test_opened': False}


def access(root, reg):
    request = approval_request(root, reg)
    approval = read_sealed(root/'evaluation_approval.json')
    if (approval['registration_sha256'] != reg['sha256'] or approval['request_sha256'] != request['sha256']
            or approval['approved'] is not True or approval['test_fitting'] is not False):
        raise ValueError('Current researcher approval is required before E3 test access')
    return request, approval


def run_evaluation(spec, parent):
    from diverge import data, rank_reporting as report
    from diverge.execution import progress
    from diverge.runtime import import_deberta

    root = protocol.root(spec)
    reg, source, original = registered(spec, parent)
    request, consent = access(root, reg)
    verify_inputs(source, original)
    check_runtime(root, parent, original)
    import_deberta()
    lock_by_unit = {(row['dataset'], row['seed']): row for row in request['seed_locks']}
    for dataset, splits in reg['test_splits'].items():
        cfg, base = dataset_context(parent, original, dataset)
        roles = None
        units = [unit for unit in reg['units'] if unit['dataset'] == dataset]
        for unit in progress(units, base, desc=f'E3 {dataset} locked test evaluation', unit='seed'):
            seed = unit['seed']
            folder = seed_directory(root, dataset, seed)
            target = folder/'test'
            if (target/'receipt.json').exists():
                receipt(target, reg)
                continue
            gate = sealed({'registration_sha256': reg['sha256'], **lock_by_unit[(dataset, seed)],
                           'approval_sha256': consent['sha256'], 'checkpoint_sha256': unit['checkpoint_sha256'],
                           'test_fitting': False, 'test_splits': splits, 'independent_test_authorized': False})
            write_immutable(target/'test_access.json', gate)
            if roles is None:
                roles, records = inputs(source, original, dataset, cfg, base, splits)
                groups = data.exact_groups(records)
                for role in roles.values():
                    role.group_by_id = groups
            lock = read_sealed(folder/'selection/policy_lock.json')
            with loaded(source, original, unit, cfg, base, target) as state:
                report.evaluate(parent, reg, unit, roles, state, lock, target, gate)
            save_receipt(target, reg, test_access_sha256=gate['sha256'], test_fitting=False)
    return report.publish(spec, parent, reg, request, consent)


def dispatch(spec, parent, path, action, job):
    if 'recovery' in action:
        from diverge import rank_recovery
        return rank_recovery.dispatch(parent, path, action, job)
    if action == 'plan':
        return plan(spec, parent)
    if action == 'status':
        return status(spec, parent)
    if action == 'prepare':
        return prepare(spec, parent)
    if action == 'prepare_evaluation':
        return prepare_evaluation(spec, parent, path)
    if action == 'approve_rank_evaluation':
        return approve(spec, parent, job)
    if action == 'run_evaluation':
        return run_evaluation(spec, parent)
    from diverge import rank_reporting as report
    reg, _, _ = registered(spec, parent)
    request, consent = access(protocol.root(spec), reg)
    if action == 'report':
        return report.publish(spec, parent, reg, request, consent)
    return report.verify(spec, reg, request, consent)
