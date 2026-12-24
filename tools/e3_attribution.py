"""Run the locked MiRAGeNews E3 training/readout attribution study."""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from diverge import protocol, rank_validation
from diverge.artifacts import approval_details, checked_file, receipt, save_receipt, seed_directory, write_approval_yaml
from diverge.records import file_hash, project_path, read_sealed, read_yaml, regular_path, sealed, write_immutable, write_json, writer_lock
from tools import e3_attribution_results as results, e3_attribution_training as forks


ID = 'training_readout_attribution'
DATASET = forks.DATASET


def context(path):
    e3_spec, parent = rank_validation.load(path)
    e3_root = protocol.root(e3_spec)
    with writer_lock(e3_root):
        clean, source, original = rank_validation.registered(e3_spec, parent)
    spec = {**parent, 'protocol_id': ID, 'scope': ID, 'datasets': {DATASET: parent['datasets'][DATASET]},
            'arms': list(forks.ARMS)}
    protocol.validate_output(spec)
    return spec, parent, clean, source, original


def contract(spec, parent, clean, source, original):
    files = [Path(__file__), Path(forks.__file__), Path(results.__file__), ROOT/'tools/e3_development.py']
    return {'kind': ID, 'specification': spec, 'source': protocol.source_identity(),
        'attribution_code': {path.relative_to(ROOT).as_posix(): file_hash(path) for path in files},
        'e3_registration_sha256': clean['sha256'], 'parent_root': source.relative_to(ROOT).as_posix(),
        'parent_registration_sha256': original['sha256'], 'numerical_environment': original['numerical_environment'],
        'datasets': {DATASET: original['datasets'][DATASET]}, 'seeds': parent['seeds'],
        'panel_seed': parent['panel_seed'], 'solver_steps': clean['solver_steps'],
        'spectrum_tolerance': clean['spectrum_tolerance'], 'numerical_samples': parent['execution']['numerical_samples'],
        'training_arms': list(forks.ARMS), 'crossed_readouts': list(results.READOUTS),
        'frozen_geometry_scope': 'warmup_prototypes_bases_raw_base_weights_both_modalities',
        'rank_reference': 'shared_pre_joint_warmup', 'decision_threshold': 'shared_warmup_development_threshold',
        'checkpoint_selection': 'registered_native_development_rule_per_training_arm',
        'validation_views': list(results.VIEWS), 'test_scope': clean['test_scope'],
        'test_splits': clean['test_splits'][DATASET], 'test_counts': clean['test_counts'][DATASET],
        'matched_dose_scope': 'policy_selection_and_validation_audit_only',
        'test_fitting': False, 'independent_test_authorized': False, 'dose': parent['dose'],
        'statistics': {**parent['statistics'], 'primary_family': list(results.CONTRASTS)},
        'primary_estimands': {name: [list(term) for term in terms] for name, terms in results.CONTRASTS.items()},
        'retention': {'retire_owned_bundles_after_verified_seed_export': True, 'preserve_parent_snapshots': True}}


def build_registration(spec, parent, clean, source, original):
    cfg, base = rank_validation.dataset_context(parent, original, DATASET)
    units = [{'dataset': DATASET, 'seed': unit['seed'], 'reuse': forks.reusable(source, original, unit, cfg, base)}
             for unit in clean['units'] if unit['dataset'] == DATASET]
    if [unit['seed'] for unit in units] != parent['seeds']:
        raise ValueError('Use the complete paired MiRAGeNews E3 seed roster')
    return sealed({**contract(spec, parent, clean, source, original), 'units': units})


def registered(root, definition):
    reg = read_sealed(root/'registration.json')
    if sealed({**definition, 'units': reg['units']}) != reg or [u['seed'] for u in reg['units']] != definition['seeds']:
        raise ValueError('Attribution code, parent inputs or locked study settings changed')
    return reg


def describe(reg):
    return {'registration_sha256': reg['sha256'], 'datasets': [DATASET], 'seeds': reg['seeds'],
            'shared_warmups_needed': sum(forks.WARMUP not in u['reuse'] for u in reg['units']),
            'joint_branches_needed': {arm: sum(arm not in u['reuse'] for u in reg['units']) for arm in forks.ARMS},
            'reused_archives': {arm: sum(arm in u['reuse'] for u in reg['units']) for arm in (forks.WARMUP, *forks.ARMS)},
            'fixed_threshold': reg['decision_threshold'], 'fixed_rank_reference': reg['rank_reference'],
            'test_splits': reg['test_splits'], 'test_scope': reg['test_scope'], 'test_fitting': False,
            'training_dispatched': False, 'test_inference_dispatched': False, 'retention': reg['retention']}


def ood_request(reg):
    return sealed({'registration_sha256': reg['sha256'], 'test_splits': reg['test_splits'],
        'test_scope': reg['test_scope'], 'test_fitting': False, 'matched_dose_ood': False,
        'independent_test_authorized': False, 'access_dependency': 'verified_training_and_development_per_seed'})


def prepare(root, reg, path):
    write_immutable(root/'registration.json', reg)
    scope = ood_request(reg)
    write_immutable(root/'ood_request.json', scope)
    training = write_approval_yaml(root/'approve_training.yaml', action='approve_training', specification=path,
        request_sha256=reg['sha256'], rationale='Approve the paired joint forks and retirement of owned bundles after verified seed export.')
    evaluation = write_approval_yaml(root/'approve_ood.yaml', action='approve_ood', specification=path,
        request_sha256=scope['sha256'], rationale='Approve retrospective native attribution on the four locked MiRAGeNews domains.')
    return {**describe(reg), 'training_approval_yaml': training, 'ood_approval_yaml': evaluation}


def approval(root, reg, name, job=None):
    scope = ood_request(reg)
    if read_sealed(root/'ood_request.json') != scope:
        raise ValueError('The declared OOD scope changed after registration')
    request = reg if name == 'training' else scope
    required = {'registration_sha256': reg['sha256'], 'request_sha256': request['sha256'],
                'approved': True, 'test_fitting': False, 'scope': name}
    target = root/(name+'_approval.json')
    if job is not None:
        value = sealed({**required, **approval_details(job, 'request_sha256', request['sha256'])})
        write_immutable(target, value)
    else:
        value = read_sealed(target)
        if any(value.get(key) != expected for key, expected in required.items()):
            raise ValueError(f'Current researcher approval is required for {name}')
    return value['sha256']


def preflight(root, reg, parent, original, cfg, base):
    from diverge.cache import cached_encoders
    from diverge.core.storage import estimate_storage_layout
    from diverge.environment import inspect_environment
    from diverge.runtime import import_deberta

    rank_validation.check_runtime(root, parent, original)
    import_deberta()
    environment = inspect_environment(base, probe=True)
    if environment['problems']:
        raise RuntimeError('Resolve dependency and CUDA problems before attribution: '+str(environment['problems']))
    cache = cached_encoders(base)
    variants = protocol.variants(cfg)
    layout = estimate_storage_layout(cfg, base, {'arms': {arm: variants[arm] for arm in ('PR', 'AFFINE')}})
    if layout['status'] != 'estimated_from_cached_meta_shapes':
        raise RuntimeError(f'Cannot estimate the registered seed working set: {layout}')
    stage = layout['stage_bytes']
    working = max(2*stage['base']+2*stage['evidence']+max(stage.values()), 3*stage['joint'])
    missing = []
    for unit in reg['units']:
        seed = unit['seed']
        if (seed_directory(root, DATASET, seed)/'receipt.json').exists():
            continue
        missing.append(sum(arm not in unit['reuse'] and not (forks.run_path(root, seed, arm)/'evaluation_bundle.pt').is_file()
                           for arm in (forks.WARMUP, *forks.ARMS)))
    reserve = int((parent['execution']['minimum_free_gib']+parent['execution']['raw_artifact_budget_gib'])*2**30)
    required = working + max(missing, default=0)*layout['bundle_bytes'] + reserve if missing else 0
    free = shutil.disk_usage(root).free
    value = sealed({'registration_sha256': reg['sha256'], 'status': 'passed' if free >= required else 'blocked_storage',
        'required_free_bytes': required, 'free_bytes': free, 'largest_seed_resume_working_bytes': working,
        'largest_pending_bundle_count': max(missing, default=0), 'disk_reserve_bytes': reserve,
        'layout': layout, 'cached_encoders': cache, 'environment': environment, 'historical_deletion': False})
    write_json(root/'preflight.json', value)
    if free < required:
        raise RuntimeError(f'Attribution storage needs {required/2**30:.1f} GiB free, available {free/2**30:.1f}; see preflight.json')
    return value


def training_roles(source, original, cfg, base):
    from diverge.datasets.partition import TrainingRole

    splits, _ = rank_validation.inputs(source, original, DATASET, cfg, base, ['train'])
    train = splits['train']
    archive = read_sealed(source/DATASET/'data_roles.json')
    if archive['sha256'] != original['datasets'][DATASET]['roles_sha256']:
        raise ValueError('Use the original E3 data role allocation')
    names = ('fit', 'development', 'reliability_fit', 'calibration_A', 'calibration_B', results.FIT, results.AUDIT)
    if set(archive['roles']) != set(names):
        raise ValueError('Parent training roles differ from the preregistered split')
    indices = {row['id']: i for i, row in enumerate(train.rows)}
    groups = {row['id']: row['group_id'] for row in archive['samples']}
    roles = {}
    observed, covered = set(), set()
    for name in names:
        ids = archive['roles'][name]
        role = TrainingRole(train, [indices[key] for key in ids], name)
        role.group_by_id = {key: groups[key] for key in ids}
        role_groups = set(role.group_by_id.values())
        if (len(set(ids)) != len(ids) or covered.intersection(ids) or observed & role_groups
                or {row['label'] for row in role.rows} != {0, 1}):
            raise ValueError('Attribution needs disjoint nonempty training, selection and audit groups')
        observed |= role_groups
        covered.update(ids)
        roles[name] = role
    if covered != set(indices):
        raise ValueError('Attribution roles must cover the fixed train membership exactly once')
    return roles


def verify_mirage_inputs(source, original):
    view = read_sealed(source/DATASET/'membership/proposal.json')
    if view['sha256'] != original['datasets'][DATASET]['membership_view_sha256']:
        raise ValueError('The parent MiRAGeNews membership approval changed')
    old_root = protocol.root(original['specification'])/DATASET
    inputs = {name: checksum for name, checksum in original['input_files'].items()
              if name in view['input_files'] or project_path(name).is_relative_to(old_root)}
    if any(inputs.get(name) != checksum for name, checksum in view['input_files'].items()):
        raise ValueError('The MiRAGeNews data manifests differ from the parent registration')
    rank_validation.verify_inputs(source, {**original, 'input_files': inputs})


def test_roles(source, original, cfg, base, splits):
    from diverge.data import exact_groups

    roles, records = rank_validation.inputs(source, original, DATASET, cfg, base, splits)
    groups = exact_groups(records)
    for role in roles.values():
        role.group_by_id = groups
    return {('test:'+split, 'clean'): role for split, role in roles.items()}


def retire(root, reg, unit, proof):
    """Retire only this cohort's large files after sealed seed results exist."""
    for arm in (forks.WARMUP, *forks.ARMS):
        if arm in unit['reuse']:
            continue
        run = forks.run_path(root, unit['seed'], arm)
        complete = read_sealed(run/'completion.json')
        if (complete['binding']['study_registration_sha256'] != reg['sha256']
                or complete['sha256'] != proof['checkpoints'][arm]['completion_sha256']):
            raise ValueError('Cannot retire a checkpoint belonging to another seed or cohort')
        names = ('evaluation_bundle.pt', 'fork_auxiliary.pt') if arm == forks.WARMUP else ('evaluation_bundle.pt',)
        inventory = {name: complete['files'][name] for name in names}
        record = sealed({'registration_sha256': reg['sha256'], 'completion_sha256': complete['sha256'],
                         'seed_receipt_sha256': proof['sha256'], 'files': inventory})
        intent = run/'attribution_retirement_intent.json'
        if intent.exists():
            if read_sealed(intent) != record:
                raise ValueError('Retirement intent differs from the verified seed')
        else:
            for name, checksum in inventory.items():
                checked_file(run, name, checksum)
            write_immutable(intent, record)
        for name, checksum in inventory.items():
            target = regular_path(run/name, root, exists=False)
            if target.exists():
                if file_hash(target) != checksum:
                    raise ValueError('Retirement file changed after verification')
                target.unlink()
        write_immutable(run/'attribution_retired.json', record)


def run_all(root, reg, spec, parent, source, original, approvals):
    from diverge.execution import progress

    if (root/'report/export.json').exists():
        return results.verify(root, reg, approvals)
    verify_mirage_inputs(source, original)
    cfg, base = rank_validation.dataset_context(parent, original, DATASET)
    preflight(root, reg, parent, original, cfg, base)
    roles, tests = None, None
    for unit in progress(reg['units'], base, desc='E3 training/readout attribution', unit='seed'):
        seed = unit['seed']
        folder = seed_directory(root, DATASET, seed)
        if (folder/'receipt.json').exists():
            proof = receipt(folder, reg)
            if proof['approval_sha256'] != approvals:
                raise ValueError('Completed seed belongs to a different approval')
            retire(root, reg, unit, proof)
            continue
        if roles is None:
            roles = training_roles(source, original, cfg, base)
        snapshots, proofs, history, threshold, batch = forks.train_block(spec, reg, root, source, unit, cfg, base, roles)
        trained = sealed({'registration_sha256': reg['sha256'], 'seed': seed, 'threshold': threshold,
                          'checkpoints': proofs, 'training': history})
        write_immutable(folder/'training.json', trained)
        validation = {(role, view): roles[role] for role in (results.FIT, results.AUDIT) for view in results.VIEWS}
        development = results.measure(folder/'development', reg, parent, seed, cfg, base, validation,
                                      snapshots, proofs, threshold, batch, development=True)
        gate = sealed({'registration_sha256': reg['sha256'], 'seed': seed, 'training_sha256': trained['sha256'],
            'development_sha256': development['sha256'], 'ood_approval_sha256': approvals['ood'],
            'test_splits': reg['test_splits'], 'test_scope': reg['test_scope'], 'test_fitting': False})
        write_immutable(folder/'test_access.json', gate)
        if tests is None:
            tests = test_roles(source, original, cfg, base, reg['test_splits'])
        test = results.measure(folder/'test', reg, parent, seed, cfg, base, tests,
                               snapshots, proofs, threshold, batch, development=False, test_access=gate)
        done = save_receipt(folder, reg, approval_sha256=approvals, checkpoints=proofs, training_sha256=trained['sha256'],
                            development_sha256=development['sha256'], test_sha256=test['sha256'])
        retire(root, reg, unit, done)
    return results.publish(root, reg, base['data']['labels'], approvals)


def main(argv=None):
    from diverge.runtime import remote_only

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    parser.add_argument('action', nargs='?', choices=('plan', 'prepare', 'run_all', 'verify'))
    args = parser.parse_args(argv)
    remote_only()
    path = project_path(args.yaml_file)
    job = read_yaml(regular_path(path, ROOT)) if args.action is None else None
    if job is not None:
        if job.get('action') not in ('approve_training', 'approve_ood'):
            parser.error('Use a study action or pass a generated attribution approval YAML')
        path = project_path(job['specification'])
    spec, parent, clean, source, original = context(path)
    root = protocol.root(spec)
    definition = contract(spec, parent, clean, source, original)
    with writer_lock(root):
        exists = (root/'registration.json').exists()
        if exists:
            reg = registered(root, definition)
        elif args.action in ('plan', 'prepare'):
            reg = build_registration(spec, parent, clean, source, original)
        else:
            raise FileNotFoundError('Prepare the attribution registry first')
        if args.action == 'plan':
            result = describe(reg)
        elif args.action == 'prepare':
            result = prepare(root, reg, path)
        elif job is not None:
            name = job['action'].removeprefix('approve_')
            result = {'approval_sha256': approval(root, reg, name, job), 'approval_scope': name,
                      'test_inference_dispatched': False}
        else:
            approvals = {name: approval(root, reg, name) for name in ('training', 'ood')}
            result = (run_all(root, reg, spec, parent, source, original, approvals) if args.action == 'run_all'
                      else results.verify(root, reg, approvals))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
