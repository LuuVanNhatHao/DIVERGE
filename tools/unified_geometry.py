"""Evaluate native and rank-conditioned geometry from one verified PR cohort."""

from contextlib import contextmanager
import copy
import json
from pathlib import Path
import os
import shutil
import sys
import argparse

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from diverge import protocol, rank_validation
from diverge.artifacts import approval_details, checked_file, receipt, save_receipt, seed_directory, write_approval_yaml
from diverge.core.provenance import config_identity
from diverge.records import (digest, file_hash, project_path, read_sealed, read_yaml, regular_path,
                             sealed, write_immutable, writer_lock)
from tools import unified_geometry_records as records, unified_geometry_report as reporting, unified_rank_audit as audit


def source_context(path, dataset):
    e3, parent = rank_validation.load(path)
    explicit = os.environ.get('DIVERGE_UNIFIED_CHECKPOINT_ROOT')
    e3_path = protocol.root(e3)/'registration.json'
    if explicit:
        source = project_path(explicit)
    elif e3_path.is_file():
        source = project_path(read_sealed(e3_path)['parent_root'])
    else:
        source = protocol.root(parent)
    original = read_sealed(regular_path(source/'registration.json', ROOT/'outputs'))
    if dataset not in original['datasets'] or original['specification']['seeds'] != parent['seeds']:
        raise ValueError('The selected cohort does not contain the registered benchmark and complete seed roster')
    if original['kind'] == 'final_validation_registry':
        consent = read_sealed(source/'training_approval.json')
        if consent.get('registration_sha256') != original['sha256'] or consent.get('approved') is not True:
            raise ValueError('The original E1 cohort requires its signed training approval')
    else:
        checked, _ = rank_validation.source_proof(source, parent)
        if checked != original:
            raise ValueError('The original checkpoint cohort changed during inspection')
    cfg, base = rank_validation.dataset_context(parent, original, dataset)
    return parent, source, original, cfg, base


def checkpoint_unit(source, original, dataset, seed, cfg, base, *, hash_bundle=True):
    from diverge.training import qualify
    run = rank_validation.run_directory(source, dataset, seed)
    required = ('completion.json','evaluation_bundle.json','prediction_parity.json','evaluation_bundle.pt')
    missing = [str(run/name) for name in required if not (run/name).is_file()]
    if missing:
        return None, missing
    complete = read_sealed(run/'completion.json')
    meta = read_sealed(checked_file(run, 'evaluation_bundle.json', complete['files']['evaluation_bundle.json']))
    parity = read_sealed(checked_file(run, 'prediction_parity.json', complete['files']['prediction_parity.json']))
    binding = complete['binding']
    links = [value for key,value in binding.items() if key.endswith('_registration_sha256')]
    if (complete['status'] != 'complete' or binding != meta['binding'] or links != [original['sha256']]
            or complete['state_sha256'] != meta['state_sha256'] or parity['status'] != 'passed'
            or binding['config_sha256'] != config_identity(cfg, base)
            or binding['roles_sha256'] != original['datasets'][dataset]['roles_sha256']
            or binding['variant_sha256'] != digest(original['datasets'][dataset]['variants']['PR'])
            or binding['seed'] != seed or binding['run_id'] != f'PR__seed_{seed}'
            or binding['numerical_environment'] != original['numerical_environment']
            or meta['preprocessing_sha256'] != digest({'data': base['data'], 'model': base['model']})
            or meta['official_test_used_for_selection'] is not False or meta['resumable'] is not False
            or complete['files']['evaluation_bundle.pt'] != meta['bundle_file_sha256']):
        raise ValueError(f'Incompatible PR checkpoint, selection, configuration or role provenance at {run}')
    if hash_bundle:
        checked_file(run, 'evaluation_bundle.pt', meta['bundle_file_sha256'])
    qualify(meta, 'PR')
    return {'dataset': dataset, 'seed': seed, 'checkpoint_sha256': meta['sha256'],
        'completion_sha256': complete['sha256'], 'bundle_file_sha256': meta['bundle_file_sha256'],
        'state_sha256': meta['state_sha256'], 'threshold': meta['threshold'],
        'eval_batch_size': meta['eval_batch_size'], 'precision': meta['precision']}, []


def definition(path, dataset, parent, source, original, cfg, base):
    from diverge.core.provenance import source_manifest
    files = (Path(__file__), Path(records.__file__), Path(reporting.__file__), Path(audit.__file__))
    view = read_sealed(source/dataset/'membership/proposal.json')
    if view['sha256'] != original['datasets'][dataset]['membership_view_sha256']:
        raise ValueError('Checkpoint membership differs from its reviewed data proposal')
    return {'kind': 'unified_geometry_evaluation', 'schema_version': 1, 'dataset': dataset,
        'study_file_sha256': file_hash(project_path(path)), 'cohort_root': source.relative_to(ROOT).as_posix(),
        'cohort_registration_sha256': original['sha256'], 'seeds': parent['seeds'],
        'source': source_manifest(), 'tools': {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files},
        'model_config_sha256': config_identity(cfg, base), 'membership_sha256': view['sha256'],
        'roles_sha256': original['datasets'][dataset]['roles_sha256'],
        'test_splits': parent['datasets'][dataset]['ood_splits'],
        'test_counts': {s: view['retained_counts'][s] for s in parent['datasets'][dataset]['ood_splits']},
        'labels': base['data']['labels'], 'numerical_environment': original['numerical_environment'],
        'solver_steps': cfg['solver']['steps'], 'spectrum_tolerance': cfg['checks']['spectrum_tolerance'],
        'panel_seed': parent['panel_seed'], 'numerical_samples': parent['execution']['numerical_samples'],
        'native_threshold': 'selected_pr_checkpoint_threshold', 'initial_rank_point': 'before_adaptation',
        'rank1_constraint': 'initial_principal_eigenvector', 'readout_policies': records.policies(cfg['solver']['steps']),
        'controls': parent['controls'], 'dose': parent['dose'], 'statistics': parent['statistics'],
        'estimands': reporting.estimands(), 'test_fitting': False,
        'test_scope': 'retrospective_previously_inspected_benchmarks', 'independent_test_authorized': False,
        'matched_rank_groups': ['G1','G2'], 'matched_overall_test_qualification': 'all_domains_and_pooled',
        'require_original_sample_membership': True, 'automatic_checkpoint_training': False}


def inspect(path, dataset, *, verify_bundles=False):
    parent, source, original, cfg, base = source_context(path, dataset)
    contract = definition(path, dataset, parent, source, original, cfg, base)
    root = ROOT/'outputs/DIVERGE/unified_geometry'/dataset/digest(contract)[:16]
    units, missing = [], []
    for seed in parent['seeds']:
        unit, absent = checkpoint_unit(source, original, dataset, seed, cfg, base, hash_bundle=verify_bundles)
        if unit is not None:
            units.append(unit)
        missing.extend(absent)
    prerequisites = ('membership/proposal.json', 'data_roles.json', 'role_allocation.json')
    missing.extend(str(source/dataset/name) for name in prerequisites if not (source/dataset/name).is_file())
    return root, contract, units, missing, (parent, source, original, cfg, base)


def plan(root, contract, units, missing):
    return {'output_root': str(root), 'dataset': contract['dataset'], 'authoritative_cohort': contract['cohort_root'],
        'checkpoint_count_required': len(contract['seeds']), 'checkpoint_count_available': len(units),
        'missing_artifacts': missing, 'status': 'missing_artifacts' if missing else 'checkpoint_reuse_available',
        'new_pr_training_runs': 0, 'automatic_recovery': False,
        'small_control_heads_per_seed': ['scalar_margin','metric_gate'],
        'control_head_fitting': {'fit_role': 'fit', 'selection_role': 'development', **contract['controls']},
        'selection_role': 'policy_selection', 'audit_role': 'validation_audit', 'test_splits': contract['test_splits'],
        'threshold_source': contract['native_threshold'], 'test_scope': contract['test_scope'],
        'test_fitting': False, 'inference_dispatched': False}


def prepare(root, contract, units, missing, path):
    if missing:
        raise FileNotFoundError('Restore the registered artifacts before evaluation. Missing: '+json.dumps(missing))
    reg = sealed({**contract, 'units': units})
    write_immutable(root/'registration.json', reg)
    template = write_approval_yaml(root/'approve_development.yaml', action='approve_development', specification=path,
        dataset=reg['dataset'], output_root=root.relative_to(ROOT).as_posix(), request_sha256=reg['sha256'],
        rationale='Approve canonical development inference, frozen-snapshot control heads and original numerical checks.')
    return {**plan(root, contract, units, []), 'registration_sha256': reg['sha256'], 'approval_yaml': template}


def registered(root, contract, units):
    reg = read_sealed(root/'registration.json')
    if reg != sealed({**contract, 'units': units}):
        raise ValueError('Checkpoint hashes, native thresholds, code or protocol changed after unified registration')
    return reg


def approval(root, reg, scope, job=None):
    request = reg if scope == 'development' else read_sealed(root/'evaluation_request.json')
    if request.get('registration_sha256', reg['sha256']) != reg['sha256']:
        raise ValueError('Evaluation request belongs to a different unified cohort')
    identity = {'registration_sha256': reg['sha256'], 'request_sha256': request['sha256'], 'approved': True,
                'scope': scope, 'test_fitting': False}
    if job is not None:
        result = sealed({**identity, **approval_details(job, 'request_sha256', request['sha256'])})
        write_immutable(root/(scope+'_approval.json'), result)
    else:
        result = read_sealed(root/(scope+'_approval.json'))
        if any(result.get(key) != value for key,value in identity.items()):
            raise ValueError('Current researcher approval is required for '+scope)
    return result


@contextmanager
def loaded(source, original, unit, cfg, base, target):
    import torch
    from diverge.core.canonical import load_bundle, state_hash
    from diverge.execution import init_runtime, resolve_device
    from diverge.model import Model
    from diverge.runtime import import_deberta

    runtime = copy.deepcopy(base)
    runtime['training'].update(precision=unit['precision'], eval_batch_size=unit['eval_batch_size'])
    runtime['project'].update(seed=unit['seed'], output_dir=str(target/'runtime'), run_name='PR')
    init_runtime(runtime, 'Unified geometry evaluation')
    device = resolve_device(runtime)
    if device.type != 'cuda':
        raise RuntimeError('Run checkpoint inference and control fitting on Vast with CUDA')
    import_deberta()
    model = Model(cfg, runtime, original['datasets'][unit['dataset']]['variants']['PR']).to(device)
    run = rank_validation.run_directory(source, unit['dataset'], unit['seed'])
    meta = load_bundle(run, model, expected_binding=read_sealed(run/'evaluation_bundle.json')['binding'])
    if meta['sha256'] != unit['checkpoint_sha256']:
        raise ValueError('Loaded model differs from the authoritative checkpoint registry')
    try:
        yield model, runtime, device
    finally:
        if state_hash(model.state_dict()) != unit['state_sha256']:
            raise ValueError('Readout evaluation or control fitting changed the source PR checkpoint')
        del model
        torch.cuda.empty_cache()


def roles(source, original, unit, cfg, base, names):
    from diverge.datasets.partition import TrainingRole
    train, _ = rank_validation.inputs(source, original, unit['dataset'], cfg, base, ['train'])
    train = train['train']
    archive = read_sealed(source/unit['dataset']/'data_roles.json')
    if archive['sha256'] != original['datasets'][unit['dataset']]['roles_sha256']:
        raise ValueError('Source role allocation changed')
    indices = {row['id']:i for i,row in enumerate(train.rows)}
    groups = {row['id']:row['group_id'] for row in archive['samples']}
    output, occupied = {}, set()
    for name in names:
        ids = archive['roles'][name]
        part = TrainingRole(train, [indices[key] for key in ids], name)
        part.group_by_id = {key: groups[key] for key in ids}
        current = set(part.group_by_id.values())
        if not ids or occupied & current or {row['label'] for row in part.rows} != {0,1}:
            raise ValueError('Control fitting, checkpoint selection, policy selection and audit require disjoint roles')
        occupied |= current
        output[name] = part
    return output


def encoded(role, name, parent, cfg, state, *, paired_views=False):
    from diverge import data, panels
    from diverge.datasets.roles import role_loader
    model, runtime, device = state
    loader = (role_loader(role, cfg, runtime, parent['panel_seed'], 0, views=['clean','stress']) if paired_views
              else data.shift_loader(role, parent, runtime, 'clean'))
    return panels.encode(model, loader, runtime, device, role=name)


def control_heads(folder, reg, parent, unit, roles, cfg, state):
    from diverge import controls
    model, runtime, device = state
    if (folder/'heads.json').exists():
        return controls.load_heads(folder, model, device, parent, reg), read_sealed(folder/'heads.json')
    fit = encoded(roles['fit'], 'fit', parent, cfg, state)
    development = encoded(roles['development'], 'development', parent, cfg, state, paired_views=True)
    return controls.fit_heads(fit, model, runtime, device, parent, folder, reg, unit['seed'], selection_panel=development)


def measure(panel, state, heads, reg, unit, target, *, points, stage, numerical):
    from diverge.core.provenance import write_csv
    model, runtime, device = state
    shared = records.SharedReadouts(panel, model, runtime, device, heads, steps=reg['solver_steps'],
        tolerance=reg['spectrum_tolerance'], numerical=numerical, panel_seed=reg['panel_seed'],threshold=unit['threshold'])
    cases = shared.cases
    if stage == 'selection':
        from diverge.rank_reporting import check_references
        references = check_references(cases, model.cfg, numerical)
        extra = shared.transfer_cases(numerical, reg['panel_seed'])
        references.extend(audit.check_transfer_references(extra, model.cfg, numerical))
        cases = [*cases, *extra]
        write_csv(target/'references.csv', references)
        if any(row['negative_gap'] or not row['derivatives_qualified'] for row in references):
            raise ValueError('Critical derivative or negative-objective-gap failure blocks test access')
        points = records.fit_points(shared, reg['labels'], unit['threshold'], reg['dose'])
    else:
        references = []
    values = records.encode_records(shared, unit, reg, points=points, stage=stage)
    records.validate_records(values, unit, reg, expected_role=panel.rows[0]['role'], expected_count=len(panel.rows))
    # The exporter is shared by both reports, including Full and Affine predictions.
    records.write_records(target/'predictions.parquet', values, unit, reg,
                          expected_role=panel.rows[0]['role'], expected_count=len(panel.rows))
    write_immutable(target/'readout_checks.json', sealed({'native_parity': shared.native_parity,
        'checkpoint_sha256': unit['checkpoint_sha256'], 'samples': len(panel.rows),
        'sample_membership_sha256': digest([(r['id'],r['input_sha256'],r['target']) for r in panel.rows]),
        'rank_partition_counts': {g: sum(row['rank_group'] == g for row in shared.rows) for g in records.RANKS}}))
    if cases:
        audit.save_cases(target, cases)
        write_csv(target/'rank_audit.csv', audit.audit_cases(cases, model.cfg, unit['precision']))
    return values, points, references


def prepare_evaluation(root, reg, context, path):
    from diverge.execution import progress
    parent, source, original, cfg, base = context
    approval(root, reg, 'development')
    rank_validation.check_runtime(root, parent, original)
    split_roles, locks = None, []
    for unit in progress(reg['units'], base, desc='Unified geometry development', unit='seed'):
        folder = seed_directory(root, reg['dataset'], unit['seed'])
        target = folder/'development'
        if not (target/'receipt.json').exists():
            if split_roles is None:
                split_roles = roles(source, original, unit, cfg, base,
                                    ['fit','development','policy_selection','validation_audit'])
            with loaded(source, original, unit, cfg, base, folder) as state:
                heads, head_proof = control_heads(folder/'controls', reg, parent, unit, split_roles, cfg, state)
                selected = encoded(split_roles['policy_selection'], 'policy_selection', parent, cfg, state)
                _, points, references = measure(selected, state, heads, reg, unit, target/'selection',
                    points=[], stage='selection', numerical=reg['numerical_samples'])
                # Freeze operating points before observing the held-out audit.
                write_immutable(target/'selection_lock.json', sealed({'registration_sha256': reg['sha256'],
                    'checkpoint_sha256': unit['checkpoint_sha256'], 'points': points, 'test_used': False}))
                audit_panel = encoded(split_roles['validation_audit'], 'validation_audit', parent, cfg, state)
                audited, _, _ = measure(audit_panel, state, heads, reg, unit, target/'audit',
                    points=points, stage='audit', numerical=0)
                observed = [{**records.matched_observation(audited, p, reg['labels'], unit['threshold'], reg['dose']),
                             'scope': p['scope'], 'rank_group': p['rank_group'], 'control': p['control']} for p in points]
            lock = sealed({'registration_sha256': reg['sha256'], 'checkpoint_sha256': unit['checkpoint_sha256'],
                'threshold': unit['threshold'], 'points': points, 'audit': observed, 'head_proof_sha256': head_proof['sha256'],
                'fitting_role': 'policy_selection', 'test_used': False})
            write_immutable(target/'policy_lock.json', lock)
            proof = save_receipt(target, reg, checkpoint_sha256=unit['checkpoint_sha256'], policy_lock_sha256=lock['sha256'],
                numerical_qualified=all(row['qualified'] for row in references), numerical_cases=len(references),
                unqualified_reference_count=sum(not row['qualified'] for row in references), test_used=False)
        else:
            proof = receipt(target, reg)
        if proof['checkpoint_sha256'] != unit['checkpoint_sha256'] or proof['test_used'] is not False:
            raise ValueError('Development receipt belongs to another native checkpoint')
        locks.append({'seed': unit['seed'], 'selection_sha256': proof['sha256'],
                      'unqualified_reference_count': proof['unqualified_reference_count']})
    request = sealed({'registration_sha256': reg['sha256'], 'seed_locks': locks,
        'test_splits': reg['test_splits'], 'test_scope': reg['test_scope'], 'test_fitting': False})
    write_immutable(root/'evaluation_request.json', request)
    template = write_approval_yaml(root/'approve_evaluation.yaml', action='approve_evaluation', specification=path,
        dataset=reg['dataset'], output_root=root.relative_to(ROOT).as_posix(), request_sha256=request['sha256'],
        rationale='Approve the same-checkpoint native and frozen matched-dose policies on the registered historical test domains.')
    return {'output_root': str(root), 'request_sha256': request['sha256'], 'approval_yaml': template,
            'seed_locks': locks, 'test_inference_dispatched': False}


def run_evaluation(root, reg, context):
    from diverge import controls, data
    from diverge.execution import progress
    parent, source, original, cfg, base = context
    consent = approval(root, reg, 'evaluation')
    request = read_sealed(root/'evaluation_request.json')
    if request['test_splits'] != reg['test_splits'] or request['test_fitting'] is not False:
        raise ValueError('Historical evaluation scope differs from the registered request')
    rank_validation.check_runtime(root, parent, original)
    test_roles = None
    for unit, locked in progress(list(zip(reg['units'],request['seed_locks'],strict=True)),
                                 base, desc='Unified same-checkpoint OOD evaluation', unit='seed'):
        folder = seed_directory(root, reg['dataset'], unit['seed'])
        selection = receipt(folder/'development', reg)
        policy = read_sealed(folder/'development/policy_lock.json')
        if (locked['seed'] != unit['seed'] or locked['selection_sha256'] != selection['sha256']
                or selection['policy_lock_sha256'] != policy['sha256'] or policy['test_used'] is not False
                or policy['checkpoint_sha256'] != unit['checkpoint_sha256'] or policy['threshold'] != unit['threshold']):
            raise ValueError('Shared development policy or native threshold changed before test access')
        target = folder/'test'
        gate = sealed({'registration_sha256': reg['sha256'], 'selection_sha256': selection['sha256'],
            'approval_sha256': consent['sha256'], 'checkpoint_sha256': unit['checkpoint_sha256'],
            'threshold': unit['threshold'], 'test_fitting': False})
        write_immutable(target/'test_access.json', gate)
        if (target/'receipt.json').exists():
            proof = receipt(target, reg)
            if proof['test_access_sha256'] != gate['sha256']:
                raise ValueError('Completed test predictions belong to another approved access')
            continue
        if test_roles is None:
            test_roles, inputs = rank_validation.inputs(source, original, reg['dataset'], cfg, base, reg['test_splits'])
            groups = data.exact_groups(inputs)
            for role in test_roles.values():
                role.group_by_id = groups
        with loaded(source, original, unit, cfg, base, folder) as state:
            heads = controls.load_heads(folder/'controls', state[0], state[2], parent, reg)
            if read_sealed(folder/'controls/heads.json')['sha256'] != policy['head_proof_sha256']:
                raise ValueError('Control head state changed after the evaluation request')
            for split, role in test_roles.items():
                partition = target/split
                if (partition/'receipt.json').exists():
                    if receipt(partition, reg)['test_access_sha256'] != gate['sha256']:
                        raise ValueError('Test domain uses another approval')
                    continue
                panel = encoded(role, 'test:'+split, parent, cfg, state)
                if len(panel.rows) != reg['test_counts'][split]:
                    raise ValueError('OOD membership changed after registration')
                measure(panel, state, heads, reg, unit, partition, points=policy['points'], stage='test',
                        numerical=min(reg['numerical_samples'],len(panel.rows)))
                save_receipt(partition, reg, test_access_sha256=gate['sha256'], samples=len(panel.rows))
        save_receipt(target, reg, selection_sha256=selection['sha256'], approval_sha256=consent['sha256'],
                     test_access_sha256=gate['sha256'], test_fitting=False)
    return reporting.publish(root, reg, consent)


def main(argv=None):
    from diverge.runtime import remote_only
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    parser.add_argument('action', nargs='?', choices=('plan','output','prepare','prepare_evaluation','run_evaluation','verify'))
    parser.add_argument('--dataset', choices=('mirage_news','mm_health'), default='mirage_news')
    args = parser.parse_args(argv)
    path = project_path(args.yaml_file)
    job = read_yaml(path) if args.action is None else None
    dataset = args.dataset
    if job is not None:
        if job.get('action') not in ('approve_development','approve_evaluation'):
            parser.error('Use a study action or a generated unified approval YAML')
        path, dataset = project_path(job['specification']), job['dataset']
    if args.action not in ('plan','output'):
        remote_only()
    try:
        root, contract, units, missing, context = inspect(path, dataset, verify_bundles=args.action != 'output')
    except (FileNotFoundError, ValueError) as error:
        if args.action == 'plan':
            print(json.dumps({'status': 'missing_or_incompatible_source', 'required_artifact': str(error),
                              'new_pr_training_runs': 0, 'inference_dispatched': False}, indent=2))
            return 1
        raise
    if job is not None and project_path(job['output_root']) != root:
        raise ValueError('Approval YAML points at another versioned evaluation directory')
    if args.action == 'output':
        print(root)
        return 0
    if args.action == 'plan':
        result = plan(root, contract, units, missing)
    else:
        with writer_lock(root):
            if args.action == 'prepare':
                result = prepare(root, contract, units, missing, path)
            else:
                if missing:
                    raise FileNotFoundError('Registered PR checkpoint artifacts are missing: '+json.dumps(missing))
                reg = registered(root, contract, units)
                if job is not None:
                    scope = job['action'].removeprefix('approve_')
                    result = {'approval_sha256': approval(root, reg, scope, job)['sha256'],
                              'test_inference_dispatched': False}
                elif args.action == 'prepare_evaluation':
                    result = prepare_evaluation(root, reg, context, path)
                elif args.action == 'run_evaluation':
                    result = run_evaluation(root, reg, context)
                else:
                    result = reporting.verify(root, reg, approval(root, reg, 'evaluation'))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
