"""PR-only recovery for E3 when the original inference snapshots are unavailable."""

from diverge import protocol
from diverge.artifacts import approval_details, seed_directory, write_approval_yaml
from diverge.records import read_sealed, sealed, write_immutable


KIND = 'rank_conditioned_pr_recovery'


def specification(parent):
    spec = {**parent, 'protocol_id': 'rank_reference', 'arms': ['PR']}
    protocol.validate_output(spec)
    return spec


def registration(spec):
    reg = read_sealed(protocol.root(spec)/'registration.json')
    if (reg['kind'] != KIND or reg['specification'] != spec or reg['runs'] != protocol.roster(spec)):
        raise ValueError('E3 recovery requires the registered PR-only roster')
    protocol.require_execution_source(reg['source'])
    from diverge.rank_validation import verify_inputs
    verify_inputs(protocol.root(spec), reg)
    return reg


def prepare(spec, path):
    from diverge.core.provenance import numerical_environment, source_manifest
    from diverge.mechanistic import registration_inputs

    request, approval, files, datasets = registration_inputs(spec)
    reg = sealed({'kind': KIND, 'specification': spec, 'source': protocol.source_identity(), 'datasets': datasets,
                  'registration_git_revision': source_manifest()['git_revision'],
                  'numerical_environment': numerical_environment(), 'input_files': files,
                  'data_request_sha256': request['sha256'], 'data_approval_sha256': approval['sha256'],
                  'runs': protocol.roster(spec), 'fresh_pr_models': len(protocol.roster(spec)),
                  'shared_warmups': len(protocol.seed_units(spec)), 'official_test_opened': False})
    root = protocol.root(spec)
    write_immutable(root/'registration.json', reg)
    template = write_approval_yaml(root/'approve_training.yaml', action='approve_rank_recovery', specification=path,
        request_sha256=reg['sha256'], rationale='Approve PR-only checkpoint recovery on the reviewed data for E3.')
    return {'registration_sha256': reg['sha256'], 'pr_branches': reg['fresh_pr_models'],
            'shared_warmups': reg['shared_warmups'], 'approval_yaml': template, 'official_test_opened': False}


def approve(spec, job):
    reg = registration(spec)
    details = approval_details(job, 'request_sha256', reg['sha256'])
    approval = sealed({'registration_sha256': reg['sha256'], 'approved': True, 'official_test_authorized': False, **details})
    write_immutable(protocol.root(spec)/'training_approval.json', approval)
    return {'approval_sha256': approval['sha256'], 'pr_branches_authorized': reg['fresh_pr_models'],
            'official_test_authorized': False}


def train(spec):
    from diverge import data, training
    from diverge.core.provenance import numerical_environment
    from diverge.execution import progress
    from diverge.mechanistic import preflight_registered

    root = protocol.root(spec)
    reg = registration(spec)
    approval = read_sealed(root/'training_approval.json')
    if (approval['registration_sha256'] != reg['sha256'] or approval['approved'] is not True
            or approval['official_test_authorized'] is not False or reg['numerical_environment'] != numerical_environment()):
        raise ValueError('The current PR recovery approval and numerical environment are required')
    if (root/'recovery_complete.json').exists():
        return read_sealed(root/'recovery_complete.json')
    preflight_registered(spec, reg, warmups_span_phases=True)
    units = []
    for dataset in spec['datasets']:
        cfg, base = protocol.model_context(spec, dataset)
        roles = None
        for seed in progress(spec['seeds'], base, desc=f'E3 {dataset} PR checkpoint recovery', unit='seed'):
            run = training.run_root(spec, dataset, seed, 'PR')
            complete = training.completed(spec, reg, dataset, cfg, base, seed, 'PR')
            if complete is None:
                if roles is None:
                    data.validate_images(spec, dataset, cfg, base)
                    roles, role_record = data.roles(spec, dataset, cfg, base, processors=True)
                    if role_record['sha256'] != reg['datasets'][dataset]['roles_sha256']:
                        raise ValueError('The registered PR recovery role allocation changed')
                training.warmup(spec, reg, dataset, cfg, base, roles, seed)
                complete = training.train_branch(spec, reg, dataset, cfg, base, roles, seed, 'PR')
            meta = read_sealed(run/'evaluation_bundle.json')
            training.qualify(meta, 'PR')
            proof = sealed({'registration_sha256': reg['sha256'], 'dataset': dataset, 'seed': seed,
                            'completion_sha256': complete['sha256'], 'checkpoint_sha256': meta['sha256'],
                            'official_test_opened': False})
            write_immutable(seed_directory(root, dataset, seed)/'rank_recovery.json', proof)
            units.append({'dataset': dataset, 'seed': seed, 'receipt_sha256': proof['sha256']})
    result = sealed({'registration_sha256': reg['sha256'], 'training_approval_sha256': approval['sha256'],
                     'seeds': units, 'pr_checkpoints_completed': len(units), 'official_test_opened': False})
    write_immutable(root/'recovery_complete.json', result)
    return result


def dispatch(parent, path, action, job):
    from diverge import data
    from diverge.records import writer_lock

    spec = specification(parent)
    with writer_lock(protocol.root(spec)):
        if action == 'prepare_recovery_data':
            return data.prepare_raw(path, spec=spec, approval_action='approve_rank_recovery_data')
        if action == 'approve_rank_recovery_data':
            return data.approve_data(path, job, spec=spec)
        if action == 'prepare_recovery':
            return prepare(spec, path)
        if action == 'approve_rank_recovery':
            return approve(spec, job)
        return train(spec)
