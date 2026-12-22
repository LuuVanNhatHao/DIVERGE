"""Fresh MiRAGeNews training and matched E1 evaluation."""
from __future__ import annotations

import shutil

from diverge import data, dose, metrics, protocol, validation_protocol as p
from diverge.artifacts import receipt, save_receipt
from diverge.records import digest, file_hash, read_sealed, sealed, write_immutable
from diverge.runtime import import_deberta


PREDICTION_FIELDS = ('id', 'view', 'role', 'group_id', 'target', 'input_sha256', 'logit_0', 'logit_1',
                     'prob_0', 'prob_1', 'base_prob_0', 'base_prob_1', 'centered_logit_delta_l2')


def preflight(path):
    from diverge.mechanistic import preflight_registered

    return preflight_registered(*p.registered(path, training=True), warmups_span_phases=True)


def runtime(path):
    spec, reg = p.registered(path, training=True)
    pre = read_sealed(protocol.root(spec)/'preflight.json')
    if pre['registration_sha256'] != reg['sha256'] or pre['status'] != 'passed':
        raise ValueError('Run the current final validation CUDA, cache and disk preflight')
    cfg, base = protocol.model_context(spec, p.SOURCE)
    return spec, reg, pre, cfg, base


def require_space(spec, pre):
    free = shutil.disk_usage(protocol.root(spec)).free
    reserve = spec['execution']['minimum_free_gib']*2**30
    needed = reserve + pre['working_set_bytes'] + (len(spec['arms'])+1)*pre['per_bundle_bytes']
    if free < needed:
        raise RuntimeError(f'Next paired seed needs {needed/2**30:.1f} GiB free. Available {free/2**30:.1f} GiB.')


def source_roles(spec, reg, cfg, base):
    data.validate_images(spec, p.SOURCE, cfg, base)
    roles, allocation = data.roles(spec, p.SOURCE, cfg, base, processors=True)
    if allocation['sha256'] != reg['datasets'][p.SOURCE]['roles_sha256']:
        raise ValueError('MiRAGeNews training roles differ from the registered cohort')
    return roles


def model_lock(spec, reg, cfg, base, seed, arm, *, allow_retired=False):
    from diverge import training

    done = training.completed(spec, reg, p.SOURCE, cfg, base, seed, arm, allow_retired=allow_retired)
    if done is None:
        raise ValueError(f'Training has not completed for {arm}, seed {seed}')
    folder = training.run_root(spec, p.SOURCE, seed, arm)
    meta = read_sealed(folder/'evaluation_bundle.json')
    check = read_sealed(folder/'prediction_parity.json')
    if check['status'] != 'passed' or meta['state_sha256'] != done['state_sha256']:
        raise ValueError(f'Checkpoint parity or identity changed for {arm}, seed {seed}')
    training.qualify(meta, arm, native_only=True)
    return {'completion_sha256': done['sha256'], 'bundle_sha256': meta['sha256'],
            'threshold': meta['threshold'], 'state_sha256': meta['state_sha256']}


def numerical_lock(spec, reg, folder, policies):
    proof = receipt(folder, reg)
    expected = spec['execution']['numerical_samples']*sum(map(len, policies.values()))
    if (proof['test_used'] is not False or proof['cases'] != expected or proof['required_cases'] != expected
            or any(proof[key] for key in ('derivative_failures', 'negative_objective_gaps', 'rank_bound_failures'))):
        raise ValueError('Full registered derivative, objective-gap and rank coverage is required')
    return proof


def e1_policies():
    from diverge.model import primary_policies

    principal = primary_policies()
    return {'base': {'readout': 'base'}, **principal,
            'local_geometry': {**principal['pr'], 'transfer': 'none'}}


def e1_references():
    policies = e1_policies()
    return {'PR': {name: policies[name] for name in ('pr', 'affine', 'fixed', 'local_geometry')}}


def compact(rows):
    return [{name: row[name] for name in PREDICTION_FIELDS} for row in rows]


def panel_identity(rows):
    return digest([(row['role'], row['view'], row['id'], row['group_id'], row['target'], row['input_sha256'])
                   for row in rows])


def policies_for_lock(lock):
    result = e1_policies()
    for name, point in lock['operating_pairs'].items():
        if point['qualified']:
            result[f'{name}_pr'] = point['left_policy']
            result[f'{name}_control'] = point['right_policy']
    return result


def measure_e1(panel, model, runtime, device, heads, policies, folder, identity, labels, threshold, settings):
    from diverge import panels

    scores = {}
    coverage = set()
    for name, policy in policies.items():
        values, _ = panels.predict(panel, model, runtime, device, policy, head=heads.get(policy['readout']))
        rows = compact(values)
        coverage.add(panel_identity(rows))
        panels.write_predictions(folder/(name+'.parquet'), rows, identity={**identity, 'policy': name})
        scores[name] = metrics.summarize(rows, labels, threshold, settings['quantiles'])
    if len(coverage) != 1:
        raise ValueError('E1 readouts did not see the same ordered evaluation panel')
    return scores


def matching_observation(left, right, settings):
    support = dose.common_support(left, right, settings)
    preserve = all(row['preservation'] is not None and row['preservation'] >= settings['primary_preservation']
                   for row in (left, right))
    return {**support, 'qualified': support['qualified'] and preserve,
            'preservation_left': left['preservation'], 'preservation_right': right['preservation'],
            'meets_preservation_floor': preserve}


def prepare_e1_seed(spec, reg, cfg, base, roles, seed):
    from diverge import controls, numerics, panels, training
    from diverge.core.canonical import parity
    from diverge.datasets.roles import role_loader

    folder = p.seed_root(spec, seed)/'e1'
    if (folder/'selection'/'receipt.json').is_file():
        return e1_seed_lock(spec, reg, cfg, base, seed)

    model_identity = model_lock(spec, reg, cfg, base, seed, 'PR')
    identity = {'registration_sha256': reg['sha256'], 'seed': seed, 'model': model_identity}
    threshold = model_identity['threshold']
    with training.loaded(spec, reg, p.SOURCE, cfg, base, seed, 'PR', folder) as (model, rt, device, _):
        fit = panels.encode(model, data.shift_loader(roles['fit'], spec, rt), rt, device, role='fit')
        development = panels.encode(model, role_loader(roles['development'], cfg, rt, spec['panel_seed'],
            0, views=['clean', 'stress']), rt, device, role='development')
        heads, head_proof = controls.fit_heads(fit, model, rt, device, spec, folder/'controls', reg, seed,
                                               selection_panel=development)
        del fit, development
        selected = panels.encode(model, data.shift_loader(roles['policy_selection'], spec, rt),
                                 rt, device, role='policy_selection')
        policies = e1_policies()
        cache = {}

        def predict(policy):
            key = digest(policy)
            if key not in cache:
                values, _ = panels.predict(selected, model, rt, device, policy, head=heads.get(policy['readout']))
                cache[key] = compact(values)
            return cache[key]

        native, _ = panels.predict(selected, model, rt, device, {'readout': 'native'})
        intervention, _ = panels.predict(selected, model, rt, device, policies['pr'])

        def decisions(rows):
            return [{**row, 'threshold': threshold, 'prediction': int(row['prob_1'] >= threshold)} for row in rows]

        check = parity(decisions(native), decisions(intervention), cfg['checks']['parity'],
                       precision=rt['training']['precision'])
        if check['status'] != 'passed':
            raise ValueError('E1 PR policy does not reproduce the native checkpoint readout')
        pairs = {name: dose.search_operating_pair(policies['pr'], policies[name], predict, spec['dose'],
                    base['data']['labels'], threshold) for name in p.COMPARATORS}
        lock = sealed({**identity, 'fit_role': 'policy_selection', 'test_used': False, 'operating_pairs': pairs,
                       'controls_sha256': head_proof['sha256'], 'native_parity': check})
        write_immutable(folder/'selection'/'policy_lock.json', lock)
        del selected, cache
        audit = panels.encode(model, data.shift_loader(roles['validation_audit'], spec, rt),
                              rt, device, role='validation_audit')
        scores = measure_e1(audit, model, rt, device, heads, policies_for_lock(lock), folder/'selection'/'audit',
                            {**identity, 'policy_lock_sha256': lock['sha256']}, base['data']['labels'], threshold, spec['dose'])
    numerical = numerics.check_seed(spec, reg, p.SOURCE, cfg, base, roles, seed, folder/'numerics', policies=e1_references())
    qualified = {name: (matching_observation(scores[f'{name}_pr'], scores[f'{name}_control'], spec['dose'])
                 if pairs[name]['qualified'] else {'qualified': False, 'reason': pairs[name]['reason']})
                 for name in p.COMPARATORS}
    save_receipt(folder/'selection', reg, seed=seed, model=model_identity,
        policy_lock_sha256=lock['sha256'], numerical_sha256=numerical['sha256'],
        selection_and_audit_qualification=qualified, audit_scores=scores, test_used=False)
    return e1_seed_lock(spec, reg, cfg, base, seed)


def e1_seed_lock(spec, reg, cfg, base, seed):
    folder = p.seed_root(spec, seed)/'e1'
    selection = receipt(folder/'selection', reg)
    locked = read_sealed(folder/'selection'/'policy_lock.json')
    numerical = numerical_lock(spec, reg, folder/'numerics', e1_references())
    current = model_lock(spec, reg, cfg, base, seed, 'PR')
    heads = read_sealed(folder/'controls'/'heads.json')
    if (selection['model'] != current or selection['policy_lock_sha256'] != locked['sha256']
            or selection['numerical_sha256'] != numerical['sha256'] or locked['controls_sha256'] != heads['sha256']
            or file_hash(folder/'controls'/'heads.pt') != heads['weights_sha256']
            or selection['test_used'] is not False or locked['test_used'] is not False):
        raise ValueError('E1 seed model, operating points or numerical receipt changed')
    return {'selection_sha256': selection['sha256'], 'model': current, 'numerical_sha256': numerical['sha256']}


def train_e1(path):
    from diverge import training
    from diverge.execution import progress

    spec, reg, pre, cfg, base = runtime(path)
    root = protocol.root(spec)
    import_deberta()
    roles = source_roles(spec, reg, cfg, base)
    locks = {}
    for seed in progress(spec['seeds'], base, desc='E1 train and lock', unit='seed'):
        if not (p.seed_root(spec, seed)/'e1'/'selection'/'receipt.json').exists():
            require_space(spec, pre)
            training.warmup(spec, reg, p.SOURCE, cfg, base, roles, seed)
            training.train_branch(spec, reg, p.SOURCE, cfg, base, roles, seed, 'PR')
        locks[str(seed)] = prepare_e1_seed(spec, reg, cfg, base, roles, seed)
    request = sealed({'experiment': 'e1', 'registration_sha256': reg['sha256'], 'seeds': spec['seeds'],
        'seed_locks': locks, 'test_splits': spec['datasets'][p.SOURCE]['ood_splits'], 'test_fitting': False})
    write_immutable(root/'e1_request.json', request)
    confirmations = [receipt(p.seed_root(spec, seed)/'e1'/'selection', reg)['selection_and_audit_qualification']
                     for seed in spec['seeds']]
    counts = {name: sum(item[name]['qualified'] for item in confirmations) for name in p.COMPARATORS}
    return {'models': len(locks), 'qualified_seed_counts_on_development': counts,
            'approval_yaml': p.approval_template(path, root, 'e1', request), 'official_test_opened': False}


def evaluate_e1(path):
    from diverge import controls, panels, training
    from diverge.encoders import load_processors
    from diverge.execution import progress
    from diverge.final_reports import report

    spec, reg, _, cfg, base = runtime(path)
    access = p.approval(spec, reg, 'e1')
    request = p.access_request(spec, reg, 'e1')
    for seed in spec['seeds']:
        if e1_seed_lock(spec, reg, cfg, base, seed) != request['seed_locks'][str(seed)]:
            raise ValueError('E1 policy or checkpoint changed after test approval')
    import_deberta()
    tokenizer, processor = load_processors(base)
    membership = read_sealed(protocol.root(spec)/p.SOURCE/'membership'/'proposal.json')
    groups = data.exact_groups([row for row in membership['input_records'] if row['split'] in request['test_splits']])
    roles = {split: data.view_dataset(spec, p.SOURCE, base, split, tokenizer, processor)
             for split in request['test_splits']}
    for role in roles.values():
        role.group_by_id = groups
    for seed in progress(spec['seeds'], base, desc='E1 matched OOD test', unit='seed'):
        folder = p.seed_root(spec, seed)/'e1'
        target = folder/'test'
        if (target/'receipt.json').exists():
            receipt(target, reg)
            continue
        lock = read_sealed(folder/'selection'/'policy_lock.json')
        identity = {'registration_sha256': reg['sha256'], 'approval_sha256': access['sha256'],
                    'seed': seed, 'selection_sha256': request['seed_locks'][str(seed)]['selection_sha256']}
        write_immutable(target/'test_access.json', sealed({**identity, 'test_fitting': False}))
        with training.loaded(spec, reg, p.SOURCE, cfg, base, seed, 'PR', folder) as (model, rt, device, meta):
            heads = controls.load_heads(folder/'controls', model, device, spec, reg)
            scores = {}
            for split, role in roles.items():
                panel = panels.encode(model, data.shift_loader(role, spec, rt), rt, device, role='test:'+split)
                scores[split] = measure_e1(panel, model, rt, device, heads, policies_for_lock(lock), target/split,
                    {**identity, 'split': split}, base['data']['labels'], meta['threshold'], spec['dose'])
        save_receipt(target, reg, seed=seed, approval_sha256=access['sha256'],
                     selection_sha256=identity['selection_sha256'], scores=scores, test_fitting=False)
    return report(path, 'e1')
