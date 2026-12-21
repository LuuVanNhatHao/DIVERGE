"""Bind the V3 pilot to the completed V2.5 cohort and explicit approval."""
from __future__ import annotations

import math
import re
import shutil

import yaml

from diverge_v25 import protocol as v25
from tools.diverge_core.common import (
    ROOT, digest, file_hash, project_path, read_sealed, read_yaml, regular_path, sealed, write_immutable,
)


def load(path):
    spec = read_yaml(regular_path(project_path(path), ROOT))
    fields = {'schema_version', 'protocol_id', 'parent_specification', 'recipient', 'solver_steps',
              'amplitudes', 'comparators', 'split_seed', 'ridge_alpha', 'harm_weight', 'audit_views'}
    if set(spec) != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Complete V3 pilot specification required')
    if not isinstance(spec['protocol_id'], str) or not re.fullmatch('[a-z][a-z0-9_]*', spec['protocol_id']):
        raise ValueError('Invalid V3 output namespace')
    parent = v25.load(regular_path(project_path(spec['parent_specification']), ROOT))
    if (spec['recipient'] != 'vision' or spec['solver_steps'] != 10 or spec['amplitudes'] != [.5, 1.]
            or spec['comparators'] != ['affine', 'scalar', 'gate'] or spec['audit_views'] != ['clean', 'stress']):
        raise ValueError('Use the declared fixed-vision pilot, budgets and common-snapshot controls')
    if type(spec['split_seed']) is not int or spec['split_seed'] < 0 or any(
            type(spec[key]) not in (int, float) or not math.isfinite(spec[key]) or spec[key] <= 0
            for key in ('ridge_alpha', 'harm_weight')):
        raise ValueError('Finite positive policy penalties and an explicit split seed are required')
    regular_path(root(spec)/'.path_probe', ROOT, exists=False)
    return spec, parent


def root(spec):
    return ROOT/'outputs/DIVERGE_V3'/spec['protocol_id']


def seed_dir(folder, unit):
    return folder/unit['dataset']/'seeds'/str(unit['seed'])


def roster(parent):
    return [{'dataset': dataset, 'seed': seed} for dataset in parent['datasets'] for seed in parent['seeds']]


def plan(spec, parent):
    runs = roster(parent)
    return {'protocol_id': spec['protocol_id'], 'parent_protocol_id': parent['protocol_id'],
            'pr_checkpoints': len(runs), 'runs': runs, 'actions': ['evidence', 'half', 'full'],
            'recipient': spec['recipient'], 'solver_steps': spec['solver_steps'],
            'policy_fit_input': 'group-disjoint subdivisions of V2.5 policy_selection',
            'evaluation_role': 'validation_audit', 'retains_parent_bundles': True,
            'fresh_encoder_training': False, 'official_test_authorized': False, 'phase_c_authorized': False}


def status(spec, parent):
    folder = root(spec)
    units = roster(parent)
    return {'protocol_id': spec['protocol_id'], 'registered_pr_checkpoints': len(units),
        'policy_locks': sum((seed_dir(folder, unit)/'policy_lock.json').is_file() for unit in units),
        'completed_seed_units': sum((seed_dir(folder, unit)/'receipt.json').is_file() for unit in units),
        'REMOTE_DEVELOPMENT_PILOT_COMPLETE': (folder/'report/summary.json').is_file()
            and (folder/'exports/export.json').is_file(),
        'official_test_authorized': False, 'phase_c_authorized': False}


def source_identity():
    paths = sorted((ROOT/'src/diverge_v3').glob('*.py')) + [ROOT/'tools/diverge_v3.py']
    files = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}
    return {'files': files, 'sha256': digest(files)}


def parent_context(parent):
    folder = v25.root(parent)
    reg = read_sealed(folder/'registration.json')
    verification = read_sealed(folder/'verification.json')
    report = read_sealed(folder/'report/summary.json')
    if (reg['specification'] != parent or reg['runs'] != v25.roster(parent)
            or verification['registration_sha256'] != reg['sha256']
            or report['registration_sha256'] != reg['sha256'] or report['verification_sha256'] != verification['sha256']
            or verification['REMOTE_EXECUTION_COMPLETE'] is not True or verification['native_outputs_verified'] is not True
            or verification['native_models'] != len(v25.roster(parent))):
        raise ValueError('The completed V2.5 registration, verification and report must agree')
    current, _ = v25.require_execution_source(reg['source'])
    if report['execution_source_sha256'] != current['sha256']:
        raise ValueError('V3 expects the V2.5 execution source that produced the verified parent report')
    return reg, verification, report


def seed_binding(parent, reg, unit, expected_receipt):
    dataset, seed = unit['dataset'], unit['seed']
    folder = v25.root(parent)/dataset/'seeds'/str(seed)
    run = v25.root(parent)/dataset/'runs'/f'PR__seed_{seed}'
    done = read_sealed(folder/'receipt.json')
    if (done['sha256'] != expected_receipt or done['registration_sha256'] != reg['sha256']
            or done['all_seed_jobs_complete'] is not True or done['results_only_export_verified'] is not True):
        raise ValueError(f'Parent seed receipt differs for {dataset} seed {seed}')
    cover = {'completion': read_sealed(run/'completion.json'),
             'bundle': read_sealed(run/'evaluation_bundle.json'),
             'heads': read_sealed(folder/'controls/heads.json'),
             'policy': read_sealed(folder/'policy_lock.json')}
    regular_path(run/'evaluation_bundle.pt', run)
    regular_path(folder/'controls/heads.pt', folder)
    if (cover['completion']['binding']['v25_registration_sha256'] != reg['sha256']
            or cover['heads']['binding']['registration_sha256'] != reg['sha256']
            or cover['heads']['binding']['native_state_sha256'] != cover['bundle']['state_sha256']
            or cover['policy']['sha256'] != done['policy_lock_sha256']
            or cover['policy']['arms']['PR']['bundle_metadata_sha256'] != cover['bundle']['sha256']):
        raise ValueError(f'PR bundle, common controls and readout lineage differ for {dataset} seed {seed}')
    return {**unit, 'parent_seed_sha256': done['sha256'],
            **{name+'_sha256': record['sha256'] for name, record in cover.items()}}


def inventory(spec, parent):
    reg, verification, report = parent_context(parent)
    seeds = {(row['dataset'], row['seed']): row['receipt_sha256'] for row in verification['seeds']}
    units = roster(parent)
    if len(verification['seeds']) != len(units) or set(seeds) != {(run['dataset'], run['seed']) for run in units}:
        raise ValueError('Parent verification must cover the complete registered seed roster')
    runs = [seed_binding(parent, reg, run, seeds[run['dataset'], run['seed']]) for run in units]
    return reg, sealed({'kind': 'v3_evidence_correction_pilot_registration', 'specification': spec,
        'source': source_identity(), 'parent_registration_sha256': reg['sha256'],
        'parent_report_sha256': report['sha256'], 'parent_verification_sha256': verification['sha256'],
        'parent_mechanistic_gates_verified': report['REMOTE_MECHANISTIC_GATES_VERIFIED'],
        'parent_unqualified_references': verification['unqualified_references_preserved'],
        'runs': runs, 'dose_settings': parent['dose'], 'fresh_encoder_training': False,
        'official_test_authorized': False, 'phase_c_authorized': False})


def check_capacity(spec, parent):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The V3 pilot uses the retained PR encoders on Vast CUDA')
    free = shutil.disk_usage(root(spec)).free
    if free < parent['execution']['minimum_free_gib'] * 2**30:
        raise RuntimeError('Available disk is below the original V2.5 reserve')


def prepare(spec, parent, specification):
    _, registration = inventory(spec, parent)
    folder = root(spec)
    write_immutable(folder/'registration.json', registration)
    target = regular_path(folder/'approve_pilot.yaml', folder, exists=False)
    if not target.exists():
        target.write_text(yaml.safe_dump({'action': 'approve', 'specification': specification,
            'registration_sha256': registration['sha256'], 'accept': False,
            'researcher': 'luuvannhathao', 'rationale': 'Approve the fixed-vision development pilot only.'},
            sort_keys=False), encoding='utf8')
    return {'registration_sha256': registration['sha256'], 'approval_yaml': str(target),
            'pr_checkpoints': len(registration['runs']), 'official_test_authorized': False}


def approved_registration(spec, parent, *, require_approval=True):
    parent_reg, current = inventory(spec, parent)
    registered = read_sealed(root(spec)/'registration.json')
    if current != registered:
        raise ValueError('The V3 source, specification or parent artifacts differ from registration')
    if require_approval:
        approval = read_sealed(root(spec)/'approval.json')
        if (approval['kind'] != 'v3_development_pilot_approval'
                or approval['registration_sha256'] != registered['sha256'] or approval['approved'] is not True
                or approval['official_test_authorized'] is not False or approval['phase_c_authorized'] is not False):
            raise ValueError('Receipt must authorize this exact development-only pilot')
    return parent_reg, registered


def approve(spec, parent, job):
    _, reg = approved_registration(spec, parent, require_approval=False)
    if job.get('accept') is not True or job.get('registration_sha256') != reg['sha256'] or any(
            not isinstance(job.get(key), str) or not job[key].strip() for key in ('researcher', 'rationale')):
        raise ValueError('Review the generated V3 pilot YAML and explicitly set accept: true')
    approval = sealed({'kind': 'v3_development_pilot_approval', 'registration_sha256': reg['sha256'],
        'researcher': job['researcher'].strip(), 'rationale': job['rationale'].strip(),
        'approved': True, 'official_test_authorized': False, 'phase_c_authorized': False})
    write_immutable(root(spec)/'approval.json', approval)
    return {'approval_sha256': approval['sha256'], 'official_test_authorized': False}
