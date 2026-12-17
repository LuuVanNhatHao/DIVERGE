"""Separate, source-bound A/B registration; historical PTS namespaces are read-only."""
import copy
import json
from pathlib import Path
import yaml
from diverge_v2.provenance import (ROOT, root_of, digest, sealed, file_hash, read_sealed,
    write_immutable, write_json, verify_files, config_identity, numerical_environment)
from diverge_pts1 import protocol as parent

SEEDS = [7, 13, 42, 44, 46]
ARMS = ['PR', 'AFFINE', 'FIXED', 'SCALAR', 'GATE']
CONTRASTS = [['PR', 'AFFINE'], ['PR', 'FIXED'], ['PR', 'SCALAR'], ['PR', 'GATE']]


def load(path):
    path = Path(path); path = path if path.is_absolute() else ROOT/path
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    keys = {'schema_version', 'model_config', 'source_specification', 'source_registration_sha256',
        'source_verification_sha256', 'seeds', 'audit_seeds', 'arms', 'panel_seed', 'panel_epoch',
        'views', 'calibration_bins', 'reuse_verified_pts1_PR', 'probability_calibration_refit',
        'official_test_authorized', 'phase_c_authorized'}
    if not isinstance(spec, dict) or set(spec) != keys or spec['schema_version'] != 1:
        raise ValueError('Complete explicit A/B specification required')
    if (spec['seeds'] != SEEDS or spec['audit_seeds'] != [7, 42] or spec['arms'] != ARMS
        or spec['panel_seed'] != 2026 or spec['panel_epoch'] != 0 or spec['views'] != ['clean', 'stress']
        or spec['calibration_bins'] != 15 or spec['reuse_verified_pts1_PR'] is not True
        or any(spec[k] is not False for k in ['probability_calibration_refit', 'official_test_authorized', 'phase_c_authorized'])):
        raise ValueError('Use the bounded A/B roster; no additional grid, probability refit or official test')
    from diverge_v2.config import load as model_load
    cfg, base = model_load(spec['model_config'])
    _, oldcfg, oldbase, native = parent.load(spec['source_specification'])
    if cfg['protocol_id'] != 'geometric_value_ab_v1' or not compatible(cfg, base, oldcfg, oldbase):
        raise ValueError('A/B must preserve the PTS-1 numerical recipe, roles and runtime')
    newroot, oldroot = root_of(cfg).resolve(), root_of(oldcfg).resolve()
    if newroot == oldroot or newroot.is_relative_to(oldroot) or oldroot.is_relative_to(newroot):
        raise ValueError('A/B cannot overwrite PTS-1')
    return spec, cfg, base, native


def compatible(cfg, base, oldcfg, oldbase):
    def numerical(value):
        result = copy.deepcopy(value)
        for key in ['protocol_id', 'output_root']:
            result.pop(key, None)
        result['phase_b'].pop('retention', None)
        return result
    return numerical(cfg) == numerical(oldcfg) and base == oldbase


def source_identity(spec):
    paths = [*ROOT.glob('src/diverge_closure/*.py'), ROOT/'tools/diverge_closure.py',
        ROOT/'config/diverge_closure.yaml', ROOT/spec['model_config'],
        *ROOT.glob('config/diverge_closure_jobs/*.yaml')]
    pspec, _, _, _ = parent.load(spec['source_specification'])
    return {'files': {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths))},
            'pts1_source': parent.source_identity(pspec)}


def context(path):
    parent.remote_only()
    spec, cfg, base, native = load(path)
    pspec, pcfg, pbase, pvariant, preg = parent.registered(spec['source_specification'])
    origin = root_of(pcfg)
    verified = read_sealed(origin/'verification/receipt.json')
    if (preg['sha256'] != spec['source_registration_sha256']
        or verified['sha256'] != spec['source_verification_sha256'] or verified['status'] != 'passed'
        or verified['registration_sha256'] != preg['sha256']):
        raise ValueError('A/B requires the reviewed completed PTS-1 evidence')
    audit = sealed({'kind': 'geometric_readout_A_registration', 'specification': spec,
        'source': source_identity(spec), 'parent_registration_sha256': preg['sha256'],
        'parent_verification_sha256': verified['sha256'], 'new_training_runs': 0,
        'official_test_authorized': False, 'numerical_environment': numerical_environment()})
    write_immutable(root_of(cfg)/'audit_registration.json', audit)
    return spec, cfg, base, native, pspec, pcfg, pbase, preg, audit


def variants(native):
    return {'PR': copy.deepcopy(native),
        'AFFINE': {**native, 'objective': 'affine_class'},
        'FIXED': {**native, 'transfer': 'fixed'},
        'SCALAR': {**native, 'kind': 'scalar'},
        'GATE': {**native, 'kind': 'metric_gate'}}


def save_receipt(folder, registration, **payload):
    files = {p.relative_to(folder).as_posix(): file_hash(p) for p in sorted(folder.rglob('*'))
        if p.is_file() and p != folder/'receipt.json' and 'runtime' not in p.relative_to(folder).parts}
    value = sealed({'registration_sha256': registration['sha256'], **payload, 'files': files})
    write_immutable(folder/'receipt.json', value); return value


def receipt(folder, registration):
    value = read_sealed(folder/'receipt.json')
    if value['registration_sha256'] != registration['sha256']:
        raise ValueError('A/B artifact registration differs')
    verify_files(folder, value['files']); return value


def prepare(path):
    spec, cfg, base, native, pspec, pcfg, pbase, preg, audit = context(path)
    root = root_of(cfg); audited = receipt(root/'audit', audit)
    from diverge_pts1.data import prepare as roles_prepare
    _, roles = roles_prepare(cfg, base, pspec)
    if roles['sha256'] != preg['roles_sha256']:
        raise ValueError('B must preserve the exact PTS-1 role allocation')
    from diverge_v2.checkpoint import verified_completion
    from diverge_pts1.training import binding as parent_binding
    runs = []
    for seed in SEEDS:
        for arm in ARMS:
            reuse = arm == 'PR' and seed in spec['audit_seeds']
            source = root_of(pcfg)/'runs'/f'J1__seed_{seed}' if reuse else None
            proof = verified_completion(source, parent_binding(preg, pcfg, pbase, 'J1', seed)) if reuse else None
            if reuse and (proof is None or not proof['qualified_transfer']):
                raise ValueError('Source PR reuse unavailable; restore the authentic bundle rather than silently rerunning')
            runs.append({'arm': arm, 'seed': seed, 'run_id': f'{arm}__seed_{seed}',
                'origin': 'verified_pts1_J1' if reuse else 'fresh',
                'source_completion_sha256': proof['sha256'] if proof else None,
                'variant': variants(native)[arm]})
    reg = sealed({'kind': 'geometric_value_B_registration', 'specification': spec,
        'source': source_identity(spec), 'config_sha256': config_identity(cfg, base),
        'expanded_model_config': cfg, 'reference_model_config': base['model'],
        'reference_data_config': base['data'], 'reference_training_config': base['training'],
        'numerical_environment': numerical_environment(), 'roles_sha256': roles['sha256'],
        'audit_registration_sha256': audit['sha256'], 'audit_receipt_sha256': audited['sha256'],
        'runs': runs, 'registered_runs': 25, 'reused_runs': 2, 'fresh_runs': 23,
        'contrasts': CONTRASTS, 'training': cfg['training'], 'solver_steps': 10,
        'recipient': 'vision', 'coupling': 'none', 'dynamic': 'fixed',
        'score_control_recipient_scope': 'score correction has no latent recipient; same observed modalities; report this qualification',
        'matching': {'relative_tolerance': cfg['diagnostics']['matching_relative_tolerance'],
            'absolute_floor': cfg['diagnostics']['matching_absolute_floor'],
            'maximum_scale': cfg['diagnostics']['matching_maximum_scale'],
            'iterations': cfg['diagnostics']['matching_iterations'],
            'fit_role': 'development', 'uses_labels': False,
            'geometry_criteria': ['weight_mae', 'anchor_l2', 'logit_l2'], 'scalar_criteria': ['logit_l2'],
            'qualification': 'all declared mean magnitudes within original tolerance; quantiles also reported',
            'strict_geometry_specific_superiority_automatic': False},
        'thresholds': ['common PR selected threshold per seed', '0.5', 'own selection-refitted'],
        'selection_rule': 'native geometry only; incumbent PR unless alternative exceeds its development mean by registered minimum meaningful delta',
        'minimum_meaningful_delta': cfg['selection']['minimum_meaningful_delta'],
        'multiple_comparisons': 'four predeclared paired seed contrasts; two-sided exact sign-flip and Holm; five-seed minimum p=0.0625; exploratory',
        'audit_is_previously_inspected_development': True, 'phase_c_authorized': False,
        'official_test_authorized': False, 'automatic_recipe_freeze': False,
        'stopping_rule': 'one bounded cohort; failed matching remains ineligible, no automatic search or extra arms'})
    write_immutable(root/'registration.json', reg)
    approval = {'action': 'approve_training', 'specification': 'config/diverge_closure.yaml',
        'request_sha256': reg['sha256'], 'accept': False, 'researcher': 'luuvannhathao',
        'rationale': 'Approve A/B four-contrast cohort: 25 registered, two authentic PR reuses and 23 fresh runs; same J1 training recipe; no official test or Phase C.'}
    path = root/'approve_training.yaml'
    if not path.exists(): path.write_bytes(yaml.safe_dump(approval, sort_keys=False).encode())
    return {'registration_sha256': reg['sha256'], 'registered_runs': 25, 'reused_runs': 2,
        'fresh_runs': 23, 'approval_yaml': str(path), 'official_test_opened': False}


def registered(path, *, approved=True):
    values = context(path); spec, cfg, base = values[:3]; reg = read_sealed(root_of(cfg)/'registration.json')
    if (reg['source'] != source_identity(spec) or reg['config_sha256'] != config_identity(cfg, base)
        or reg['numerical_environment'] != numerical_environment()
        or reg['roles_sha256'] != read_sealed(root_of(cfg)/'data_roles.json')['sha256']
        or reg['audit_receipt_sha256'] != receipt(root_of(cfg)/'audit', values[-1])['sha256']):
        raise ValueError('B source/config/environment/audit changed after registration')
    if approved:
        approval = read_sealed(root_of(cfg)/'training_approval.json')
        if approval['request_sha256'] != reg['sha256'] or approval['approved'] is not True:
            raise ValueError('Explicit approval for the concrete 23-fresh-run cohort required')
    return (*values, reg)


def approve_training(path, job):
    *values, reg = registered(path, approved=False); cfg = values[1]
    if (job.get('accept') is not True or job.get('request_sha256') != reg['sha256']
        or not job.get('researcher', '').strip() or not job.get('rationale', '').strip()):
        raise ValueError('Review the concrete registry and set accept:true in the generated training approval YAML')
    value = sealed({'kind': 'geometric_value_training_consent', 'request_sha256': reg['sha256'],
        'approved': True, 'researcher': job['researcher'].strip(), 'rationale': job['rationale'].strip(),
        'official_test_authorized': False})
    write_immutable(root_of(cfg)/'training_approval.json', value)
    return {'approval_sha256': value['sha256'], 'fresh_runs_authorized': 23, 'official_test_opened': False}
