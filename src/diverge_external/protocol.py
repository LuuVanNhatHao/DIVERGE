"""Immutable external registry, concrete consents and separate train/test entry gates."""
import copy
import json
import platform
import os
from pathlib import Path
import re
import yaml

from tools.diverge_core.common import (ROOT, project_path, read_yaml, read_sealed, sealed,
    digest, file_hash, regular_path, write_json, write_immutable)
from diverge_confirmatory import protocol as parent


def remote_only():
    if platform.system() != 'Linux':
        raise RuntimeError('Real MM-Health execution belongs to researcher Linux/Vast; use the bounded local verifier')


def load(path):
    spec = read_yaml(project_path(path))
    expected = {'schema_version', 'protocol_id', 'output_root', 'protocol_specification',
        'protocol_sha256', 'recipe_lock_sha256', 'seeds', 'arms', 'panel_seed', 'panel_epoch',
        'views', 'validation', 'retention', 'official_test_after_training'}
    optional = {'membership_resolution'} if 'membership_resolution' in spec else set()
    if set(spec) != expected | optional or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Complete external execution specification required')
    if (spec['seeds'] != parent.SEEDS or spec['arms'] != parent.REQUIRED+parent.RETAINED
            or spec['panel_seed'] != 2026 or spec['panel_epoch'] != 0 or spec['views'] != ['clean', 'stress']
            or spec['validation'] != {'audit_split_seed': 20261218, 'audit_fraction_of_development': .5}
            or spec['retention'] != {'delete_completed_resume_states': True,
                'preserve_inference_bundles_until_verified_final_report': True, 'preserve_final_candidate': True}
            or spec['official_test_after_training'] is not False):
        raise ValueError('Preserve the reviewed 50-model design, inherited roles, panels and separate test gate')
    if not re.fullmatch('[a-z][a-z0-9_]*', spec['protocol_id']): raise ValueError('Unsafe external protocol ID')
    intended = (ROOT/'outputs/experiments/mm_health/diverge_v2').resolve()
    target = output(spec).resolve()
    if target == intended or not target.is_relative_to(intended): raise ValueError('Separate MM-Health output namespace required')
    for key in ('protocol_sha256', 'recipe_lock_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', spec[key]): raise ValueError('Reviewed protocol and actual native lock SHAs required')
    if optional:
        from .resolution import validate_spec
        validate_spec(spec)
    return spec


def output(spec): return project_path(spec['output_root'])/spec['protocol_id']


def source():
    from diverge_v2.provenance import source_manifest
    paths = [*ROOT.glob('src/diverge_external/*.py'), ROOT/'tools/diverge_external.py',
        ROOT/'config/diverge_external.yaml', *ROOT.glob('config/diverge_external_jobs/*.yaml'),
        ROOT/'tools/diverge_external_resolution.py', ROOT/'tools/diverge_external_overlap.py',
        ROOT/'tools/diverge_external_recover.py',
        ROOT/'tools/diverge_external_matching_recover.py', ROOT/'config/diverge_external_matching_recover.yaml',
        ROOT/'config/diverge_external_resolution.yaml', ROOT/'config/diverge_external_modality_clean.yaml',
        *ROOT.glob('config/diverge_external_resolution_jobs/*.yaml')]
    return {'files': {f.relative_to(ROOT).as_posix(): file_hash(f) for f in sorted(set(paths))},
            'parent_training_sha256': source_manifest()['training_sha256']}


def plan(spec):
    return {'kind': 'mm_health_locked_external_execution_plan', 'arms': spec['arms'], 'seeds': spec['seeds'],
        'fresh_models': 50, 'historical_weights_reused': False, 'maximum_stage_epochs': {'base': 4, 'evidence': 2, 'joint': 6},
        'output_root': str(output(spec)), 'training_dispatched': False, 'official_test_opened': False,
        'next': 'prepare immutable registration; explicitly approve its concrete training budget'}


def context(path):
    remote_only(); spec = load(path); pspec = parent.load(spec['protocol_specification'])
    prepared = parent.verify(pspec)
    doc = read_sealed(parent.output(pspec)/'protocol_draft.json')
    if doc['sha256'] != spec['protocol_sha256'] or doc['parent_recipe_lock_sha256'] != spec['recipe_lock_sha256']:
        raise ValueError('This external controller requires the reviewed actual PR lock and protocol')
    from diverge_closure.protocol import load as closure_load
    from diverge_v2.config import validate
    from diverge_v2.provenance import root_of
    _, oldcfg, oldbase, _ = closure_load('config/diverge_closure.yaml')
    cfg, base = copy.deepcopy(oldcfg), copy.deepcopy(oldbase)
    cfg.update(protocol_id=spec['protocol_id'], output_root=spec['output_root'],
               reference_config=pspec['benchmark_config'])
    cfg['roles'] = copy.deepcopy(doc['role_policy'])
    base['data'] = copy.deepcopy(doc['benchmark_data_contract'])
    base['model'] = copy.deepcopy(doc['encoder_contract'])
    base['training'] = copy.deepcopy(doc['runtime'])
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = base['training']['cublas_workspace_config']
    base['project'].update(output_dir=str(output(spec)), data_lock_file=str(output(spec)/'data_lock.yaml'))
    if cfg['training'] != doc['training'] or cfg['solver']['steps'] != 10:
        raise ValueError('External execution cannot retune the native training or solver recipe')
    # The old Phase-B orchestrator intentionally only accepts Mirage. Validate
    # the common V2 schema, then install ONLY its unchanged numerical contracts
    # in the compatibility key used by the existing literal-CE/canonical kernels.
    # This is a new external schema, never a relaxation of the Phase-B validator.
    compatibility = cfg.pop('phase_b')
    validate(cfg, base)
    cfg['phase_b'] = {k: copy.deepcopy(compatibility[k]) for k in
        ('literal_target_mass', 'parity', 'verification', 'numerical_sampling', 'retention')}
    if (cfg['phase_b']['literal_target_mass'] is not True
            or {k: cfg['phase_b'][k] for k in ('parity', 'verification', 'numerical_sampling')} != doc['derivative_and_parity_policy']):
        raise ValueError('Original numerical and derivative criteria must remain exact')
    if root_of(cfg).resolve() != output(spec).resolve() or output(spec).resolve() == parent.output(pspec).resolve():
        raise ValueError('External execution must not modify the protocol or historical result namespace')
    if 'membership_resolution' in spec:
        from .resolution import bind
        doc = bind(spec, cfg, base, doc)
    return spec, cfg, base, doc


def continue_source(root, registration, *, create=False):
    current = source()
    matching = ROOT/'docs/verification/diverge_external_matching_patch.json'
    if matching.exists():
        repair = read_sealed(matching)
        if registration['source'] == repair['original_source'] and current == repair['execution_source']:
            from .matching_runtime import require
            return require(root, registration['source'], current, create=create)
    original = read_sealed(ROOT/'docs/verification/diverge_external_audit_patch.json')
    if registration['source'] == original['original_source'] and current == original['execution_source']:
        from .audit_runtime import continuation
        return continuation(root, registration, current, create=create)
    from .resolution import continue_source as extension
    return extension(root, registration, current, create=create)


def save_receipt(folder, reg, **payload):
    files = {f.relative_to(folder).as_posix(): file_hash(f) for f in sorted(folder.rglob('*'))
        if f.is_file() and f.name != 'receipt.json' and 'runtime' not in f.relative_to(folder).parts}
    record = sealed({'registration_sha256': reg['sha256'], **payload, 'files': files})
    write_immutable(folder/'receipt.json', record); return record


def receipt(folder, reg):
    result = read_sealed(folder/'receipt.json')
    if result['registration_sha256'] != reg['sha256']: raise ValueError('External artifact registration changed')
    for name, expected in result['files'].items():
        if file_hash(regular_path(folder/name, folder)) != expected: raise ValueError('External artifact changed: '+name)
    return result


def prepare(path):
    spec, cfg, base, doc = context(path)
    from .data import prepare_roles, audit_membership
    from diverge_v2.provenance import config_identity, numerical_environment
    _, roles = prepare_roles(cfg, base, spec)
    audit = audit_membership(cfg, base, roles)
    runs = copy.deepcopy(doc['runs'])
    payload = {'kind': 'mm_health_locked_external_registration', 'specification': spec,
        'protocol_sha256': doc['sha256'], 'recipe_lock_sha256': doc['parent_recipe_lock_sha256'],
        'source': source(), 'config_sha256': config_identity(cfg, base),
        'config': cfg, 'reference': base, 'numerical_environment': numerical_environment(),
        'roles_sha256': roles['sha256'], 'data_audit_sha256': audit['sha256'],
        'data_inputs': audit['input_files'], 'runs': runs, 'arms': doc['arms'], 'seeds': doc['seeds'],
        'statistics': doc['statistics'], 'matching': doc['matching'], 'parent_qualification_limits': doc['parent_qualification_limits'],
        'test_exposure': doc['specification']['test_exposure'],
        'inherited_development_subdivision': spec['validation'],
        'subdivision_scope': 'same PTS1/J1 selection/audit split within train development; official validation remains separate',
        'test_authorized': False, 'automatic_test_evaluation': False, 'capacity_matching_claimed': False,
        'numerical_gate': 'current coverage and zero derivative failures required; unqualified references retained as reference-claim limits',
        'roster_scope': 'one external fixed-recipe cohort, no outcome-driven additional runs'}
    if 'membership_resolution' in doc: payload['membership_resolution'] = doc['membership_resolution']
    reg = sealed(payload)
    root = output(spec); write_immutable(root/'registration.json', reg)
    job = {'action': 'approve_training', 'specification': str(path),
        'request_sha256': reg['sha256'], 'accept': False,
        'researcher': 'luuvannhathao', 'rationale': 'Approve the locked 50-model MM-Health cohort, unchanged native recipe, source/group audit and resume-state retention; no test access.'}
    target = root/'approve_training.yaml'
    if not target.exists(): target.write_bytes(yaml.safe_dump(job, sort_keys=False).encode('utf-8'))
    return {'registration_sha256': reg['sha256'], 'fresh_models': 50, 'data_counts': audit['split_counts'],
        'approval_yaml': str(target), 'training_dispatched': False, 'official_test_opened': False}


def registered(path, *, approved=True):
    spec, cfg, base, doc = context(path)
    from diverge_v2.provenance import config_identity, numerical_environment
    reg = read_sealed(output(spec)/'registration.json')
    current = source()
    if reg['source'] != current:
        continue_source(output(spec), reg)
    if (reg['specification'] != spec or reg['protocol_sha256'] != doc['sha256']
            or reg['config_sha256'] != config_identity(cfg, base) or reg['config'] != cfg or reg['reference'] != base
            or reg['numerical_environment'] != numerical_environment() or reg['runs'] != doc['runs']
            or reg['arms'] != doc['arms'] or reg['seeds'] != doc['seeds']
            or reg['statistics'] != doc['statistics'] or reg['matching'] != doc['matching']
            or reg['parent_qualification_limits'] != doc['parent_qualification_limits']
            or reg.get('membership_resolution') != doc.get('membership_resolution')):
        raise ValueError('External execution source/config/environment differs from immutable registration')
    from .data import validate_audit
    validate_audit(cfg, base, reg)
    if approved:
        approval = read_sealed(output(spec)/'training_approval.json')
        if (approval['request_sha256'] != reg['sha256'] or approval['approved'] is not True
                or approval['kind'] != 'mm_health_external_training_consent' or approval['official_test_authorized'] is not False):
            raise ValueError('Concrete external 50-model training approval required')
    return spec, cfg, base, doc, reg


def approve_training(path, job):
    spec, cfg, base, doc, reg = registered(path, approved=False)
    consent = _consent(job, reg['sha256'], 'mm_health_external_training_consent')
    write_immutable(output(spec)/'training_approval.json', consent)
    return {'approval_sha256': consent['sha256'], 'fresh_models_authorized': 50, 'official_test_authorized': False}


def _consent(job, request_sha256, kind):
    if (job.get('accept') is not True or job.get('request_sha256') != request_sha256
            or not isinstance(job.get('researcher'), str) or not job['researcher'].strip()
            or not isinstance(job.get('rationale'), str) or not job['rationale'].strip()):
        raise ValueError('Explicit acceptance of this exact external request with researcher/rationale required')
    return sealed({'kind': kind, 'request_sha256': request_sha256, 'approved': True,
        'researcher': job['researcher'].strip(), 'rationale': job['rationale'].strip(),
        'official_test_authorized': kind == 'mm_health_external_test_consent'})
