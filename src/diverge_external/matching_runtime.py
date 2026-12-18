"""Exact post-training source continuation; native runs/data approvals stay immutable."""
from pathlib import Path

from tools.diverge_core.common import ROOT, digest, read_sealed, sealed, write_immutable

PROTECTED = tuple('src/diverge_external/'+name+'.py' for name in ('model', 'training', 'cache', 'metrics', 'numerics'))
MATCHING_OPTIONS = ('matching_relative_tolerance', 'matching_absolute_floor', 'matching_maximum_scale', 'matching_iterations')
ALLOWED_CHANGES = {'src/diverge_external/matching.py', 'src/diverge_external/matching_runtime.py',
    'src/diverge_external/evaluation.py', 'src/diverge_external/protocol.py',
    'src/diverge_external/resolution.py', 'src/diverge_external/reporting.py',
    'tools/diverge_external_matching_recover.py', 'config/diverge_external_matching_recover.yaml'}


def require(root, previous, current, *, create=False):
    root = Path(root)
    patch = read_sealed(ROOT/'docs/verification/diverge_external_matching_patch.json')
    changed = {name for name in set(previous['files']) | set(current['files'])
        if previous['files'].get(name) != current['files'].get(name)}
    if (patch['original_source'] != previous or patch['execution_source'] != current
            or changed != ALLOWED_CHANGES
            or previous['parent_training_sha256'] != current['parent_training_sha256']
            or any(previous['files'][name] != current['files'][name] for name in PROTECTED)):
        raise ValueError('Source change exceeds the exact published post-training matching repair')
    reg = read_sealed(root/'registration.json'); approval = read_sealed(root/'training_approval.json')
    if (reg['source'] != previous or approval['request_sha256'] != reg['sha256'] or approval['approved'] is not True
            or approval['kind'] != 'mm_health_external_training_consent' or approval['official_test_authorized'] is not False):
        raise ValueError('Matching repair requires the exact existing approved native training registry')
    membership = reg.get('membership_resolution')
    if membership:
        data_root = root/'data_resolution'
        request = read_sealed(data_root/'request.json'); consent = read_sealed(data_root/'approval.json'); view = read_sealed(data_root/'view.json')
        if (request['execution_source'] != previous or request['sha256'] != membership['request_sha256']
                or request['kind'] != 'mm_health_membership_resolution_request'
                or consent['kind'] != 'mm_health_membership_resolution_consent'
                or view['kind'] != 'mm_health_approved_membership_view'
                or consent['sha256'] != membership['approval_sha256'] or view['sha256'] != membership['view_sha256']
                or consent['request_sha256'] != request['sha256'] or consent['approved'] is not True
                or consent['official_test_authorized'] is not False or view['request_sha256'] != request['sha256']
                or view['approval_sha256'] != consent['sha256']):
            raise ValueError('Post-training repair cannot rewrite approved dataset membership')
    value = sealed({'kind': 'mm_health_post_training_matching_continuation', 'patch_sha256': patch['sha256'],
        'registration_sha256': reg['sha256'], 'training_approval_sha256': approval['sha256'],
        'original_source_sha256': digest(previous), 'execution_source_sha256': digest(current),
        'roles_sha256': reg['roles_sha256'], 'config_sha256': reg['config_sha256'],
        'data_audit_sha256': reg['data_audit_sha256'], 'membership_resolution': membership,
        'matching_options': {k: reg['config']['diagnostics'][k] for k in MATCHING_OPTIONS},
        'native_training_unchanged': True, 'native_checkpoint_bindings_unchanged': True,
        'matching_acceptance_criteria_unchanged': True, 'no_new_training_or_test_authorization': True})
    path = root/'source_continuations'/('matching_runtime_'+patch['sha256']+'.json')
    if create: write_immutable(path, value)
    if read_sealed(path) != value: raise ValueError('Explicit post-training matching continuation receipt differs')
    return value


def recover(path, expected_registration):
    from . import protocol as p, training as t, evaluation as e, numerics as n, reporting as r
    from tools.diverge_core.common import writer_lock
    p.remote_only(); spec = p.load(path); root = p.output(spec)
    with writer_lock(root):
        reg = read_sealed(root/'registration.json')
        if reg['sha256'] != expected_registration: raise ValueError('Recovery is pinned to the reviewed existing training registration')
        continuation = require(root, reg['source'], p.source(), create=True)
        p.registered(path)
        # This verifies existing files/bundle bindings; it never calls train().
        print('Checking 50 existing native bundles and their file hashes; no training is dispatched.', flush=True)
        verified = t.verify_training(path)
        if len(verified['models']) != 50: raise ValueError('All fifty existing training bundles are required')
        print('Verified 50 existing native training bundles; resuming post-training development matching.', flush=True)
        e.phase(path, 'development'); n.verify(path)
        e.phase(path, 'validation_audit'); e.phase(path, 'validation')
        request = r.prepare_evaluation(path)
    return {'training_models_verified': 50, 'training_rerun': False, 'continuation_sha256': continuation['sha256'],
        'evaluation_request': request, 'official_test_opened': False}
