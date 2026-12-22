"""The final MiRAGeNews mechanism and independent DGM4 transfer protocol."""
from __future__ import annotations

from diverge import protocol, statistics
from diverge.artifacts import approval_details, seed_directory, write_approval_yaml
from diverge.config import read_config
from diverge.core.provenance import config_identity, numerical_environment, source_manifest
from diverge.datasets.releases import DGM4_REPO, DGM4_REVISION
from diverge.records import ROOT, file_hash, project_path, read_sealed, regular_path, sealed, write_immutable


SOURCE = 'mirage_news'
TARGET = 'dgm4'
ARMS = ['PR', 'AFFINE', 'EVIDENCE_ONLY']
COMPARATORS = ('affine', 'scalar', 'gate')
APPROVAL_FILE = {'training': 'training_approval.json', 'e1': 'e1_approval.json', 'e2': 'e2_approval.json'}


def load(path):
    settings = protocol.study_settings(path, 'final_validation')
    if (set(settings) != {'schema_version', 'output_root', 'protocol_id', 'independent_benchmark'}
            or settings['protocol_id'] != 'final_validation'
            or settings['independent_benchmark'] != 'config/dgm4.yaml'):
        raise ValueError('Use the DIVERGE final validation specification and the official DGM4 profile')
    parent = protocol.load(path)
    spec = {**parent, **settings, 'datasets': {SOURCE: parent['datasets'][SOURCE]}, 'arms': ARMS,
            'scope': 'final_source_training_and_frozen_independent_transfer'}
    spec['statistics']['primary_family'] = list(COMPARATORS)
    protocol.validate_output(spec)
    _, source = protocol.model_context(spec, SOURCE)
    target = read_config(settings['independent_benchmark'])
    if (target['data']['dataset'] != TARGET or target['data']['labels'] != source['data']['labels']
            or target['model'] != {**source['model'], 'local_files_only': target['model']['local_files_only']}):
        raise ValueError('DGM4 must share the source encoders, preprocessing and binary label order')
    return spec


def plan(path, experiment):
    spec = load(path)
    return {'experiment': experiment.upper(), 'protocol_id': spec['protocol_id'],
            'training_benchmark': SOURCE, 'evaluation_benchmark': SOURCE if experiment == 'e1' else TARGET,
            'primary_metric': 'ECR' if experiment == 'e1' else 'macro_f1',
            'comparison_family': list(COMPARATORS) if experiment == 'e1' else ARMS[1:],
            'seeds': spec['seeds'], 'evaluated_checkpoints': len(spec['seeds'])*(1 if experiment == 'e1' else 3),
            'newly_trained_branches': len(spec['seeds'])*(1 if experiment == 'e1' else 2),
            'shared_warmups': len(spec['seeds']), 'test_fitting': False,
            'output_root': str(protocol.root(spec)), 'official_test_opened': False}


def seed_root(spec, seed):
    return seed_directory(protocol.root(spec), SOURCE, seed)


def status(spec, experiment):
    root = protocol.root(spec)
    paths = [seed_root(spec, seed) for seed in spec['seeds']]
    test_receipt = 'e1/test/receipt.json' if experiment == 'e1' else 'receipt.json'
    runs = root/SOURCE/'runs'
    completed = {arm: sum((runs/f'{arm}__seed_{seed}'/'completion.json').is_file() for seed in spec['seeds'])
                 for arm in ('WARMUP', *ARMS)}
    return {'experiment': experiment.upper(), 'registered': (root/'registration.json').is_file(),
            'training_completions': completed,
            'seed_units': len(paths), 'e1_selection_receipts': sum((path/'e1/selection/receipt.json').is_file() for path in paths),
            'test_receipts': sum((path/test_receipt).is_file() for path in paths),
            'test_approval_present': (root/APPROVAL_FILE[experiment]).is_file(),
            'report_exported': (root/'reports'/experiment/'export.json').is_file(),
            'status_from_artifact_presence': True}


def prepare(path):
    from diverge import data
    from diverge.mechanistic import registration_inputs, review_perturbations
    from diverge.runtime import import_deberta

    spec = load(path)
    root = protocol.root(spec)
    if (root/'registration.json').is_file():
        _, reg = registered(path)
    else:
        request, approval, inputs, datasets = registration_inputs(spec)
        cfg, base = protocol.model_context(spec, SOURCE)
        roles, _ = data.roles(spec, SOURCE, cfg, base)
        import_deberta()
        review_perturbations(spec, SOURCE, cfg, base, roles)
        preview = root/SOURCE/'perturbation_review.json'
        inputs[preview.relative_to(ROOT).as_posix()] = file_hash(preview)
        reg = sealed({'kind': 'final_validation_registry', 'specification': spec,
            'source': protocol.source_identity(), 'git_revision': source_manifest()['git_revision'],
            'numerical_environment': numerical_environment(), 'input_files': inputs, 'datasets': datasets,
            'data_request_sha256': request['sha256'], 'data_approval_sha256': approval['sha256'],
            'runs': protocol.roster(spec), 'power_sensitivity': statistics.power_sensitivity(len(spec['seeds']), spec['statistics']),
            'test_fitting': False, 'e1_scope': 'retrospective_four_ood_domains',
            'e2_scope': {'dataset': TARGET, 'repo': DGM4_REPO, 'revision': DGM4_REVISION,
                         'split': 'test', 'source_only_training': True, 'target_recipe_selection': False},
            'e1_positive_dose_fractions': [1., .75, .5, .25]})
        write_immutable(root/'registration.json', reg)
    return {'registration_sha256': reg['sha256'], 'fresh_final_models': len(reg['runs']),
            'approval_yaml': approval_template(path, root, 'training', reg), 'official_test_opened': False}


def registered(path, *, training=False):
    spec = load(path)
    root = protocol.root(spec)
    reg = read_sealed(root/'registration.json')
    if (reg['specification'] != spec or reg['runs'] != protocol.roster(spec)
            or reg['numerical_environment'] != numerical_environment()):
        raise ValueError('Final validation settings, roster or numerical environment changed')
    protocol.require_execution_source(reg['source'])
    if config_identity(*protocol.model_context(spec, SOURCE)) != reg['datasets'][SOURCE]['model_context_sha256']:
        raise ValueError('The MiRAGeNews model context changed after registration')
    for name, expected in reg['input_files'].items():
        if file_hash(regular_path(project_path(name), ROOT)) != expected:
            raise ValueError(f'Registered source input changed: {name}')
    if (read_sealed(root/'data_request.json')['sha256'] != reg['data_request_sha256']
            or read_sealed(root/'data_approval.json')['sha256'] != reg['data_approval_sha256']):
        raise ValueError('Registered membership review changed')
    if training:
        approval(spec, reg, 'training')
    return spec, reg


def approval_template(path, root, kind, request):
    descriptions = {
        'training': 'Approve the reviewed perturbations, 10 MiRAGeNews warm-ups and the three registered joint branches per seed.',
        'e1': 'Approve retrospective MiRAGeNews OOD evaluation of the locked same-checkpoint policies.',
        'e2': 'I confirm DGM4 official test results have not informed the source recipe. Approve the frozen cross-benchmark evaluation.'}
    basename = 'approve_training.yaml' if kind == 'training' else f'approve_{kind}.yaml'
    action = 'approve_validation_training' if kind == 'training' else f'approve_validation_{kind}'
    return write_approval_yaml(root/basename, action=action, specification=path,
                               request_sha256=request['sha256'], rationale=descriptions[kind])


def access_request(spec, reg, kind):
    if kind == 'training':
        return reg
    request = read_sealed(protocol.root(spec)/f'{kind}_request.json')
    if (request['registration_sha256'] != reg['sha256'] or request['experiment'] != kind
            or request['test_fitting'] is not False or request['seeds'] != spec['seeds']):
        raise ValueError('The test request differs from the locked final validation cohort')
    return request


def approve(path, job, kind):
    spec, reg = registered(path, training=kind != 'training')
    request = access_request(spec, reg, kind)
    details = approval_details(job, 'request_sha256', request['sha256'])
    value = sealed({'kind': kind, 'registration_sha256': reg['sha256'], 'request_sha256': request['sha256'],
                    'approved': True, 'independent_test_attested': kind == 'e2', **details})
    write_immutable(protocol.root(spec)/APPROVAL_FILE[kind], value)
    return {'approval_sha256': value['sha256'], 'experiment': kind, 'official_test_opened': False}


def approval(spec, reg, kind):
    request = access_request(spec, reg, kind)
    value = read_sealed(protocol.root(spec)/APPROVAL_FILE[kind])
    if (value['kind'] != kind or value['registration_sha256'] != reg['sha256']
            or value['request_sha256'] != request['sha256'] or value['approved'] is not True
            or value['independent_test_attested'] is not (kind == 'e2')):
        raise ValueError(f'Current explicit {kind} approval is required')
    return value
