"""Explicit V2.5 registry, source identity and conditional test authorization."""
from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path

import yaml

from tools.diverge_core.common import (
    ROOT, digest, file_hash, project_path, read_sealed, read_yaml, regular_path,
    sealed, write_immutable, write_json,
)

ARMS = ['PR', 'PR_TEXT', 'AFFINE', 'EVIDENCE_ONLY', 'SCALAR', 'GATE']
FAMILY = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
STAGE_REPAIR = ROOT/'docs/verification/v25_stage_repair.json'
PANEL_REPAIR = ROOT/'docs/verification/v25_panel_repair.json'
SOURCE_REPAIRS = {
    STAGE_REPAIR: ('v25_paired_stage_model_adapter', 'stage_source_continuation.json', 'v25_paired_stage_source_continuation'),
    PANEL_REPAIR: ('v25_locked_panel_manifest', 'panel_source_continuation.json', 'v25_panel_source_continuation'),
}


def remote_only():
    if os.environ.get('DIVERGE_REMOTE_EXECUTION') != 'vast':
        raise RuntimeError('Full V2.5 execution is remote only: export DIVERGE_REMOTE_EXECUTION=vast on Vast.ai')


def load(path):
    spec = read_yaml(project_path(path))
    fields = {'schema_version', 'protocol_id', 'output_root', 'parent_model_config', 'datasets',
        'seeds', 'arms', 'panel_seed', 'role_seed', 'development_fractions', 'shift', 'dose',
        'controls', 'statistics', 'execution', 'retention'}
    if set(spec) != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Complete explicit V2.5 specification required')
    if not re.fullmatch(r'[a-z][a-z0-9_]*', spec['protocol_id']):
        raise ValueError('Unsafe V2.5 protocol ID')
    if spec['arms'] != ARMS or list(spec['datasets']) != ['mirage_news', 'mm_health']:
        raise ValueError('Use the declared two-benchmark six-arm V2.5 roster')
    nested = {
        'shift': {'text_fractions', 'image_blur_radii', 'protected_words', 'semantic_status',
            'principal_selection', 'minimum_degradation', 'strength_gap_tolerance'},
        'dose': {'solver_steps', 'amplitudes', 'trajectory_amplitudes_at_steps', 'preservation_targets',
            'primary_preservation', 'relative_tolerance', 'absolute_floor', 'quantiles', 'root_iterations'},
        'controls': {'head_epochs', 'head_batch_size', 'head_learning_rate', 'head_weight_decay', 'hidden', 'donor_permutations'},
        'statistics': {'primary_family', 'confidence', 'alpha', 'test', 'multiplicity', 'bootstrap_iterations',
            'bootstrap_seed', 'sesoi_mf1', 'sesoi_ecr', 'target_power', 'calibration_bins'},
        'execution': {'require_cuda', 'seed_streaming', 'minimum_free_gib', 'raw_artifact_budget_gib',
            'max_workers', 'max_cpu_threads', 'numerical_samples', 'test_exposure', 'phase_c_authorized'},
        'retention': {'delete_completed_resume_states', 'preserve_pr_bundles',
            'retire_controls_after_seed_report', 'keep_warmup_until_all_forks_complete'}}
    for key, fields in nested.items():
        if not isinstance(spec[key], dict) or set(spec[key]) != fields:
            raise ValueError('Unknown/incomplete V2.5 fields: '+key)
    for dataset, settings in spec['datasets'].items():
        if set(settings) != {'reference_config', 'test_splits', 'ood_splits', 'membership_resolution'}:
            raise ValueError('Incomplete benchmark contract')
        if (not settings['test_splits'] or len(set(settings['test_splits'])) != len(settings['test_splits'])
                or not settings['ood_splits'] or not set(settings['ood_splits']) <= set(settings['test_splits'])):
            raise ValueError('Explicit unique benchmark test/OOD splits required')
        expected = 'reject_material_overlap' if dataset == 'mirage_news' else 'reviewed_lower_priority_exclusion'
        if settings['membership_resolution'] != expected:
            raise ValueError('Do not weaken the reviewed membership policy')
        tests = ['test1_nyt_mj', 'test2_bbc_dalle', 'test3_cnn_dalle', 'test4_bbc_sdxl', 'test5_cnn_sdxl'] if dataset == 'mirage_news' else ['test']
        if settings['test_splits'] != tests or settings['ood_splits'] != (tests[1:] if dataset == 'mirage_news' else tests):
            raise ValueError('Preserve every declared official test and the four-domain Mirage OOD endpoint')
    if any(type(spec[key]) is not int or spec[key] < 0 for key in ('panel_seed', 'role_seed')):
        raise ValueError('Panel and role seeds must be explicit nonnegative integers')
    for section, names in {'controls': ('head_epochs', 'head_batch_size', 'hidden', 'donor_permutations'),
            'statistics': ('bootstrap_iterations', 'calibration_bins'),
            'execution': ('max_workers', 'max_cpu_threads'), 'dose': ('root_iterations',)}.items():
        if any(type(spec[section][name]) is not int or spec[section][name] < 1 for name in names):
            raise ValueError('Positive integer budgets required: '+section)
    for section, names in {'controls': ('head_learning_rate',),
            'statistics': ('sesoi_mf1', 'sesoi_ecr'),
            'execution': ('raw_artifact_budget_gib',), 'shift': ('minimum_degradation', 'strength_gap_tolerance')}.items():
        if any(isinstance(spec[section][name], bool) or not isinstance(spec[section][name], (int, float))
                or not math.isfinite(spec[section][name]) or spec[section][name] <= 0 for name in names):
            raise ValueError('Finite positive numeric settings required: '+section)
    if (spec['controls']['head_weight_decay'] < 0 or spec['controls']['donor_permutations'] != 3
            or spec['statistics']['calibration_bins'] != 15 or spec['statistics']['target_power'] != .8
            or spec['dose']['quantiles'] != [.1, .25, .5, .75, .9]
            or spec['dose']['root_iterations'] < 48 or spec['execution']['minimum_free_gib'] < 24):
        raise ValueError('Preserve the declared fitting, matching, calibration, power and disk criteria')
    shift = spec['shift']
    if (len(shift['text_fractions']) != 3 or len(shift['image_blur_radii']) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1 for v in shift['text_fractions'])
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in shift['image_blur_radii'])
            or not shift['protected_words'] or any(not isinstance(w, str) or not w for w in shift['protected_words'])
            or shift['semantic_status'] != 'assumed_label_preserving_requires_training_panel_review'
            or shift['principal_selection'] != 'closest_unimodal_degradation_pair_then_lower_severity'):
        raise ValueError('Use three bounded predeclared shift levels and review cue/label assumptions')
    seeds = spec['seeds']
    if len(seeds) < 10 or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('V2.5 final study requires at least ten distinct predeclared paired seeds')
    if (spec['statistics']['primary_family'] != FAMILY or spec['statistics']['test'] != 'exact_two_sided_sign_flip'
            or spec['statistics']['multiplicity'] != 'holm' or spec['statistics']['alpha'] != .05
            or spec['statistics']['confidence'] != .95):
        raise ValueError('Do not weaken the registered six-contrast statistical family')
    fractions = spec['development_fractions']
    if (list(fractions) != ['development', 'policy_selection', 'validation_audit']
            or min(fractions.values()) <= 0 or abs(sum(fractions.values())-1) > 1e-12):
        raise ValueError('Disjoint model-selection, policy-selection and audit fractions required')
    dose = spec['dose']
    if (dose['solver_steps'] != [0, 1, 5, 10, 20, 50, 100]
            or dose['trajectory_amplitudes_at_steps'] != [10, 20]
            or dose['preservation_targets'] != [.95, .98, .99] or dose['primary_preservation'] != .98
            or dose['relative_tolerance'] != .1 or dose['absolute_floor'] != 1e-8
            or dose['amplitudes'][0] != 0 or dose['amplitudes'][-1] != 1
            or dose['amplitudes'] != sorted(set(dose['amplitudes']))
            or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 <= a <= 1 for a in dose['amplitudes'])):
        raise ValueError('Use the bounded feasible dose protocol and original matching tolerance')
    if (spec['execution']['phase_c_authorized'] is not False
            or spec['execution']['test_exposure'] != 'retrospective_previously_inspected_benchmarks'
            or spec['execution']['require_cuda'] is not True or spec['execution']['seed_streaming'] is not True
            or spec['execution']['numerical_samples'] != 16):
        raise ValueError('V2.5 cannot authorize Phase C, relabel observed test data, or reduce numerical coverage')
    if any(value is not True for value in spec['retention'].values()):
        raise ValueError('Preserve the declared dependency-aware V2.5 retention policy')
    if not root(spec).resolve().is_relative_to((ROOT/'outputs/DIVERGE_V25').resolve()):
        raise ValueError('V2.5 must use its separate output namespace')
    regular_path(root(spec)/'.path_probe', ROOT, exists=False)
    # Reject NaN/inf even in currently unused nested fields.
    digest(spec)
    return spec


def root(spec):
    return project_path(spec['output_root'])/spec['protocol_id']


def source_identity():
    from diverge_v2.provenance import source_manifest
    parent = source_manifest()
    paths = [*ROOT.glob('src/diverge_v25/*.py'), *ROOT.glob('config/v25/*.yaml'),
        ROOT/'tools/diverge_v25.py', ROOT/'tools/verify_v25_local.py',
        *ROOT.glob('config/v25_jobs/*.yaml'), ROOT/'config/data_download_v25.yaml',
        ROOT/'data_unzip.py', ROOT/'scripts/prepare_data.py', ROOT/'tools/cache_pretrained.py',
        ROOT/'requirements-v25.txt', *ROOT.glob('config/diverge_v2*.yaml'),
        ROOT/'config/diverge_mirage_news.yaml', ROOT/'config/diverge_mm_health.yaml']
    for package in ('diverge_direction', 'diverge_pts1', 'diverge_closure', 'diverge_external', 'diverge_refinement'):
        paths.extend(ROOT.glob('src/'+package+'/*.py'))
    files = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths)) if p.is_file()}
    return {'files': files, 'parent_training_sha256': parent['training_sha256'],
        'parent_files': parent['files'], 'sha256': digest([files, parent['files']])}


def require_execution_source(registered_source):
    current = source_identity()
    if registered_source == current:
        return current, []

    # Reconstruct exact previous fingerprints from the published repairs, so
    # approvals stay attached to the source the researcher originally reviewed.
    previous = current
    repairs = []
    for manifest, (kind, _, _) in reversed(SOURCE_REPAIRS.items()):
        repair = read_sealed(manifest)
        if repair['execution_source_sha256'] != previous['sha256']:
            continue
        files = {**previous['files'], **repair['original_file_hashes']}
        previous = {**previous, 'files': files, 'sha256': digest([files, previous['parent_files']])}
        if repair['kind'] != kind or repair['registration_source_sha256'] != previous['sha256']:
            raise ValueError('V2.5 published source repair does not match its predecessor')
        repairs.append((manifest, repair))
        if registered_source == previous:
            return current, list(reversed(repairs))
    raise ValueError('V2.5 source changed outside the published repairs')


def variants(cfg):
    from diverge_v2.model import principal_variant
    native = {**principal_variant(cfg), 'recipient': 'vision', 'direction': 'both',
        'coupling': 'none', 'coupling_maximum': 0., 'dynamic': 'fixed'}
    return {'PR': native, 'PR_TEXT': {**native, 'recipient': 'text'},
        'AFFINE': {**native, 'objective': 'affine_class'},
        'EVIDENCE_ONLY': {**native, 'kind': 'evidence_only'},
        'SCALAR': {**native, 'kind': 'scalar'}, 'GATE': {**native, 'kind': 'metric_gate'}}


def model_context(spec, dataset):
    from bmrga.utils.config import read_config
    from diverge_v2.config import load as parent_load, validate
    cfg, _ = parent_load(spec['parent_model_config'])
    cfg = copy.deepcopy(cfg)
    cfg['reference_config'] = spec['datasets'][dataset]['reference_config']
    base = read_config(cfg['reference_config'])
    cfg.update(protocol_id='v25_'+spec['protocol_id'], output_root='outputs/experiments/'+dataset+'/diverge_v2')
    cfg['roles'].update(seed=spec['role_seed'], source_ids_authoritative=dataset == 'mm_health')
    cfg['training']['runtime_overrides'] = {'max_workers': spec['execution']['max_workers'],
        'max_cpu_threads': spec['execution']['max_cpu_threads']}
    base['training'].update(cfg['training']['runtime_overrides'])
    compatibility = cfg.pop('phase_b')
    validate(cfg, base)
    cfg['phase_b'] = {key: copy.deepcopy(compatibility[key]) for key in
        ('literal_target_mass', 'parity', 'verification', 'numerical_sampling', 'retention')}
    if not cfg['phase_b']['literal_target_mass']:
        raise ValueError('The original literal CE derivative contract is mandatory')
    base['model']['local_files_only'] = True
    base['project'].update(output_dir=str(root(spec)/dataset), data_lock_file=str(root(spec)/dataset/'data_lock.yaml'))
    return cfg, base


def roster(spec):
    return [{'dataset': dataset, 'seed': seed, 'arm': arm, 'run_id': f'{arm}__seed_{seed}',
        'warmup_id': f'WARMUP__seed_{seed}', 'kind': 'joint_continuation'}
        for dataset in spec['datasets'] for seed in spec['seeds'] for arm in ARMS]


def plan(path):
    spec = load(path)
    return {'kind': 'v25_fresh_study_plan', 'protocol_id': spec['protocol_id'],
        'datasets': list(spec['datasets']), 'seeds': spec['seeds'], 'arms': ARMS,
        'fresh_final_models': len(roster(spec)), 'shared_base_evidence_warmups': len(spec['datasets'])*len(spec['seeds']),
        'warmup_epochs_max': 6, 'joint_epochs_max_per_model': 6,
        'common_snapshot_controls_are_additional_small_head_fits': True,
        'primary_family': FAMILY, 'output_root': str(root(spec)),
        'seed_streaming': True, 'official_test_opened': False,
        'phase_c_authorized': False, 'new_training_dispatched': False}


def registered(path, *, training=False, access=False):
    spec = load(path)
    reg = read_sealed(root(spec)/'registration.json')
    if reg['specification'] != spec:
        raise ValueError('V2.5 configuration changed after registration')
    current, repairs = require_execution_source(reg['source'])
    from diverge_v2.provenance import numerical_environment
    if reg['numerical_environment'] != numerical_environment():
        raise ValueError('V2.5 numerical package environment differs from registration')
    from diverge_v2.provenance import config_identity
    for dataset in spec['datasets']:
        cfg, base = model_context(spec, dataset)
        if config_identity(cfg, base) != reg['datasets'][dataset]['model_context_sha256']:
            raise ValueError('Expanded parent model/data/runtime changed after V2.5 registration')
    for name, expected in reg['input_files'].items():
        if file_hash(regular_path(project_path(name), ROOT)) != expected:
            raise ValueError('Registered V2.5 input changed: '+name)
    if training:
        require_approval(spec, reg, 'training')
    if access:
        require_approval(spec, reg, 'access')
    if training:
        for manifest, repair in repairs:
            _, filename, kind = SOURCE_REPAIRS[manifest]
            receipt = sealed({'kind': kind,
                'registration_sha256': reg['sha256'], 'repair_sha256': repair['sha256'],
                'registration_source_sha256': reg['source']['sha256'],
                'execution_source_sha256': repair['execution_source_sha256'],
                'parent_training_sha256': current['parent_training_sha256']})
            write_immutable(root(spec)/filename, receipt)
    return spec, reg


def approval_template(spec, request, kind, specification):
    target = root(spec)/('approve_'+kind+'.yaml')
    job = {'action': 'approve_'+kind, 'specification': str(specification), 'accept': False,
        'request_sha256': request['sha256'], 'researcher': 'luuvannhathao',
        'rationale': ('Approve this exact V2.5 training registry and reviewed training-only perturbation assumptions; no Phase C.'
            if kind == 'training' else 'Approve retrospective test inference of this locked roster, conditional on per-run training/parity/auxiliary/numerical gates; no test fitting or Phase C.')}
    if not target.exists():
        target.write_text(yaml.safe_dump(job, sort_keys=False), encoding='utf-8')
    return str(target)


def approve(path, job, kind):
    spec, reg = registered(path)
    request = reg if kind == 'training' else read_sealed(root(spec)/'access_request.json')
    if (job.get('accept') is not True or job.get('request_sha256') != request['sha256']
            or not isinstance(job.get('researcher'), str) or not job['researcher'].strip()
            or not isinstance(job.get('rationale'), str) or not job['rationale'].strip()):
        raise ValueError('Review the generated '+kind+' YAML and explicitly set accept: true')
    value = sealed({'kind': 'v25_'+kind+'_consent', 'registration_sha256': reg['sha256'],
        'request_sha256': request['sha256'], 'approved': True, 'researcher': job['researcher'].strip(),
        'rationale': job['rationale'].strip(), 'phase_c_authorized': False,
        'official_test_conditional_authorization': kind == 'access'})
    write_immutable(root(spec)/(kind+'_approval.json'), value)
    return {'approval_sha256': value['sha256'], 'kind': kind, 'official_test_opened': False}


def require_approval(spec, reg, kind):
    value = read_sealed(root(spec)/(kind+'_approval.json'))
    request = reg if kind == 'training' else read_sealed(root(spec)/'access_request.json')
    if (value['kind'] != 'v25_'+kind+'_consent' or value['registration_sha256'] != reg['sha256']
            or value['request_sha256'] != request['sha256'] or value['approved'] is not True
            or value['phase_c_authorized'] is not False):
        raise ValueError('Explicit current V2.5 '+kind+' approval required')
    return value


def save_receipt(folder, reg, **metadata):
    files = {f.relative_to(folder).as_posix(): file_hash(f) for f in sorted(folder.rglob('*'))
        if f.is_file() and f.name != 'receipt.json' and 'runtime' not in f.relative_to(folder).parts
        and f.suffix not in ('.pt', '.tmp')}
    value = sealed({'registration_sha256': reg['sha256'], **metadata, 'files': files})
    write_immutable(folder/'receipt.json', value)
    return value


def receipt(folder, reg):
    value = read_sealed(folder/'receipt.json')
    if value['registration_sha256'] != reg['sha256']:
        raise ValueError('Receipt belongs to another V2.5 registry')
    for name, expected in value['files'].items():
        if file_hash(regular_path(folder/name, folder)) != expected:
            raise ValueError('V2.5 artifact changed: '+str(folder/name))
    return value
