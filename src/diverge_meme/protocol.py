"""Versioned small external roster and researcher-bound train/test consents."""
from __future__ import annotations
import copy
import os
import platform
from pathlib import Path

from tools.diverge_core.common import (ROOT, project_path, read_yaml, sealed, read_sealed,
    digest, file_hash, regular_path, write_json, write_immutable)

SEEDS = [7, 13, 42, 44, 46]
ARMS = ['PR', 'AFFINE', 'EVIDENCE_ONLY']
RECIPE_LOCK = 'a8d79c02c2595237005f5e52b13f5ae643620a87b89694302352b37f297a746c'
PARENT_NUMERICAL_RECIPE = 'a5a0c39b4c9943920e58396289c22b6653a65b725a6134512f9781d97133b2d8'


def remote_only():
    if platform.system() != 'Linux' or os.environ.get('DIVERGE_REMOTE_EXECUTION') != 'vast':
        raise RuntimeError('Full execution belongs to Vast: export DIVERGE_REMOTE_EXECUTION=vast. Local use: plan or tests only.')


def load(path):
    spec = read_yaml(project_path(path))
    expected = {'schema_version', 'dataset', 'protocol_id', 'model_config', 'raw_root',
        'seeds', 'arms', 'parent_recipe_lock_sha256', 'primary_metric', 'selection_metric',
        'selection_split', 'test_splits', 'expected_counts', 'labels', 'label_status',
        'minimum_free_gib', 'preserve_final_pr_bundles', 'numerical_samples_per_geometry_model'}
    if set(spec) != expected or spec['schema_version'] != 1:
        raise ValueError('Complete small external specification required')
    name = spec['dataset']
    if name not in ('hateful_memes', 'mami') or spec['protocol_id'] != name+'_pr_external_15_v1':
        raise ValueError('Separate, fixed 15-model external namespace required')
    hm = name == 'hateful_memes'
    if (spec['seeds'] != SEEDS or spec['arms'] != ARMS or spec['parent_recipe_lock_sha256'] != RECIPE_LOCK
            or spec['model_config'] != 'config/diverge_closure_model.yaml'
            or spec['primary_metric'] != ('auroc' if hm else 'macro_f1')
            or spec['selection_metric'] != spec['primary_metric']
            or spec['selection_split'] != ('dev_unseen' if hm else 'train_development')
            or spec['test_splits'] != (['test_unseen', 'test_seen'] if hm else ['test'])
            or spec['expected_counts'] != ({'train': 8500, 'dev_unseen': 540, 'test_unseen': 2000, 'test_seen': 1000}
                                            if hm else {'train': 10000, 'test': 1000})
            or spec['labels'] != (['not_hateful', 'hateful'] if hm else ['not_misogynous', 'misogynous'])
            or spec['label_status'] != ('pinned_original_annotation_mirror' if hm else 'community_mirror_official_gold_unverified')
            or spec['minimum_free_gib'] != 24 or spec['preserve_final_pr_bundles'] is not True
            or spec['numerical_samples_per_geometry_model'] != 16):
        raise ValueError('Do not retune the locked main-model external design')
    raw = project_path(spec['raw_root'])
    intended = ROOT/'data'/('Hateful-Memes' if hm else 'MAMI')
    if raw.resolve() != intended.resolve():
        raise ValueError('Raw datasets must use their separate data/ directories')
    regular_path(raw/'source_check.json', ROOT/'data', exists=False)
    return spec


def output(spec):
    return ROOT/'outputs/experiments'/spec['dataset']/'diverge_v2'/spec['protocol_id']


def context(path):
    """Validate the existing parent first, then apply a new explicit task contract.

    The Phase-B validator stays unchanged. No dataset is disguised as Mirage.
    """
    spec = load(path)
    from diverge_v2.config import load as load_parent
    cfg, base = load_parent(spec['model_config'])
    keys = ('geometry', 'evidence', 'transfer', 'dynamic', 'solver', 'reference',
            'training', 'roles', 'calibration', 'degradation')
    signature = digest({'numerical_recipe': {k: cfg[k] for k in keys},
                        'model': base['model'], 'runtime': base['training']})
    if signature != PARENT_NUMERICAL_RECIPE:
        raise ValueError('The inherited numerical recipe/runtime differs from the reviewed parent snapshot')
    from diverge_direction.protocol import arms
    pr = arms(cfg)['D8']
    variants = {'PR': pr, 'AFFINE': {**pr, 'objective': 'affine_class'},
                'EVIDENCE_ONLY': {**pr, 'kind': 'evidence_only', 'transfer': 'none'}}
    if (cfg['solver']['steps'] != 10 or cfg['dynamic']['policy'] != 'fixed'
            or {k: v['epochs'] for k, v in cfg['training']['stages'].items()} != {'base': 4, 'evidence': 2, 'joint': 6}
            or pr['recipient'] != 'vision' or pr['coupling'] != 'none' or pr['transfer'] != 'directed'):
        raise ValueError('Reviewed J1 / vision-recipient / 10-step numerical recipe changed')
    cfg, base = copy.deepcopy(cfg), copy.deepcopy(base)
    cfg.update(protocol_id=spec['protocol_id'], output_root=str(output(spec).parent))
    cfg['phase_b'] = {k: cfg['phase_b'][k] for k in
        ('literal_target_mass', 'parity', 'verification', 'numerical_sampling', 'retention')}
    cfg['phase_b']['retention']['preserve_arms'] = ['PR']
    raw = project_path(spec['raw_root'])
    base['data'] = {'dataset': spec['dataset'], 'storage_root': 'data', 'root': str(raw),
        'raw_dir': str(raw), 'prepared_dir': str(raw/'prepared_external_v1'),
        'labels': spec['labels'], 'positive_label': 1,
        'required_splits': list(spec['expected_counts']), 'test_splits': spec['test_splits']}
    base['model']['local_files_only'] = True
    base['project'].update(output_dir=str(output(spec)), data_lock_file=str(output(spec)/'data_lock.yaml'))
    return spec, cfg, base, variants


def source():
    from diverge_v2.provenance import source_manifest
    parent = source_manifest()
    paths = [*ROOT.glob('src/diverge_meme/*.py'), *ROOT.glob('src/diverge_direction/*.py'),
        *ROOT.glob('src/diverge_pts1/*.py'), ROOT/'tools/diverge_meme.py',
        *ROOT.glob('config/diverge_meme*.yaml'), *ROOT.glob('config/diverge_meme_jobs/*/*.yaml'),
        ROOT/'config/mirage_news.yaml', ROOT/'config/diverge_mirage_news.yaml', ROOT/'config/diverge_closure_model.yaml',
        ROOT/'config/diverge_pts1_model.yaml', ROOT/'config/diverge_direction_45.yaml',
        ROOT/'config/diverge_v2_phase_b_compact_mirage_news.yaml',
        ROOT/'config/diverge_v2_phase_b_mirage_news.yaml', ROOT/'config/diverge_v2_mirage_news.yaml']
    inventory = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths))}
    return sealed({'files': inventory, 'parent_training_sha256': parent['training_sha256'],
                   'parent_evaluation_sha256': parent['evaluation_sha256']})


def plan(path):
    spec, cfg, base, variants = context(path)
    return {'kind': 'small_external_native_model_comparison', 'dataset': spec['dataset'],
        'models': 15, 'arms': spec['arms'], 'seeds': SEEDS, 'variants': variants,
        'maximum_epochs': {'base': 4, 'evidence': 2, 'joint': 6},
        'primary_metric': spec['primary_metric'], 'selection_split': spec['selection_split'],
        'selection_views': ['clean', 'stress'], 'primary_test_view': 'clean',
        'test_splits': spec['test_splits'], 'label_status': spec['label_status'],
        'output_root': str(output(spec)), 'matching_study_included': False,
        'geometry_specific_superiority_claimed': False, 'training_dispatched': False,
        'official_test_opened': False, 'V3_implemented': False}


def register(path):
    remote_only(); spec, cfg, base, variants = context(path)
    from .data import prepare
    audit, allocation = prepare(spec, cfg, base)
    from diverge_v2.provenance import config_identity, numerical_environment
    reg = sealed({'kind': 'small_external_training_registry', 'specification': spec,
        'source': source(), 'config_sha256': config_identity(cfg, base),
        'data_audit_sha256': audit['sha256'], 'roles_sha256': allocation['sha256'],
        'numerical_environment': numerical_environment(),
        'runs': [{'run_id': f'{arm}__seed_{seed}', 'arm': arm, 'seed': seed,
                  'variant': variants[arm]} for seed in SEEDS for arm in ARMS],
        'training_dispatched': False, 'official_test_authorized': False,
        'scope': 'native main-model external comparison; no core ablation or magnitude-matching claim'})
    root = output(spec); write_immutable(root/'registration.json', reg)
    request(path, reg, 'training', {'models': 15, 'run_ids': [r['run_id'] for r in reg['runs']],
        'best_and_last_deleted_after_verified_final_bundle': True,
        'control_bundles_deleted_after_verified_results_export': True,
        'preserve_PR_bundles': True, 'official_test_authorized': False})
    return {'registered_models': 15, 'registration_sha256': reg['sha256'],
        'approval_yaml': str(root/'approve_training.yaml'), 'official_test_opened': False}


def registered(path, *, training_approval=True):
    remote_only(); values = context(path); spec, cfg, base, variants = values
    reg = read_sealed(output(spec)/'registration.json')
    from diverge_v2.provenance import config_identity, numerical_environment
    if (reg['specification'] != spec or reg['source'] != source()
            or reg['config_sha256'] != config_identity(cfg, base)
            or reg['numerical_environment'] != numerical_environment()):
        raise ValueError('Registered source/config/package environment changed; preserve this cohort')
    from .data import validate_prepared
    validate_prepared(spec, cfg, base, reg)
    if training_approval:
        require_approval(spec, reg, 'training')
    return (*values, reg)


def request(path, reg, kind, scope):
    spec = load(path); root = output(spec)
    value = sealed({'kind': kind, 'registration_sha256': reg['sha256'], 'scope': scope,
        'automatic_approval': False})
    target = root/('request_'+kind+'.json'); write_immutable(target, value)
    import yaml
    template = {'action': 'approve', 'specification': str(Path(path).as_posix()),
        'kind': kind, 'request_sha256': value['sha256'], 'accept': False,
        'researcher': 'luuvannhathao', 'rationale': 'Approve the exact registered '+kind+' scope.'}
    approval = root/('approve_'+kind+'.yaml')
    if not approval.exists():
        approval.write_text(yaml.safe_dump(template, sort_keys=False), encoding='utf8')
    return value


def approve(job):
    values = registered(job['specification'], training_approval=False); spec, reg = values[0], values[-1]
    if set(job) != {'action', 'specification', 'kind', 'request_sha256', 'accept', 'researcher', 'rationale'}:
        raise ValueError('Complete consent YAML required')
    if job['kind'] not in ('training', 'evaluation') or job['accept'] is not True:
        raise ValueError('Set accept: true only after reviewing the concrete request')
    if any(not isinstance(job[k], str) or not job[k].strip() for k in ('researcher', 'rationale')):
        raise ValueError('Named researcher and rationale required')
    current = read_sealed(output(spec)/('request_'+job['kind']+'.json'))
    if current['sha256'] != job['request_sha256'] or current['registration_sha256'] != reg['sha256']:
        raise ValueError('Approval request/registration differs')
    response = sealed({'request_sha256': current['sha256'], 'registration_sha256': reg['sha256'],
        'kind': job['kind'], 'accepted': True, 'researcher': job['researcher'], 'rationale': job['rationale']})
    write_immutable(output(spec)/('approval_'+job['kind']+'.json'), response)
    return {'approval_sha256': response['sha256'], 'kind': job['kind'], 'models': 15,
            'official_test_inference_executed': False}


def require_approval(spec, reg, kind):
    root = output(spec); req = read_sealed(root/('request_'+kind+'.json'))
    approval = read_sealed(root/('approval_'+kind+'.json'))
    if (req['registration_sha256'] != reg['sha256'] or approval['registration_sha256'] != reg['sha256']
            or approval['request_sha256'] != req['sha256'] or approval['accepted'] is not True
            or approval['kind'] != kind):
        raise ValueError('Current explicit '+kind+' approval is required')
    return req, approval
