"""Immutable source/config/role-bound pilot registration and researcher consent."""
import json
import platform
from pathlib import Path
import yaml
from diverge_v2.provenance import (ROOT, root_of, sealed, digest, file_hash, read_sealed,
    write_immutable, config_identity, source_manifest, numerical_environment, verify_files)

SEEDS = [7, 42]
BRANCHES = ['J0', 'J1', 'J2']


def remote_only():
    if platform.system() != 'Linux':
        raise RuntimeError('Experimental execution is restricted to researcher Linux/Vast; use the bounded local verifier')


def load(path):
    path = Path(path); path = path if path.is_absolute() else ROOT/path
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    keys = {'schema_version', 'model_config', 'pts0_root', 'pts0_verification_sha256',
            'seeds', 'branches', 'panel_seed', 'panel_epoch', 'views', 'validation', 'probe', 'retention'}
    if not isinstance(spec, dict) or set(spec) != keys or spec['schema_version'] != 1:
        raise ValueError('Complete explicit PTS-1 specification required')
    if (spec['seeds'] != SEEDS or spec['branches'] != BRANCHES or spec['panel_seed'] != 2026
            or spec['panel_epoch'] != 0 or spec['views'] != ['clean', 'stress']
            or spec['validation'] != {'audit_split_seed': 20261218, 'audit_fraction_of_development': .5}
            or spec['probe'] != {'C': 1., 'max_iterations': 1000, 'random_seed': 2026}
            or spec['retention'] != {'retire_completed_resume_states': True,
                 'preserve_all_six_inference_bundles': True, 'preserve_small_fork_optimizer_state': True}):
        raise ValueError('Do not silently change the registered paired pilot or retention')
    from diverge_v2.config import load as model_load
    cfg, base = model_load(spec['model_config'])
    if (cfg['protocol_id'] != 'pts1_paired_joint_v1' or base['data']['dataset'] != 'mirage_news'
            or cfg['roles']['seed'] != 20261217 or cfg['solver']['steps'] != 10
            or cfg['execution']['require_cuda'] is not True
            or [cfg['training']['stages'][s]['epochs'] for s in ('base', 'evidence', 'joint')] != [4, 2, 6]):
        raise ValueError('Use the separate Mirage PTS-1 D8 curriculum')
    from diverge_direction.protocol import arms
    variant = arms(cfg)['D8']
    if variant['objective'] != 'anchor' or variant['transfer'] != 'directed' or variant['coupling'] != 'none':
        raise ValueError('PTS-1 holds the D8 mechanism fixed')
    root = root_of(cfg).resolve(); old = (ROOT/spec['pts0_root']).resolve()
    if not root.is_relative_to((ROOT/'outputs/experiments/mirage_news/diverge_v2').resolve()):
        raise ValueError('PTS-1 outputs must remain in the experiment namespace')
    if root == old or root.is_relative_to(old) or old.is_relative_to(root):
        raise ValueError('Historical PTS output is read-only')
    return spec, cfg, base, variant


def source_identity(spec):
    paths = [*ROOT.glob('src/diverge_pts1/*.py'), ROOT/'tools/diverge_pts1.py',
             ROOT/'config/diverge_pts1.yaml', ROOT/spec['model_config'],
             *ROOT.glob('config/diverge_pts1_jobs/*.yaml')]
    from diverge_direction.protocol import extension_source
    from diverge_refinement.protocol import source_identity as mrv_source
    from diverge_pts.protocol import source_identity as pts_source
    from diverge_direction.protocol import load as direction_load
    study, _, _ = direction_load('config/diverge_direction_45_study.yaml')
    parent = source_manifest()
    return {'files': {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths))},
        'parent_training_sha256': parent['training_sha256'],
        'parent_evaluation_sha256': parent['evaluation_sha256'],
        'direction_sha256': extension_source(study)['sha256'],
        'mrv_source': mrv_source({}), 'pts0_source': pts_source()}


def roster():
    return [{'run_id': f'{arm}__seed_{seed}', 'arm': arm, 'seed': seed,
             'kind': 'shared_base_evidence' if arm == 'J0' else 'joint_continuation',
             'depends_on': [] if arm == 'J0' else [f'J0__seed_{seed}']}
            for seed in SEEDS for arm in BRANCHES]


def plan(spec, cfg, base, variant):
    return sealed({'kind': 'pts1_paired_joint_pilot', 'specification': spec,
        'execution_source': source_identity(spec), 'config_sha256': config_identity(cfg, base),
        'variant': variant, 'runs': roster(), 'shared_warmups': 2, 'joint_continuations': 4,
        'maximum_stage_epochs': {'base': 4, 'evidence': 2, 'joint': 6},
        'contrasts': ['J1-J0', 'J2-J0', 'J2-J1'],
        'primary_estimands': ['Q: base MF1', 'F: adapted MF1', 'G: F-Q'],
        'primary_threshold': 'J0 adapted selection threshold per seed; shared across snapshots and readouts',
        'secondary_thresholds': ['0.5', 'branch/policy threshold fitted on selection only'],
        'checkpoint_selection': 'first strict best mean clean/stress selection MF1; original patience/min_delta',
        'selection_panel': 'seed 2026 epoch 0 for every stage, epoch and branch',
        'paired_joint_exposure': 'reuse J1 batch/accumulation plan, seed epoch RNG, hash ordered minibatch inputs',
        'optimizer_policy': 'new main optimizer and scheduler per stage; identical J0 auxiliary optimizer states for J1/J2; original per-epoch refit',
        'J2_treatment': 'freeze all encoders/projectors and persistent buffers; force eval for that entire mapping',
        'audit_policy': 'score only after all six snapshots and selection thresholds are sealed; never fit/select on audit',
        'diagnostics': ['own-base and common-J0-base correction/harm sets', 'NLL/Brier/AUROC',
            'paired fit-only linear separability probes', 'anchor/affine none at 20 steps',
            'none/fixed/utility at 10 steps', 'fit-only bias and scalar controls', 'native FP64 references'],
        'decision_rule': 'two-seed descriptive pilot; report each seed and view, no automatic winner or significance claim',
        'claim_limits': ['random group holdout is not domain-held-out validation',
            'two seeds cannot establish geometry-specific superiority or independent generalization',
            'a larger G can reflect a degraded Q', 'fixed-probe degradation alone does not prove information loss',
            'old unqualified references and failed matching remain unresolved'],
        'reuse_historical_training': False, 'official_test_inference_authorized': False,
        'phase_c_authorized': False, 'architecture_freeze_authorized': False})


def prepare(path):
    remote_only(); spec, cfg, base, variant = load(path); root = root_of(cfg)
    parent = read_sealed(ROOT/spec['pts0_root']/'verification/receipt.json')
    if parent['sha256'] != spec['pts0_verification_sha256']:
        raise ValueError('PTS-0 verification is not the reviewed parent')
    from .data import prepare as prepare_roles
    _, roles = prepare_roles(cfg, base, spec)
    registration = sealed({'plan': plan(spec, cfg, base, variant), 'roles_sha256': roles['sha256'],
        'parent_verification_sha256': parent['sha256'], 'numerical_environment': numerical_environment(),
        'automatic_approval': False, 'official_test_opened': False})
    write_immutable(root/'registration.json', registration)
    job = {'action': 'approve', 'specification': 'config/diverge_pts1.yaml',
        'registration_sha256': registration['sha256'], 'accept': False,
        'researcher': 'luuvannhathao',
        'rationale': 'Approve the PTS-1 two-seed paired pilot: two shared warmups and four joint continuations, fixed D8, no test inference.'}
    approval = root/'approve_training.yaml'
    if not approval.exists():
        approval.write_bytes(yaml.safe_dump(job, sort_keys=False).encode('utf-8'))
    return {'registration_sha256': registration['sha256'], 'counts': roles['counts'],
        'shared_warmups': 2, 'joint_continuations': 4, 'snapshots': 6,
        'approval_yaml': str(approval), 'source_grouping_status': roles['source_grouping_status'],
        'domain_holdout_claimed': False, 'official_test_opened': False}


def registered(path, *, approved=True):
    spec, cfg, base, variant = load(path); root = root_of(cfg)
    reg = read_sealed(root/'registration.json')
    if reg['plan'] != plan(spec, cfg, base, variant) or reg['numerical_environment'] != numerical_environment():
        raise ValueError('PTS-1 code, configuration, plan or numerical environment changed after registration')
    roles = read_sealed(root/'data_roles.json')
    if reg['roles_sha256'] != roles['sha256']:
        raise ValueError('PTS-1 role allocation changed')
    if approved:
        consent = read_sealed(root/'training_approval.json')
        if consent['registration_sha256'] != reg['sha256'] or consent['approved'] is not True:
            raise ValueError('Explicit consent for this exact training registry is required')
    return spec, cfg, base, variant, reg


def approve(path, job):
    spec, cfg, base, variant, reg = registered(path, approved=False)
    if (job.get('accept') is not True or job.get('registration_sha256') != reg['sha256']
            or not str(job.get('researcher', '')).strip() or not str(job.get('rationale', '')).strip()):
        raise ValueError('Set accept:true in the generated, source-bound approval YAML and provide researcher/rationale')
    consent = sealed({'kind': 'pts1_explicit_training_approval', 'registration_sha256': reg['sha256'],
        'approved': True, 'researcher': job['researcher'].strip(), 'rationale': job['rationale'].strip(),
        'official_test_authorized': False, 'phase_c_authorized': False})
    write_immutable(root_of(cfg)/'training_approval.json', consent)
    return {'approval_sha256': consent['sha256'], 'official_test_opened': False}


def save_receipt(folder, reg, **payload):
    files = {p.relative_to(folder).as_posix(): file_hash(p) for p in sorted(folder.rglob('*'))
             if p.is_file() and p != folder/'receipt.json'
             and 'runtime' not in p.relative_to(folder).parts}
    value = sealed({'registration_sha256': reg['sha256'], **payload, 'files': files})
    write_immutable(folder/'receipt.json', value)
    return value


def receipt(folder, reg):
    value = read_sealed(folder/'receipt.json')
    if value['registration_sha256'] != reg['sha256']:
        raise ValueError('Receipt belongs to another PTS-1 registry')
    verify_files(folder, value['files']); return value
