"""New namespace and explicit approvals; the frozen A/B evidence is read-only."""
import copy
import json
import os
from pathlib import Path
import platform
import yaml
from tools.diverge_core.common import (ROOT, project_path, read_yaml, read_sealed,
    file_hash, digest, sealed, write_json, write_immutable, regular_path)
from diverge_v2.provenance import root_of, config_identity, numerical_environment, source_manifest, verify_files

SEEDS = [7, 13, 42, 44, 46]
ARMS = ['PR', 'AFFINE', 'FIXED', 'SCALAR', 'GATE']
SPLITS = ['test1_nyt_mj', 'test2_bbc_dalle', 'test3_cnn_dalle', 'test4_bbc_sdxl', 'test5_cnn_sdxl']
KEYS = {'schema_version', 'protocol_id', 'output_root', 'closure_specification', 'parent_specification',
    'seeds', 'arms', 'test_splits', 'views', 'panel_seed', 'panel_epoch', 'fresh_training_reason',
    'test_status', 'official_test_automatically_authorized'}


def remote_only():
    if platform.system() != 'Linux': raise RuntimeError('Full Mirage execution belongs to researcher Linux/Vast')


def load(path):
    spec = read_yaml(project_path(path))
    if (set(spec) != KEYS or spec['schema_version'] != 1 or spec['protocol_id'] != 'mirage_final_pr_25_v1'
            or spec['output_root'] != 'outputs/experiments/mirage_news/diverge_v2'
            or spec['closure_specification'] != 'config/diverge_closure.yaml'
            or spec['parent_specification'] != 'config/diverge_confirmatory.yaml'
            or spec['seeds'] != SEEDS or spec['arms'] != ARMS or spec['test_splits'] != SPLITS
            or spec['views'] != ['clean', 'stress'] or spec['panel_seed'] != 2026 or spec['panel_epoch'] != 0
            or spec['fresh_training_reason'] != 'historical_mirage_inference_bundles_deleted'
            or spec['test_status'] != 'exploratory_previously_inspected_benchmarks'
            or spec['official_test_automatically_authorized'] is not False):
        raise ValueError('Preserve the frozen five-arm completion, five seeds, test exposure and separate test gate')
    return spec


def output(spec): return project_path(spec['output_root'])/spec['protocol_id']


def source():
    paths = [*ROOT.glob('src/diverge_mirage_final/*.py'), ROOT/'tools/diverge_mirage_final.py',
        ROOT/'config/diverge_mirage_final.yaml', *ROOT.glob('config/diverge_mirage_final_jobs/*.yaml')]
    from diverge_external.protocol import source as libraries
    return {'files': {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)},
        'frozen_libraries': libraries(), 'training_sha256': source_manifest()['training_sha256']}


def context(path):
    spec = load(path)
    from diverge_closure.protocol import load as closure_load, variants
    from diverge_confirmatory.protocol import load as parent_load, parent_evidence
    parent_spec = parent_load(spec['parent_specification'])
    records, _ = parent_evidence(parent_spec)  # metadata/source only; no deleted weights needed
    _, cfg, base, native = closure_load(spec['closure_specification'])
    # Environment probing can initialize CUDA before init_runtime is called.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = base['training']['cublas_workspace_config']
    if (cfg != records['registration.json']['expanded_model_config']
            or base['data'] != records['registration.json']['reference_data_config']
            or base['model'] != records['registration.json']['reference_model_config']
            or base['training'] != records['registration.json']['reference_training_config']
            or native != records['recipe_lock.json']['candidate']['variant']):
        raise ValueError('The native PR recipe, training/runtime or original Mirage contract changed')
    cfg = copy.deepcopy(cfg); base = copy.deepcopy(base)
    cfg['protocol_id'] = spec['protocol_id']; cfg['output_root'] = spec['output_root']
    return spec, cfg, base, records, variants(native)


def plan(path):
    spec = load(path)
    return {'kind': 'final_mirage_official_completion_plan', 'registered_models': 25,
        'fresh_models_needed_if_not_yet_completed_here': 25, 'historical_weights_reused': False,
        'reason': spec['fresh_training_reason'], 'historical_65_and_45_runs_rerun': False,
        'arms': ARMS, 'seeds': SEEDS, 'maximum_stage_epochs': {'base': 4, 'evidence': 2, 'joint': 6},
        'test_splits': SPLITS, 'primary': 'mean clean MF1 over four OOD splits per seed; ID excluded',
        'runs': [{'run_id': f'{a}__seed_{s}', 'arm': a, 'seed': s} for s in SEEDS for a in ARMS],
        'output_root': str(output(spec)), 'official_test_opened': False,
        'test_status': spec['test_status'], 'scientific_superiority_claimed': False}


def receipt(folder, reg):
    value = read_sealed(folder/'receipt.json')
    if value['registration_sha256'] != reg['sha256']: raise ValueError('Final Mirage receipt belongs to another registry')
    verify_files(folder, value['files']); return value


def save_receipt(folder, reg, **payload):
    folder.mkdir(parents=True, exist_ok=True)
    files = {f.relative_to(folder).as_posix(): file_hash(f) for f in sorted(folder.rglob('*'))
        if f.is_file() and f.name != 'receipt.json' and 'runtime' not in f.relative_to(folder).parts and 'cache' not in f.relative_to(folder).parts}
    value = sealed({'registration_sha256': reg['sha256'], **payload, 'files': files})
    write_immutable(folder/'receipt.json', value); return value


def roles(values, processors=False):
    from bmrga.data.partition import TrainingRole
    from diverge_v2.data import official_dataset
    spec, cfg, base, records, _ = values
    tokenizer = processor = None
    if processors:
        from bmrga.models.encoders import load_processors
        local = copy.deepcopy(base); local['model']['local_files_only'] = True
        tokenizer, processor = load_processors(local)
    dataset = official_dataset(base, 'train', tokenizer, processor)
    origin = project_path(read_yaml(project_path(spec['parent_specification']))['closure_root'])
    allocation = read_sealed(origin/'data_roles.json')
    if allocation['sha256'] != records['registration.json']['roles_sha256']:
        raise ValueError('Frozen final-recipe role allocation differs')
    by_id = {str(r['id']): i for i, r in enumerate(dataset.rows)}
    samples = {r['id']: r for r in allocation['samples']}
    flat = [i for ids in allocation['roles'].values() for i in ids]
    if len(flat) != len(set(flat)) or set(flat) != set(by_id) or set(samples) != set(by_id):
        raise ValueError('Restored original train membership differs from the locked partition')
    result = {}; claimed = set()
    from bmrga.data.schema import fingerprint
    for row in dataset.rows:
        if fingerprint(row) != samples[str(row['id'])]['pair_sha256']:
            raise ValueError('Original train row/label/source/prepared image path changed')
    for name, ids in allocation['roles'].items():
        groups = {samples[i]['group_id'] for i in ids}
        if claimed & groups: raise ValueError('A frozen duplicate/source group crosses roles')
        claimed.update(groups)
        result[name] = TrainingRole(dataset, sorted(by_id[i] for i in ids), name)
        result[name].group_by_id = {i: samples[i]['group_id'] for i in ids}
    write_immutable(root_of(cfg)/'data_roles.json', allocation)
    return result, allocation


def audit(values, allocation):
    from bmrga.utils.runtime import progress
    from diverge_v2.data import _image_signature
    from diverge_v2.phase_b_membership import inspect_membership
    spec, cfg, base, _, _ = values; root = root_of(cfg)
    rows = []; images = {}; files = {}; image_files = {}
    for split in ['train', *SPLITS]:
        path = project_path(base['data']['prepared_dir'])/(split+'.jsonl'); files[str(path.relative_to(ROOT).as_posix())] = file_hash(path)
        with path.open(encoding='utf-8') as stream:
            for line in progress(stream, base, desc='Final Mirage label-blind audit '+split, unit='sample'):
                if not line.strip(): continue
                raw = json.loads(line); image = project_path(raw['image_path'])
                if image not in images:
                    images[image] = _image_signature(image); image_files[image.relative_to(ROOT).as_posix()] = file_hash(image)
                exact, phash = images[image]; text = ' '.join(raw['text'].casefold().split())
                row = {'id': str(raw['id']), 'split': split, 'image_sha256': exact,
                    'phash': phash, 'normalized_text': text, 'text_sha256': __import__('hashlib').sha256(text.encode()).hexdigest()}
                for field in cfg['roles']['source_id_fields']: row['source:'+field] = raw.get(field)
                rows.append(row)
    result = inspect_membership(rows, allocation, cfg['roles'])
    if result['material_overlap_count'] or result['cross_role_group_count']:
        from diverge_v2.provenance import write_csv
        write_csv(root/'membership/overlap.csv', result['findings']); raise ValueError('Original Mirage overlap gate failed; no automatic removals')
    counts = {s: sum(r['split']==s for r in rows) for s in ['train', *SPLITS]}
    if counts != {'train':10000, **{s:500 for s in SPLITS}}: raise ValueError('Use the full original Mirage train and five test splits')
    write_json(root/'membership/inputs.json', sealed({'records': [{k:v for k,v in r.items() if k not in ('normalized_text','phash')} for r in rows]}))
    value = sealed({**{k:v for k,v in result.items() if k!='findings'}, 'input_files': files,
        'image_files': image_files, 'roles_sha256': allocation['sha256'], 'split_counts': counts,
        'official_test_inference_executed': False, 'data_modified': False})
    write_immutable(root/'membership/audit.json', value); return value


def validate_inputs(root, reg, images=False):
    saved = read_sealed(root/'membership/audit.json')
    if saved['sha256'] != reg['data_audit_sha256']: raise ValueError('Final Mirage data audit changed')
    for name, expected in {**saved['input_files'], **(saved['image_files'] if images else {})}.items():
        if file_hash(project_path(name)) != expected: raise ValueError('Locked Mirage input changed: '+name)
    return saved


def prepare(path):
    remote_only(); values = context(path); spec,cfg,base,records,variants = values; root = root_of(cfg)
    if (root/'registration.json').exists():
        reg = registered(path, approved=False)[-1]
    else:
        _, allocation = roles(values); membership = audit(values, allocation)
        reg = sealed({'kind':'mirage_final_PR_fresh_restoration_registry', 'specification':spec,
            'source':source(), 'config_sha256':config_identity(cfg,base), 'numerical_environment':numerical_environment(),
            'parent_recipe_lock_sha256':records['recipe_lock.json']['sha256'], 'parent_report_sha256':records['reports/summary.json']['sha256'],
            'roles_sha256':allocation['sha256'], 'data_audit_sha256':membership['sha256'],
            'runs':[{'run_id':f'{a}__seed_{s}','arm':a,'seed':s,'variant':variants[a]} for s in SEEDS for a in ARMS],
            'fresh_training':True, 'reason':spec['fresh_training_reason'], 'historical_results_read_only':True,
            'official_test_authorized':False, 'primary_contrasts':['PR-'+a for a in ARMS if a!='PR'],
            'primary_estimand':'per-seed mean of four clean OOD split MF1; then five-seed mean/sample SD',
            'threshold_fit_role':'development', 'matching_fit_role':'development', 'test_status':spec['test_status'],
            'matching_tolerance':cfg['diagnostics'], 'numerical_reference_settings':cfg['reference'],
            'derivative_settings':cfg['phase_b']['verification'], 'failed_qualifications_preserved':True})
        write_immutable(root/'registration.json', reg)
    target = root/'approve_training.yaml'
    if not target.exists(): target.write_bytes(yaml.safe_dump({'action':'approve_training','specification':str(path),
        'request_sha256':reg['sha256'],'accept':False,'researcher':'luuvannhathao',
        'rationale':'Approve restoration of 25 frozen PR/AFFINE/FIXED/SCALAR/GATE models after deleted Mirage weights; preserve old results; no official test yet.'},sort_keys=False).encode('utf-8'))
    return {'registered_models':25,'fresh_models':25,'approval_yaml':str(target),'official_test_opened':False}


def registered(path, approved=True):
    values = context(path); spec,cfg,base,records,_ = values; root = root_of(cfg); reg = read_sealed(root/'registration.json')
    if (reg['specification'] != spec or reg['source'] != source() or reg['config_sha256'] != config_identity(cfg,base)
            or reg['numerical_environment'] != numerical_environment() or reg['parent_recipe_lock_sha256'] != records['recipe_lock.json']['sha256']):
        raise ValueError('Final Mirage registry source/config/environment/recipe differs')
    validate_inputs(root,reg)
    if approved:
        consent = read_sealed(root/'training_approval.json')
        if consent['request_sha256'] != reg['sha256'] or consent['approved'] is not True or consent['kind']!='mirage_final_training_consent':
            raise ValueError('Explicit approval of this concrete restoration registry is required')
    return (*values,reg)


def consent(job, expected, kind):
    if (job.get('accept') is not True or job.get('request_sha256') != expected or not str(job.get('researcher','')).strip()
            or not str(job.get('rationale','')).strip()): raise ValueError('Explicit acceptance, exact request SHA and researcher/rationale are required')
    return sealed({'kind':kind,'request_sha256':expected,'approved':True,'researcher':job['researcher'].strip(),
        'rationale':job['rationale'].strip(),'official_test_authorized':kind=='mirage_final_test_consent'})


def approve_training(path,job):
    values=registered(path,approved=False); value=consent(job,values[-1]['sha256'],'mirage_final_training_consent')
    write_immutable(root_of(values[1])/'training_approval.json',value)
    return {'approval_sha256':value['sha256'],'fresh_models_authorized':25,'official_test_opened':False}
