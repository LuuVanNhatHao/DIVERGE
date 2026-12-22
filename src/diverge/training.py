"""Shared warm-up and paired joint training, streamed by seed."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
import json
import shutil
import time

import torch

from diverge.core.rng import restore_rng
from diverge.execution import init_runtime, resolve_device
from diverge.core import stages
from diverge.core import checkpoint
from diverge.core.canonical import capture, load_bundle, parity, state_hash, write_bundle
from diverge.core.provenance import config_identity, read_csv
from diverge.records import digest, file_hash, read_sealed, regular_path, sealed, write_immutable
from diverge import protocol as p
from diverge.artifacts import receipt, seed_directory
from diverge.model import Model, common_state, transplant_warmup


def run_root(spec, dataset, seed, arm):
    return p.root(spec)/dataset/'runs'/f'{arm}__seed_{seed}'


def binding(spec, reg, dataset, cfg, base, seed, arm):
    variant = p.variants(cfg)['PR' if arm == 'WARMUP' else arm]
    return {'mechanism': 'diverge', 'source_scope': 'training',
        'numerical_sha256': reg['source']['parent_training_sha256'],
        'study_source_sha256': reg['source']['sha256'], 'study_registration_sha256': reg['sha256'],
        'config_sha256': config_identity(cfg, base), 'numerical_environment': reg['numerical_environment'],
        'roles_sha256': reg['datasets'][dataset]['roles_sha256'], 'seed': seed,
        'run_id': f'{arm}__seed_{seed}', 'variant_sha256': digest(variant),
        'phase': spec.get('scope', 'mechanistic_fresh_mechanistic'), 'evidence_status': 'measured'}


def completed(spec, reg, dataset, cfg, base, seed, arm, *, allow_retired=False):
    root = run_root(spec, dataset, seed, arm)
    path = root/'completion.json'
    if not path.exists():
        return None
    record = read_sealed(path)
    if record['binding'] != binding(spec, reg, dataset, cfg, base, seed, arm) or record['status'] != 'complete':
        raise ValueError('Training completion belongs to another mechanistic study experiment')
    retired = None
    retirement_path = root/'bundle_retirement.json'
    intent_path = root/'retirement_intent.json'
    if retirement_path.exists() or intent_path.exists():
        if not allow_retired:
            raise ValueError('Required mechanistic study inference state was retired after its completed dependencies')
        retired = read_sealed(retirement_path if retirement_path.exists() else intent_path)
        if retired['completion_sha256'] != record['sha256'] or retired['registration_sha256'] != reg['sha256']:
            raise ValueError('Bundle retirement differs from original verified completion')
        done = receipt(seed_directory(p.root(spec), dataset, seed), reg)
        if retired['seed_receipt_sha256'] != done['sha256']:
            raise ValueError('Retirement is not bound to this seed export')
        expected_names = {'evaluation_bundle.pt', 'fork_auxiliary.pt'} if arm == 'WARMUP' else {'evaluation_bundle.pt'}
        if set(retired['deleted_files']) != expected_names:
            raise ValueError('Retirement includes an undeclared file')
    for name, expected in record['files'].items():
        if retired and name in retired['deleted_files']:
            if (retired['deleted_files'][name] != expected
                    or retirement_path.exists() and (root/name).exists()
                    or (root/name).exists() and file_hash(regular_path(root/name, root)) != expected):
                raise ValueError('Retired archive differs from its original inventory')
            continue
        if file_hash(regular_path(root/name, root)) != expected:
            raise ValueError('Completed training artifact changed: '+str(root/name))
    return record


def _runtime(base, run, seed):
    runtime = copy.deepcopy(base)
    runtime['project'].update(seed=seed, output_dir=str(run.parent), run_name=run.name)
    init_runtime(runtime, 'mechanistic study '+run.name)
    device = resolve_device(runtime)
    if device.type != 'cuda':
        raise RuntimeError('mechanistic study full training/inference requires CUDA on Vast')
    return runtime, device


def _show_validation(run, labels):
    from diverge.core.metrics import score_records
    rows = read_csv(run/'development_predictions.csv')
    selected = json.loads((run/'selected_development.json').read_text(encoding='utf-8'))
    for view in ('clean', 'stress'):
        score_records([r for r in rows if r['view'] == view], labels, selected['threshold'],
            print_report=True, title='mechanistic study '+run.name+' selected '+view)


def _complete(run, bind, model, selected, records, **extra):
    files = [f for f in run.rglob('*') if f.is_file() and f.name not in
        ('best.pt', 'last.pt', 'completion.json') and f.suffix in ('.json', '.csv', '.pt')]
    result = checkpoint.completion(run, bind, files, stage_records=records,
        state_sha256=state_hash(model.state_dict()),
        qualified_transfer=bool((selected['auxiliary'] or {}).get('qualified_transfer', False)),
        **extra)
    stages.retire_resume_states(run, bind)
    return result


def warmup(spec, reg, dataset, cfg, base, roles, seed):
    run = run_root(spec, dataset, seed, 'WARMUP')
    existing = completed(spec, reg, dataset, cfg, base, seed, 'WARMUP')
    if existing is not None:
        if any(run.rglob('best.pt')) or any(run.rglob('last.pt')):
            stages.retire_resume_states(run, existing['binding'])
        return existing
    started = time.perf_counter()
    runtime, device = _runtime(base, run, seed)
    model = Model(cfg, runtime, p.variants(cfg)['PR']).to(device)
    model.configure_support([sum(r['label'] == c for r in roles['fit'].rows) for c in range(model.classes)])
    opts = stages._aux_optimizers(model, runtime)
    bind = binding(spec, reg, dataset, cfg, base, seed, 'WARMUP')
    stage_spec = {'panel_seed': spec['panel_seed'], 'panel_epoch': 0, 'views': ['clean', 'stress']}
    selected = None; records = {}
    for stage in ('base', 'evidence'):
        for key in ('batch_size', 'eval_batch_size', 'accumulation_steps'):
            runtime['training'][key] = base['training'][key]
        selected, records[stage] = stages.run_stage(model, run/'stages'/stage, stage, bind, cfg,
            runtime, roles, stage_spec, device, opts,
            auxiliary=None if selected is None else selected['auxiliary'])
    stage_root = run/'stages/evidence'
    for name in ('development_predictions.csv', 'selected_development.json'):
        shutil.copyfile(stage_root/name, run/name)
    selection = json.loads((run/'selected_development.json').read_text(encoding='utf-8'))
    runtime['training'].update(selected['resolved_runtime']['training'])
    write_bundle(run, model, selected, selection, cfg, runtime, configuration_base=base)
    load_bundle(run, model, expected_binding=bind, cfg=cfg, base=base)
    # Evidence-stage selection already enables geometry at inference.
    # Pre-joint describes the learned parameter state, not adaptation=False.
    model.configure_stage('evidence')
    from diverge.datasets.roles import role_loader
    actual = capture(model, role_loader(roles['development'], cfg, runtime, spec['panel_seed'], 0,
        views=['clean', 'stress']), runtime, device, adapt=True, role='development', threshold=selection['threshold'])
    check = parity(read_csv(run/'development_predictions.csv'), actual, cfg['checks']['parity'],
                   precision=runtime['training']['precision'])
    if check['status'] != 'passed':
        raise ValueError('Common warmup reload parity failed')
    write_immutable(run/'prediction_parity.json', sealed(check))
    checkpoint.save(run/'fork_auxiliary.pt', {'binding': bind,
        'model_state_sha256': state_hash(model.state_dict()),
        'common_state_sha256': state_hash(common_state(model.state_dict())),
        'auxiliary': selected['auxiliary'], 'aux_optimizers': selected['aux_optimizers'], 'rng': selected['rng']})
    _show_validation(run, base['data']['labels'])
    write_immutable(run/'efficiency.json', sealed({'common_warmup_seconds': time.perf_counter()-started,
        'shared_by_final_models': len(spec['arms']), 'includes_checkpoint_and_reload_parity': True}))
    result = _complete(run, bind, model, selected, records, shared_base_evidence=True,
        official_test_used=False, common_state_sha256=state_hash(common_state(model.state_dict())),
        warmup_selection_recipe='PR_geometry_readout_as_in_warmup_selection')
    del model, selected, opts
    gc.collect(); torch.cuda.empty_cache()
    return result


def train_branch(spec, reg, dataset, cfg, base, roles, seed, arm):
    run = run_root(spec, dataset, seed, arm)
    existing = completed(spec, reg, dataset, cfg, base, seed, arm)
    if existing is not None:
        if any(run.rglob('best.pt')) or any(run.rglob('last.pt')):
            stages.retire_resume_states(run, existing['binding'])
        return existing
    if shutil.disk_usage(p.root(spec)).free < spec['execution']['minimum_free_gib']*2**30:
        raise RuntimeError('mechanistic study reached the registered disk reserve; no next branch dispatched')
    parent = run_root(spec, dataset, seed, 'WARMUP')
    origin = completed(spec, reg, dataset, cfg, base, seed, 'WARMUP')
    if origin is None:
        raise ValueError('A completed common warmup is required before every joint fork')
    runtime, device = _runtime(base, run, seed)
    model = Model(cfg, runtime, p.variants(cfg)[arm]).to(device)
    model.configure_support([sum(r['label'] == c for r in roles['fit'].rows) for c in range(model.classes)])
    parent_meta = read_sealed(parent/'evaluation_bundle.json')
    if file_hash(parent/'evaluation_bundle.pt') != parent_meta['bundle_file_sha256']:
        raise ValueError('Common warmup archive changed')
    saved = torch.load(parent/'evaluation_bundle.pt', map_location='cpu', weights_only=False)
    shared_hash = transplant_warmup(model, saved['model'])
    fork = torch.load(parent/'fork_auxiliary.pt', map_location='cpu', weights_only=False)
    if (fork['binding'] != origin['binding'] or fork['model_state_sha256'] != parent_meta['state_sha256']
            or shared_hash != fork['common_state_sha256'] or state_hash(saved['model']) != parent_meta['state_sha256']):
        raise ValueError('Common initialization or auxiliary handoff differs')
    del saved
    opts = stages._aux_optimizers(model, runtime)
    for name, opt in opts.items():
        opt.load_state_dict(fork['aux_optimizers'][name])
    restore_rng(fork['rng'])
    write_immutable(run/'warmup_origin.json', sealed({'registration_sha256': reg['sha256'],
        'warmup_completion_sha256': origin['sha256'], 'warmup_bundle_sha256': parent_meta['sha256'],
        'common_state_sha256': shared_hash, 'child_variant': model.variant,
        'recipe_buffer_preserved': True, 'control_head_initialized_separately': model.control is not None}))
    plan_path = parent/'joint_batch_plan.json'
    pair = json.loads(plan_path.read_text(encoding='utf-8')) if plan_path.exists() else None
    if arm != 'PR' and pair is None:
        raise ValueError('PR must establish the common joint batch/accumulation plan first')
    bind = binding(spec, reg, dataset, cfg, base, seed, arm)
    stage_spec = {'panel_seed': spec['panel_seed'], 'panel_epoch': 0, 'views': ['clean', 'stress']}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    selected, stage = stages.run_stage(model, run/'stages/joint', 'joint', bind, cfg, runtime,
        roles, stage_spec, device, opts, auxiliary=fork['auxiliary'], paired_plan=pair,
        reference_t0=parent_meta['threshold'])
    write_immutable(plan_path, selected['resolved_runtime'])
    runtime['training'].update(selected['resolved_runtime']['training'])
    stages.finalize(run, run/'stages/joint', model, selected, bind, cfg, base, runtime,
        roles, stage_spec, device)
    _show_validation(run, base['data']['labels'])
    write_immutable(run/'efficiency.json', sealed({'joint_and_bundle_seconds': time.perf_counter()-started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(device),
        'parameters': sum(v.numel() for v in model.parameters()),
        'capacity_matched': False, 'same_common_warmup': True,
        'matched_batch_plan_sha256': digest(selected['resolved_runtime'])}))
    result = _complete(run, bind, model, selected, {'joint': stage}, shared_warmup_completion_sha256=origin['sha256'],
        common_state_sha256=shared_hash, registered_joint_schedule_and_loss=True,
        shared_warmup_selection_recipe='PR', independently_selected_V2_warmup_claimed=False, official_test_used=False)
    del model, selected, opts, fork
    gc.collect(); torch.cuda.empty_cache()
    return result


def qualify(meta, arm, *, native_only=False):
    aux = meta.get('auxiliary') or {}
    classes = aux.get('local_class', [])
    class_ok = len(classes) == 2 and all(r.get('qualified') is True for r in classes)
    # E/G is an explicit geometry plug-in, so EVIDENCE_ONLY must also supply
    # qualified trained CAR/utility state, even though its native readout does not use it.
    transfer_required = arm != 'SCALAR' and not (native_only and arm == 'EVIDENCE_ONLY')
    if not class_ok or transfer_required and aux.get('qualified_transfer') is not True:
        raise ValueError('Unqualified active auxiliary state; native fallback is not the locked mechanistic study method: '+arm)
    return {'local_class_qualified': class_ok, 'transfer_required': transfer_required,
        'qualified_transfer': aux.get('qualified_transfer') is True}


@contextmanager
def loaded(spec, reg, dataset, cfg, base, seed, arm, folder, *, native_only=False):
    complete = completed(spec, reg, dataset, cfg, base, seed, arm)
    if complete is None:
        raise ValueError('mechanistic study model is not trained: '+arm)
    run = run_root(spec, dataset, seed, arm)
    meta = read_sealed(run/'evaluation_bundle.json')
    runtime = copy.deepcopy(base)
    runtime['training'].update(precision=meta['precision'], eval_batch_size=meta['eval_batch_size'])
    runtime['project'].update(seed=seed, output_dir=str(folder/'runtime'), run_name=arm)
    init_runtime(runtime, 'mechanistic study EVALUATE '+arm)
    device = resolve_device(runtime)
    if device.type != 'cuda':
        raise RuntimeError('Full mechanistic study inference requires CUDA on Vast')
    model = Model(cfg, runtime, p.variants(cfg)[arm]).to(device)
    load_bundle(run, model, expected_binding=complete['binding'], cfg=cfg, base=base)
    qualify(meta, arm, native_only=native_only)
    before = state_hash(model.state_dict())
    try:
        yield model, runtime, device, meta
    finally:
        if state_hash(model.state_dict()) != before:
            raise ValueError('mechanistic study inference/frozen head fitting changed the native model state')
        del model
        gc.collect(); torch.cuda.empty_cache()


def retire_seed(spec, reg, dataset, cfg, base, seed, proof):
    """Only after a complete verified results-only seed report and export."""
    if not proof.get('all_seed_jobs_complete') or not proof.get('results_only_export_verified'):
        raise ValueError('Every dependent inference, reference and export must finish before retirement')
    deleted = []
    for arm in ['WARMUP', *spec['arms']]:
        if arm == 'PR' and spec['retention']['preserve_pr_bundles']:
            continue
        run = run_root(spec, dataset, seed, arm)
        if (run/'bundle_retirement.json').exists():
            completed(spec, reg, dataset, cfg, base, seed, arm, allow_retired=True)
            continue
        partial_retirement = (run/'retirement_intent.json').exists()
        complete = completed(spec, reg, dataset, cfg, base, seed, arm, allow_retired=partial_retirement)
        names = ['evaluation_bundle.pt']+(['fork_auxiliary.pt'] if arm == 'WARMUP' else [])
        inventory = {}
        for name in names:
            expected = complete['files'].get(name)
            target = regular_path(run/name, run, exists=not partial_retirement)
            if expected is None or target.exists() and file_hash(target) != expected:
                raise ValueError('Only the verified inference/auxiliary archive can be retired')
            inventory[name] = expected
        # Intent is sealed before unlink; a crash can resume retirement safely.
        intent = sealed({'registration_sha256': reg['sha256'], 'completion_sha256': complete['sha256'],
            'seed_receipt_sha256': proof['sha256'], 'deleted_files': inventory, 'reason': 'all registered seed dependencies exported'})
        write_immutable(run/'retirement_intent.json', intent)
        for name in inventory:
            (run/name).unlink(missing_ok=True)
            deleted.append(str(run/name))
        write_immutable(run/'bundle_retirement.json', intent)
    return deleted
