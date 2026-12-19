"""Sequential fresh training with unchanged V2 losses, stages and auxiliary fits."""
from __future__ import annotations
import copy
import gc
import json
import math
from pathlib import Path
import shutil
import time
from contextlib import contextmanager

import numpy as np
import torch
from bmrga.engine.runner import _scheduler, _grad_scaler
from bmrga.utils.runtime import init_runtime, resolve_device, progress
from diverge_v2 import checkpoint
from diverge_v2.training import _optimizer, _aux_optimizers, _train_epoch, UpdateBudget
from diverge_v2.auxiliary import refit
from diverge_v2.batching import resolve as resolve_batches
from diverge_v2.data import role_loader
from diverge_v2.metrics import choose_threshold, score_records
from diverge_v2.canonical import capture, write_bundle, load_bundle, parity, state_hash
from diverge_v2.provenance import (sealed, read_sealed, digest, file_hash, write_json,
    write_immutable, write_csv, read_csv, verify_files)
from diverge_pts1.model import PilotModel
from diverge_pts1.training import ObservedLoader, paired_rng, retire_resume_states
from . import protocol as p
from . import data


def run_root(spec, item): return p.output(spec)/'runs'/item['run_id']


def binding(values, item):
    spec, cfg, base, variants, reg = values
    return {'mechanism': 'diverge_v2', 'source_scope': 'training',
        'numerical_sha256': reg['source']['parent_training_sha256'],
        'meme_registration_sha256': reg['sha256'], 'config_sha256': reg['config_sha256'],
        'roles_sha256': reg['roles_sha256'], 'numerical_environment': reg['numerical_environment'],
        'run_id': item['run_id'], 'variant_sha256': digest(item['variant']), 'seed': item['seed'],
        'phase': spec['protocol_id'], 'evidence_status': 'measured'}


def verify_run(values, item, *, require_bundle=False):
    run = run_root(values[0], item); path = run/'completion.json'
    if not path.exists(): return None
    record = read_sealed(path)
    if record['binding'] != binding(values, item) or record['status'] != 'complete':
        raise ValueError('Completed external run identity differs: '+item['run_id'])
    inventory = dict(record['files'])
    if not (run/'evaluation_bundle.pt').exists():
        if require_bundle: raise ValueError('This bundle was already retired; preserved outputs can still be reported')
        proof = read_sealed(run/'retired_bundle.json')
        report = read_sealed(p.output(values[0])/'report/summary.json')
        export = read_sealed(p.output(values[0])/'export.json')
        if (item['arm'] == 'PR' or proof['completion_sha256'] != record['sha256']
                or proof['report_sha256'] != report['sha256'] or export['report_sha256'] != report['sha256']
                or proof['bundle_sha256'] != inventory['evaluation_bundle.pt']):
            raise ValueError('Missing bundle lacks an exact completed-export retirement receipt')
        inventory.pop('evaluation_bundle.pt')
    verify_files(run, inventory)
    return record


def selection_score(records, threshold, spec, base, *, print_report=False):
    if not records or {r['role'] for r in records} != {'development'}:
        raise ValueError('Checkpoint selection may only inspect development inputs')
    metrics = {}
    for view in ('clean', 'stress'):
        rows = [r for r in records if r['view'] == view]
        value = score_records(rows, base['data']['labels'], threshold,
            print_report=print_report, title=spec['dataset']+' development '+view)[0]
        value['auroc'] = value['roc_auc']; metrics[view] = value
    scores = [v[spec['selection_metric']] for v in metrics.values()]
    if any(v is None or not math.isfinite(v) for v in scores):
        raise ValueError('Checkpoint selection metric is undefined/nonfinite')
    return {'selection_metric': spec['selection_metric'], 'selection_value': float(np.mean(scores)),
        'worst_view_value': min(scores), 'views': metrics, 'official_test_used': False}


def selection(model, roles, cfg, runtime, spec, device, *, print_report=False):
    rows = capture(model, role_loader(roles['development'], cfg, runtime, 2026, 0,
        views=['clean', 'stress']), runtime, device, adapt=model.stage != 'base', role='development')
    threshold, _ = choose_threshold(rows, runtime['training']['threshold'], runtime)
    for row in rows: row.update(threshold=threshold, prediction=int(row['prob_1'] >= threshold))
    return rows, threshold, selection_score(rows, threshold, spec, runtime, print_report=print_report)


def run_stage(model, stage_root, stage, bind, cfg, runtime, roles, spec, device, aux_opts,
              *, auxiliary=None, paired_plan=None):
    """Epoch-boundary resume; task metric selection is explicit and source bound."""
    stage_root = Path(stage_root); stage_root.mkdir(parents=True, exist_ok=True)
    marker, last = stage_root/'stage_completion.json', stage_root/'last.pt'
    if marker.exists():
        record = read_sealed(marker)
        if record['binding'] != bind or file_hash(stage_root/'best.pt') != record['checkpoint_sha256']:
            raise ValueError('Selected stage handoff differs')
        saved = checkpoint.load(stage_root/'best.pt', model, bind)
        for name, opt in aux_opts.items(): opt.load_state_dict(saved['aux_optimizers'][name])
        runtime['training'].update(saved['resolved_runtime']['training'])
        if paired_plan is not None and saved['resolved_runtime'] != paired_plan:
            raise ValueError('Completed control batch plan differs from PR')
        return saved, record
    model.configure_stage(stage)
    budget = UpdateBudget(clip=runtime['training']['max_grad_norm'])
    inspection = checkpoint.inspect(last, bind) if last.exists() else None
    if inspection:
        resolved = inspection['resolved_runtime']
        if paired_plan is not None and resolved != paired_plan:
            raise ValueError('Resumed control batch plan differs from PR')
    elif paired_plan is not None:
        resolved = copy.deepcopy(paired_plan)
    else:
        example = next(iter(role_loader(roles['fit'], cfg, runtime, bind['seed'], 1, training=True, teacher=True)))
        train_plan = resolve_batches(runtime, cfg, model, example, device, training=True)
        eval_plan = resolve_batches(runtime, cfg, model, example, device, training=False)
        resolved = {'training': copy.deepcopy(runtime['training']), 'train_plan': train_plan, 'eval_plan': eval_plan}
        resolved['training'].update(batch_size=train_plan['batch_size'],
            accumulation_steps=train_plan['accumulation_steps'], eval_batch_size=eval_plan['batch_size'])
    runtime['training'].update(resolved['training'])
    write_immutable(stage_root/'resolved_runtime.json', resolved)
    optimizer = _optimizer(model, runtime, stage)
    updates = math.ceil(len(roles['fit'])/(runtime['training']['batch_size']*runtime['training']['accumulation_steps']))
    scheduler = _scheduler(optimizer, runtime, updates*cfg['training']['stages'][stage]['epochs'])
    scaler = _grad_scaler(runtime['training']['precision'], device)
    start = 0; history = []; early = {'best': None, 'patience_anchor': None, 'bad_epochs': 0, 'best_epoch': None}
    if inspection:
        saved = checkpoint.load(last, model, bind, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, aux_optimizers=aux_opts, resume=True, payload=inspection)
        if saved['stage'] != stage: raise ValueError('Resume stage differs')
        start = saved['epoch']; history = saved['history']; early = saved['early_stopping']
        auxiliary = saved['auxiliary']
        budget.total = saved['optimizer_updates']['total']; budget.by_role = dict(saved['optimizer_updates']['by_role'])
    counts = np.array([sum(r['label'] == c for r in roles['fit'].rows) for c in range(model.classes)])
    configured = runtime['training']['class_weights']; weights = None
    if configured == 'auto': weights = torch.tensor(counts.sum()/(counts*len(counts)), device=device, dtype=torch.float32)
    elif isinstance(configured, list): weights = torch.tensor(configured, device=device, dtype=torch.float32)
    stopping = runtime['training']['early_stopping']
    stopped = stopping['enabled'] and early['bad_epochs'] >= stopping['patience']
    for epoch in ([] if stopped else range(start, cfg['training']['stages'][stage]['epochs'])):
        started = time.perf_counter(); model.configure_stage(stage); paired_rng(bind['seed'], epoch+1, stage)
        loader = ObservedLoader(role_loader(roles['fit'], cfg, runtime, bind['seed'], epoch+1, training=True, teacher=True))
        trained = _train_epoch(model, loader, runtime, device, optimizer, scheduler, scaler, weights, stage, epoch+1, budget)
        if stage != 'base': auxiliary = refit(model, roles, cfg, runtime, bind['seed'], epoch+1, device, aux_opts, budget)
        rows, threshold, score = selection(model, roles, cfg, runtime, spec, device, print_report=True)
        value = score['selection_value']; strict = early['best'] is None or value > early['best']
        if strict: early.update(best=value, best_epoch=epoch+1)
        if early['patience_anchor'] is None or value > early['patience_anchor']+stopping['min_delta']:
            early.update(patience_anchor=value, bad_epochs=0)
        else: early['bad_epochs'] += 1
        history.append({'stage': stage, 'epoch': epoch+1, **trained, **score,
            'threshold': threshold, 'exposure': loader.evidence(), 'elapsed_seconds': time.perf_counter()-started})
        payload = checkpoint.state(model, optimizer, scheduler, scaler, aux_opts, binding=bind,
            stage=stage, epoch=epoch+1, history=history, early=early, threshold=threshold,
            auxiliary=auxiliary, updates={'total': budget.total, 'by_role': budget.by_role})
        payload['resolved_runtime'] = resolved
        checkpoint.save(last, payload)
        if strict:
            checkpoint.save(stage_root/'best.pt', payload)
            write_csv(stage_root/'development_predictions.csv', rows)
            write_json(stage_root/'selected_development.json', {'epoch': epoch+1, 'threshold': threshold, 'score': score})
        write_json(stage_root/'history.json', history)
        print(f'EXTERNAL {spec["dataset"]} {bind["run_id"]} {stage} {epoch+1}/{cfg["training"]["stages"][stage]["epochs"]}'
              f' | {spec["selection_metric"]}={value:.6f} | best epoch={early["best_epoch"]}', flush=True)
        if stopping['enabled'] and early['bad_epochs'] >= stopping['patience']: break
    selected = checkpoint.load(stage_root/'best.pt', model, bind)
    for name, opt in aux_opts.items(): opt.load_state_dict(selected['aux_optimizers'][name])
    record = sealed({'binding': bind, 'stage': stage, 'completed_epochs': len(history),
        'selected_epoch': selected['epoch'], 'checkpoint_sha256': file_hash(stage_root/'best.pt'),
        'resolved_runtime_sha256': digest(resolved), 'history_sha256': file_hash(stage_root/'history.json'),
        'optimizer_updates': {'total': budget.total, 'by_role': budget.by_role}})
    write_immutable(marker, record)
    return selected, record


def preflight(path):
    values = p.registered(path); spec, cfg, base, variants, reg = values; root = p.output(spec)
    if not torch.cuda.is_available(): raise RuntimeError('External production requires CUDA on Vast')
    from bmrga.utils.environment import inspect_environment
    from diverge_v2.phase_b_preflight import cached_encoders
    from diverge_v2.phase_b_retention import estimate_storage_layout
    env = inspect_environment(base, probe=True)
    if env['problems']: raise RuntimeError('Resolve package/precision problems: '+str(env['problems']))
    cache = cached_encoders(base)
    native = {a: {k: v for k, v in item.items() if k not in ('recipient', 'direction')} for a, item in variants.items()}
    layout = estimate_storage_layout(cfg, base, {'arms': native})
    if layout['status'] != 'estimated_from_cached_meta_shapes':
        raise RuntimeError('Pinned cached architecture metadata is required for the storage estimate')
    pending = [r for r in reg['runs'] if verify_run(values, r) is None]
    sizes = layout['stage_bytes']; bundle = layout['bundle_bytes']
    # Six stage archives, one atomic replacement, and an atomic inference bundle.
    working = 2*sum(sizes.values())+max(sizes.values())+2*bundle if pending else 0
    retained = sum(layout['per_arm'][r['arm']]['bundle_bytes'] for r in pending)
    reserve = spec['minimum_free_gib']*2**30; reports = 1024**3
    required = working+retained+reserve+reports; free = shutil.disk_usage(root).free
    record = sealed({'registration_sha256': reg['sha256'], 'status': 'passed' if free >= required else 'blocked_storage',
        'free_bytes': free, 'required_free_bytes': required, 'remaining_models': len(pending),
        'working_atomic_bytes': working, 'future_bundle_bytes': retained, 'reserve_bytes': reserve,
        'results_and_export_estimate_bytes': reports, 'environment': env, 'encoder_cache': cache,
        'architecture_layout': layout, 'pretrained_weights_loaded': False, 'official_test_opened': False})
    write_json(root/'preflight.json', record)
    if free < required: raise RuntimeError(f'External needs {required/2**30:.1f} GiB free; available {free/2**30:.1f} GiB. See preflight.json')
    return record


def train(path):
    values = p.registered(path); spec, cfg, base, variants, reg = values; root = p.output(spec)
    pre = read_sealed(root/'preflight.json')
    if pre['registration_sha256'] != reg['sha256'] or pre['status'] != 'passed':
        raise ValueError('Current CUDA/cache/storage preflight required')
    data.validate_prepared(spec, cfg, base, reg, images=True)
    roles, _ = data.roles(spec, cfg, base, processors=True); results = []
    for number, item in enumerate(progress(reg['runs'], base, desc=spec['dataset']+': 15 sequential models', unit='model'), 1):
        run = run_root(spec, item); bind = binding(values, item)
        complete = verify_run(values, item)
        if complete is not None:
            if (run/'evaluation_bundle.pt').exists(): retire_resume_states(run, bind)
            results.append({'run_id': item['run_id'], 'status': 'verified_existing'}); continue
        if shutil.disk_usage(root).free < spec['minimum_free_gib']*2**30+pre['working_atomic_bytes']:
            raise RuntimeError('Insufficient atomic working space plus reserve before the next model')
        print(f'External model {number}/15: {item["run_id"]}', flush=True)
        runtime = copy.deepcopy(base)
        runtime['project'].update(seed=item['seed'], output_dir=str(run.parent), run_name=run.name)
        init_runtime(runtime, 'MEME EXTERNAL '+item['run_id']); device = resolve_device(runtime)
        if device.type != 'cuda': raise RuntimeError('No CPU fallback for external production')
        model = PilotModel(cfg, runtime, item['variant']).to(device)
        model.configure_support([sum(r['label'] == c for r in roles['fit'].rows) for c in range(model.classes)])
        opts = _aux_optimizers(model, runtime); auxiliary = None; stages = {}; started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        for stage in ('base', 'evidence', 'joint'):
            for key in ('batch_size', 'eval_batch_size', 'accumulation_steps'): runtime['training'][key] = base['training'][key]
            pair = None
            if item['arm'] != 'PR':
                reference = next(r for r in reg['runs'] if r['arm'] == 'PR' and r['seed'] == item['seed'])
                reference_complete = verify_run(values, reference)
                if reference_complete is None: raise ValueError('Same-seed PR must complete before its controls')
                plan_path = run_root(spec, reference)/'stages'/stage/'resolved_runtime.json'
                pair = json.loads(plan_path.read_text(encoding='utf8'))
            selected, stages[stage] = run_stage(model, run/'stages'/stage, stage, bind, cfg,
                runtime, roles, spec, device, opts, auxiliary=auxiliary, paired_plan=pair)
            auxiliary = selected['auxiliary']
        for name in ('development_predictions.csv', 'selected_development.json'):
            (run/name).write_bytes((run/'stages/joint'/name).read_bytes())
        chosen = json.loads((run/'selected_development.json').read_text(encoding='utf8'))
        write_bundle(run, model, selected, chosen, cfg, runtime, configuration_base=base)
        load_bundle(run, model, expected_binding=bind, cfg=cfg, base=base)
        actual, _, _ = selection(model, roles, cfg, runtime, spec, device)
        for row in actual: row.update(threshold=chosen['threshold'], prediction=int(row['prob_1'] >= chosen['threshold']))
        proof = parity(read_csv(run/'development_predictions.csv'), actual, cfg['phase_b']['parity'],
                       precision=runtime['training']['precision'])
        if proof['status'] != 'passed': raise ValueError('Final assembled bundle prediction parity failed')
        write_json(run/'prediction_parity.json', sealed(proof))
        write_json(run/'efficiency.json', {'seconds': time.perf_counter()-started,
            'peak_cuda_bytes': torch.cuda.max_memory_allocated(device),
            'parameters': sum(v.numel() for v in model.parameters()),
            'capacity_matched': False, 'same_optimizer_update_count_claimed': False})
        files = [f for f in run.rglob('*') if f.is_file() and f.name not in ('best.pt', 'last.pt', 'completion.json')
                 and f.suffix in ('.json', '.csv', '.pt')]
        checkpoint.completion(run, bind, files, stage_records=stages, state_sha256=state_hash(model.state_dict()),
            qualified_transfer=bool(auxiliary['qualified_transfer']), fresh_target_benchmark_training=True,
            selection_metric=spec['selection_metric'], selection_split=spec['selection_split'], official_test_used=False)
        retire_resume_states(run, bind)
        results.append({'run_id': item['run_id'], 'status': 'native_bundle_verified_best_and_last_deleted'})
        del model, opts, selected; gc.collect(); torch.cuda.empty_cache()
    return {'models': len(results), 'runs': results, 'official_test_opened': False}


def verify_training(path):
    values = p.registered(path); spec, reg = values[0], values[-1]; results = []
    for item in reg['runs']:
        complete = verify_run(values, item)
        if complete is None: raise ValueError('Unfinished model: '+item['run_id'])
        run = run_root(spec, item); meta = read_sealed(run/'evaluation_bundle.json')
        classes = (meta.get('auxiliary') or {}).get('local_class', [])
        if len(classes) != 2 or not all(r.get('qualified') is True for r in classes):
            raise ValueError('Active local-class calibration unqualified: '+item['run_id'])
        if item['arm'] != 'EVIDENCE_ONLY' and complete['qualified_transfer'] is not True:
            raise ValueError('Directed CAR/utility transfer unqualified; a fallback is not the locked method: '+item['run_id'])
        if (read_sealed(run/'prediction_parity.json')['status'] != 'passed'
                or meta['binding'] != complete['binding'] or meta['state_sha256'] != complete['state_sha256']):
            raise ValueError('Bundle/strict reload qualification failed')
        results.append({'run_id': item['run_id'], 'completion_sha256': complete['sha256']})
    value = sealed({'registration_sha256': reg['sha256'], 'models': results,
        'all_15_training_bundles_qualified': True, 'official_test_opened': False})
    write_immutable(p.output(spec)/'training_verification.json', value)
    return value


@contextmanager
def loaded(values, item, folder):
    spec, cfg, base, variants, reg = values
    complete = verify_run(values, item, require_bundle=True)
    if complete is None: raise ValueError('Training incomplete')
    run = run_root(spec, item); meta = read_sealed(run/'evaluation_bundle.json')
    runtime = copy.deepcopy(base)
    runtime['training'].update(eval_batch_size=meta['eval_batch_size'], precision=meta['precision'])
    runtime['project'].update(seed=item['seed'], output_dir=str(folder/'runtime'), run_name=item['run_id'])
    init_runtime(runtime, 'MEME EXTERNAL EVALUATE '+item['run_id']); device = resolve_device(runtime)
    if device.type != 'cuda': raise RuntimeError('Production evaluation requires CUDA')
    model = PilotModel(cfg, runtime, item['variant']).to(device)
    load_bundle(run, model, expected_binding=binding(values, item), cfg=cfg, base=base)
    try: yield model, runtime, device, meta
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()
