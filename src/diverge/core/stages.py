"""Shared warmup and paired joint forks using the unchanged DIVERGE numerical kernels."""

import copy


import hashlib

import json

import math

import random

import time

from pathlib import Path

import numpy as np

import torch

from diverge.core.schedule import _scheduler, _grad_scaler


from diverge.execution import progress

from diverge.core import checkpoint

from diverge.core.optimization import _optimizer, _aux_optimizers, _train_epoch, UpdateBudget

from diverge.core.auxiliary import refit

from diverge.core.batching import resolve as resolve_batches

from diverge.datasets.roles import role_loader, sample_seed

from diverge.core.metrics import choose_threshold, score_records

from diverge.core.canonical import (
    capture,
    write_bundle,
    load_bundle,
    parity,
    state_hash,
    input_hashes,
    tensor_hash,
)

from diverge.records import sealed, read_sealed, digest, file_hash, write_json, write_immutable
from diverge.core.provenance import write_csv, read_csv


def representation_hash(model):
    return state_hash(model.encoders.state_dict())


def structure_hash(value):
    if isinstance(value, torch.Tensor):
        return tensor_hash(value)
    if isinstance(value, dict):
        return digest({str(k): structure_hash(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return digest([structure_hash(x) for x in value])
    return digest(value)

class ObservedLoader:
    """Record actual input ordering, without caching images or modifying RNG."""
    def __init__(self, loader):
        self.loader = loader; self.chain = hashlib.sha256(); self.samples = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            self.chain.update(json.dumps({'batch_size': len(batch['id'])}, separators=(',', ':')).encode())
            for identity, view, value in zip(batch['id'], batch['view'], input_hashes(batch)):
                self.chain.update(json.dumps([identity, view, value], separators=(',', ':')).encode())
                self.samples += 1
            yield batch

    def evidence(self):
        return {'ordered_inputs_sha256': self.chain.hexdigest(), 'samples': self.samples}

def paired_rng(seed, epoch, stage='joint'):
    value = sample_seed(seed, epoch, stage, 'pts1_fit_rng', 'all') % (2**63-1)
    random.seed(value); np.random.seed(value % 2**32); torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)

def selection(model, roles, cfg, runtime, spec, device):
    records = capture(model, role_loader(roles['development'], cfg, runtime,
        spec['panel_seed'], spec['panel_epoch'], views=spec['views']), runtime, device,
        adapt=model.stage != 'base', role='development')
    threshold, _ = choose_threshold(records, runtime['training']['threshold'], runtime)
    metrics = {}
    for view in spec['views']:
        selected = [r for r in records if r['view'] == view]
        metrics[view] = score_records(selected, runtime['data']['labels'], threshold)[0]
    for row in records:
        row.update(threshold=threshold, prediction=int(row['prob_1'] >= threshold))
    scores = [v['macro_f1'] for v in metrics.values()]
    return records, threshold, {'mean_macro_f1': float(np.mean(scores)),
        'worst_view_macro_f1': min(scores), 'views': metrics}

def run_stage(model, stage_root, stage, bind, cfg, runtime, roles, spec, device,
              aux_opts, *, auxiliary=None, paired_plan=None, budget=None, reference_t0=None):
    """Epoch-boundary resume; only curriculum orchestration differs from DIVERGE."""
    stage_root = Path(stage_root); stage_root.mkdir(parents=True, exist_ok=True)
    marker = stage_root/'stage_completion.json'; last = stage_root/'last.pt'
    if marker.exists():
        record = read_sealed(marker)
        if record['binding'] != bind or file_hash(stage_root/'best.pt') != record['checkpoint_sha256']:
            raise ValueError('Stage handoff identity/checkpoint differs')
        saved = checkpoint.load(stage_root/'best.pt', model, bind)
        for name, optimizer in aux_opts.items():
            optimizer.load_state_dict(saved['aux_optimizers'][name])
        runtime['training'].update(saved['resolved_runtime']['training'])
        return saved, record
    model.configure_stage(stage)
    if stage == 'joint' and reference_t0 is None:
        raise ValueError('Joint diagnostics require the locked warm-up threshold')
    budget = budget or UpdateBudget(clip=runtime['training']['max_grad_norm'])
    inspection = checkpoint.inspect(last, bind) if last.exists() else None
    if inspection:
        resolved = inspection['resolved_runtime']
        if paired_plan is not None and resolved != paired_plan:
            raise ValueError('Resumed joint batch plan differs from the paired reference')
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
    if stage == 'joint' and paired_plan is None:
        write_immutable(stage_root.parent/'joint_batch_plan.json', resolved)
    optimizer = _optimizer(model, runtime, stage)
    n_updates = math.ceil(len(roles['fit'])/(runtime['training']['batch_size']*runtime['training']['accumulation_steps']))
    scheduler = _scheduler(optimizer, runtime, n_updates*cfg['training']['stages'][stage]['epochs'])
    scaler = _grad_scaler(runtime['training']['precision'], device)
    initial = {'state_sha256': state_hash(model.state_dict()), 'representation_sha256': representation_hash(model),
        'aux_optimizer_sha256': structure_hash({k: v.state_dict() for k, v in aux_opts.items()}),
        'main_optimizer_entries': len(optimizer.state),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'trainable_encoder_projector_parameters': sum(p.numel() for p in model.encoders.parameters() if p.requires_grad),
        'fresh_main_optimizer_and_scheduler': True, 'same_dropout_masks_claimed': False}
    start = 0; history = []; early = {'best': None, 'patience_anchor': None, 'bad_epochs': 0, 'best_epoch': None}
    if inspection:
        saved = checkpoint.load(last, model, bind, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, aux_optimizers=aux_opts, resume=True, payload=inspection)
        if saved['stage'] != stage:
            raise ValueError('Resume stage differs')
        start = saved['epoch']; history = saved['history']; early = saved['early_stopping']
        auxiliary = saved['auxiliary']; initial = saved['stage_initial']
        budget.total = saved['optimizer_updates']['total']; budget.by_role = dict(saved['optimizer_updates']['by_role'])
    write_immutable(stage_root/'initial_state.json', initial)
    stopping = runtime['training']['early_stopping']
    counts = np.array([sum(r['label'] == c for r in roles['fit'].rows) for c in range(model.classes)])
    configured = runtime['training']['class_weights']; weights = None
    if configured == 'auto':
        weights = torch.tensor(counts.sum()/(counts*len(counts)), device=device, dtype=torch.float32)
    elif isinstance(configured, list):
        weights = torch.tensor(configured, device=device, dtype=torch.float32)
    stopped = stopping['enabled'] and early['bad_epochs'] >= stopping['patience']
    for epoch in ([] if stopped else range(start, cfg['training']['stages'][stage]['epochs'])):
        started = time.perf_counter(); model.configure_stage(stage)
        paired_rng(bind['seed'], epoch+1, stage)
        loader = ObservedLoader(role_loader(roles['fit'], cfg, runtime, bind['seed'], epoch+1,
                                           training=True, teacher=True))
        trained = _train_epoch(model, loader, runtime, device, optimizer, scheduler, scaler,
                               weights, stage, epoch+1, budget)
        if stage != 'base':
            auxiliary = refit(model, roles, cfg, runtime, bind['seed'], epoch+1, device, aux_opts, budget)
        records, threshold, score = selection(model, roles, cfg, runtime, spec, device)
        fixed = None
        if stage == 'joint':
            fixed_rows = [{**r, 'threshold': reference_t0,
                'prediction': int(r['prob_1'] >= reference_t0)} for r in records]
            write_csv(stage_root/f'panel_epoch_{epoch+1}.csv', fixed_rows)
            parts = []
            for view in spec['views']:
                selected_rows = [r for r in records if r['view'] == view]
                base_rows = [{**r, 'prob_0': r['base_prob_0'], 'prob_1': r['base_prob_1']} for r in selected_rows]
                q = score_records(base_rows, runtime['data']['labels'], reference_t0)[0]['macro_f1']
                f = score_records(selected_rows, runtime['data']['labels'], reference_t0)[0]['macro_f1']
                parts.append({'view': view, 'Q': q, 'F': f, 'G': f-q})
            fixed = {'threshold': reference_t0, 'views': parts,
                **{key: float(np.mean([p[key] for p in parts])) for key in ['Q', 'F', 'G']}}
        strict = early['best'] is None or score['mean_macro_f1'] > early['best']
        if strict:
            early.update(best=score['mean_macro_f1'], best_epoch=epoch+1)
        if early['patience_anchor'] is None or score['mean_macro_f1'] > early['patience_anchor']+stopping['min_delta']:
            early.update(patience_anchor=score['mean_macro_f1'], bad_epochs=0)
        else:
            early['bad_epochs'] += 1
        history.append({'epoch': epoch+1, 'stage': stage, **trained, **score,
            'threshold': threshold, 'exposure': loader.evidence(),
            'elapsed_seconds': time.perf_counter()-started,
            'warmup_threshold_diagnostics': fixed,
            'representation_sha256': representation_hash(model),
            'auxiliary_snapshot_sha256': auxiliary['main_snapshot_sha256'] if auxiliary else None})
        payload = checkpoint.state(model, optimizer, scheduler, scaler, aux_opts, binding=bind,
            stage=stage, epoch=epoch+1, history=history, early=early, threshold=threshold,
            auxiliary=auxiliary, updates={'total': budget.total, 'by_role': budget.by_role})
        payload.update(resolved_runtime=resolved, stage_initial=initial)
        checkpoint.save(last, payload)
        if strict:
            checkpoint.save(stage_root/'best.pt', payload)
            write_csv(stage_root/'development_predictions.csv', records)
            write_json(stage_root/'selected_development.json', {'epoch': epoch+1, 'threshold': threshold, 'score': score})
        write_json(stage_root/'history.json', history)
        print(f'DIVERGE {bind["run_id"]} {stage} {epoch+1}/{cfg["training"]["stages"][stage]["epochs"]} '
              f'| selection MF1={score["mean_macro_f1"]:.6f} | best epoch={early["best_epoch"]}', flush=True)
        if stopping['enabled'] and early['bad_epochs'] >= stopping['patience']:
            break
    selected = checkpoint.load(stage_root/'best.pt', model, bind)
    for name, opt in aux_opts.items():
        opt.load_state_dict(selected['aux_optimizers'][name])
    record = sealed({'binding': bind, 'stage': stage, 'completed_epochs': len(history),
        'selected_epoch': selected['epoch'], 'checkpoint_sha256': file_hash(stage_root/'best.pt'),
        'optimizer_updates': {'total': budget.total, 'by_role': dict(budget.by_role)},
        'initial': initial, 'resolved_runtime_sha256': digest(resolved),
        'history_sha256': file_hash(stage_root/'history.json')})
    write_immutable(marker, record)
    return selected, record

def finalize(root, stage_root, model, payload, bind, cfg, base, runtime, roles, spec, device):
    for name in ['development_predictions.csv', 'selected_development.json']:
        (root/name).write_bytes((stage_root/name).read_bytes()) if root != stage_root else None
    selected = json.loads((root/'selected_development.json').read_text(encoding='utf-8'))
    write_bundle(root, model, payload, selected, cfg, runtime, configuration_base=base)
    load_bundle(root, model, expected_binding=bind, cfg=cfg, base=base)
    rows, _, _ = selection(model, roles, cfg, runtime, spec, device)
    # Parity is at the selected threshold, rather than a newly optimized one.
    for row in rows:
        row.update(threshold=selected['threshold'], prediction=int(row['prob_1'] >= selected['threshold']))
    check = parity(read_csv(root/'development_predictions.csv'), rows, cfg['checks']['parity'],
                   precision=runtime['training']['precision'])
    if check['status'] != 'passed':
        raise ValueError('PTS assembled bundle reload prediction parity failed')
    write_json(root/'prediction_parity.json', sealed(check))
    return check

def retire_resume_states(root, bind):
    completed = checkpoint.verified_completion(root, bind)
    if completed is None:
        raise ValueError('Never retire an incomplete snapshot')
    required = {'evaluation_bundle.pt', 'evaluation_bundle.json', 'prediction_parity.json'}
    if not required.issubset(completed['files']):
        raise ValueError('Retirement requires a verified assembled inference bundle and replay proof')
    metadata = read_sealed(root/'evaluation_bundle.json')
    if (metadata['binding'] != bind or file_hash(root/'evaluation_bundle.pt') != metadata['bundle_file_sha256']
            or read_sealed(root/'prediction_parity.json')['status'] != 'passed'):
        raise ValueError('Assembled snapshot/parity is not qualified for retirement')
    candidates = sorted(root.rglob('best.pt'))+sorted(root.rglob('last.pt'))
    records = []
    for path in candidates:
        resolved = path.resolve()
        if not resolved.is_relative_to(root.resolve()) or path.is_symlink():
            raise ValueError('Checkpoint retirement target escapes its completed run')
        records.append({'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                        'sha256': file_hash(path)})
        path.unlink()
    if records:
        write_immutable(root/'retention'/('retired_'+digest(records)+'.json'), sealed({
            'binding': bind, 'completion_sha256': completed['sha256'], 'deleted': records,
            'inference_bundle_preserved': True, 'fork_auxiliary_state_preserved': True}))
