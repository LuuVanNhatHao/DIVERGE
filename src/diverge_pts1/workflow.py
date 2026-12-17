"""Cache-only GPU/storage checks and guarded development-only execution."""
import copy
import os
import shutil
from diverge_v2.provenance import root_of, read_sealed, sealed, write_json, digest
from .protocol import registered, remote_only


def preflight(path):
    remote_only(); spec, cfg, base, variant, reg = registered(path)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = base['training']['cublas_workspace_config']
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('PTS-1 training requires CUDA on Vast')
    from bmrga.utils.environment import inspect_environment
    from diverge_v2.phase_b_preflight import cached_encoders
    from diverge_v2.phase_b_retention import estimate_storage_layout
    environment = inspect_environment(base, probe=True)
    if environment['problems']:
        raise RuntimeError('Resolve environment problems: '+str(environment['problems']))
    cache = cached_encoders(base)
    native = {k: v for k, v in variant.items() if k not in ('recipient', 'direction')}
    layout = estimate_storage_layout(cfg, base, {'arms': {'D8': native}})
    bundle = layout.get('bundle_bytes', 2*1024**3)
    sizes = layout.get('stage_bytes', {s: 5*1024**3 for s in ('base', 'evidence', 'joint')})
    # J0 is assembled and compacted before J1/J2. Include atomic-write headroom.
    working = max(3*sizes['base'], 2*sizes['base']+3*sizes['evidence'], 3*sizes['joint'])
    reserve = max(24, cfg['execution']['minimum_free_gib'])*1024**3
    needed = int(working+6*bundle+reserve+1024**3)
    root = root_of(cfg); root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    value = sealed({'kind': 'pts1_gpu_storage_preflight', 'registration_sha256': reg['sha256'],
        'status': 'passed' if free >= needed else 'blocked_storage', 'environment': environment,
        'encoder_cache': cache, 'storage': {'free_bytes': free, 'required_free_bytes': needed,
            'working_set_with_atomic_reserve_bytes': working, 'six_inference_bundles_bytes': 6*bundle,
            'reserve_bytes': reserve, 'layout': layout}, 'official_test_opened': False,
        'pretrained_model_forward_executed': False})
    write_json(root/'preflight.json', value)
    if value['status'] != 'passed':
        raise RuntimeError(f'PTS-1 needs {needed/1024**3:.1f} GiB free, available {free/1024**3:.1f} GiB; see preflight.json')
    return value


def require_preflight(spec, cfg, base, reg):
    record = read_sealed(root_of(cfg)/'preflight.json')
    if record['registration_sha256'] != reg['sha256'] or record['status'] != 'passed':
        raise ValueError('A passing GPU/storage preflight for this exact registry is required')
    return record


def paired_integrity(cfg, base, reg):
    from .training import binding
    from diverge_v2 import checkpoint
    from .protocol import SEEDS, BRANCHES
    root = root_of(cfg); output = []
    for seed in SEEDS:
        completed = {}
        for arm in BRANCHES:
            run = root/'runs'/f'{arm}__seed_{seed}'
            row = checkpoint.verified_completion(run, binding(reg, cfg, base, arm, seed))
            if row is None:
                raise ValueError('All six snapshots must be complete before any audit scoring')
            if read_sealed(run/'prediction_parity.json')['status'] != 'passed':
                raise ValueError('Bundle replay parity is required')
            completed[arm] = row
        initial = {a: completed[a]['stage_records']['joint']['initial'] for a in ['J1', 'J2']}
        for name in ['state_sha256', 'representation_sha256', 'aux_optimizer_sha256']:
            if initial['J1'][name] != initial['J2'][name]:
                raise ValueError('Paired joint starts differ: '+name)
        if initial['J1']['state_sha256'] != completed['J0']['state_sha256']:
            raise ValueError('Joint fork is not the exact assembled J0 snapshot')
        if any(initial[a]['main_optimizer_entries'] != 0 for a in initial):
            raise ValueError('Main joint optimizer must restart identically with empty state')
        if initial['J2']['trainable_encoder_projector_parameters'] != 0:
            raise ValueError('J2 representation was not fully frozen')
        if initial['J1']['trainable_encoder_projector_parameters'] <= 0:
            raise ValueError('J1 must preserve trainable original representation')
        if completed['J2']['representation_sha256'] != completed['J0']['representation_sha256']:
            raise ValueError('J2 representation parameters/buffers changed')
        plans = [completed[a]['stage_records']['joint']['resolved_runtime_sha256'] for a in ['J1', 'J2']]
        import json
        actual_plan = json.loads((root/'runs'/f'J0__seed_{seed}'/'joint_batch_plan.json').read_text(encoding='utf-8'))
        if plans[0] != plans[1] or plans[0] != digest(actual_plan):
            raise ValueError('J1/J2 batch, accumulation or precision plans differ')
        histories = {}
        for arm in ['J1', 'J2']:
            histories[arm] = json.loads((root/'runs'/f'{arm}__seed_{seed}'/'stages/joint/history.json').read_text(encoding='utf-8'))
        common = min(len(v) for v in histories.values())
        if common < 1:
            raise ValueError('Paired continuations have no completed common epoch')
        for i in range(common):
            a, b = histories['J1'][i], histories['J2'][i]
            if a['exposure'] != b['exposure'] or a['optimizer_updates'] != b['optimizer_updates']:
                raise ValueError('Paired joint minibatch inputs or main updates differ')
        output.append({'seed': seed, 'common_epochs': common,
            'J1_completed_epochs': len(histories['J1']), 'J2_completed_epochs': len(histories['J2']),
            'full_exposure_equal': len(histories['J1']) == len(histories['J2']),
            'common_epoch_inputs_and_updates_equal': True, 'same_initial_main_and_auxiliary_state': True,
            'frozen_representation_verified': True,
            'early_stopping_may_change_total_exposure': True})
    return output
