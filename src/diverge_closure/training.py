"""B: five registered models, authentic PR reuse, unchanged J1 stage kernels."""
import copy
import gc
import json
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
import torch
from bmrga.utils.runtime import init_runtime, resolve_device, progress
from diverge_v2 import checkpoint
from diverge_v2.canonical import load_bundle, state_hash
from diverge_v2.provenance import (root_of, read_sealed, write_json, write_immutable,
    sealed, digest, file_hash, config_identity, verify_files)
from diverge_pts1 import training as stages
from diverge_pts1.data import prepare as prepare_roles
from .model import ClosureModel
from . import protocol as p


def binding(reg, cfg, base, item):
    return {'mechanism': 'diverge_v2', 'source_scope': 'training',
        'numerical_sha256': reg['source']['pts1_source']['parent_training_sha256'],
        'config_sha256': config_identity(cfg, base), 'numerical_environment': reg['numerical_environment'],
        'ab_registration_sha256': reg['sha256'], 'roles_sha256': reg['roles_sha256'],
        'run_id': item['run_id'], 'seed': item['seed'], 'phase': 'geometry_value_development',
        'variant_sha256': digest(item['variant']), 'evidence_status': 'measured'}


def location(values, item):
    spec, cfg, base, native, pspec, pcfg, pbase, preg, audit, reg = values
    if item['origin'] == 'verified_pts1_J1':
        return root_of(pcfg)/'runs'/f'J1__seed_{item["seed"]}', pcfg, pbase, stages.binding(preg, pcfg, pbase, 'J1', item['seed'])
    return root_of(cfg)/'runs'/item['run_id'], cfg, base, binding(reg, cfg, base, item)


def verify_run(values, item):
    run, cfg, base, bound = location(values, item)
    complete = checkpoint.verified_completion(run, bound)
    if complete is None: raise ValueError('Missing completed B run: '+item['run_id'])
    if item['origin'] == 'verified_pts1_J1' and complete['sha256'] != item['source_completion_sha256']:
        raise ValueError('Authenticated PR reuse source differs')
    return complete


def preflight(path):
    values = p.registered(path); spec, cfg, base, native = values[:4]; reg = values[-1]
    if not torch.cuda.is_available(): raise RuntimeError('B requires CUDA on Vast')
    from bmrga.utils.environment import inspect_environment
    from diverge_v2.phase_b_preflight import cached_encoders
    from diverge_v2.phase_b_retention import estimate_storage_layout
    environment = inspect_environment(base, probe=True)
    if environment['problems']: raise RuntimeError('Resolve environment problems: '+str(environment['problems']))
    cache = cached_encoders(base)
    variants = {k: {a: b for a, b in v.items() if a not in ('recipient', 'direction')}
                for k, v in p.variants(native).items()}
    layout = estimate_storage_layout(cfg, base, {'arms': variants})
    sizes = layout.get('stage_bytes', {s: 5*1024**3 for s in ['base', 'evidence', 'joint']})
    pending = [r for r in reg['runs'] if r['origin'] == 'fresh' and
               not (root_of(cfg)/'runs'/r['run_id']/'completion.json').exists()]
    working = max(3*sizes['base'], 2*sizes['base']+3*sizes['evidence'],
                  2*sizes['base']+2*sizes['evidence']+3*sizes['joint'])
    retained = len(pending)*layout.get('bundle_bytes', 2*1024**3)
    reserve = int(max(24, cfg['execution']['minimum_free_gib'])*1024**3)
    required = int(working+retained+reserve+1024**3)
    root = root_of(cfg); free = shutil.disk_usage(root).free
    record = sealed({'kind': 'geometry_value_B_preflight', 'registration_sha256': reg['sha256'],
        'status': 'passed' if free >= required else 'blocked_storage', 'environment': environment,
        'encoder_cache': cache, 'storage': {'free_bytes': free, 'required_free_bytes': required,
            'working_with_atomic_reserve_bytes': working, 'future_inference_bundles_bytes': retained,
            'remaining_fresh_runs': len(pending), 'reserve_bytes': reserve, 'layout': layout},
        'pretrained_model_forward_executed': False, 'official_test_opened': False})
    write_json(root/'preflight.json', record)
    if record['status'] != 'passed':
        raise RuntimeError(f'B storage needs {required/2**30:.1f} GiB free, available {free/2**30:.1f} GiB; see preflight.json')
    return record


def reference_joint_plan(values, seed):
    reg = values[-1]; item = next(r for r in reg['runs'] if r['seed'] == seed and r['arm'] == 'PR')
    complete = verify_run(values, item); run, cfg, base, bound = location(values, item)
    relative = 'stages/joint_batch_plan.json' if item['origin'] != 'fresh' else 'stages/joint/resolved_runtime.json'
    if file_hash(run/relative) != complete['files'][relative]: raise ValueError('Reference joint batching changed')
    return json.loads((run/relative).read_text(encoding='utf-8'))


def train(path):
    values = p.registered(path); spec, cfg, base, native, pspec = values[:5]; reg = values[-1]
    root = root_of(cfg); pre = read_sealed(root/'preflight.json')
    if pre['registration_sha256'] != reg['sha256'] or pre['status'] != 'passed':
        raise ValueError('Current approved B GPU/storage preflight required')
    roles, allocation = prepare_roles(cfg, base, pspec, with_processors=True)
    if allocation['sha256'] != reg['roles_sha256']: raise ValueError('B data membership changed')
    results = []
    for item in progress(reg['runs'], base, desc='B: 25 registered models (2 PR reused)', unit='run'):
        run, _, _, bound = location(values, item)
        if item['origin'] != 'fresh':
            proof = verify_run(values, item)
            write_immutable(root/'runs'/item['run_id']/'reuse.json', sealed({'registration_sha256': reg['sha256'],
                'source_root': str(run), 'source_completion_sha256': proof['sha256'],
                'source_binding': bound, 'source_recipe_compatibility': 'exact numerical config except namespace/retention',
                'origin': 'authentic previously inspected PTS1 J1; not a new independent training replicate'}))
            results.append({'run_id': item['run_id'], 'status': 'verified_authentic_reuse'}); continue
        complete = checkpoint.verified_completion(run, bound)
        if complete is not None:
            stages.retire_resume_states(run, bound)
            results.append({'run_id': item['run_id'], 'status': 'verified_existing'}); continue
        if shutil.disk_usage(root).free < cfg['execution']['minimum_free_gib']*2**30:
            raise RuntimeError('Free disk is below the registered reserve before the next B run')
        runtime = copy.deepcopy(base); runtime['project'].update(seed=item['seed'], output_dir=str(run.parent), run_name=run.name)
        init_runtime(runtime, 'GEOMETRY VALUE B '+item['run_id']); device = resolve_device(runtime)
        if cfg['execution']['require_cuda'] and device.type != 'cuda': raise RuntimeError('B production cannot fall back to CPU')
        model = ClosureModel(cfg, runtime, item['variant']).to(device)
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
        model.configure_support([sum(r['label'] == c for r in roles['fit'].rows) for c in range(model.classes)])
        aux_opts = stages._aux_optimizers(model, runtime); auxiliary = None; records = {}; reference_t0 = None
        started = time.perf_counter()
        for stage in ['base', 'evidence', 'joint']:
            for key in ['batch_size', 'eval_batch_size', 'accumulation_steps']:
                runtime['training'][key] = base['training'][key]
            pair = reference_joint_plan(values, item['seed']) if stage == 'joint' and item['arm'] != 'PR' else None
            selected, record = stages.run_stage(model, run/'stages'/stage, stage, bound, cfg, runtime,
                roles, pspec, device, aux_opts, auxiliary=auxiliary, paired_plan=pair,
                reference_t0=reference_t0)
            auxiliary = selected['auxiliary']; reference_t0 = selected['threshold']; records[stage] = record
            write_immutable(run/'stages'/stage/'resolved_runtime.json', selected['resolved_runtime'])
            if pair is not None and digest(pair) != record['resolved_runtime_sha256']:
                raise ValueError('B joint batching/update plan differs from the PR reference')
        runtime['training'].update(selected['resolved_runtime']['training'])
        stages.finalize(run, run/'stages/joint', model, selected, bound, cfg, base, runtime, roles, pspec, device)
        counts = {'total': sum(v.numel() for v in model.parameters()),
            'trainable_joint': sum(v.numel() for v in model.parameters() if v.requires_grad),
            'non_encoder': sum(v.numel() for k, v in model.named_parameters() if not k.startswith('encoders.'))}
        write_json(run/'efficiency.json', {'elapsed_training_and_bundle_seconds': time.perf_counter()-started,
            'parameter_counts': counts, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'feed_forward_control_solver_steps': 0 if item['arm'] in ('SCALAR', 'GATE') else 10,
            'capacity_matching_claimed': False})
        files = [f for f in run.rglob('*') if f.is_file() and f.name not in ['best.pt', 'last.pt', 'completion.json']
                 and f.suffix in ('.json', '.csv', '.pt')]
        checkpoint.completion(run, bound, files, stage_records=records,
            state_sha256=state_hash(model.state_dict()), qualified_transfer=bool(auxiliary['qualified_transfer']),
            parameter_counts=counts, native_training_scale=1.,
            recipient_scope='vision metric correction' if item['arm'] != 'SCALAR' else 'direct fused-margin score control; latent recipient not applicable')
        stages.retire_resume_states(run, bound)
        results.append({'run_id': item['run_id'], 'status': 'completed_native_bundle_retained_resume_states_retired'})
        del model, aux_opts, selected; gc.collect(); torch.cuda.empty_cache()
    return {'registered': len(results), 'reused': 2, 'fresh': 23, 'results': results, 'matching_pending': True}


@contextmanager
def loaded(values, item, folder):
    spec, cfg, base = values[:3]; reg = values[-1]
    complete = verify_run(values, item); run, effective, reference, bound = location(values, item)
    meta = read_sealed(run/'evaluation_bundle.json'); runtime = copy.deepcopy(reference)
    runtime['training'].update(eval_batch_size=meta['eval_batch_size'], precision=meta['precision'])
    runtime['project'].update(seed=item['seed'], output_dir=str(folder/'runtime'), run_name=item['run_id'])
    init_runtime(runtime, 'GEOMETRY VALUE B EVALUATE '+item['run_id']); device = resolve_device(runtime)
    if cfg['execution']['require_cuda'] and device.type != 'cuda': raise RuntimeError('B evaluation requires CUDA on Vast')
    model = ClosureModel(effective, runtime, item['variant']).to(device)
    load_bundle(run, model, expected_binding=bound, cfg=effective, base=reference)
    try: yield model, runtime, device, meta, complete
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()
