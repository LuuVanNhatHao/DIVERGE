"""Fresh external training using the reviewed native J1 stage kernels."""
import copy
import gc
import json
from contextlib import contextmanager
import shutil
import time

import torch
from bmrga.utils.runtime import init_runtime, resolve_device, progress
from diverge_v2 import checkpoint
from diverge_v2.canonical import load_bundle, state_hash
from diverge_v2.provenance import (root_of, config_identity, read_sealed, sealed, digest,
    file_hash, write_json, write_immutable, regular_path, verify_files)
from diverge_pts1 import training as stages
from .model import ExternalModel
from .data import prepare_roles, validate_audit
from . import protocol as p


def binding(reg, cfg, base, item):
    return {'mechanism': 'diverge_v2', 'source_scope': 'training',
        'numerical_sha256': reg['source']['parent_training_sha256'],
        'external_registration_sha256': reg['sha256'], 'config_sha256': config_identity(cfg, base),
        'roles_sha256': reg['roles_sha256'], 'numerical_environment': reg['numerical_environment'],
        'run_id': item['run_id'], 'variant_sha256': digest(item['variant']), 'seed': item['seed'],
        'phase': 'mm_health_external', 'evidence_status': 'measured'}


def run_root(values, item): return root_of(values[1])/'runs'/item['run_id']


def verify_run(values, item, *, allow_retired=True):
    cfg, base, reg = values[1], values[2], values[-1]
    run = run_root(values, item); path = run/'completion.json'
    if not path.exists(): return None
    complete = read_sealed(path)
    if complete['binding'] != binding(reg, cfg, base, item) or complete['status'] != 'complete':
        raise ValueError('External completed model has incompatible provenance')
    missing_bundle = not (run/'evaluation_bundle.pt').exists()
    files = dict(complete['files'])
    if missing_bundle:
        if not allow_retired: raise FileNotFoundError('Inference bundle was retired after verified reporting: '+item['run_id'])
        retired = read_sealed(run/'retired_bundle.json')
        if (retired['completion_sha256'] != complete['sha256'] or retired['registration_sha256'] != reg['sha256']
                or retired['bundle_sha256'] != files['evaluation_bundle.pt'] or item['arm'] == 'PR'):
            raise ValueError('Missing inference bundle lacks its exact authorized retirement receipt')
        final = read_sealed(root_of(cfg)/'verification/receipt.json')
        if retired['verification_sha256'] != final['sha256']: raise ValueError('Retirement final verification differs')
        files.pop('evaluation_bundle.pt')
    verify_files(run, files)
    return complete


def preflight(path):
    values = p.registered(path); spec, cfg, base, doc, reg = values; root = root_of(cfg)
    if not torch.cuda.is_available(): raise RuntimeError('MM-Health production requires CUDA on Vast')
    from bmrga.utils.environment import inspect_environment
    from diverge_v2.phase_b_preflight import cached_encoders
    from diverge_v2.phase_b_retention import estimate_storage_layout
    env = inspect_environment(base, probe=True)
    if env['problems']: raise RuntimeError('Resolve dependency/precision problems: '+str(env['problems']))
    encoders = cached_encoders(base)
    variants = {arm: {k: v for k, v in value.items() if k not in ('recipient', 'direction')}
                for arm, value in reg['arms'].items()}
    layout = estimate_storage_layout(cfg, base, {'arms': variants})
    if layout['status'] != 'estimated_from_cached_meta_shapes':
        raise RuntimeError('Resolve pinned cached architecture configs before a qualified storage estimate: '+str(layout.get('reason')))
    pending = [r for r in reg['runs'] if verify_run(values, r) is None]
    sizes = layout['stage_bytes']
    working = max(3*sizes['base'], 2*sizes['base']+3*sizes['evidence'],
        2*sizes['base']+2*sizes['evidence']+3*sizes['joint']) if pending else 0
    membership = validate_audit(cfg, base, reg)
    counts = membership['split_counts']; roles = read_sealed(root/'data_roles.json')
    # Both native and matched files for the seven geometry/score references,
    # native only for three controls with no declared magnitude match.
    rows = 2*(sum(len(roles['roles'][k]) for k in ('development', 'validation_audit'))+counts['validation']+counts['test'])*85
    future_rows = int(rows*1200*1.5)  # CSVs plus atomic results ZIP and metadata.
    cache = int(cfg['diagnostics']['max_cached_samples']*2*cfg['geometry']['dim']*4*4)
    reserve = int(max(24, cfg['execution']['minimum_free_gib'])*2**30)
    retained = sum(layout['per_arm'][r['arm']]['bundle_bytes'] for r in pending)
    required = int(working+retained+reserve+future_rows+cache)
    free = shutil.disk_usage(root).free
    record = sealed({'kind': 'mm_health_external_preflight', 'registration_sha256': reg['sha256'],
        'status': 'passed' if free >= required else 'blocked_storage', 'environment': env,
        'encoder_cache': encoders, 'architecture_layout': layout, 'remaining_fresh_models': len(pending),
        'free_bytes': free, 'required_free_bytes': required, 'working_atomic_bytes': working,
        'future_bundle_bytes': retained, 'future_raw_outputs_and_zip_estimate_bytes': future_rows,
        'bounded_embedding_cache_estimate_bytes': cache, 'reserve_bytes': reserve,
        'pretrained_weights_loaded': False, 'official_test_inference_executed': False})
    write_json(root/'preflight.json', record)
    if record['status'] != 'passed':
        raise RuntimeError(f'MM-Health needs {required/2**30:.1f} GiB free, available {free/2**30:.1f} GiB; see preflight.json; no historical files were deleted')
    return record


def paired_plan(values, seed):
    item = next(r for r in values[-1]['runs'] if r['arm'] == 'PR' and r['seed'] == seed)
    complete = verify_run(values, item)
    if complete is None: raise ValueError('Train the same-seed PR before its controls')
    run = run_root(values, item); relative = 'stages/joint/resolved_runtime.json'
    if file_hash(run/relative) != complete['files'][relative]: raise ValueError('Reference joint runtime changed')
    return json.loads((run/relative).read_text(encoding='utf-8'))


def train(path):
    values = p.registered(path); spec, cfg, base, doc, reg = values; root = root_of(cfg)
    pre = read_sealed(root/'preflight.json')
    if pre['registration_sha256'] != reg['sha256'] or pre['status'] != 'passed':
        raise ValueError('Current approved CUDA/cache/storage preflight required')
    validate_audit(cfg, base, reg, images=True)
    roles, allocation = prepare_roles(cfg, base, spec, processors=True)
    if allocation['sha256'] != reg['roles_sha256']: raise ValueError('Train role identities changed')
    results = []
    for item in progress(reg['runs'], base, desc='MM-Health: 50 fresh models, sequential', unit='run'):
        run = run_root(values, item); bind = binding(reg, cfg, base, item)
        completed = verify_run(values, item)
        if completed is not None:
            if (run/'evaluation_bundle.pt').exists(): stages.retire_resume_states(run, bind)
            results.append({'run_id': item['run_id'], 'status': 'verified_existing'}); continue
        if shutil.disk_usage(root).free < cfg['execution']['minimum_free_gib']*2**30:
            raise RuntimeError('Below registered free-disk reserve before next fresh model')
        runtime = copy.deepcopy(base)
        runtime['project'].update(seed=item['seed'], output_dir=str(run.parent), run_name=run.name)
        init_runtime(runtime, 'MM-HEALTH '+item['run_id']); device = resolve_device(runtime)
        if device.type != 'cuda': raise RuntimeError('External training cannot fall back to CPU')
        model = ExternalModel(cfg, runtime, item['variant']).to(device)
        model.configure_support([sum(r['label'] == c for r in roles['fit'].rows) for c in range(model.classes)])
        torch.cuda.reset_peak_memory_stats(device)
        opts = stages._aux_optimizers(model, runtime); auxiliary = None; records = {}; t0 = None
        started = time.perf_counter()
        for stage in ('base', 'evidence', 'joint'):
            for key in ('batch_size', 'eval_batch_size', 'accumulation_steps'): runtime['training'][key] = base['training'][key]
            pair = paired_plan(values, item['seed']) if stage == 'joint' and item['arm'] != 'PR' else None
            selected, records[stage] = stages.run_stage(model, run/'stages'/stage, stage, bind, cfg,
                runtime, roles, spec, device, opts, auxiliary=auxiliary, paired_plan=pair, reference_t0=t0)
            auxiliary = selected['auxiliary']; t0 = selected['threshold']
            write_immutable(run/'stages'/stage/'resolved_runtime.json', selected['resolved_runtime'])
            if pair is not None and digest(pair) != records[stage]['resolved_runtime_sha256']:
                raise ValueError('Control joint exposure differs from its PR reference')
        runtime['training'].update(selected['resolved_runtime']['training'])
        stages.finalize(run, run/'stages/joint', model, selected, bind, cfg, base, runtime, roles, spec, device)
        parameters = {'total': sum(v.numel() for v in model.parameters()),
            'non_encoder': sum(v.numel() for k, v in model.named_parameters() if not k.startswith('encoders.')),
            'trainable_joint': sum(v.numel() for v in model.parameters() if v.requires_grad)}
        write_json(run/'efficiency.json', {'training_and_bundle_seconds': time.perf_counter()-started,
            'peak_cuda_bytes': torch.cuda.max_memory_allocated(device), 'parameters': parameters,
            'capacity_matched': False, 'iterative_steps': 10 if item['variant']['kind'] in ('geometry', 'legacy_independent') else 0})
        files = [f for f in run.rglob('*') if f.is_file() and f.name not in ('best.pt', 'last.pt', 'completion.json')
                 and f.suffix in ('.json', '.csv', '.pt')]
        checkpoint.completion(run, bind, files, stage_records=records, state_sha256=state_hash(model.state_dict()),
            qualified_transfer=bool(auxiliary['qualified_transfer']), parameter_counts=parameters,
            recipient_scope='vision metric correction; legacy and fused-score controls have their original scopes',
            fresh_target_benchmark_training=True, official_test_used=False)
        stages.retire_resume_states(run, bind)
        results.append({'run_id': item['run_id'], 'status': 'native_bundle_verified_best_and_last_deleted'})
        del model, opts, selected; gc.collect(); torch.cuda.empty_cache()
    return {'models': len(results), 'results': results, 'official_test_opened': False}


@contextmanager
def loaded(values, item, folder):
    spec, cfg, base, doc, reg = values
    complete = verify_run(values, item, allow_retired=False)
    if complete is None: raise ValueError('Model has not completed training')
    run = run_root(values, item); meta = read_sealed(run/'evaluation_bundle.json')
    runtime = copy.deepcopy(base)
    runtime['training'].update(eval_batch_size=meta['eval_batch_size'], precision=meta['precision'])
    runtime['project'].update(seed=item['seed'], output_dir=str(folder/'runtime'), run_name=item['run_id'])
    init_runtime(runtime, 'MM-HEALTH EVALUATE '+item['run_id']); device = resolve_device(runtime)
    if device.type != 'cuda': raise RuntimeError('External evaluation requires CUDA on Vast')
    model = ExternalModel(cfg, runtime, item['variant']).to(device)
    load_bundle(run, model, expected_binding=binding(reg, cfg, base, item), cfg=cfg, base=base)
    try: yield model, runtime, device, meta, complete
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()


def qualification(item, complete, meta):
    kind = item['variant']['kind']
    transfer = item['variant']['transfer'] == 'directed' and kind in ('geometry', 'direct_logit', 'metric_gate')
    # The scalar head uses margin and calibrated class disagreement, not CAR or
    # utility features. Do not reject a strong scalar control for an unused fit.
    classes = kind not in ('legacy_independent', 'legacy_full', 'static')
    fitted = (meta.get('auxiliary') or {}).get('local_class', [])
    class_ok = len(fitted) == 2 and all(v.get('qualified') is True for v in fitted)
    if transfer and complete['qualified_transfer'] is not True:
        raise ValueError('Directed CAR/utility calibration unqualified; fallback is not the locked method: '+item['run_id'])
    if classes and not class_ok:
        raise ValueError('Active local-class calibration unqualified: '+item['run_id'])
    return {'transfer_required': transfer, 'qualified_transfer': complete['qualified_transfer'],
        'class_calibration_required': classes, 'class_calibration_qualified': class_ok if classes else None}


def verify_training(path):
    values = p.registered(path); reg = values[-1]; records = []
    for item in reg['runs']:
        complete = verify_run(values, item)
        if complete is None: raise ValueError('Unfinished external training: '+item['run_id'])
        meta = read_sealed(run_root(values, item)/'evaluation_bundle.json')
        proof = read_sealed(run_root(values, item)/'prediction_parity.json')
        if (proof['status'] != 'passed' or meta['binding'] != complete['binding']
                or meta['state_sha256'] != complete['state_sha256']
                or meta['development_predictions_sha256'] != complete['files']['development_predictions.csv']
                or meta['auxiliary']['qualified_transfer'] != complete['qualified_transfer']):
            raise ValueError('Native bundle reload qualification failed')
        qualifiers = qualification(item, complete, meta)
        records.append({'run_id': item['run_id'], 'completion_sha256': complete['sha256'],
            'bundle_metadata_sha256': meta['sha256'], **qualifiers})
    result = sealed({'registration_sha256': reg['sha256'], 'models': records,
        'all_50_training_bundles_qualified': True, 'official_test_opened': False})
    write_immutable(root_of(values[1])/'training_verification.json', result)
    return result
