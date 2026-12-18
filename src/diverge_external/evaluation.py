"""Selection-only fits, sealed diagnostics, then separately authorized test inference."""
import copy
import json
import time
from contextlib import contextmanager
import numpy as np
import torch

from bmrga.utils.runtime import progress
from diverge_v2.canonical import capture, parity, state_hash
from diverge_v2.data import role_loader
from diverge_v2.matching import fit_scales
from diverge_v2.metrics import choose_threshold
from diverge_pts1.data import input_panel
from diverge_v2.provenance import (root_of, sealed, read_sealed, read_csv, write_csv, write_json, write_immutable, digest)
from . import protocol as p
from .cache import PanelCache
from .data import prepare_roles, validate_audit, official_dataset
from .training import loaded, run_root, verify_training

MATCHABLE = {'geometry', 'metric_gate', 'scalar', 'direct_logit'}


def conditions(item):
    return ['native', 'matched'] if item['variant']['kind'] in MATCHABLE else ['native']


def stamp(rows, threshold):
    return [{**r, 'threshold': float(threshold), 'prediction': int(float(r['prob_1']) >= threshold)} for r in rows]


@contextmanager
def scaled(model, scales):
    old = model.posthoc_control_scale.detach().clone()
    values = scales*2 if len(scales) == 1 else scales
    try:
        model.posthoc_control_scale.copy_(old.new_tensor(values)); yield
    finally: model.posthoc_control_scale.copy_(old)


def group_map(cfg, split):
    records = [r for r in read_sealed(root_of(cfg)/'membership/inputs.json')['records'] if r['split'] == split]
    parents = list(range(len(records))); seen = {}
    def find(i):
        while parents[i] != i: parents[i] = parents[parents[i]]; i = parents[i]
        return i
    for i, row in enumerate(records):
        for field in ('image_sha256', 'text_sha256', 'source:source_id'):
            value = row.get(field)
            if not value: continue
            key = field, value
            if key in seen:
                a, b = find(i), find(seen[key]); parents[max(a, b)] = min(a, b)
            else: seen[key] = i
    clusters = {}
    for i, row in enumerate(records): clusters.setdefault(find(i), []).append(row['id'])
    ids = {g: digest(sorted(values)) for g, values in clusters.items()}
    return {row['id']: ids[find(i)] for i, row in enumerate(records)}


def phase(path, mode):
    if mode not in ('development', 'validation_audit', 'validation', 'test'): raise ValueError('Unknown external scoring role')
    values = p.registered(path); spec, cfg, base, doc, reg = values; root = root_of(cfg)
    authorization = None
    # This guard precedes every official test dataset/loader/model construction.
    if mode == 'test':
        from .reporting import require_test_authorization
        authorization = require_test_authorization(values)
    training = verify_training(path)
    folder = root/mode
    if (folder/'receipt.json').exists():
        done = p.receipt(folder, reg)
        if mode == 'test' and done['test_authorization_sha256'] != authorization['sha256']:
            raise ValueError('Saved test outputs belong to another authorization')
        return done
    development = None if mode == 'development' else p.receipt(root/'development', reg)
    validate_audit(cfg, base, reg, images=True)
    roles, allocation = prepare_roles(cfg, base, spec, processors=True)
    if allocation['sha256'] != reg['roles_sha256']: raise ValueError('Evaluation roles changed')
    if mode in roles:
        role = roles[mode]
    else:
        from bmrga.models.encoders import load_processors
        local = copy.deepcopy(base); local['model']['local_files_only'] = True
        tokenizer, processor = load_processors(local)
        role = official_dataset(base, mode, tokenizer, processor); role.role = mode
    groups = group_map(cfg, 'train' if mode in roles else mode)
    role.group_by_id = groups
    manifests = {}; reference_panel = None
    for item in progress(reg['runs'], base, desc='MM-Health '+mode+' native/matched', unit='model'):
        target = folder/item['run_id']; target.mkdir(parents=True, exist_ok=True)
        selected = root/'development'/item['run_id']
        if (target/'receipt.json').exists():
            proof = p.receipt(target, reg)
            if mode == 'test' and proof['test_authorization_sha256'] != authorization['sha256']:
                raise ValueError('Partial test resume authorization differs')
            manifests[item['run_id']] = proof['sha256']; continue
        with loaded(values, item, target) as (model, runtime, device, meta, complete):
            before = state_hash(model.state_dict())
            reference = root/'development'/f'PR__seed_{item["seed"]}'
            t0 = float(meta['threshold']) if item['arm'] == 'PR' else read_sealed(reference/'thresholds.json')['conditions']['native']['PR_shared']
            cache = PanelCache(target, cfg, device)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            started = time.perf_counter()
            canonical = cache.capture(model, role_loader(role, cfg, runtime, spec['panel_seed'], 0, views=spec['views']),
                runtime, role=mode, threshold=t0)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            elapsed = time.perf_counter()-started
            actual = input_panel(canonical)
            panel = sealed({'role': mode, 'actual_inputs_sha256': actual, 'observations': len(canonical),
                'panel_seed': spec['panel_seed'], 'panel_epoch': 0, 'views': spec['views']})
            write_immutable(folder/'panel_manifest.json', panel)
            native = cache.rows(model, canonical, t0, [1., 1.], condition='native')
            source_proof = None
            if mode == 'development':
                source = read_csv(run_root(values, item)/'development_predictions.csv')
                source_proof = parity(source, stamp(native, meta['threshold']), cfg['phase_b']['parity'], precision=runtime['training']['precision'])
                if source_proof['status'] != 'passed': raise ValueError('Selection inference differs from selected native snapshot')
                if item['arm'] == 'PR':
                    info = {'status': 'reference', 'qualified': True, 'scales': [1., 1.], 'criteria': ['reference'],
                        'uses_labels': False, 'fit_role': 'development', 'capacity_matching_claimed': False}
                    write_json(target/'reference.json', sealed({'input_panel_sha256': actual,
                        'budgets': cache.distribution(model, [1., 1.]), 'completion_sha256': complete['sha256']}))
                elif item['variant']['kind'] in MATCHABLE:
                    ref = read_sealed(reference/'reference.json')
                    if ref['input_panel_sha256'] != actual: raise ValueError('Control/PR matching actual input panel differs')
                    dimension = 1 if item['variant']['kind'] in ('scalar', 'direct_logit') else 2
                    info = fit_scales(lambda x: cache.distribution(model, x), ref['budgets'], cfg['diagnostics'], role='development', dimensions=dimension)
                    info.update(reference_distribution=ref['budgets'], achieved_distribution=cache.distribution(model, info['scales']),
                        native_distribution=cache.distribution(model, [1., 1.]), capacity_matching_claimed=False,
                        acceptance_criteria_weakened=False, input_panel_sha256=actual,
                        scope='logit_mean_only' if dimension == 1 else 'weight_anchor_logit_means')
                else:
                    info = {'status': 'not_applicable_reference_scope', 'qualified': False, 'scales': [1., 1.],
                        'criteria': [], 'fit_role': 'development', 'uses_labels': False, 'capacity_matching_claimed': False}
                settings = {'conditions': {}, 'source_completion_sha256': complete['sha256'], 'fit_role': 'development',
                    'official_test_used': False, 'source_native_threshold': float(meta['threshold'])}
                write_json(target/'matching.json', sealed(info))
            else:
                info = read_sealed(selected/'matching.json'); settings = read_sealed(selected/'thresholds.json')
            proofs = {}; rows_by_condition = {}; solver_diagnostics = []
            for condition in conditions(item):
                amplitude = [1., 1.] if condition == 'native' else info['scales']
                rows = native if condition == 'native' else cache.rows(model, canonical, t0, amplitude, condition=condition)
                if condition == 'matched':
                    with scaled(model, amplitude):
                        replay = capture(model, role_loader(role, cfg, runtime, spec['panel_seed'], 0, views=spec['views']),
                            runtime, device, adapt=True, role=mode, threshold=t0)
                    proof = parity(rows, replay, cfg['phase_b']['parity'], precision=runtime['training']['precision'])
                    if proof['status'] != 'passed': raise ValueError('Matched cached/canonical inference parity failed')
                else:
                    proof = parity(canonical, rows, cfg['phase_b']['parity'], precision=runtime['training']['precision'])
                proofs[condition] = proof
                if mode == 'development':
                    own = float(meta['threshold']) if condition == 'native' else choose_threshold(rows, runtime['training']['threshold'], runtime)[0]
                    settings['conditions'][condition] = {'selection_refit': own, 'PR_shared': t0, 'fixed_05': .5}
                threshold = settings['conditions'][condition]['selection_refit']
                rows = [{**r, 'group_id': groups[r['id']]} for r in stamp(rows, threshold)]
                write_csv(target/(condition+'_predictions.csv'), rows); rows_by_condition[condition] = rows
                solver_diagnostics.extend(cache.solver_diagnostics(model, canonical, amplitude, condition))
            if mode == 'development':
                base_rows = [{**r, 'prob_0': r['base_prob_0'], 'prob_1': r['base_prob_1']} for r in native]
                settings['base_threshold'] = choose_threshold(base_rows, runtime['training']['threshold'], runtime)[0]
                write_json(target/'thresholds.json', sealed(settings))
                if item['variant']['kind'] in ('geometry', 'legacy_independent'):
                    from .numerics import archive
                    archive(cache, canonical, cfg, target/'numerics', model)
            write_csv(target/'solver_diagnostics.csv', solver_diagnostics)
            cache.clear()
            write_json(target/'parity.json', sealed({'conditions': proofs, 'selected_snapshot_replay': source_proof}))
            write_json(target/'efficiency.json', {'canonical_encoder_native_and_cache_seconds': elapsed,
                'observations': len(canonical), 'scope': 'canonical native plus cached head; excludes matching fit/reference replay',
                'iterative_steps': 10 if item['variant']['kind'] in ('geometry', 'legacy_independent') else 0,
                'parameters': complete['parameter_counts'], 'capacity_matching_claimed': False})
            if state_hash(model.state_dict()) != before: raise ValueError('Evaluation or matching changed native model state')
            proof = p.save_receipt(target, reg, run_id=item['run_id'], role=mode,
                source_completion_sha256=complete['sha256'], panel_sha256=panel['sha256'],
                development_receipt_sha256=p.receipt(selected, reg)['sha256'] if mode != 'development' else None,
                native_state_sha256=before, matching_status=info['status'],
                test_authorization_sha256=authorization['sha256'] if authorization else None,
                native_and_matched_parity='passed', official_test_used_for_fitting=False)
            manifests[item['run_id']] = proof['sha256']
            del model
    panel = read_sealed(folder/'panel_manifest.json')
    if set(manifests) != {r['run_id'] for r in reg['runs']}: raise ValueError('All fifty models required before sealing a scoring phase')
    return p.save_receipt(folder, reg, snapshots=manifests, role=mode,
        panel_sha256=panel['sha256'], training_verification_sha256=training['sha256'],
        development_receipt_sha256=development['sha256'] if development else None,
        test_authorization_sha256=authorization['sha256'] if authorization else None,
        official_test_opened=mode == 'test', test_used_for_fitting_or_selection=False)
