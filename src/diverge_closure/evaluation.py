"""B: selection-only magnitude matching and thresholds, then fixed exploratory audit."""
import json
import time
from contextlib import contextmanager
import numpy as np
import torch
from bmrga.utils.runtime import progress
from diverge_v2.canonical import classify, capture, parity, state_hash
from diverge_v2.data import role_loader
from diverge_v2.matching import budgets, fit_scales
from diverge_v2.metrics import choose_threshold, transitions
from diverge_v2.provenance import root_of, digest, sealed, read_csv, read_sealed, write_json, write_csv, write_immutable, file_hash
from diverge_pts1.evaluation import encode
from diverge_pts1.data import prepare as prepare_roles, input_panel
from diverge_pts.panel import prediction_rows
from . import protocol as p
from .training import loaded, location, verify_run
from .model import rescaled
from .metrics import metric


@contextmanager
def temporary_scale(model, values):
    before = model.posthoc_control_scale.detach().clone()
    values = values*2 if len(values) == 1 else values
    try:
        model.posthoc_control_scale.copy_(model.posthoc_control_scale.new_tensor(values))
        yield
    finally:
        model.posthoc_control_scale.copy_(before)


def fit_matching(model, native, reference, rows, cfg):
    if {r['role'] for r in rows} != {'development'}:
        raise ValueError('Magnitude fitting must never inspect audit/test labels or inputs')
    if input_panel(rows) != reference['input_panel_sha256']:
        raise ValueError('PR/control actual matching inputs differ')
    dimensions = 1 if model.variant['kind'] == 'scalar' else 2
    with torch.no_grad():
        def evaluate(scales): return budgets(rescaled(model, native, scales))
        result = fit_scales(evaluate, reference['budgets'], cfg['diagnostics'], role='development', dimensions=dimensions)
        matched = rescaled(model, native, result['scales'])
    return {**result, 'reference_distribution': reference['budgets'],
        'native_distribution': budgets(native), 'achieved_distribution': budgets(matched),
        'input_panel_sha256': input_panel(rows),
        'quantiles_reported_but_not_substituted_for_existing_mean_criteria': True,
        'capacity_matching_claimed': False, 'acceptance_criteria_weakened': False,
        'recipient_scope': 'latent recipient not applicable for fused-margin control' if dimensions == 1 else 'vision; text delta fixed zero'}, matched


def measured_rows(rows, reference, thresholds, *, item, condition, qualified, scope):
    ref = {(r['id'], r['view'], r['role']): r for r in reference}
    if len(ref) != len(reference) or len(rows) != len(reference): raise ValueError('PR comparison coverage differs')
    result = []
    for mode, threshold in thresholds.items():
        for view in ['clean', 'stress', 'mean_views']:
            current = [r for r in rows if view == 'mean_views' or r['view'] == view]
            for row in current:
                other = ref[(row['id'], row['view'], row['role'])]
                if row['input_sha256'] != other['input_sha256'] or int(row['target']) != int(other['target']):
                    raise ValueError('Actual transformed inputs/targets differ from PR')
            values = metric(current, threshold)
            if view == 'mean_views':
                parts = [r for r in result if r['threshold_mode'] == mode]
                for key in ['macro_f1', 'accuracy', 'nll', 'brier_binary', 'auroc', 'ece_top_label_fixed_bins']:
                    values[key] = float(np.mean([r[key] for r in parts]))
            truth = [int(r['target']) for r in current]
            pred = [float(r['prob_1']) >= threshold for r in current]
            own = [float(r['base_prob_1']) >= threshold for r in current]
            common = [float(ref[(r['id'], r['view'], r['role'])]['base_prob_1']) >= thresholds['PR_shared'] for r in current]
            result.append({'arm': item['arm'], 'seed': item['seed'], 'run_id': item['run_id'],
                'condition': condition, 'role': current[0]['role'], 'view': view, 'threshold_mode': mode,
                **values, **{'own_base_'+k: v for k, v in transitions(own, pred, truth).items()},
                **{'common_PR_base_'+k: v for k, v in transitions(common, pred, truth).items()},
                'matched_budget_qualified': bool(qualified), 'matching_scope': scope,
                'strict_geometry_specific_superiority_established': False, 'official_test_used': False})
    return result


def phase(values, roles, *, audit=False):
    spec, cfg, base, native, pspec = values[:5]; reg = values[-1]; root = root_of(cfg)
    name = 'audit' if audit else 'selection'; role = 'validation_audit' if audit else 'development'
    parent = root/'evaluation'/name
    if (parent/'receipt.json').exists(): return p.receipt(parent, reg)
    if audit: selection = p.receipt(root/'evaluation/selection', reg)
    results = {}; manifest_hash = None
    for item in progress(reg['runs'], base, desc='B '+role+' native/matched', unit='run'):
        folder = parent/item['run_id']; folder.mkdir(parents=True, exist_ok=True)
        if (folder/'receipt.json').exists():
            results[item['run_id']] = p.receipt(folder, reg)['sha256']; continue
        selected_folder = root/'evaluation/selection'/item['run_id']
        with loaded(values, item, folder) as (model, runtime, device, meta, complete):
            before = state_hash(model.state_dict())
            pr_folder = root/'evaluation/selection'/f'PR__seed_{item["seed"]}'
            if item['arm'] == 'PR': t0 = float(meta['threshold'])
            else: t0 = float(json.loads((pr_folder/'thresholds.json').read_text())['native']['PR_shared'])
            if device.type == 'cuda': torch.cuda.synchronize(device)
            started = time.perf_counter()
            encoded, canonical = encode(model, roles[role], cfg, runtime, spec, device, threshold=t0)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            capture_seconds = time.perf_counter()-started
            actual = input_panel(canonical)
            panel = sealed({'role': role, 'actual_inputs_sha256': actual,
                'observations': len(canonical), 'panel_seed': spec['panel_seed'], 'panel_epoch': 0})
            write_immutable(parent/'panel_manifest.json', panel); manifest_hash = panel['sha256']
            with torch.no_grad(): output = classify(model, encoded, runtime, adapt=True)
            native_rows = prediction_rows(canonical, output, t0, 'native')
            native_proof = parity(canonical, native_rows, cfg['phase_b']['parity'], precision=runtime['training']['precision'])
            if native_proof['status'] != 'passed': raise ValueError('B cached/native actual-input parity failed')
            if not audit:
                run = location(values, item)[0]
                source = read_csv(run/'development_predictions.csv')
                replay = [{**r, 'threshold': float(meta['threshold']),
                    'prediction': int(float(r['prob_1']) >= float(meta['threshold']))} for r in canonical]
                if parity(source, replay, cfg['phase_b']['parity'], precision=runtime['training']['precision'])['status'] != 'passed':
                    raise ValueError('B canonical inference differs from selected training snapshot')
            if audit:
                settings = json.loads((selected_folder/'thresholds.json').read_text())
                matched_info = read_sealed(selected_folder/'matching.json')
            elif item['arm'] == 'PR':
                reference = {'input_panel_sha256': actual, 'budgets': budgets(output), 'source_completion_sha256': complete['sha256']}
                write_json(folder/'reference.json', sealed(reference))
                matched_info = {'qualified': True, 'status': 'reference', 'scales': [1., 1.],
                    'fit_role': 'development', 'uses_labels': False, 'native_training_scale': 1., 'capacity_matching_claimed': False}
                settings = {}
            else:
                reference = read_sealed(pr_folder/'reference.json')
                matched_info, matched_output = fit_matching(model, output, reference, canonical, cfg)
                settings = {}
            if audit or item['arm'] == 'PR':
                with torch.no_grad(): matched_output = rescaled(model, output, matched_info['scales'])
            matched_rows = prediction_rows(canonical, matched_output, t0, 'matched')
            with temporary_scale(model, matched_info['scales']):
                replay = capture(model, role_loader(roles[role], cfg, runtime, spec['panel_seed'], 0, views=spec['views']),
                    runtime, device, adapt=True, role=role, threshold=t0)
            matched_proof = parity(matched_rows, replay, cfg['phase_b']['parity'], precision=runtime['training']['precision'])
            if matched_proof['status'] != 'passed': raise ValueError('B matched cached/canonical replay parity failed')
            if not audit:
                write_json(folder/'matching.json', sealed(matched_info))
                for condition, rows in [('native', native_rows), ('matched', matched_rows)]:
                    threshold, _ = choose_threshold(rows, runtime['training']['threshold'], runtime)
                    settings[condition] = {'PR_shared': t0, 'fixed_05': .5, 'selection_refit': threshold}
                write_json(folder/'thresholds.json', settings)
                if item['arm'] in ('PR', 'AFFINE', 'FIXED'):
                    from diverge_pts1.numerics import check
                    check(output, canonical, cfg, runtime, folder/'numerics')
                else:
                    write_json(folder/'numerics/summary.json', {'status': 'not_applicable_no_iterative_solver',
                        'cases': 0, 'qualified_references': 0, 'derivative_failures': 0})
            if any(x['PR_shared'] != t0 for x in settings.values()): raise ValueError('B shared threshold differs')
            write_csv(folder/'native_predictions.csv', native_rows); write_csv(folder/'matched_predictions.csv', matched_rows)
            write_json(folder/'parity.json', sealed({'native': native_proof, 'matched': matched_proof}))
            write_json(folder/'efficiency.json', {'encoder_and_native_capture_seconds': capture_seconds,
                'observations': len(canonical), 'cuda_measured': device.type == 'cuda',
                'scope': 'canonical encoder + native head; excludes matching fit and FP64 references',
                'iterative_steps': 0 if item['arm'] in ('SCALAR', 'GATE') else 10,
                'parameter_counts': complete.get('parameter_counts',
                    {'trainable_joint': complete['stage_records']['joint']['initial']['trainable_parameters']}),
                'capacity_matching_claimed': False})
            if state_hash(model.state_dict()) != before: raise ValueError('B matching/evaluation changed trained weights')
            done = p.save_receipt(folder, reg, run_id=item['run_id'], role=role,
                panel_sha256=panel['sha256'], source_completion_sha256=complete['sha256'],
                matched_budget_qualified=bool(matched_info['qualified']), matching_status=matched_info['status'],
                native_and_matched_parity='passed', source_state_sha256=before,
                selection_receipt_sha256=p.receipt(selected_folder, reg)['sha256'] if audit else None,
                audit_used_for_matching_or_threshold=False, official_test_opened=False)
            results[item['run_id']] = done['sha256']
            del encoded, output, matched_output, canonical, native_rows, matched_rows
            del model
    panel = read_sealed(parent/'panel_manifest.json')
    if len(results) != 25: raise ValueError('All B registered comparisons are required')
    return p.save_receipt(parent, reg, snapshots=results, role=role,
        panel_sha256=panel['sha256'], source_selection_sha256=selection['sha256'] if audit else None,
        audit_used_for_matching_or_threshold=False, official_test_opened=False)


def evaluate(path):
    values = p.registered(path); cfg, base, pspec, reg = values[1], values[2], values[4], values[-1]
    for item in reg['runs']: verify_run(values, item)
    roles, allocation = prepare_roles(cfg, base, pspec, with_processors=True)
    if allocation['sha256'] != reg['roles_sha256']: raise ValueError('B roles changed before evaluation')
    selected = phase(values, roles, audit=False)
    audited = phase(values, roles, audit=True)
    return {'selection_sha256': selected['sha256'], 'audit_sha256': audited['sha256'],
            'registered_models': 25, 'official_test_opened': False, 'phase_c_authorized': False}
