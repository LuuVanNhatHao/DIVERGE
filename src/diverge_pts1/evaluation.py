"""Seal all selection fits first; then score the untouched audit role."""
import copy
import gc
import json
from contextlib import contextmanager
import warnings
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from bmrga.utils.runtime import init_runtime, resolve_device, progress
from diverge_v2.data import role_loader
from diverge_v2.canonical import capture, classify, load_bundle, parity, state_hash
from diverge_v2.loss import unchanged_eval
from diverge_v2.auxiliary import move
from diverge_v2.diagnostics import fit_bias_controls
from diverge_v2.metrics import choose_threshold
from diverge_v2.provenance import (root_of, digest, sealed, write_json, write_immutable,
    write_csv, read_csv, read_sealed, file_hash)
from diverge_pts.panel import prediction_rows, versions
from diverge_refinement.development import forward
from .protocol import roster, registered, save_receipt, receipt
from .training import binding
from .model import PilotModel
from .data import input_panel


def policies():
    rows = [{'policy_id': 'base', 'kind': 'base'},
        {'policy_id': 'D8_native', 'kind': 'geometry', 'objective': 'anchor', 'transfer': 'directed', 'solver_steps': 10},
        {'policy_id': 'anchor_none_10', 'kind': 'geometry', 'objective': 'anchor', 'transfer': 'none', 'solver_steps': 10},
        {'policy_id': 'anchor_fixed_10', 'kind': 'geometry', 'objective': 'anchor', 'transfer': 'fixed', 'solver_steps': 10},
        {'policy_id': 'anchor_none_20', 'kind': 'geometry', 'objective': 'anchor', 'transfer': 'none', 'solver_steps': 20},
        {'policy_id': 'affine_none_20', 'kind': 'geometry', 'objective': 'affine_class', 'transfer': 'none', 'solver_steps': 20},
        {'policy_id': 'bias_only', 'kind': 'bias_only'}, {'policy_id': 'scalar_margin', 'kind': 'scalar_margin'},
        {'policy_id': 'probe_refit', 'kind': 'probe'}, {'policy_id': 'probe_J0_fixed', 'kind': 'probe'}]
    return [{**row, 'target': 'learned'} for row in rows]


@contextmanager
def loaded(item, cfg, base, variant, reg, folder):
    run = root_of(cfg)/'runs'/item['run_id']; meta = read_sealed(run/'evaluation_bundle.json')
    runtime = copy.deepcopy(base)
    runtime['training'].update(eval_batch_size=meta['eval_batch_size'], precision=meta['precision'])
    runtime['project'].update(seed=item['seed'], output_dir=str(folder/'runtime'), run_name=item['run_id'])
    init_runtime(runtime, 'PTS-1 diagnostics '+item['run_id']); device = resolve_device(runtime)
    if device.type != 'cuda':
        raise RuntimeError('Real PTS-1 evaluation requires CUDA on Vast')
    model = PilotModel(cfg, runtime, variant, frozen_representation=item['arm'] == 'J2').to(device)
    load_bundle(run, model, expected_binding=binding(reg, cfg, base, item['arm'], item['seed']), cfg=cfg, base=base)
    try:
        yield model, runtime, device, meta
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()


def encode(model, role, cfg, runtime, spec, device, *, threshold, views=None):
    if role.split != 'train' or role.role not in ('fit', 'development', 'validation_audit'):
        raise ValueError('Only official-train pilot roles may be encoded')
    cache = {'text': [], 'vision': []}
    def observed(module, args, output):
        for name, value in zip(['text', 'vision'], output):
            cache[name].append(value.detach().float().cpu())
    hook = model.encoders.register_forward_hook(observed)
    try:
        rows = capture(model, role_loader(role, cfg, runtime, spec['panel_seed'], spec['panel_epoch'],
            views=views or spec['views']), runtime, device, adapt=True, role=role.role, threshold=threshold)
    finally:
        hook.remove()
    if len(rows) > cfg['diagnostics']['max_cached_samples']:
        raise ValueError('PTS-1 embedding cache exceeds the existing declared bound')
    values = {k: torch.cat(v).to(device) for k, v in cache.items()}
    if any(len(v) != len(rows) for v in values.values()):
        raise ValueError('Canonical encoder cache coverage differs')
    return values, rows


def fit_probe(encoded, rows, settings):
    if {r['role'] for r in rows} != {'fit'} or {r['view'] for r in rows} != {'clean'}:
        raise ValueError('Diagnostic probe may fit only clean training-fit examples')
    x = torch.cat([encoded['text'], encoded['vision']], -1).detach().cpu().numpy().astype(np.float64)
    y = np.array([int(r['target']) for r in rows])
    mean = x.mean(0); std = np.maximum(x.std(0), 1e-6)
    estimator = LogisticRegression(C=settings['C'], max_iter=settings['max_iterations'],
        solver='lbfgs', random_state=settings['random_seed'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        estimator.fit((x-mean)/std, y)
    qualified = bool(estimator.n_iter_.max() < settings['max_iterations'] and
                     not any(issubclass(w.category, ConvergenceWarning) for w in caught))
    return {'kind': 'fit_only_linear_separability_probe', 'mean': mean.tolist(), 'std': std.tolist(),
        'coefficient': estimator.coef_[0].tolist(), 'intercept': float(estimator.intercept_[0]),
        'classes': estimator.classes_.tolist(), 'qualified': qualified,
        'fit_ids_sha256': digest(sorted(r['id'] for r in rows)), 'settings': settings,
        'inference_module_added': False, 'coordinate_change_alone_is_not_information_loss': True}


def probe_output(encoded, native, probe):
    x = torch.cat([encoded['text'], encoded['vision']], -1).double()
    score = ((x-x.new_tensor(probe['mean']))/x.new_tensor(probe['std']))@x.new_tensor(probe['coefficient'])+probe['intercept']
    if probe['classes'] != [0, 1]:
        raise ValueError('Binary diagnostic probe class order changed')
    return {**native, 'logits': torch.stack([-score, score], -1).float()*.5}


def control_qualified(policy, fitted):
    if policy['kind'] == 'probe':
        name = 'probe' if policy['policy_id'] == 'probe_refit' else 'J0_probe'
        return fitted[name]['qualified']
    if policy['kind'] in ('bias_only', 'scalar_margin'):
        return fitted['bias_controls'][policy['kind']]['qualified']
    return True


def role_phase(spec, cfg, base, variant, reg, roles, *, audit=False):
    root = root_of(cfg); phase = root/'evaluation'/('audit' if audit else 'selection')
    if (phase/'receipt.json').exists():
        return receipt(phase, reg)
    role_name = 'validation_audit' if audit else 'development'
    if audit:
        selection_receipt = receipt(root/'evaluation/selection', reg)
    results = {}; panels = {}; unqualified = []
    for item in progress(roster(), base, desc='PTS-1 '+role_name, unit='snapshot'):
        folder = phase/item['run_id']; old = folder/'receipt.json'
        if old.exists():
            done = receipt(folder, reg); results[item['run_id']] = done['sha256']; panels[item['run_id']] = done['panel_sha256']
            unqualified.extend(done['unqualified_readouts']); continue
        folder.mkdir(parents=True, exist_ok=True)
        sel_folder = root/'evaluation/selection'/item['run_id']
        with loaded(item, cfg, base, variant, reg, folder) as (model, runtime, device, meta):
            initial_versions = versions(model); initial_state = state_hash(model.state_dict())
            j0_sel = root/'evaluation/selection'/f'J0__seed_{item["seed"]}'
            if item['arm'] == 'J0':
                reference_threshold = float(meta['threshold'])
            else:
                reference_threshold = float(json.loads((j0_sel/'thresholds.json').read_text(encoding='utf-8'))['D8_native']['J0_shared'])
            if audit:
                fitted = json.loads((sel_folder/'fitted_diagnostics.json').read_text(encoding='utf-8'))
                thresholds = json.loads((sel_folder/'thresholds.json').read_text(encoding='utf-8'))
            else:
                fit_values, fit_rows = encode(model, roles['fit'], cfg, runtime, spec, device,
                    threshold=reference_threshold, views=['clean'])
                probe = fit_probe(fit_values, fit_rows, spec['probe'])
                j0_probe = probe if item['arm'] == 'J0' else json.loads((j0_sel/'fitted_diagnostics.json').read_text(encoding='utf-8'))['probe']
                if probe['fit_ids_sha256'] != j0_probe['fit_ids_sha256']:
                    raise ValueError('Snapshot probes were not fitted on the same examples')
                fitted = {'probe': probe, 'J0_probe': j0_probe,
                    'bias_controls': fit_bias_controls(model, roles['fit'], cfg, runtime, spec['panel_seed'], device)}
                write_json(folder/'fitted_diagnostics.json', fitted)
                del fit_values, fit_rows
                thresholds = {}
            values, canonical = encode(model, roles[role_name], cfg, runtime, spec, device, threshold=reference_threshold)
            if not audit:
                original = read_csv(root/'runs'/item['run_id']/'development_predictions.csv')
                replay_selected = [{**row, 'threshold': float(meta['threshold']),
                    'prediction': int(row['prob_1'] >= float(meta['threshold']))} for row in canonical]
                saved_parity = parity(original, replay_selected, cfg['phase_b']['parity'],
                    precision=runtime['training']['precision'])
                if saved_parity['status'] != 'passed':
                    raise ValueError('Current canonical inference differs from the selected snapshot outputs')
                write_json(folder/'selected_snapshot_parity.json', sealed(saved_parity))
            native = forward(model, values, runtime, {'kind': 'geometry', 'objective': 'anchor',
                'target': 'learned', 'transfer': 'directed', 'solver_steps': 10}, {})
            replay = prediction_rows(canonical, native, reference_threshold, 'D8_native')
            canonical_parity = parity(canonical, replay, cfg['phase_b']['parity'], precision=runtime['training']['precision'])
            if canonical_parity['status'] != 'passed':
                raise ValueError('PTS-1 cached native forward differs from canonical inference')
            manifest = sealed({'role': role_name, 'actual_inputs_sha256': input_panel(canonical),
                'seed': spec['panel_seed'], 'epoch': spec['panel_epoch'],
                'rows': [{k: r[k] for k in ['id', 'view', 'role', 'input_sha256']} for r in canonical]})
            shared = phase/'panel_manifest.json'
            write_immutable(shared, manifest)
            write_json(folder/'canonical_parity.json', sealed(canonical_parity))
            skipped = []
            for policy in progress(policies(), runtime, desc=item['run_id']+' readouts', unit='policy'):
                name = policy['policy_id']
                if not control_qualified(policy, fitted):
                    skipped.append({'run_id': item['run_id'], 'policy': name, 'reason': 'fit_did_not_qualify_original_criteria'})
                    continue
                if name == 'D8_native':
                    output = native
                elif policy['kind'] == 'probe':
                    output = probe_output(values, native, fitted['probe' if name == 'probe_refit' else 'J0_probe'])
                else:
                    output = forward(model, values, runtime, policy, fitted['bias_controls'])
                rows = prediction_rows(canonical, output, reference_threshold, name)
                if not audit:
                    threshold, _ = choose_threshold(rows, runtime['training']['threshold'], runtime)
                    thresholds[name] = {'J0_shared': reference_threshold, 'fixed_05': .5, 'policy_selection_refit': threshold}
                if name not in thresholds or thresholds[name]['J0_shared'] != reference_threshold:
                    raise ValueError('Audit may use only previously sealed selection thresholds')
                write_csv(folder/('predictions_'+name+'.csv'), rows)
            if not audit:
                write_json(folder/'thresholds.json', thresholds)
                from .numerics import check
                check(native, canonical, cfg, runtime, folder/'numerics')
            if versions(model) != initial_versions or state_hash(model.state_dict()) != initial_state:
                raise ValueError('Inference diagnostics changed snapshot parameters or buffers')
            done = save_receipt(folder, reg, run_id=item['run_id'], role=role_name,
                panel_sha256=manifest['sha256'], bundle_sha256=file_hash(root/'runs'/item['run_id']/'evaluation_bundle.pt'),
                state_sha256=initial_state, canonical_native_parity='passed',
                fit_and_thresholds_locked_before_audit=audit,
                selected_diagnostics_sha256=receipt(sel_folder, reg)['sha256'] if audit else None,
                unqualified_readouts=skipped, parameter_buffer_versions_unchanged=True,
                qualified_transfer=bool(meta['auxiliary']['qualified_transfer']), official_test_opened=False)
            results[item['run_id']] = done['sha256']; panels[item['run_id']] = manifest['sha256']; unqualified.extend(skipped)
            del values, native, canonical, output
    if len(set(panels.values())) != 1 or len(results) != 6:
        raise ValueError('All six snapshots must share one actual-input panel per role')
    return save_receipt(phase, reg, role=role_name, snapshots=results,
        panel_sha256=next(iter(panels.values())), unqualified_readouts=unqualified,
        selection_receipt_sha256=selection_receipt['sha256'] if audit else None,
        audit_used_for_fit_or_selection=False, official_test_opened=False)


def evaluate(path):
    spec, cfg, base, variant, reg = registered(path)
    from .workflow import paired_integrity
    paired = paired_integrity(cfg, base, reg)
    from .data import prepare
    roles, record = prepare(cfg, base, spec, with_processors=True)
    if record['sha256'] != reg['roles_sha256']:
        raise ValueError('PTS roles changed before evaluation')
    selected = role_phase(spec, cfg, base, variant, reg, roles, audit=False)
    audited = role_phase(spec, cfg, base, variant, reg, roles, audit=True)
    return {'selection_sha256': selected['sha256'], 'audit_sha256': audited['sha256'],
        'paired_training': paired, 'official_test_opened': False, 'phase_c_authorized': False}
