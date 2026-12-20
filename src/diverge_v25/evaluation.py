"""Development-locked interventions; per-seed test gates and results-only exports."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import torch

from bmrga.utils.runtime import progress
from diverge_v2.canonical import parity
from diverge_v2.data import role_loader
from diverge_v2.provenance import write_csv
from tools.diverge_core.common import digest, file_hash, read_sealed, sealed, write_immutable, write_json
from . import controls, data, dose, metrics, numerics, panels, protocol as p, training
from .model import intervention_policies, policy_id, primary_policies


def loader(role, cfg, spec, runtime, view, shift=None):
    if view == 'stress':
        return role_loader(role, cfg, runtime, spec['panel_seed'], 0, views=['stress'])
    if view.startswith('text_shift_'):
        return data.shift_loader(role, spec, runtime, view, text_index=int(view.rsplit('_', 1)[1]))
    if view.startswith('vision_shift_'):
        return data.shift_loader(role, spec, runtime, view, image_index=int(view.rsplit('_', 1)[1]))
    if view == 'both_shift':
        if shift is None:
            raise ValueError('The principal shift must be selected before paired both-shift inference')
        return data.shift_loader(role, spec, runtime, view, text_index=shift['text_index'], image_index=shift['image_index'])
    if view != 'clean':
        raise ValueError('Unknown V2.5 panel view')
    return data.shift_loader(role, spec, runtime, view)


def _predict(panel, model, runtime, device, policy, heads, spec, *, donor=None):
    head = heads.get(policy.get('readout'))
    return panels.predict(panel, model, runtime, device, policy, head=head, donor=donor,
        permutation_seed=spec['panel_seed'])[0]


def _panel_manifest(spec, dataset, panel, *, shift=None):
    role = panel.rows[0]['role']
    view = panel.rows[0]['view']
    value = sealed({'role': role, 'view': view,
        'samples': len(panel.rows), 'input_panel_sha256': digest([(r['id'], r['input_sha256']) for r in panel.rows])})
    filename = f"{role.replace(':', '_')}__{view}"
    if view == 'both_shift':
        if shift is None:
            raise ValueError('Combined panel identity requires its locked text and image severities')
        # Seeds can select different pairs under the same view label. Keep the
        # record payload stable so existing partition hashes remain valid.
        filename += f"__text_{shift['text_index']:d}__vision_{shift['image_index']:d}"
    target = p.root(spec)/dataset/'panels'/(filename+'.json')
    write_immutable(target, value)
    return value


def _recipient_operating(spec, base, cfg, roles, model, runtime, device, heads, shift, threshold):
    result = {}; observed = {}
    left = {'readout': 'geometry', 'objective': 'anchor', 'transfer': 'none', 'recipient': 'vision', 'steps': 10}
    right = {**left, 'recipient': 'text'}
    for kind, index in (('text', shift['text_index']), ('vision', shift['image_index'])):
        view = kind+'_shift_'+str(index)
        panel = panels.encode(model, loader(roles['policy_selection'], cfg, spec, runtime, view),
            runtime, device, role='policy_selection')
        observed[view] = panel
        result[view] = dose.choose_operating_pair(left, right,
            lambda policy: _predict(panel, model, runtime, device, policy, heads, spec),
            spec['dose'], base['data']['labels'], threshold, spec['dose']['primary_preservation'],
            selection_metric='macro_f1')
    if all('selection_left' in value for value in result.values()):
        common_budget = min(value['target_output_dose'] for value in result.values())
        for view, panel in observed.items():
            result[view] = dose.choose_operating_pair(left, right,
                lambda policy: _predict(panel, model, runtime, device, policy, heads, spec),
                spec['dose'], base['data']['labels'], threshold, spec['dose']['primary_preservation'],
                selection_metric='macro_f1', target_output_dose=common_budget)
        points = list(result.values())
        if all('selection_left' in value for value in points):
            cross = dose.common_support(points[0]['selection_left'], points[1]['selection_left'], spec['dose'])
            cross_right = dose.common_support(points[0]['selection_right'], points[1]['selection_right'], spec['dose'])
            for value in result.values():
                value['common_four_cell_output_dose'] = common_budget
                value['cross_shift_output_support'] = {'vision': cross, 'text': cross_right}
                if not cross['qualified'] or not cross_right['qualified']:
                    value['qualified'] = False
                    value['reason'] = 'cross_shift_output_distribution_matching_failed'
    return result


def _prepare_policy_lock(spec, reg, dataset, cfg, base, roles, seed, folder):
    path = folder/'policy_lock.json'
    if path.exists():
        result = read_sealed(path)
        if result['registration_sha256'] != reg['sha256']:
            raise ValueError('Policy lock belongs to another registry')
        return result
    locked = {}; shift = None; operating = {}; common_heads = None
    for arm in progress(p.ARMS, base, desc='V2.5 lock selection policies', unit='model'):
        with training.loaded(spec, reg, dataset, cfg, base, seed, arm, folder/'policy_runtime'/arm) as (model, runtime, device, meta):
            if arm == 'PR':
                fit = panels.encode(model, data.shift_loader(roles['fit'], spec, runtime), runtime, device, role='fit')
                head_selection = panels.encode(model, role_loader(roles['development'], cfg, runtime,
                    spec['panel_seed'], 0, views=['clean', 'stress']), runtime, device, role='development')
                heads, common_heads = controls.fit_heads(fit, model, runtime, device, spec, folder/'controls', reg, seed,
                    selection_panel=head_selection)
                del fit, head_selection
            else:
                heads = {}
            selected = panels.encode(model, data.shift_loader(roles['policy_selection'], spec, runtime),
                runtime, device, role='policy_selection')
            panel_identity = _panel_manifest(spec, dataset, selected)
            predictions = {}; readouts = {'native': {'readout': 'native'}, 'base': {'readout': 'base'}, 'evidence': {'readout': 'evidence'}}
            if arm == 'EVIDENCE_ONLY':
                readouts['geometry_plugin'] = primary_policies()['pr']
            if arm == 'PR':
                readouts['pr'] = primary_policies()['pr']
            fitted = {}
            for name, policy in readouts.items():
                rows = _predict(selected, model, runtime, device, policy, heads, spec)
                predictions[name] = rows
                calibration = metrics.fit_probability_calibration(rows, role='policy_selection')
                threshold = metrics.choose_policy_threshold(rows, base['training']['threshold'])
                calibrated_threshold = (metrics.choose_policy_threshold(metrics.calibrated(rows, calibration),
                    base['training']['threshold']) if calibration['qualified'] else None)
                fitted[name] = {'policy': policy, 'threshold': threshold, 'calibration': calibration,
                    'calibrated_threshold': calibrated_threshold, 'margin_association': metrics.margin_regression(rows)}
                panels.write_predictions(folder/'policy_selection'/arm/(name+'.parquet'), rows,
                    identity={'registration_sha256': reg['sha256'], 'dataset': dataset, 'seed': seed, 'arm': arm})
            if arm == 'PR':
                # Native parity includes every logit, probability and base field.
                expected = [{**r, 'threshold': meta['threshold'], 'prediction': int(r['prob_1'] >= meta['threshold'])}
                    for r in predictions['native']]
                actual = [{**r, 'threshold': meta['threshold'], 'prediction': int(r['prob_1'] >= meta['threshold'])}
                    for r in predictions['pr']]
                check = parity(expected, actual, cfg['phase_b']['parity'], precision=runtime['training']['precision'])
                if check['status'] != 'passed':
                    raise ValueError('V2.5 PR intervention helper does not reproduce native logits')
                write_immutable(folder/'common_native_parity.json', sealed(check))
                unimodal = {}
                views = ['clean']+[f'text_shift_{i}' for i in range(3)]+[f'vision_shift_{i}' for i in range(3)]
                for view in views:
                    panel = selected if view == 'clean' else panels.encode(model,
                        loader(roles['policy_selection'], cfg, spec, runtime, view), runtime, device, role='policy_selection')
                    _panel_manifest(spec, dataset, panel)
                    scores = {}
                    for modality in ('text', 'vision'):
                        rows = _predict(panel, model, runtime, device, {'readout': 'unimodal_'+modality}, heads, spec)
                        scores[modality] = metrics.summarize(rows, base['data']['labels'], .5)['macro_f1']
                    unimodal[view] = scores
                shift = dose.choose_principal_shift(unimodal, spec['shift'])
                shift['unimodal_selection_scores'] = unimodal
                principal = primary_policies()
                def evaluate(policy):
                    return _predict(selected, model, runtime, device, policy, heads, spec)
                for target in progress(spec['dose']['preservation_targets'], runtime,
                        desc='V2.5 selection-only dose/preservation targets', unit='target'):
                    tag = f'{target:.2f}'
                    for name in ('affine', 'scalar', 'gate', 'fixed'):
                        operating[tag+'_'+name] = dose.choose_operating_pair(principal['pr'], principal[name],
                            evaluate, spec['dose'], base['data']['labels'], meta['threshold'], target)
                key = f'{spec["dose"]["primary_preservation"]:.2f}_'
                candidates = [(name, operating[key+name]) for name in ('scalar', 'gate') if operating[key+name]['qualified']]
                selected_control = max(candidates, key=lambda x: (x[1]['selection_right']['ECR'], x[0]))[0] if candidates else None
                fitted['strong_control_selection'] = {'selected_control': selected_control,
                    'rule': 'highest selection ECR at the registered preservation and output-dose constraints; tie by ID',
                    'test_used': False}
                fitted['recipient_operating'] = _recipient_operating(spec, base, cfg, roles,
                    model, runtime, device, heads, shift, meta['threshold'])
            if arm == 'PR_TEXT':
                if shift is None:
                    raise ValueError('PR must lock the principal shift before the text-trained support check')
                support = {}
                for kind, index in (('text', shift['text_index']), ('vision', shift['image_index'])):
                    view = kind+'_shift_'+str(index)
                    panel = panels.encode(model, loader(roles['policy_selection'], cfg, spec, runtime, view),
                        runtime, device, role='policy_selection')
                    for modality in ('text', 'vision'):
                        rows = _predict(panel, model, runtime, device, {'readout': 'unimodal_'+modality}, heads, spec)
                        support[view+'_'+modality] = metrics.summarize(rows, base['data']['labels'], .5)['macro_f1']
                tview = 'text_shift_'+str(shift['text_index']); vview = 'vision_shift_'+str(shift['image_index'])
                gap_t = support[tview+'_vision']-support[tview+'_text']
                gap_v = support[vview+'_vision']-support[vview+'_text']
                support['strength_control_qualified'] = bool(gap_t > 0 and gap_v < 0
                    and abs(abs(gap_t)-abs(gap_v)) <= spec['shift']['strength_gap_tolerance'])
                fitted['recipient_training_support_check'] = support
                fitted['recipient_operating'] = _recipient_operating(spec, base, cfg, roles,
                    model, runtime, device, heads, shift, meta['threshold'])
            locked[arm] = {'bundle_metadata_sha256': meta['sha256'], 'native_threshold': meta['threshold'],
                'panel_sha256': panel_identity['sha256'], 'readouts': fitted}
            del selected, predictions, heads
        del model
        gc.collect(); torch.cuda.empty_cache()
    value = sealed({'registration_sha256': reg['sha256'], 'dataset': dataset, 'seed': seed,
        'arms': locked, 'shift': shift, 'operating_pairs': operating,
        'common_controls_sha256': common_heads['sha256'], 'fit_role': 'policy_selection',
        'test_used': False, 'source_sha256': reg['source']['sha256']})
    write_immutable(path, value)
    return value


def require_test_gate(spec, reg, dataset, cfg, base, seed, lock, numerical):
    approval = p.require_approval(spec, reg, 'access')
    p.require_execution_source(reg['source'])
    if lock['source_sha256'] != reg['source']['sha256']:
        raise ValueError('Source changed before conditional test access')
    models = {}
    for arm in p.ARMS:
        done = training.completed(spec, reg, dataset, cfg, base, seed, arm)
        if done is None:
            raise ValueError('All six paired-seed branches must complete before test access')
        run = training.run_root(spec, dataset, seed, arm)
        meta = read_sealed(run/'evaluation_bundle.json')
        check = read_sealed(run/'prediction_parity.json')
        if (check['status'] != 'passed' or meta['state_sha256'] != done['state_sha256']
                or lock['arms'][arm]['bundle_metadata_sha256'] != meta['sha256']):
            raise ValueError('Training/parity/policy state differs before first test inference')
        training.qualify(meta, arm)
        models[arm] = done['sha256']
    if (numerical['cases'] != numerical['required_cases'] or numerical['derivative_failures']
            or numerical['negative_objective_gaps'] or numerical['rank_bound_failures']):
        raise ValueError('Full numerical coverage and literal derivative/gap checks are mandatory before test')
    return sealed({'registration_sha256': reg['sha256'], 'approval_sha256': approval['sha256'],
        'dataset': dataset, 'seed': seed, 'training_completions': models,
        'policy_lock_sha256': lock['sha256'], 'numerical_sha256': numerical['sha256'],
        'unqualified_references_preserved': numerical['unqualified_references_preserved'],
        'phase_c_authorized': False, 'test_fitting': False})


def _policies_for_view(spec, arm, view, lock):
    values = intervention_policies(spec, arm)
    if view not in ('clean', 'stress'):
        result = {name: policy for name, policy in values.items() if name.startswith('recipient_') or name in ('native', 'base')}
        fitted = lock['arms'][arm]['readouts'].get('recipient_operating', {}).get(view)
        if fitted and all('alpha' in fitted[key] for key in ('left_policy', 'right_policy')):
            result['recipient_matched_vision'] = fitted['left_policy']
            result['recipient_matched_text'] = fitted['right_policy']
        return result
    if arm == 'PR':
        for name, fitted in lock['operating_pairs'].items():
            # Even failed fits are retained in the lock. They never become a
            # qualified matched contrast by evaluating a convenient subset.
            if all('alpha' in fitted[key] for key in ('left_policy', 'right_policy')):
                values['op_'+name+'_left'] = fitted['left_policy']
                values['op_'+name+'_right'] = fitted['right_policy']
    return values


def _evaluate_arm_role(spec, reg, dataset, cfg, base, roles, seed, arm, role_name, lock, folder):
    target = folder/'evaluation'/role_name.replace(':', '_')/arm
    if (target/'receipt.json').exists():
        return p.receipt(target, reg)
    manifest = []; summaries = []; costs = []; fitted_readouts = lock['arms'][arm]['readouts']
    with training.loaded(spec, reg, dataset, cfg, base, seed, arm, target) as (model, runtime, device, meta):
        if role_name in roles:
            role = roles[role_name]
        else:
            # This branch is reached only after require_test_gate and marker publication.
            from bmrga.models.encoders import load_processors
            tokenizer, processor = load_processors(base)
            role = data.view_dataset(spec, dataset, base, role_name.removeprefix('test:'), tokenizer, processor)
        heads = controls.load_heads(folder/'controls', model, device, spec, reg) if arm == 'PR' else {}
        views = ['clean', 'stress']
        if arm in ('PR', 'PR_TEXT'):
            views += [f'text_shift_{i}' for i in range(3)]+[f'vision_shift_{i}' for i in range(3)]+['both_shift']
        for view in progress(views, runtime, desc='V2.5 '+role_name+' '+arm, unit='view'):
            if shutil.disk_usage(p.root(spec)).free < spec['execution']['minimum_free_gib']*2**30:
                raise RuntimeError('V2.5 reached the disk reserve before the next inference partition; no bundle retired early')
            panel = panels.encode(model, loader(role, cfg, spec, runtime, view, lock['shift']), runtime, device, role=role_name)
            panel_identity = _panel_manifest(spec, dataset, panel, shift=lock['shift'])
            policies = _policies_for_view(spec, arm, view, lock)
            pool = panels.donor_pool(panel, model, runtime, device) if any('donor_mode' in q for q in policies.values()) else None
            for name, policy in progress(list(policies.items()), runtime,
                    desc='V2.5 '+view+' readouts', unit='policy', leave=False):
                rows, timing = panels.predict(panel, model, runtime, device, policy,
                    head=heads.get(policy.get('readout')), donor=pool, permutation_seed=spec['panel_seed'])
                identity = {'registration_sha256': reg['sha256'], 'dataset': dataset, 'seed': seed,
                    'arm': arm, 'policy_name': name, 'policy_sha256': policy_id(policy),
                    'checkpoint_metadata_sha256': meta['sha256'], 'panel_sha256': panel_identity['sha256']}
                point = None
                if name.startswith('op_'):
                    point = lock['operating_pairs'][name[3:].rsplit('_', 1)[0]]
                elif name.startswith('recipient_matched_'):
                    point = fitted_readouts['recipient_operating'][view]
                identity['matching_status'] = ('qualified' if point['qualified'] else 'attempted_unqualified') if point else 'not_applicable_native_or_diagnostic'
                identity['operating_point_fit_role'] = 'policy_selection' if point else None
                file = target/view/(name+'.parquet')
                panels.write_predictions(file, rows, identity=identity)
                thresholds = {'native_original': meta['threshold'], 'fixed_05': .5,
                    'shared_PR': lock['arms']['PR']['native_threshold']}
                if name in fitted_readouts:
                    thresholds['readout_own'] = fitted_readouts[name]['threshold']
                for mode, threshold in thresholds.items():
                    score = metrics.summarize(rows, base['data']['labels'], threshold, spec['dose']['quantiles'])
                    summaries.append({'dataset': dataset, 'seed': seed, 'arm': arm, 'role': role_name,
                        'view': view, 'policy': name, 'threshold_mode': mode, **score})
                if name in fitted_readouts and fitted_readouts[name]['calibration']['qualified']:
                    calibration = fitted_readouts[name]['calibration']
                    adjusted = metrics.calibrated(rows, calibration)
                    score = metrics.summarize(adjusted, base['data']['labels'],
                        fitted_readouts[name]['calibrated_threshold'], spec['dose']['quantiles'])
                    summaries.append({'dataset': dataset, 'seed': seed, 'arm': arm, 'role': role_name,
                        'view': view, 'policy': name, 'threshold_mode': 'probability_calibrated_own', **score,
                        'calibration_fit_role': 'policy_selection', 'calibration_is_not_geometric_adaptation': True})
                    write_immutable(target/view/(name+'_calibration_audit.json'), sealed({
                        'calibration': calibration, 'margin_association_audit': metrics.regression_audit(
                            rows, fitted_readouts[name]['margin_association']), 'test_fitting': False}))
                manifest.append({**identity, 'role': role_name, 'view': view,
                    'file': str(file.relative_to(folder)), 'rows': len(rows)})
                costs.append({'dataset': dataset, 'seed': seed, 'arm': arm, 'role': role_name,
                    'view': view, 'policy': name, 'encoding_seconds_for_this_shared_panel': panel.encoding_seconds,
                    **timing, 'evaluation_batch_size': runtime['training']['eval_batch_size'],
                    'encoding_cost_is_shared_not_summed_per_policy': True})
            del panel, pool
        del heads
    del model
    write_csv(target/'metrics.csv', summaries)
    write_csv(target/'inference_costs.csv', costs)
    write_immutable(target/'partitions.json', sealed({'partitions': manifest}))
    return p.save_receipt(target, reg, policy_lock_sha256=lock['sha256'], partitions=manifest,
        metrics=summaries, test_fitting=False)


def export_seed(folder, reg):
    target = folder/'results_only.zip'
    # Export only scientific results. Training directories and all .pt weights
    # are excluded; common-head fit provenance is retained in heads.json.
    selected = [f for f in sorted(folder.rglob('*')) if f.is_file() and f != target
        and f.name not in ('receipt.json',) and f.suffix not in ('.pt', '.tmp', '.zip')
        and 'runtime' not in str(f.relative_to(folder))]
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as output:
        for file in selected:
            output.write(file, file.relative_to(folder).as_posix())
    with zipfile.ZipFile(target) as check:
        if check.testzip() is not None or len(check.infolist()) != len(selected):
            raise ValueError('Results-only seed export failed read-back verification')
    return {'file': target.name, 'bytes': target.stat().st_size, 'sha256': file_hash(target),
        'files': len(selected), 'checkpoints_included': False, 'training_directories_included': False}


def run_seed(spec, reg, dataset, cfg, base, roles, seed):
    folder = p.root(spec)/dataset/'seeds'/str(seed)
    lock = _prepare_policy_lock(spec, reg, dataset, cfg, base, roles, seed, folder)
    numerical = numerics.check_seed(spec, reg, dataset, cfg, base, roles, seed, folder/'numerics')
    gate = require_test_gate(spec, reg, dataset, cfg, base, seed, lock, numerical)
    write_immutable(folder/'test_access.json', gate)  # Before constructing test datasets or processors.
    receipts = {}; native_scores = []
    for role in ['validation_audit', *['test:'+s for s in spec['datasets'][dataset]['test_splits']]]:
        for arm in p.ARMS:
            value = _evaluate_arm_role(spec, reg, dataset, cfg, base, roles, seed, arm, role, lock, folder)
            receipts[role+'/'+arm] = value['sha256']
            if role.removeprefix('test:') in spec['datasets'][dataset]['ood_splits']:
                native_scores.extend(r for r in value['metrics'] if r['view'] == 'clean'
                    and r['policy'] == 'native' and r['threshold_mode'] == 'native_original')
    seed_report = sealed({'registration_sha256': reg['sha256'], 'dataset': dataset, 'seed': seed,
        'models': len(p.ARMS), 'reference_cases': numerical['cases'],
        'unqualified_references_preserved': numerical['unqualified_references_preserved'],
        'primary_operating_qualification': {k: v['qualified'] for k, v in lock['operating_pairs'].items()},
        'recipient_shift_strength_qualified': lock['shift']['qualified'],
        'native_clean_domain_means': {arm: float(np.mean([r['macro_f1'] for r in native_scores if r['arm'] == arm]))
            for arm in p.ARMS}, 'full_cohort_statistics_complete': False,
        'statistical_superiority_claimed': False})
    write_immutable(folder/'seed_summary.json', seed_report)
    lines = ['# V2.5 seed result', '', f'{dataset}; seed {seed}. Full-cohort statistics are pending.', '',
        '| Arm | Clean OOD/test Macro-F1 |', '| --- | --- |']
    for arm, value in seed_report['native_clean_domain_means'].items():
        lines.append(f'| {arm} | {metrics.formatted_percent(value)} |')
    lines += ['', 'All matching/reference failures remain in the raw results; this seed report makes no superiority claim.']
    (folder/'seed_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    export = export_seed(folder, reg)
    return p.save_receipt(folder, reg, dataset=dataset, seed=seed,
        policy_lock_sha256=lock['sha256'], numerical_sha256=numerical['sha256'],
        all_seed_jobs_complete=True, results_only_export_verified=True,
        results_export=export, role_arm_receipts=receipts,
        all_references_qualified=numerical['all_references_qualified'],
        official_test_inference_executed=True, test_fitting=False, phase_c_authorized=False)
