"""A: existing PTS-1 bundles, actual-input parity, calibration and geometric drift."""
import copy
import json
import numpy as np
import torch
from torch.nn import functional as F
from diverge_v2.canonical import classify, parity, state_hash
from diverge_v2.data import role_loader
from diverge_v2.provenance import (root_of, read_sealed, read_csv, write_json, write_csv,
    digest, file_hash)
from diverge_pts1.evaluation import loaded, encode
from diverge_pts1.data import prepare as prepare_roles, input_panel
from diverge_pts.panel import prediction_rows
from bmrga.utils.runtime import progress
from . import protocol as p
from .metrics import calibration, metric


def base_logits(geometry, encoded):
    with torch.no_grad(), torch.autocast(device_type=encoded['text'].device.type, enabled=False):
        coefficients = geometry.coefficients(encoded['text'].float(), encoded['vision'].float())
        return coefficients[0]['logits']+coefficients[1]['logits']


def geometry_stats(geometry, previous=None):
    """Parameter summaries, not an assumption that coordinate drift is harmful."""
    result = []
    with torch.no_grad():
        for suffix, modality in [('t', 'text'), ('v', 'vision')]:
            proto = F.normalize(getattr(geometry, 'prototypes_'+suffix), dim=-1)
            flat = proto.reshape(-1, geometry.dim)
            basis = F.normalize(getattr(geometry, 'basis_'+suffix), dim=0)
            weights = F.softplus(getattr(geometry, 'raw_base_'+suffix))+geometry.base_offset
            matrix = geometry.dim/geometry.rank*(basis*weights[None])@basis.T
            matrix += geometry.eps*torch.eye(geometry.dim, device=matrix.device)
            difference = flat[:, None]-flat[None]
            euclidean = difference.square().sum(-1).sqrt()
            squared_metric = torch.einsum('ijd,de,ije->ij', difference, matrix, difference)
            labels = torch.arange(geometry.classes, device=proto.device).repeat_interleave(geometry.k)
            within = (labels[:, None] == labels[None]) & ~torch.eye(len(flat), dtype=torch.bool, device=proto.device)
            between = labels[:, None] != labels[None]
            small = (basis*weights.sqrt()[None]).T@(basis*weights.sqrt()[None])
            eigenvalues = torch.linalg.eigvalsh(geometry.dim/geometry.rank*small)+geometry.eps
            row = {'modality': modality, 'base_weight_mean': float(weights.mean()),
                'base_weight_min': float(weights.min()), 'base_weight_max': float(weights.max()),
                'metric_trace': float(torch.trace(matrix)), 'metric_frobenius_norm': float(matrix.norm()),
                'metric_min_eigenvalue': geometry.eps if geometry.rank < geometry.dim else float(eigenvalues.min()),
                'metric_max_eigenvalue': float(eigenvalues.max()),
                'prototype_within_class_l2': float(euclidean[within].mean()) if within.any() else None,
                'prototype_between_class_l2': float(euclidean[between].mean()),
                'prototype_within_class_metric_squared': float(squared_metric[within].mean()) if within.any() else None,
                'prototype_between_class_metric_squared': float(squared_metric[between].mean()),
                'coordinate_drift_alone_is_not_degradation': True}
            if previous is not None:
                old = F.normalize(getattr(previous, 'prototypes_'+suffix).to(proto.device), dim=-1)
                oldbasis = F.normalize(getattr(previous, 'basis_'+suffix).to(proto.device), dim=0)
                oldweights = F.softplus(getattr(previous, 'raw_base_'+suffix).to(proto.device))+previous.base_offset
                oldmatrix = previous.dim/previous.rank*(oldbasis*oldweights[None])@oldbasis.T
                oldmatrix += previous.eps*torch.eye(previous.dim, device=proto.device)
                row.update(prototype_normalized_parameter_drift_l2=float((proto-old).norm()),
                    metric_operator_drift_frobenius=float((matrix-oldmatrix).norm()),
                    base_weight_drift_l2=float((weights-oldweights).norm()))
            result.append(row)
    return result


def observable_rows(output, rows, encoded, parent_encoded):
    y = torch.tensor([int(r['target']) for r in rows], device=output['logits'].device)
    if output['logits'].shape[-1] != 2: raise ValueError('Binary closure audit required')
    index = torch.arange(len(y), device=y.device)
    result = []
    margins = {name: value[index, y]-value[index, 1-y] for name, value in
               [('base', output['base_logits']), ('adapted', output['logits'])]}
    with torch.no_grad():
        for m, modality in enumerate(['text', 'vision']):
            c = output['coefficients'][m]
            original = (torch.einsum('bar,br->ba', c['q'], c['base'])+c['offset']).reshape(len(y), 2, -1)
            updated = (torch.einsum('bar,br->ba', c['q'], output['weights'][:, m])+c['offset']).reshape_as(original)
            correct = original[index, y].min(-1).values
            incorrect = original[index, 1-y].min(-1).values
            adapted_distance = updated[index, y].min(-1).values
            cosine = F.cosine_similarity(encoded[modality].float(), parent_encoded[modality].to(y.device).float(), dim=-1)
            for i, source in enumerate(rows):
                result.append({**{k: source[k] for k in ['id', 'view', 'role', 'target', 'input_sha256']},
                    'modality': modality, 'base_signed_class_margin': float(margins['base'][i]),
                    'adapted_signed_class_margin': float(margins['adapted'][i]),
                    'base_nearest_true_prototype_distance': float(correct[i]),
                    'base_nearest_other_prototype_distance': float(incorrect[i]),
                    'adapted_nearest_true_prototype_distance': float(adapted_distance[i]),
                    'adapted_metric_weight_mean': float(output['weights'][i, m].mean()),
                    'metric_weight_displacement_mae': float(output['delta'][i, m].abs().mean()),
                    'embedding_cosine_to_J0': float(cosine[i]),
                    'solver_projected_residual': float(output['solver']['residual'][i]),
                    'labels_used_only_after_forward': True})
    return result


def stage_history(origin, item, complete):
    run = origin/'runs'/item['run_id']; results = []
    for history in sorted(run.glob('stages/*/history.json')):
        relative = history.relative_to(run).as_posix()
        if complete['files'].get(relative) != file_hash(history):
            raise ValueError('Historical epoch history differs from completed source inventory')
        for row in json.loads(history.read_text(encoding='utf-8')):
            fixed = row.get('fixed_J0_threshold_diagnostics') or {}
            for view, values in row.get('views', {}).items():
                results.append({'run_id': item['run_id'], 'stage': row['stage'], 'epoch': row['epoch'],
                    'view': view, 'own_selection_threshold': row['threshold'],
                    'own_selection_macro_f1': values.get('macro_f1'), 'nll': values.get('nll'),
                    'auroc': values.get('auroc', values.get('roc_auc')),
                    'fixed_J0_Q_mean_views': fixed.get('Q'), 'fixed_J0_F_mean_views': fixed.get('F'),
                    'fixed_J0_G_mean_views': fixed.get('G'), 'source_history_sha256': file_hash(history),
                    'audit_used_for_epoch_selection': False})
    return results


def run(path):
    values = p.context(path)
    spec, cfg, base, native, pspec, pcfg, pbase, preg, registration = values
    root = root_of(cfg); folder = root/'audit'; origin = root_of(pcfg)
    if (folder/'receipt.json').exists(): return p.receipt(folder, registration)
    roles, allocation = prepare_roles(cfg, base, pspec, with_processors=True)
    if allocation['sha256'] != preg['roles_sha256']: raise ValueError('Readout audit role membership differs')
    metrics = []; bins = []; parameters = []; history = []; source_models = {}
    for seed in progress(spec['audit_seeds'], base, desc='A: two PTS-1 paired seeds', unit='seed'):
        previous_geometry = None; previous_values = {}; previous_panels = {}; previous_keys = {}
        for arm in ['J0', 'J1', 'J2']:
            item = {'arm': arm, 'seed': seed, 'run_id': f'{arm}__seed_{seed}'}
            out = folder/item['run_id']; out.mkdir(parents=True, exist_ok=True)
            complete = read_sealed(origin/'runs'/item['run_id']/'completion.json')
            history.extend(stage_history(origin, item, complete))
            source_models[item['run_id']] = complete['sha256']
            with loaded(item, pcfg, pbase, native, preg, folder) as (model, runtime, device, meta):
                initial = state_hash(model.state_dict())
                if arm == 'J0': previous_geometry = copy.deepcopy(model.geometry).cpu()
                parameters.extend([{**r, 'run_id': item['run_id'], 'seed': seed, 'arm': arm}
                    for r in geometry_stats(model.geometry, previous_geometry)])
                t0 = read_sealed(origin/'runs'/f'J0__seed_{seed}'/'evaluation_bundle.json')['threshold']
                for role_name, phase in [('development', 'selection'), ('validation_audit', 'audit')]:
                    encoded, canonical = encode(model, roles[role_name], pcfg, runtime, pspec, device, threshold=t0)
                    saved = read_csv(origin/'evaluation'/phase/item['run_id']/'predictions_D8_native.csv')
                    proof = parity(saved, canonical, pcfg['phase_b']['parity'], precision=runtime['training']['precision'])
                    if proof['status'] != 'passed': raise ValueError('A actual-input checkpoint replay parity failed')
                    write_json(out/(role_name+'_parity.json'), proof)
                    if arm == 'J0':
                        previous_values[role_name] = {k: v.detach().cpu() for k, v in encoded.items()}
                        previous_panels[role_name] = input_panel(canonical)
                        previous_keys[role_name] = [(r['id'], r['view'], r['role']) for r in canonical]
                    if input_panel(canonical) != previous_panels[role_name]: raise ValueError('A snapshots have different actual inputs')
                    if [(r['id'], r['view'], r['role']) for r in canonical] != previous_keys[role_name]:
                        raise ValueError('A cross-component embedding order differs from J0')
                    with torch.no_grad(): output = classify(model, encoded, runtime, adapt=True)
                    cached = prediction_rows(canonical, output, t0, 'native')
                    if parity(canonical, cached, pcfg['phase_b']['parity'], precision=runtime['training']['precision'])['status'] != 'passed':
                        raise ValueError('A cached readout differs from canonical')
                    observation = observable_rows(output, canonical, encoded, previous_values[role_name])
                    write_csv(out/(role_name+'_geometric_observations.csv'), observation)
                    old_encoded = {k: v.to(device) for k, v in previous_values[role_name].items()}
                    old_geo = previous_geometry.to(device)
                    alternatives = {'native': cached,
                        'base': prediction_rows(canonical, {**output, 'logits': output['base_logits']}, t0, 'base'),
                        'J0_geometry_current_embedding_base': prediction_rows(canonical,
                            {**output, 'logits': base_logits(old_geo, encoded)}, t0, 'J0_geometry_current_embedding_base'),
                        'current_geometry_J0_embedding_base': prediction_rows(canonical,
                            {**output, 'logits': base_logits(model.geometry, old_encoded)}, t0, 'current_geometry_J0_embedding_base')}
                    for condition, rows in alternatives.items():
                        write_csv(out/(role_name+'_'+condition+'.csv'), rows)
                        for view in spec['views']:
                            selected = [r for r in rows if r['view'] == view]
                            diagnostic, reliability = calibration(selected, bins=spec['calibration_bins'])
                            bins.extend([{**r, 'run_id': item['run_id'], 'role': role_name, 'view': view,
                                          'condition': condition} for r in reliability])
                            for mode, threshold in [('J0_shared', t0), ('fixed_05', .5), ('source_snapshot_threshold', meta['threshold'])]:
                                metrics.append({'run_id': item['run_id'], 'seed': seed, 'arm': arm,
                                    'role': role_name, 'view': view, 'condition': condition, 'threshold_mode': mode,
                                    **metric(selected, threshold),
                                    'cross_component_coordinate_mismatch_is_possible': condition not in ('native', 'base'),
                                    'probability_refit_executed': False, 'official_test_used': False})
                    previous_geometry.cpu()
                    del encoded, output, old_encoded, cached
                if state_hash(model.state_dict()) != initial: raise ValueError('A mutated an existing inference snapshot')
                del model
    write_csv(folder/'readout_calibration.csv', metrics); write_csv(folder/'reliability_bins.csv', bins)
    write_csv(folder/'prototype_metric_parameters.csv', parameters); write_csv(folder/'epoch_history.csv', history)
    return p.save_receipt(folder, registration, kind='geometric_readout_A', status='passed',
        source_models=source_models, canonical_actual_input_parity='passed',
        parameter_buffer_values_unchanged=True, new_training_runs=0, new_optimizer_steps=0,
        probability_calibration_refit=False, raw_probability_and_threshold_metrics_separated=True,
        cross_component_analysis_is_diagnostic_not_causal_proof=True,
        no_architecture_change=True, official_test_opened=False, phase_c_authorized=False)
