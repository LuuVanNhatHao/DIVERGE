"""Shared-rank attribution panels, paired contrasts and evidence export."""

from collections import defaultdict
from statistics import mean, stdev

import torch

from diverge import data, metrics, panels, rank_geometry, rank_reporting, statistics
from diverge.artifacts import checked_file, receipt, save_receipt, seed_directory, write_results_zip
from diverge.core.canonical import parity
from diverge.core.loss import unchanged_eval
from diverge.core.provenance import write_csv
from diverge.datasets.roles import role_loader
from diverge.model import remake_problem
from diverge.records import digest, file_hash, read_sealed, sealed, write_immutable
from tools.e3_attribution_training import ARMS, DATASET, WARMUP, loaded, recipe
from tools.e3_development import compare_stress_inputs


FIT, AUDIT = 'policy_selection', 'validation_audit'
VIEWS = ('clean', 'stress')
ALL_RANKS = ('all', *rank_geometry.GROUPS)
POOL = 'pooled_four_ood_domains'
IDENTITY = ('role', 'view', 'id', 'group_id', 'input_sha256', 'target')
READOUTS = rank_geometry.ARMS


CONTRASTS = {
    'pr_training_at_full': ((1, 'PR', 'full'), (-1, 'AFFINE', 'full')),
    'pr_training_at_affine': ((1, 'PR', 'affine'), (-1, 'AFFINE', 'affine')),
    'full_readout_on_pr': ((1, 'PR', 'full'), (-1, 'PR', 'affine')),
    'training_by_readout': ((1, 'PR', 'full'), (-1, 'PR', 'affine'),
                           (-1, 'AFFINE', 'full'), (1, 'AFFINE', 'affine')),
    'learned_vs_frozen_at_full': ((1, 'PR', 'full'), (-1, 'FROZEN_PR', 'full')),
    'learned_vs_frozen_correction_gain': ((1, 'PR', 'full'), (-1, 'PR', 'base'),
                                         (-1, 'FROZEN_PR', 'full'), (1, 'FROZEN_PR', 'base')),
}
EXTRA = {
    'full_readout_on_affine': ((1, 'AFFINE', 'full'), (-1, 'AFFINE', 'affine')),
    'pr_vs_affine_base': ((1, 'PR', 'base'), (-1, 'AFFINE', 'base')),
    'learned_vs_frozen_base': ((1, 'PR', 'base'), (-1, 'FROZEN_PR', 'base')),
}


def partition_name(role, view):
    return role.replace(':', '_')+'__'+view


def encode(role, name, view, parent, cfg, state):
    model, runtime, device = state
    loader = (data.shift_loader(role, parent, runtime, 'clean') if view == 'clean'
              else role_loader(role, cfg, runtime, parent['panel_seed'], 0, views=['stress']))
    return panels.encode(model, loader, runtime, device, role=name)


def reference_ranks(panel, model, runtime, device, tolerance):
    values = []
    with unchanged_eval(model), torch.no_grad():
        for start, stop, encoded in panel.batches(runtime['training']['eval_batch_size'], device):
            output = model.classify_embeddings(encoded, adapt=False, recipient_override='vision',
                transfer_override='directed', coupling_override='none', control_scale=[1., 1.])
            _, ranks = rank_geometry.spectrum(remake_problem(model, output, 'anchor'), tolerance)
            values.extend({**row, 'reference_rank': rank['rank'], 'rank_group': rank['rank_group']}
                          for row, rank in zip(panel.rows[start:stop], ranks, strict=True))
    return values


def impose_reference(readout, reference):
    for measured, fixed in zip(readout.rows, reference, strict=True):
        if any(measured[key] != fixed[key] for key in IDENTITY):
            raise ValueError('Training arms must share exactly the same ordered inputs, labels and source groups')
        measured.update(native_rank=measured['rank'], native_rank_group=measured['rank_group'],
                        rank_group=fixed['rank_group'], reference_rank=fixed['reference_rank'])


def native_parity(readout, arm, threshold, cfg, runtime):
    def records(rows):
        return [{**row, 'threshold': threshold, 'prediction': int(row['prob_1'] >= threshold)} for row in rows]

    name = 'affine' if recipe(arm) == 'AFFINE' else 'full'
    result = parity(records(readout.render('native_replay')), records(readout.render(name)),
                    cfg['checks']['parity'], precision=runtime['training']['precision'])
    if result['status'] != 'passed':
        raise ValueError(f'{arm} crossed readout differs from its native predictions')
    return result


def measure(folder, reg, parent, seed, cfg, base, panel_roles, snapshots, proofs, threshold, batch, *,
            development, test_access=None):
    expected = ([(role, view) for role in (FIT, AUDIT) for view in VIEWS] if development
                else [('test:'+split, 'clean') for split in reg['test_splits']])
    if list(panel_roles) != expected:
        raise ValueError('Panel roles differ from the locked development or historical OOD scope')
    if development and test_access is not None:
        raise ValueError('Development has no test access')
    if not development and (test_access is None or test_access['registration_sha256'] != reg['sha256']
            or test_access['seed'] != seed or test_access['test_splits'] != reg['test_splits']
            or test_access['test_fitting'] is not False):
        raise ValueError('OOD requires the locked per-seed access receipt')
    access_hash = None if test_access is None else test_access['sha256']
    if (folder/'receipt.json').is_file():
        done = receipt(folder, reg)
        if (done['checkpoints'] != proofs or done['threshold'] != threshold
                or done['access_sha256'] != access_hash
                or done['test_used'] is not (not development) or done['test_fitting'] is not False):
            raise ValueError('Previous panel receipt differs from the approved models and roles')
        return done
    with loaded(snapshots[WARMUP], WARMUP, cfg, base, batch, folder/'runtime/warmup', proofs[WARMUP]) as state:
        references = {}
        for (role, view), dataset in panel_roles.items():
            panel = encode(dataset, role, view, parent, cfg, state)
            if not development and len(panel.rows) != reg['test_counts'][role.removeprefix('test:')]:
                raise ValueError('Historical OOD membership differs from the registered counts')
            references[role, view] = reference_ranks(panel, *state, reg['spectrum_tolerance'])
    if development:
        for role in (FIT, AUDIT):
            compare_stress_inputs(references[role, 'clean'], references[role, 'stress'], role)
    amount = parent['execution']['numerical_samples']
    checks, matches = [], []
    for arm in ARMS:
        fit = {}
        target = folder/arm
        with loaded(snapshots[arm], arm, cfg, base, batch, folder/'runtime'/arm, proofs[arm]) as state:
            model, runtime, device = state
            labels = runtime['data']['labels']
            for (role, view), dataset in panel_roles.items():
                key = partition_name(role, view)
                panel = encode(dataset, role, view, parent, cfg, state)
                audit_parity = development and role == AUDIT and view == 'clean'
                values, cases = rank_geometry.readouts(panel, model, runtime, device,
                    steps=reg['solver_steps'], tolerance=reg['spectrum_tolerance'],
                    box_tolerance=cfg['reference']['box_tolerance'], panel_seed=reg['panel_seed'],
                    numerical=amount if role == FIT else 0, replay_native=audit_parity)
                impose_reference(values, references[role, view])
                if role == FIT:
                    numerical = rank_reporting.check_references(cases, cfg, amount)
                    write_csv(target/(key+'_fp64.csv'), numerical)
                    if any(r['negative_gap'] or not r['derivatives_qualified'] for r in numerical):
                        raise ValueError(f'{arm} {view} has critical FP64 verification failures')
                    checks.append({'training_arm': arm, 'view': view, 'cases': len(numerical),
                                   'unqualified': sum(not item['qualified'] for item in numerical)})
                    points = rank_reporting.fit_points(values, labels, threshold, reg['dose'])
                    fit[view] = sealed({'registration_sha256': reg['sha256'],
                        'checkpoint_sha256': proofs[arm]['checkpoint_sha256'], 'threshold': threshold,
                        'fitting_role': FIT, 'view': view, 'test_used': False, 'points': points})
                    write_immutable(target/(view+'_policy.json'), fit[view])
                    continue
                if audit_parity:
                    write_immutable(target/'native_parity.json', sealed(native_parity(values, arm, threshold, cfg, runtime)))
                points = fit[view]['points'] if development else {}
                rows = rank_reporting.wide_rows(values, points)
                identity = {'registration_sha256': reg['sha256'], 'seed': seed, 'training_arm': arm,
                    'threshold': threshold, 'checkpoint_sha256': proofs[arm]['checkpoint_sha256'],
                    'rank_reference_sha256': proofs[WARMUP]['checkpoint_sha256']}
                panels.write_predictions(target/(key+'.parquet'), rows, identity=identity)
                for group, definitions in points.items():
                    for control, point in definitions.items():
                        part = [row for row in rows if row['rank_group'] == group]
                        audit = rank_reporting.matched_cell(part, control, labels, threshold, reg['dose'])
                        matches.append({'training_arm': arm, 'view': view, 'rank_group': group, 'comparator': control,
                            'samples': len(part), 'selection_qualified': point['qualified'],
                            'selection_reason': point['reason'], 'audit_qualified': audit['qualified'],
                            'audit_reason': audit['reason'], 'audit_support': audit.get('support'),
                            'qualified': point['qualified'] and audit['qualified'],
                            **{f'{side}_{metric}': audit.get(side, {}).get(metric)
                               for side in ('full', 'control') for metric in ('ECR', 'preservation', 'macro_f1')}})
    if development:
        write_csv(folder/'matching.csv', matches)
    write_immutable(folder/'panels.json', sealed({'panels': [
        {'role': role, 'view': view, 'cases': len(rows), 'shared_rank_and_input_sha256': digest(rows)}
        for (role, view), rows in references.items()], 'rank_reference': 'shared_pre_joint_warmup'}))
    return save_receipt(folder, reg, checkpoints=proofs, threshold=threshold, numerical=checks,
                        access_sha256=access_hash, test_used=not development, test_fitting=False)


def long_cells(folder, partition_names, unit, reg, threshold):
    result = {}
    expected = None
    for arm in ARMS:
        rows = [row for partition in partition_names
                for row in panels.read_predictions(folder/arm/(partition+'.parquet'))]
        identities = [(tuple(row[key] for key in IDENTITY), row['rank_group'], row['reference_rank']) for row in rows]
        if not rows or expected is not None and identities != expected:
            raise ValueError('Receipt panels disagree on the common rank and inputs')
        expected = identities
        if any(row['registration_sha256'] != reg['sha256'] or row['training_arm'] != arm
               or row['seed'] != unit['seed'] or row['threshold'] != threshold for row in rows):
            raise ValueError('Prediction belongs to a different seed, checkpoint or threshold')
        for group in ALL_RANKS:
            part = rows if group == 'all' else [row for row in rows if row['rank_group'] == group]
            for readout in READOUTS:
                result[arm, group, readout] = rank_reporting.long_rows(part, readout)
    return result


def summarize_panel(rows, panel, seed, threshold, labels, quantiles):
    result = []
    for (arm, group, readout), values in rows.items():
        scores = metrics.summarize(values, labels, threshold, quantiles) if values else {}
        result.append({'panel': panel, 'seed': seed, 'rank_group': group, 'training_arm': arm,
            'readout': readout, 'samples': len(values), 'class_0': sum(row['target'] == 0 for row in values),
            'class_1': sum(row['target'] == 1 for row in values), 'threshold': threshold,
            **{key: scores.get(key) for key in ('macro_f1', 'accuracy', 'ECR', 'preservation', 'base_wrong',
                                                'base_correct', 'WC', 'CW', 'mean_output_dose')}})
    return result


def contrast_cells(rows, threshold, group, coefficients, weight=1., metric='macro_f1'):
    parts = [statistics.cell(rows[arm, group, readout], threshold, metric, weight*coefficient,
                             shared_group_scope='attribution_content')
             for coefficient, arm, readout in coefficients if rows[arm, group, readout]]
    return parts if len(parts) == len(coefficients) else []


def effects(rows, panel, seed, threshold, primary_cases):
    diagnostics = []
    for group in ALL_RANKS:
        definitions = {**CONTRASTS, **EXTRA}
        for arm in ARMS:
            definitions[f'full_minus_rank1_{arm}'] = ((1, arm, 'full'), (-1, arm, 'rank1'))
        for name, terms in definitions.items():
            cells = contrast_cells(rows, threshold, group, terms)
            diagnostics.append({'panel': panel, 'seed': seed, 'rank_group': group, 'contrast': name,
                                'metric': 'macro_f1', 'effect': statistics.effect(cells) if cells else None})
            if panel == POOL and group == 'all' and name in CONTRASTS and cells:
                primary_cases[name].append(cells)
    for arm in ARMS:
        terms = ((1, arm, 'full'), (-1, arm, 'rank1'))
        for metric in rank_reporting.ENDPOINTS:
            g1 = contrast_cells(rows, threshold, 'G1', terms, weight=-1., metric=metric)
            g2 = contrast_cells(rows, threshold, 'G2', terms, metric=metric)
            diagnostics.append({'panel': panel, 'seed': seed, 'rank_group': 'G2_minus_G1',
                'contrast': f'full_minus_rank1_{arm}', 'metric': metric,
                'effect': statistics.effect(g1+g2) if g1 and g2 else None})
    return diagnostics


def summary(rows, keys, endpoints):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    results = []
    for key, cells in grouped.items():
        result = dict(zip(keys, key, strict=True))
        result['seed_ids'] = [r['seed'] for r in cells if any(r[metric] is not None for metric in endpoints)]
        if 'samples' in cells[0]:
            result.update(seed_sample_cases=sum(r['samples'] for r in cells),
                          class_0=sum(r['class_0'] for r in cells), class_1=sum(r['class_1'] for r in cells),
                          base_errors=sum(r['base_wrong'] or 0 for r in cells),
                          empty_seed_cells=sum(r['samples'] == 0 for r in cells),
                          single_class_seed_cells=sum(bool(r['samples']) and not (r['class_0'] and r['class_1'])
                                                      for r in cells))
        for metric in endpoints:
            values = [r[metric] for r in cells if r[metric] is not None]
            result.update({f'{metric}_mean': mean(values) if values else None,
                           f'{metric}_sd': stdev(values) if len(values) > 1 else None,
                           f'{metric}_seeds': len(values)})
            if metric == 'effect':
                result.update(wins=sum(v > 1e-12 for v in values), losses=sum(v < -1e-12 for v in values),
                              ties=sum(abs(v) <= 1e-12 for v in values))
        results.append(result)
    return results


def publish(root, reg, labels, approvals):
    out = root/'report'
    if (out/'export.json').exists():
        return verify(root, reg, approvals)
    measured, paired, training, matches, fp64, proofs, records = [], [], [], [], [], [], []
    cases = defaultdict(list)
    names = (('development', 'validation_clean', [partition_name(AUDIT, 'clean')]),
             ('development', 'validation_stress', [partition_name(AUDIT, 'stress')]),
             *(('test', split, [partition_name('test:'+split, 'clean')]) for split in reg['test_splits']),
             ('test', POOL, [partition_name('test:'+split, 'clean') for split in reg['test_splits']]))
    for unit in reg['units']:
        seed = unit['seed']
        folder = seed_directory(root, DATASET, seed)
        proof = receipt(folder, reg)
        dev = receipt(folder/'development', reg)
        test = receipt(folder/'test', reg)
        train = read_sealed(folder/'training.json')
        gate = read_sealed(folder/'test_access.json')
        if (proof['training_sha256'] != train['sha256'] or proof['development_sha256'] != dev['sha256']
                or proof['test_sha256'] != test['sha256'] or proof['approval_sha256'] != approvals
                or dev['test_used'] or not test['test_used'] or test['test_fitting']
                or test['access_sha256'] != gate['sha256'] or gate['ood_approval_sha256'] != approvals['ood']
                or gate['training_sha256'] != train['sha256'] or gate['development_sha256'] != dev['sha256']
                or not dev['checkpoints'] == test['checkpoints'] == train['checkpoints']
                or not dev['threshold'] == test['threshold'] == train['threshold']):
            raise ValueError('Per-seed training, development and OOD receipts differ')
        threshold = train['threshold']
        proofs.append({'seed': seed, 'receipt_sha256': proof['sha256'], 'files': proof['files']})
        records.extend([folder/'training.json', folder/'test_access.json', folder/'receipt.json'])
        training.extend({'seed': seed, **row} for row in train['training'])
        fp64.extend({'seed': seed, **row} for row in dev['numerical'])
        from diverge.core.provenance import read_csv
        matches.extend({'seed': seed, **row} for row in read_csv(folder/'development/matching.csv'))
        for scope, panel, names_in_panel in names:
            long = long_cells(folder/scope, names_in_panel, unit, reg, threshold)
            measured.extend(summarize_panel(long, panel, seed, threshold, labels, reg['dose']['quantiles']))
            paired.extend(effects(long, panel, seed, threshold, cases))

    settings = reg['statistics']
    numerical_complete = bool(fp64) and all(item['unqualified'] == 0 for item in fp64)
    results = []
    for name in CONTRASTS:
        if len(cases[name]) != len(reg['units']):
            raise ValueError('Missing primary paired seed block')
        results.append({'contrast': name, 'panel': POOL, 'metric': 'macro_f1',
            **statistics.inference(cases[name], settings, qualified=numerical_complete,
                reasons=[] if numerical_complete else ['unqualified_FP64_references_preserved'], sesoi=settings['sesoi_mf1'])})
    for row, adjusted in zip(results, statistics.holm([row['raw_p'] for row in results]), strict=True):
        row['holm_p'] = adjusted if row['raw_p'] is not None else None
        interval = row['hierarchical_seed_and_shared_group_CI']
        row['positive_supported'] = bool(row['qualified'] and adjusted <= settings['alpha'] and interval and interval[0] > 0)
        row['positive_meets_sesoi'] = row['positive_supported'] and row['mean_effect'] >= settings['sesoi_mf1']
    tables = {'training_by_seed': training, 'readouts_by_seed': measured,
        'readout_summary': summary(measured, ('panel', 'rank_group', 'training_arm', 'readout'),
                                   ('macro_f1', 'accuracy', 'ECR', 'preservation', 'mean_output_dose')),
        'attribution_by_seed': paired,
        'attribution_summary': summary(paired, ('panel', 'rank_group', 'metric', 'contrast'), ('effect',)),
        'primary_retrospective_inference': results, 'matching_development_only': matches, 'fp64_by_seed': fp64}
    paths = [root/'registration.json', root/'training_approval.json', root/'ood_approval.json', *records]
    for name, rows in tables.items():
        path = out/(name+'.csv')
        write_csv(path, rows)
        paths.append(path)
    qualified = all(row['qualified'] for row in results)
    final = sealed({'registration_sha256': reg['sha256'], 'approval_sha256': approvals, 'seeds': proofs,
        'test_scope': reg['test_scope'], 'test_fitting': False, 'matched_dose_test_executed': False,
        'primary_retrospective_inference_qualified': qualified, 'REMOTE_EXPERIMENT_VERIFIED': qualified,
        'fp64_complete': numerical_complete, 'REMOTE_EXECUTION_COMPLETE': True,
        'REMOTE_NATIVE_ATTRIBUTION_VERIFIED': True, 'INDEPENDENT_CONFIRMATORY_VERIFIED': False,
        'power_sensitivity': statistics.power_sensitivity(len(reg['units']), settings)})
    write_immutable(out/'summary.json', final)
    paths.append(out/'summary.json')
    files = {path: path.relative_to(root).as_posix() for path in paths}
    hashes = {name: file_hash(path) for path, name in files.items()}
    manifest = out/'manifest.json'
    write_immutable(manifest, sealed({'registration_sha256': reg['sha256'], 'report_sha256': final['sha256'],
                                      'files': hashes}))
    files[manifest] = manifest.relative_to(root).as_posix()
    archive = root/'exports/training_readout_attribution_results_only.zip'
    write_results_zip(archive, files, root)
    export = sealed({'registration_sha256': reg['sha256'], 'report_sha256': final['sha256'],
        'results_zip': str(archive), 'zip_sha256': file_hash(archive), 'checkpoints_included': False,
        'REMOTE_NATIVE_ATTRIBUTION_VERIFIED': True, 'REMOTE_EXPERIMENT_VERIFIED': qualified,
        'primary_retrospective_inference_qualified':
            final['primary_retrospective_inference_qualified'],
        'files': {**hashes, files[manifest]: file_hash(manifest)}})
    write_immutable(out/'export.json', export)
    return export


def verify(root, reg, approvals):
    out = root/'report'
    export = read_sealed(out/'export.json')
    summary = read_sealed(out/'summary.json')
    if (summary['registration_sha256'] != reg['sha256'] or export['registration_sha256'] != reg['sha256']
            or summary['sha256'] != export['report_sha256'] or summary['approval_sha256'] != approvals
            or [row['seed'] for row in summary['seeds']] != [unit['seed'] for unit in reg['units']]):
        raise ValueError('Attribution report and approvals or seed coverage differ')
    checked_file(root, 'exports/training_readout_attribution_results_only.zip', export['zip_sha256'])
    for name, checksum in export['files'].items():
        checked_file(root, name, checksum)
    for unit in summary['seeds']:
        proof = receipt(seed_directory(root, DATASET, unit['seed']), reg)
        if proof['sha256'] != unit['receipt_sha256']:
            raise ValueError('Prediction files no longer match the verified seed export')
    return export
