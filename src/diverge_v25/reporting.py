"""Six locked contrasts, complete-cohort reporting, and checkpoint-free exports."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import shutil
import zipfile

import numpy as np

from bmrga.utils.runtime import progress
from diverge_v2.provenance import write_csv
from tools.diverge_core.common import ROOT, file_hash, read_sealed, sealed, write_immutable, write_json
from . import metrics, panels, protocol as p, statistics as stats, training


def verify(path):
    p.remote_only()
    spec, reg = p.registered(path, training=True, access=True)
    summaries = []; native_models = 0; reference_cases = 0; unqualified = 0
    for dataset in spec['datasets']:
        cfg, base = p.model_context(spec, dataset)
        for seed in progress(spec['seeds'], base, desc='Verify V2.5 '+dataset, unit='seed'):
            folder = p.root(spec)/dataset/'seeds'/str(seed)
            done = p.receipt(folder, reg)
            if not done['all_seed_jobs_complete'] or not done['results_only_export_verified']:
                raise ValueError('Incomplete V2.5 seed dependencies')
            export = done['results_export']
            if file_hash(folder/export['file']) != export['sha256']:
                raise ValueError('Results-only seed export changed')
            lock = read_sealed(folder/'policy_lock.json')
            numerical = p.receipt(folder/'numerics', reg)
            if (lock['sha256'] != done['policy_lock_sha256'] or numerical['sha256'] != done['numerical_sha256']
                    or numerical['cases'] != numerical['required_cases'] or numerical['derivative_failures']
                    or numerical['negative_objective_gaps'] or numerical['rank_bound_failures']):
                raise ValueError('Policy/numerical verification differs from the completed seed')
            for key, expected in done['role_arm_receipts'].items():
                role, arm = key.rsplit('/', 1)
                receipt = p.receipt(folder/'evaluation'/role.replace(':', '_')/arm, reg)
                if receipt['sha256'] != expected:
                    raise ValueError('Seed role/arm result lineage changed')
            for arm in ['WARMUP', *p.ARMS]:
                complete = training.completed(spec, reg, dataset, cfg, base, seed, arm, allow_retired=True)
                if complete is None:
                    raise ValueError('Registered model completion missing')
                if arm != 'WARMUP':
                    native_models += 1
            reference_cases += numerical['cases']; unqualified += numerical['unqualified_references_preserved']
            summaries.append({'dataset': dataset, 'seed': seed, 'receipt_sha256': done['sha256'],
                'reference_cases': numerical['cases'], 'unqualified_references': numerical['unqualified_references_preserved']})
    if native_models != len(reg['runs']):
        raise ValueError('V2.5 model coverage differs from its full registry')
    value = sealed({'registration_sha256': reg['sha256'], 'native_models': native_models,
        'required_native_models': len(reg['runs']), 'seeds': summaries, 'reference_cases': reference_cases,
        'unqualified_references_preserved': unqualified,
        'native_outputs_verified': True, 'REMOTE_EXECUTION_COMPLETE': True,
        'strict_claim_qualification_requires_matching_and_statistical_review': True,
        'independent_confirmatory_test_verified': False, 'phase_c_authorized': False})
    write_immutable(p.root(spec)/'verification.json', value)
    return value


def _metric_index(folder, reg):
    rows = []
    done = p.receipt(folder, reg)
    for key in done['role_arm_receipts']:
        role, arm = key.rsplit('/', 1)
        rows.extend(p.receipt(folder/'evaluation'/role.replace(':', '_')/arm, reg)['metrics'])
    index = {}
    for row in rows:
        key = row['role'], row['arm'], row['view'], row['policy'], row['threshold_mode']
        if key in index:
            raise ValueError('Duplicate aggregate metric key')
        index[key] = row
    return rows, index


def _rows(folder, role, arm, view, policy):
    return panels.read_predictions(folder/'evaluation'/role.replace(':', '_')/arm/view/(policy+'.parquet'))


def _paired_rows(folder, role, arm, view, left, right):
    a = _rows(folder, role, arm, view, left); b = _rows(folder, role, arm, view, right)
    def identities(rows):
        return [(r['id'], r['role'], r['view'], r['input_sha256'], r['target'],
            r['base_logit_0'], r['base_logit_1']) for r in rows]
    if identities(a) != identities(b):
        raise ValueError('A common-base contrast differs in inputs, labels or baseline logits')
    return a, b


def _recipient_cases(spec, dataset, folder, lock, *, matched):
    cells = []; domains = spec['datasets'][dataset]['ood_splits']
    for arm in ('PR', 'PR_TEXT'):
        threshold = lock['arms'][arm]['native_threshold']
        views = ('vision_shift_'+str(lock['shift']['image_index']), 'text_shift_'+str(lock['shift']['text_index']))
        for view, sign in zip(views, (1., -1.)):
            for split in domains:
                role = 'test:'+split
                prefix = 'recipient_matched_' if matched else 'recipient_'
                for recipient, coefficient in (('vision', sign), ('text', -sign)):
                    rows = _rows(folder, role, arm, view, prefix+recipient)
                    cells.append(stats.cell(rows, threshold, 'macro_f1', coefficient/(2*len(domains))))
    return cells


def _dose_cases(spec, dataset, folder, lock, comparator, *, matched):
    a = []; b = []; tag = f'{spec["dose"]["primary_preservation"]:.2f}_'+comparator
    for split in spec['datasets'][dataset]['ood_splits']:
        left = 'op_'+tag+'_left' if matched else 'pr'
        right = 'op_'+tag+'_right' if matched else comparator
        one, two = _paired_rows(folder, 'test:'+split, 'PR', 'clean', left, right)
        a.extend(one); b.extend(two)
    threshold = lock['arms']['PR']['native_threshold']
    return [stats.cell(a, threshold, 'ECR', 1.), stats.cell(b, threshold, 'ECR', -1.)]


def _plugin_cases(spec, dataset, folder, lock):
    cells = []; domains = spec['datasets'][dataset]['ood_splits']
    own = lock['arms']['EVIDENCE_ONLY']['readouts']
    for split in domains:
        for policy, coefficient in (('geometry_plugin', 1.), ('native', -1.)):
            rows = _rows(folder, 'test:'+split, 'EVIDENCE_ONLY', 'clean', policy)
            cells.append(stats.cell(rows, own[policy]['threshold'], 'macro_f1', coefficient/len(domains)))
    return cells


def primary_inference(spec, reg):
    containers = {name: {'cases': [], 'attempted': [], 'descriptive': [], 'reasons': []} for name in p.FAMILY}
    for dataset in spec['datasets']:
        for seed in spec['seeds']:
            folder = p.root(spec)/dataset/'seeds'/str(seed); lock = read_sealed(folder/'policy_lock.json')
            key = 'C1' if dataset == 'mirage_news' else 'C2'
            recipient_qualified = bool(lock['shift']['qualified'] and
                lock['arms']['PR_TEXT']['readouts']['recipient_training_support_check']['strength_control_qualified'])
            for arm in ('PR', 'PR_TEXT'):
                points = lock['arms'][arm]['readouts']['recipient_operating']
                recipient_qualified = recipient_qualified and all(v['qualified'] for v in points.values())
            containers[key]['descriptive'].append(_recipient_cases(spec, dataset, folder, lock, matched=False))
            if recipient_qualified:
                containers[key]['cases'].append(_recipient_cases(spec, dataset, folder, lock, matched=True))
            else:
                containers[key]['reasons'].append(f'seed_{seed}:strength_or_recipient_dose_control_unqualified')
            attempted_recipient = all(all('alpha' in point[key] for key in ('left_policy', 'right_policy'))
                for arm in ('PR', 'PR_TEXT')
                for point in lock['arms'][arm]['readouts']['recipient_operating'].values())
            if attempted_recipient:
                containers[key]['attempted'].append(_recipient_cases(spec, dataset, folder, lock, matched=True))
            if dataset == 'mm_health':
                containers['C5']['cases'].append(_plugin_cases(spec, dataset, folder, lock))
                continue
            selected = lock['arms']['PR']['readouts']['strong_control_selection']['selected_control']
            for name, comparator in (('C3', 'affine'), ('C4', selected or 'scalar'), ('C6', 'fixed')):
                fitted = lock['operating_pairs'][f'{spec["dose"]["primary_preservation"]:.2f}_'+comparator]
                containers[name]['descriptive'].append(_dose_cases(spec, dataset, folder, lock, comparator, matched=False))
                if fitted['qualified'] and (name != 'C4' or selected is not None):
                    containers[name]['cases'].append(_dose_cases(spec, dataset, folder, lock, comparator, matched=True))
                else:
                    containers[name]['reasons'].append(f'seed_{seed}:'+fitted['reason'])
                if all('alpha' in fitted[key] for key in ('left_policy', 'right_policy')):
                    containers[name]['attempted'].append(_dose_cases(spec, dataset, folder, lock, comparator, matched=True))
    results = []
    for name in p.FAMILY:
        item = containers[name]; complete = len(item['cases']) == len(spec['seeds'])
        if not complete:
            result = {'qualified': False, 'status': 'inconclusive', 'paired_seeds': len(item['cases']),
                'required_paired_seeds': len(spec['seeds']), 'raw_p': None, 'primary_mean_effect': None,
                'reasons': item['reasons'], 'scientific_superiority_supported': False,
                'failed_seeds_not_removed_from_the_family': True}
        else:
            sesoi = spec['statistics']['sesoi_ecr'] if name in ('C3', 'C4', 'C6') else spec['statistics']['sesoi_mf1']
            result = stats.inference(item['cases'], spec['statistics'], qualified=True, reasons=[], sesoi=sesoi)
            result['primary_mean_effect'] = result.get('mean_effect')
        if item['descriptive']:
            values = [stats.effect(c) for c in item['descriptive']]
            if all(v is not None for v in values):
                result['native_unmatched_descriptive_only'] = stats.paired_summary(values)
        result['attempted_operating_points_seeds'] = len(item['attempted'])
        if len(item['attempted']) == len(spec['seeds']):
            values = [stats.effect(c) for c in item['attempted']]
            if all(v is not None for v in values):
                result['attempted_matching_full_cohort_descriptive_only'] = stats.paired_summary(values)
        results.append({'contrast': name, **result})
    adjusted = stats.holm([r['raw_p'] for r in results])
    for row, value in zip(results, adjusted):
        row['holm_p'] = value
        interval = row.get('hierarchical_seed_and_shared_group_CI')
        row['scientific_superiority_supported'] = bool(row['qualified'] and row['raw_p'] is not None
            and value <= spec['statistics']['alpha'] and row['primary_mean_effect'] >= row['SESOI']
            and interval is not None and interval[0] > 0)
        row['claim_scope'] = 'retrospective_mechanistic_evidence_not_independent_confirmation'
    return results


def qualify_scientific_support(contrasts, verification):
    """A predictive p-value cannot erase an unqualified numerical reference."""
    for row in contrasts:
        dataset = 'mm_health' if row['contrast'] in ('C2', 'C5') else 'mirage_news'
        unqualified = sum(r['unqualified_references'] for r in verification['seeds'] if r['dataset'] == dataset)
        row['statistical_effect_supported'] = row['scientific_superiority_supported']
        row['strict_numerical_qualification'] = unqualified == 0
        row['unqualified_references_in_relevant_dataset'] = unqualified
        row['scientific_superiority_supported'] = bool(row['statistical_effect_supported'] and unqualified == 0)
        if unqualified:
            row['reasons'] = row.get('reasons', [])+['unqualified_numerical_references_preserved']
            if row['status'] == 'evaluated':
                row['status'] = 'evaluated_with_numerical_limitations'
    return contrasts


def _aggregate(spec, reg):
    all_metrics = []; native = []; factorial = []; registry = []
    for dataset in spec['datasets']:
        domains = spec['datasets'][dataset]['ood_splits']
        for seed in spec['seeds']:
            folder = p.root(spec)/dataset/'seeds'/str(seed)
            rows, index = _metric_index(folder, reg); all_metrics.extend(rows)
            for arm in p.ARMS:
                for view in ('clean', 'stress'):
                    parts = [index['test:'+s, arm, view, 'native', 'native_original'] for s in domains]
                    numeric = {}
                    for metric in ('macro_f1', 'accuracy', 'roc_auc', 'nll', 'argmax_ece_15', 'binary_brier'):
                        values = [r.get(metric) for r in parts]
                        numeric[metric] = float(np.mean(values)) if all(v is not None for v in values) else None
                    native.append({'dataset': dataset, 'seed': seed, 'arm': arm, 'view': view,
                        'domain_aggregation': 'equal_domain_mean_then_paired_seed', **numeric})
                run = training.run_root(spec, dataset, seed, arm)
                meta = read_sealed(run/'evaluation_bundle.json')
                origin = read_sealed(run/'warmup_origin.json')
                efficiency = read_sealed(run/'efficiency.json')
                registry.append({'dataset': dataset, 'seed': seed, 'arm': arm,
                    'state_sha256': meta['state_sha256'], 'bundle_metadata_sha256': meta['sha256'],
                    'selected_joint_epoch': meta['selected_epoch'], 'threshold': meta['threshold'],
                    'warmup_completion_sha256': origin['warmup_completion_sha256'],
                    'joint_seconds': efficiency['joint_and_bundle_seconds'],
                    'peak_cuda_bytes': efficiency['peak_cuda_bytes'], 'parameters': efficiency['parameters']})
            cells = {}
            for name, arm, policy in (('EE', 'EVIDENCE_ONLY', 'native'), ('EG', 'EVIDENCE_ONLY', 'geometry_plugin'),
                    ('PE', 'PR', 'evidence'), ('PG', 'PR', 'native')):
                values = [index['test:'+s, arm, 'clean', policy, 'readout_own']['macro_f1'] for s in domains]
                cells[name] = float(np.mean(values))
            factorial.append({'dataset': dataset, 'seed': seed, **cells,
                'readout_given_evidence_training': cells['EG']-cells['EE'],
                'readout_given_PR_training': cells['PG']-cells['PE'],
                'train_effect_given_evidence_readout': cells['PE']-cells['EE'],
                'train_effect_given_geometry_readout': cells['PG']-cells['EG'],
                'interaction': (cells['PG']-cells['PE'])-(cells['EG']-cells['EE']),
                'threshold_fit_role': 'policy_selection', 'native_thresholds_retained_separately': True})
    return all_metrics, native, factorial, registry


def _figures(folder, spec, native, all_metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for axis, dataset in zip(axes, spec['datasets']):
        values = [[r['macro_f1'] for r in native if r['dataset'] == dataset and r['arm'] == arm and r['view'] == 'clean'] for arm in p.ARMS]
        axis.boxplot(values, tick_labels=p.ARMS, showmeans=True)
        axis.tick_params(axis='x', rotation=35)
        axis.set_title(dataset); axis.set_ylabel('Macro-F1')
        axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: metrics.formatted_percent(x)))
    figure.savefig(folder/'native_performance.svg'); figure.savefig(folder/'native_performance.png', dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for axis, dataset in zip(axes, spec['datasets']):
        for name in ('solver_0', 'solver_1', 'solver_5', 'solver_10', 'solver_20', 'solver_50', 'solver_100'):
            selected = [r for r in all_metrics if r['dataset'] == dataset and r['arm'] == 'PR'
                and r['policy'] == name and r['view'] == 'clean' and r['threshold_mode'] == 'shared_PR'
                and r['role'].removeprefix('test:') in spec['datasets'][dataset]['ood_splits']]
            grouped = defaultdict(list)
            for row in selected: grouped[row['seed']].append(row)
            points = []
            for rows in grouped.values():
                wc = sum(r['WC'] for r in rows); ww = sum(r['WW'] for r in rows)
                cc = sum(r['CC'] for r in rows); cw = sum(r['CW'] for r in rows)
                if wc+ww and cc+cw: points.append((cc/(cc+cw), wc/(wc+ww)))
            if points:
                x, y = np.mean(points, axis=0)
                axis.scatter([x], [y]); axis.annotate(name.removeprefix('solver_'), (x, y))
        axis.set_title(dataset); axis.set_xlabel('Preservation'); axis.set_ylabel('Error correction rate')
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: metrics.formatted_percent(x)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: metrics.formatted_percent(x)))
    figure.savefig(folder/'solver_correction_preservation.svg'); figure.savefig(folder/'solver_correction_preservation.png', dpi=180)
    plt.close(figure)


def report(path):
    p.remote_only()
    spec, reg = p.registered(path, training=True, access=True)
    verification = verify(path)
    all_metrics, native, factorial, registry = _aggregate(spec, reg)
    contrasts = qualify_scientific_support(primary_inference(spec, reg), verification)
    folder = p.root(spec)/'report'; folder.mkdir(parents=True, exist_ok=True)
    power = stats.power_sensitivity(len(spec['seeds']), spec['statistics'])
    current, _ = p.require_execution_source(reg['source'])
    local_evidence = [read_sealed(file) for file in (
        ROOT/'docs/verification/v25_local.json', ROOT/'docs/verification/v25_stage_repair_local.json',
        ROOT/'docs/verification/v25_panel_repair_local.json',
    ) if file.exists()]
    ready = any(row['status'] == 'passed' and row['source_sha256'] == current['sha256']
                for row in local_evidence)
    strict = verification['unqualified_references_preserved'] == 0 and all(r['qualified'] for r in contrasts)
    # Complete computations and supported hypotheses are distinct. A negative
    # qualified experiment is still a valid completed experiment.
    summary = sealed({'kind': 'v25_retrospective_mechanistic_report', 'registration_sha256': reg['sha256'],
        'registration_source_sha256': reg['source']['sha256'], 'execution_source_sha256': current['sha256'],
        'verification_sha256': verification['sha256'], 'fresh_models': len(reg['runs']),
        'paired_seeds': len(spec['seeds']), 'primary_contrasts': contrasts,
        'power_sensitivity': power, 'LOCAL_IMPLEMENTATION_READY': ready,
        'REMOTE_EXECUTION_COMPLETE': True, 'REMOTE_MECHANISTIC_GATES_VERIFIED': strict,
        'REMOTE_EXPERIMENT_VERIFIED': strict,
        'remote_verification_scope': 'registered_retrospective_mechanistic_experiment_only',
        'strict_verification_pending': [] if strict else ['numerical_matching_or_strength_gate_unqualified'],
        'confirmation_pending': ['independent_uninspected_test', 'validated_variance_and_original_power_target'],
        'INDEPENDENT_CONFIRMATORY_VERIFIED': False, 'phase_c_authorized': False,
        'test_fitting': False, 'historical_results_modified': False,
        'scientific_superiority_automatic': False,
        'retrospective_significance_does_not_create_independent_confirmation': True})
    write_json(folder/'summary.json', summary)
    write_csv(folder/'metrics.csv', all_metrics); write_csv(folder/'native_scores.csv', native)
    write_csv(folder/'training_readout.csv', factorial); write_csv(folder/'training_registry.csv', registry)
    write_csv(folder/'primary_contrasts.csv', contrasts)
    write_json(folder/'power_sensitivity.json', sealed(power))
    lines = ['# DIVERGE V2.5 — retrospective mechanistic study', '',
        f'{len(reg["runs"])} fresh final models; {len(spec["seeds"])} paired seeds; six locked primary contrasts.', '',
        '| Dataset | Arm | Clean OOD/test Macro-F1 |', '| --- | --- | --- |']
    for dataset in spec['datasets']:
        for arm in p.ARMS:
            values = np.array([r['macro_f1'] for r in native if r['dataset'] == dataset and r['arm'] == arm and r['view'] == 'clean'])
            lines.append(f'| {dataset} | {arm} | {metrics.formatted_percent(float(values.mean()))} ± {metrics.formatted_percent(float(values.std(ddof=1)))} |')
    lines += ['', '| Contrast | Status | Effect | Holm p | Supported retrospectively |', '| --- | --- | --- | --- | --- |']
    for row in contrasts:
        value = row.get('primary_mean_effect')
        effect = 'NA' if value is None else f'{100*value:+.2f} điểm %'.replace('.', ',')
        lines.append(f'| {row["contrast"]} | {row["status"]} | {effect} | {metrics.formatted_percent(row["holm_p"])} | {row["scientific_superiority_supported"]} |')
    lines += ['', 'C1/C2: recipient × shift with trained-recipient, strength and output-dose controls. C3: PR–affine. C4: PR–strong common-snapshot control selected on policy selection. C5: E/G–E/E on Health. C6: utility–fixed transfer.', '',
        'Incomplete matching/strength coverage remains inconclusive; no favorable subset substitutes for the full cohort. Output-dose matching is not latent-geometry or per-example signed-margin matching.', '',
        'The training × readout table uses valid trained state and the same policy-selection threshold fitting budget for all four cells. Original native thresholds are also retained.', '',
        'Corruptions have a reviewed label-preservation assumption; they are distinct from natural OOD. Observable source/content groups do not establish exhaustive source independence.', '',
        'Ten seeds do not prove the registered power target. The power sensitivity is a planning approximation; independent confirmation and Phase C remain unauthorized.', '',
        'Native execution completion, numerical/matching qualification and scientific support are reported separately. Historical failures and unqualified references remain preserved.']
    (folder/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    _figures(folder, spec, native, all_metrics)
    return {**summary, 'report_directory': str(folder), 'export': export(path, verified=verification)}


def export(path, *, verified=None):
    p.remote_only()
    spec, reg = p.registered(path, training=True, access=True)
    verification = verified or verify(path)
    root = p.root(spec); summary = read_sealed(root/'report/summary.json')
    if summary['registration_sha256'] != reg['sha256']:
        raise ValueError('Report belongs to another V2.5 registry')
    folder = root/'exports'; folder.mkdir(parents=True, exist_ok=True)
    target = folder/'DIVERGE_V25_results_only.zip'; files = {}
    for name in ('registration.json', 'verification.json', 'access_request.json', 'access_approval.json',
                 'training_approval.json', 'data_request.json', 'data_approval.json'):
        files[root/name] = 'V25_results_only/provenance/'+name
    for manifest, (_, filename, _) in p.SOURCE_REPAIRS.items():
        continuation = root/filename
        if continuation.is_file():
            files[continuation] = 'V25_results_only/provenance/'+filename
            files[manifest] = 'V25_results_only/provenance/'+manifest.name
    files[ROOT/'config/v25/study.yaml'] = 'V25_results_only/provenance/study.yaml'
    for file in sorted((root/'report').rglob('*')):
        if file.is_file(): files[file] = 'V25_results_only/report/'+file.relative_to(root/'report').as_posix()
    for dataset in spec['datasets']:
        for name in ('data_roles.json', 'role_allocation.json', 'membership/audit.json'):
            files[root/dataset/name] = 'V25_results_only/'+dataset+'/provenance/'+name
        for seed in spec['seeds']:
            seed_root = root/dataset/'seeds'/str(seed)
            for file in sorted(seed_root.rglob('*')):
                if (file.is_file() and file.suffix not in ('.pt', '.zip', '.tmp')
                        and 'runtime' not in str(file.relative_to(seed_root))):
                    files[file] = 'V25_results_only/'+dataset+'/seeds/'+str(seed)+'/'+file.relative_to(seed_root).as_posix()
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as output:
        for file, name in files.items(): output.write(file, name)
    with zipfile.ZipFile(target) as check:
        if check.testzip() is not None:
            raise ValueError('Final V2.5 results-only export failed CRC read-back')
    result = sealed({'kind': 'v25_results_only_export', 'zip': str(target),
        'bytes': target.stat().st_size, 'sha256_zip': file_hash(target), 'files': len(files),
        'checkpoints_included': False, 'training_directories_included': False,
        'raw_predictions_included': True, 'report_sha256': summary['sha256'],
        'REMOTE_EXECUTION_COMPLETE': verification['REMOTE_EXECUTION_COMPLETE'],
        'REMOTE_EXPERIMENT_VERIFIED': summary['REMOTE_EXPERIMENT_VERIFIED']})
    write_json(folder/'export.json', result)
    return result
