"""Metrics and paired inference derived from one canonical geometry prediction source."""

from collections import defaultdict
import math
from statistics import mean, stdev

from diverge import metrics, statistics
from diverge.artifacts import checked_file, receipt, seed_directory, write_results_zip
from diverge.core.provenance import write_csv
from diverge.records import digest, file_hash, read_sealed, sealed, write_immutable
from tools import unified_geometry_records as canonical


METRICS = ('macro_f1', 'ECR', 'preservation', 'mean_output_dose')
ENDPOINTS = ('macro_f1', 'ECR')


def estimands():
    rows = []
    for mode in ('native', 'matched'):
        controls = ('affine', 'scalar', 'gate', 'fixed', 'none') if mode == 'native' else ('affine', 'scalar', 'gate')
        for aggregation in ('domain_mean', 'pooled'):
            for control in controls:
                for metric in ENDPOINTS:
                    rows.append({'mode': mode, 'scope': 'overall', 'aggregation': aggregation, 'control': control,
                                 'contrast': 'all', 'metric': metric, 'primary': True})
        for control in ('rank1', 'affine'):
            for contrast in (*canonical.RANKS, 'G2_minus_G1', 'G2_minus_G0'):
                for metric in ENDPOINTS:
                    rows.append({'mode': mode, 'scope': 'rank', 'aggregation': 'pooled', 'control': control,
                        'contrast': contrast, 'metric': metric,
                        'primary': mode == 'native' or contrast in ('G1', 'G2', 'G2_minus_G1')})
    for row in rows:
        row['estimand'] = ':'.join(str(row[key]) for key in ('mode','scope','aggregation','control','contrast','metric'))
    return rows


def partitions(rows, splits):
    by_domain = {split: [row for row in rows if row['role'] == 'test:'+split] for split in splits}
    if any(not values for values in by_domain.values()):
        raise ValueError('An official test domain is missing from the canonical panel')
    return by_domain


def score(values, labels, threshold, quantiles):
    return metrics.summarize(values, labels, threshold, quantiles) if values else {}


def seed_metrics(rows, unit, reg):
    """Pool actual observations first; domain means average complete per-domain metrics."""
    domains = partitions(rows, reg['test_splits'])
    results = []
    for group in ('all', *canonical.RANKS):
        for name in canonical.READOUTS:
            per_domain = []
            for split, values in domains.items():
                part = canonical.select(values, name, group=group)
                scores = score(part, reg['labels'], unit['threshold'], reg['dose']['quantiles'])
                item = {'dataset': unit['dataset'], 'seed': unit['seed'], 'rank_group': group, 'readout': name,
                    'aggregation': 'domain', 'domain': split, 'samples': len(part),
                    'base_errors': scores.get('base_wrong'), 'class_0': sum(r['target'] == 0 for r in part),
                    'class_1': sum(r['target'] == 1 for r in part),
                    **{metric: scores.get(metric) for metric in METRICS}}
                per_domain.append(item)
                results.append(item)
            part = canonical.select(rows, name, group=group)
            scores = score(part, reg['labels'], unit['threshold'], reg['dose']['quantiles'])
            common = {'dataset': unit['dataset'], 'seed': unit['seed'], 'rank_group': group, 'readout': name,
                      'samples': len(part), 'class_0': sum(r['target'] == 0 for r in part),
                      'class_1': sum(r['target'] == 1 for r in part), 'base_errors': scores.get('base_wrong')}
            results.append({**common, 'aggregation': 'pooled', 'domain': 'all_domains',
                            **{metric: scores.get(metric) for metric in METRICS}})
            results.append({**common, 'aggregation': 'domain_mean', 'domain': 'all_domains',
                **{metric: mean(r[metric] for r in per_domain) if all(r[metric] is not None for r in per_domain)
                   else None for metric in METRICS}})
    return results


def effect_terms(rows, unit, reg, spec):
    groups = (('G2', 1.), (spec['contrast'].split('_minus_')[1], -1.)) if '_minus_' in spec['contrast'] else (
        (spec['contrast'], 1.),)
    domains = partitions(rows, reg['test_splits'])
    panels = list(domains.values()) if spec['aggregation'] == 'domain_mean' else [rows]
    weight = 1./len(panels)
    cells = []
    for panel in panels:
        for group, coefficient in groups:
            pair = 'native' if spec['mode'] == 'native' else f'{spec["scope"]}:{group}:{spec["control"]}'
            for name, sign in (('full', 1.), (spec['control'], -1.)):
                values = canonical.select(panel, name, mode=spec['mode'], pair=pair, group=group)
                if not values or (spec['mode'] == 'matched' and (
                        len(values) != len(canonical.select(panel, 'base', group=group)))):
                    return []
                cells.append(statistics.cell(values, unit['threshold'], spec['metric'], coefficient*sign*weight,
                                             shared_group_scope='unified_content'))
    return cells


def matching(rows, unit, reg, lock, numerical):
    output = []
    domains = partitions(rows, reg['test_splits'])
    for point, audit in zip(lock['points'], lock['audit'], strict=True):
        if (point['scope'],point['rank_group'],point['control']) != (audit['scope'],audit['rank_group'],audit['control']):
            raise ValueError('Validation matching keys changed after policy selection')
        for split, panel in [*domains.items(), ('all_domains', rows)]:
            current = canonical.matched_observation(panel, point, reg['labels'], unit['threshold'], reg['dose'])
            output.append({'seed': unit['seed'], 'scope': point['scope'], 'rank_group': point['rank_group'],
                'control': point['control'], 'domain': split, 'selection_qualified': point['qualified'],
                'audit_qualified': audit['qualified'], 'test_qualified': current['qualified'],
                'selection_reason': point['reason'], 'audit_reason': audit['reason'], 'test_reason': current['reason'],
                'fp64_qualified': numerical, 'support': current.get('support'),
                'full_alpha': (point.get('left_policy') or {}).get('alpha'),
                'control_alpha': (point.get('right_policy') or {}).get('alpha'),
                'qualified': bool(point['qualified'] and audit['qualified'] and current['qualified'] and numerical),
                **{f'{side}_{key}': current.get(side, {}).get(key) for side in ('full','control')
                   for key in ('macro_f1','ECR','preservation','base_wrong','base_correct','WC','CW','mean_output_dose')}})
    return output


def qualifications(spec, rows, numerical, splits):
    reasons = []
    if not numerical:
        reasons.append('unqualified_fp64_references_preserved')
    if spec['mode'] == 'native':
        return reasons
    groups = ('G2',spec['contrast'].split('_minus_')[1]) if '_minus_' in spec['contrast'] else (spec['contrast'],)
    needed_domains = ('all_domains', *splits) if spec['scope'] == 'overall' else ('all_domains',)
    for group in groups:
        for domain in needed_domains:
            values = [r for r in rows if (r['scope'], r['rank_group'], r['control'], r['domain']) ==
                      (spec['scope'], group, spec['control'], domain)]
            if len(values) != 1 or not values[0]['qualified']:
                reasons.append(f'unqualified:{group}:{domain}')
    return reasons


def inference(cases, paired, reg):
    results = []
    for spec in reg['estimands']:
        selected = [row for row in paired if row['estimand'] == spec['estimand'] and row['included']]
        ids = [row['seed'] for row in selected]
        values = [row['effect'] for row in selected]
        complete = ids == reg['seeds']
        reasons = sorted({reason for row in paired if row['estimand'] == spec['estimand'] for reason in row['reasons']})
        if not complete:
            reasons.append('incomplete_registered_seed_coverage')
        if not spec['primary']:
            reasons.append('outside_registered_matched_primary_family')
        settings = {**reg['statistics'], 'primary_family': [
            item['estimand'] for item in reg['estimands'] if item['mode'] == spec['mode'] and item['primary']]}
        samples = [cases[spec['estimand'], seed] for seed in ids]
        sesoi = settings['sesoi_ecr' if spec['metric'] == 'ECR' else 'sesoi_mf1']
        if samples:
            actual = [statistics.effect(value) for value in samples]
            if any(v is None or not math.isclose(v, expected, abs_tol=1e-12, rel_tol=1e-10)
                   for v, expected in zip(actual, values, strict=True)):
                raise ValueError('Statistical cells and exported per-seed effects differ')
            outcome = statistics.inference(samples, settings, qualified=complete and not reasons,
                                           reasons=reasons, sesoi=sesoi)
        else:
            outcome = {'qualified': False, 'status': 'inconclusive', 'paired_seeds': 0,
                       'mean_effect': None, 'sample_sd': None, 'raw_p': None, 'reasons': reasons,
                       'conditional_on_seeds_group_CI': None, 'hierarchical_seed_and_shared_group_CI': None}
        results.append({**spec, 'required_seeds': len(reg['seeds']), 'seed_ids': ids, 'effects': values,
                        'paired_observations_sha256': digest(list(zip(ids, values))), **outcome})
    for mode in ('native','matched'):
        family = [row for row in results if row['mode'] == mode and row['primary']]
        for row, adjusted in zip(family, statistics.holm([row['raw_p'] for row in family]), strict=True):
            row['holm_p'] = adjusted if row['raw_p'] is not None else None
            ci = row.get('hierarchical_seed_and_shared_group_CI')
            row['positive_supported'] = bool(row['qualified'] and adjusted <= reg['statistics']['alpha'] and ci and ci[0] > 0)
    return results


def aggregate_metrics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['aggregation'],row['domain'],row['rank_group'],row['readout']].append(row)
    result = []
    for key, values in grouped.items():
        item = dict(zip(('aggregation','domain','rank_group','readout'), key, strict=True))
        item.update(seed_sample_cases=sum(r['samples'] for r in values),
                    base_errors=sum(r['base_errors'] or 0 for r in values),
                    class_0=sum(r['class_0'] for r in values), class_1=sum(r['class_1'] for r in values),
                    single_class_cells=sum(bool(r['samples']) and not (r['class_0'] and r['class_1']) for r in values),
                    empty_cells=sum(not r['samples'] for r in values))
        for metric in METRICS:
            observed = [r[metric] for r in values if r[metric] is not None]
            item.update({metric+'_mean': mean(observed) if observed else None,
                         metric+'_sample_sd': stdev(observed) if len(observed) > 1 else None,
                         metric+'_seeds': len(observed)})
        result.append(item)
    return result


def check_report_tables(root, reg):
    """Check report pairing and shared readouts without running a new bootstrap."""
    from diverge.core.provenance import read_csv
    import json

    target = root/'report'
    metrics_rows = read_csv(target/'native_metrics_by_seed.csv')
    overall = read_csv(target/'overall_by_seed.csv')
    lookup = {(r['seed'],r['aggregation'],r['domain'],r['readout']): r for r in metrics_rows if r['rank_group'] == 'all'}
    for row in overall:
        if row != lookup[row['seed'],row['aggregation'],row['domain'],row['readout']]:
            raise ValueError('E1 and E3 shared readout metrics differ')
    partitions = defaultdict(dict)
    for row in metrics_rows:
        key = row['seed'],row['aggregation'],row['domain'],row['readout']
        if row['rank_group'] in partitions[key]:
            raise ValueError('Duplicated seed/domain/rank metric')
        partitions[key][row['rank_group']] = row
    for values in partitions.values():
        if set(values) != {'all',*canonical.RANKS}:
            raise ValueError('Rank metrics do not form an exhaustive partition')
        for count in ('samples','class_0','class_1','base_errors'):
            if int(values['all'][count] or 0) != sum(int(values[g][count] or 0) for g in canonical.RANKS):
                raise ValueError('Rank coverage is not disjoint and exhaustive')
    parsed = [{**row, **{key:float(row[key]) if row[key] else None for key in METRICS},
               **{key:int(row[key]) if row[key] else 0 for key in ('samples','class_0','class_1','base_errors')}}
              for row in metrics_rows]
    summaries = aggregate_metrics(parsed)
    identifiers = ('aggregation','domain','rank_group','readout')
    for filename,expected in (
            ('overall_summary',[r for r in summaries if r['rank_group']=='all' and r['readout'] in canonical.OVERALL]),
            ('rank_summary',[r for r in summaries if r['readout'] in canonical.GEOMETRY])):
        actual = read_csv(target/(filename+'.csv'))
        indexed = {tuple(r[k] for k in identifiers):r for r in actual}
        if len(indexed) != len(actual) or len(actual) != len(expected):
            raise ValueError('Aggregate readout summary coverage differs from its per-seed records')
        for row in expected:
            observed = indexed[tuple(row[k] for k in identifiers)]
            if any(observed[key] != ('' if value is None else str(value)) for key,value in row.items()):
                raise ValueError('Aggregate readout summary differs from its actual per-seed metrics')
    effects = read_csv(target/'paired_effects.csv')
    statistics_rows = read_csv(target/'paired_statistics.csv')
    for row in statistics_rows:
        observed = [item for item in effects if item['estimand'] == row['estimand'] and item['included'] == 'True']
        ids = [int(item['seed']) for item in observed]
        values = [float(item['effect']) for item in observed]
        if (ids != json.loads(row['seed_ids']) or values != json.loads(row['effects'])
                or digest(list(zip(ids, values))) != row['paired_observations_sha256']
                or int(row['paired_seeds']) != len(values)):
            raise ValueError('Paired statistics and summary use different seed intersections')
        if values and (not math.isclose(float(row['mean_effect']), mean(values), abs_tol=1e-12)
                       or len(values) > 1 and not math.isclose(float(row['sample_sd']), stdev(values), abs_tol=1e-12)):
            raise ValueError('A paired mean or SD differs from its actual per-seed effects')
        if row['qualified'] == 'True' and ids != reg['seeds']:
            raise ValueError('Incomplete seed coverage cannot qualify as primary inference')
    matched = read_csv(target/'matched_effect_summary.csv')
    if matched != [r for r in statistics_rows if r['mode'] == 'matched']:
        raise ValueError('Matched-dose effect summaries and statistical tables differ')


def publish(root, reg, approval):
    from diverge import panels
    if (root/'report/export.json').exists():
        return verify(root, reg, approval)
    metrics_rows, matching_rows, paired, proofs = [], [], [], []
    cases = {}
    for unit in reg['units']:
        folder = seed_directory(root, unit['dataset'], unit['seed'])
        selection = receipt(folder/'development', reg)
        test = receipt(folder/'test', reg)
        lock = read_sealed(folder/'development/policy_lock.json')
        if (test['approval_sha256'] != approval['sha256'] or test['selection_sha256'] != selection['sha256']
                or selection['checkpoint_sha256'] != unit['checkpoint_sha256']):
            raise ValueError('Canonical test export differs from the approved checkpoint/selection')
        rows = []
        for split in reg['test_splits']:
            path = checked_file(folder/'test', split+'/predictions.parquet',
                                test['files'][split+'/predictions.parquet'])
            values = panels.read_predictions(path)
            canonical.validate_records(values, unit, reg, expected_role='test:'+split,
                                       expected_count=reg['test_counts'][split])
            rows.extend(values)
        canonical.validate_records(rows, unit, reg)
        scored = seed_metrics(rows, unit, reg)
        metrics_rows.extend(scored)
        numerical = selection['numerical_qualified']
        observed = matching(rows, unit, reg, lock, numerical)
        matching_rows.extend(observed)
        for spec in reg['estimands']:
            parts = effect_terms(rows, unit, reg, spec)
            value = statistics.effect(parts) if parts else None
            exclusions = qualifications(spec, observed, numerical, reg['test_splits'])
            if value is None:
                exclusions.append('undefined_endpoint_or_empty_rank_group')
            # Native evidence retains every finite pair. Matched effects use their qualified intersection.
            included = value is not None and (spec['mode'] == 'native' or not exclusions)
            if included:
                cases[spec['estimand'],unit['seed']] = parts
            paired.append({**spec, 'seed': unit['seed'], 'effect': value,
                           'included': included, 'reasons': exclusions})
        proofs.append({'seed': unit['seed'], 'selection_sha256': selection['sha256'], 'test_sha256': test['sha256']})
    statistical = inference(cases, paired, reg)
    fields = list(dict.fromkeys(key for row in statistical for key in row))
    statistical = [{key:row.get(key) for key in fields} for row in statistical]
    summary_rows = aggregate_metrics(metrics_rows)
    target = root/'report'
    tables = {
        'native_metrics_by_seed': metrics_rows,
        'overall_by_seed': [row for row in metrics_rows if row['rank_group'] == 'all' and row['readout'] in canonical.OVERALL],
        'overall_summary': [row for row in summary_rows if row['rank_group'] == 'all' and row['readout'] in canonical.OVERALL],
        'rank_summary': [row for row in summary_rows if row['readout'] in canonical.GEOMETRY],
        'rank_coverage': [row for row in metrics_rows if row['readout'] == 'base'],
        'matching_diagnostics': matching_rows, 'paired_effects': paired, 'paired_statistics': statistical,
        'matched_effect_summary': [row for row in statistical if row['mode'] == 'matched'],
    }
    for name, rows in tables.items():
        write_csv(target/(name+'.csv'), rows)
    check_report_tables(root, reg)
    primary_matched = [row for row in statistical if row['mode'] == 'matched' and row['primary']]
    summary = sealed({'registration_sha256': reg['sha256'], 'approval_sha256': approval['sha256'],
        'seed_receipts': proofs, 'seeds': reg['seeds'], 'test_scope': reg['test_scope'], 'test_fitting': False,
        'metric_source': 'canonical_sample_predictions', 'domain_mean_and_pooled_exported': True,
        'shared_overall_rank_predictions_verified': True, 'REMOTE_EXECUTION_COMPLETE': True,
        'REMOTE_EXPERIMENT_VERIFIED': bool(primary_matched) and all(row['qualified'] for row in primary_matched),
        'INDEPENDENT_CONFIRMATORY_VERIFIED': False,
        'power_sensitivity': {mode: statistics.power_sensitivity(len(reg['seeds']), {
            **reg['statistics'], 'primary_family': [r['estimand'] for r in reg['estimands'] if r['mode'] == mode and r['primary']]})
            for mode in ('native','matched')}})
    write_immutable(target/'summary.json', summary)
    files = {path: path.relative_to(root).as_posix() for path in sorted(root.rglob('*')) if path.is_file()
             and path.name not in ('manifest.json','export.json')
             and (path.parent == target or path.name in ('registration.json','development_approval.json',
                         'evaluation_request.json','evaluation_approval.json')
                  or 'seeds' in path.relative_to(root).parts and 'runtime' not in path.relative_to(root).parts
                  and path.suffix in ('.csv','.json','.parquet','.npz'))}
    inventory = {name: file_hash(path) for path,name in files.items()}
    manifest = target/'manifest.json'
    write_immutable(manifest, sealed({'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'],
                                      'files': inventory}))
    files[manifest] = manifest.relative_to(root).as_posix()
    archive = root/'exports/unified_geometry_results_only.zip'
    write_results_zip(archive, files, root)
    export = sealed({'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'],
                     'results_zip': str(archive), 'zip_sha256': file_hash(archive), 'checkpoints_included': False,
                     'files': {name: file_hash(path) for path,name in files.items()},
                     'REMOTE_EXECUTION_COMPLETE': True, 'REMOTE_EXPERIMENT_VERIFIED': summary['REMOTE_EXPERIMENT_VERIFIED']})
    write_immutable(target/'export.json', export)
    return export


def verify(root, reg, approval):
    export = read_sealed(root/'report/export.json')
    summary = read_sealed(root/'report/summary.json')
    manifest = read_sealed(root/'report/manifest.json')
    if (export['registration_sha256'] != reg['sha256'] or summary['registration_sha256'] != reg['sha256']
            or export['report_sha256'] != summary['sha256'] or summary['approval_sha256'] != approval['sha256']
            or manifest['report_sha256'] != summary['sha256']
            or [row['seed'] for row in summary['seed_receipts']] != reg['seeds']):
        raise ValueError('Unified report provenance differs from its registered source')
    checked_file(root, 'exports/unified_geometry_results_only.zip', export['zip_sha256'])
    for name, expected in export['files'].items():
        checked_file(root, name, expected)
    for name, expected in manifest['files'].items():
        checked_file(root, name, expected)
    for row in summary['seed_receipts']:
        folder = seed_directory(root, reg['dataset'], row['seed'])
        if (receipt(folder/'development', reg)['sha256'] != row['selection_sha256']
                or receipt(folder/'test', reg)['sha256'] != row['test_sha256']):
            raise ValueError('Canonical seed receipts changed after reporting')
    check_report_tables(root, reg)
    return export
