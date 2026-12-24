"""Format a paired native E3 table from a completed aggregate report."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import mean, stdev
import sys


ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT/'src'))

from diverge import protocol, rank_validation
from diverge.core.provenance import write_csv
from diverge.records import file_hash, read_sealed, regular_path, sealed, write_json, writer_lock


BENCHMARKS = {'mirage_news': 'MiRAGeNews', 'mm_health': 'MM-Health'}
GROUPS = {'G1': 'Rank = 1', 'G2': 'Rank > 1'}
ARMS = ('base', 'affine', 'rank1', 'full')
SCOPES = {'clean_test': 'Retrospective clean OOD/test', 'clean_audit': 'Clean validation audit',
          'stress_audit': 'Stress validation audit'}


def source_table(root, mode, clean):
    request = read_sealed(root/'evaluation_request.json')
    if request['registration_sha256'] != clean['sha256'] or request['test_fitting'] is not False:
        raise ValueError('The E3 request differs from the registered cohort')
    if mode == 'clean_audit':
        folder = root/'paper_clean_audit'
        proof = read_sealed(folder/'manifest.json')
        if (proof['clean_registration_sha256'] != clean['sha256'] or proof['clean_request_sha256'] != request['sha256']
                or proof['panel'] != 'clean_validation_audit' or proof['test_inference_dispatched'] is not False):
            raise ValueError('The clean audit table differs from its E3 lock')
        name = 'native_by_seed.csv'
    elif mode == 'stress_audit':
        folder = root.with_name(root.name+'_stress')
        reg = read_sealed(folder/'registration.json')
        proof = read_sealed(folder/'exports/export.json')
        summary = read_sealed(folder/'report/summary.json')
        if (reg['clean_registration_sha256'] != clean['sha256'] or reg['clean_request_sha256'] != request['sha256']
                or reg['units'] != clean['units']
                or proof['registration_sha256'] != reg['sha256'] or summary['registration_sha256'] != reg['sha256']
                or proof['report_sha256'] != summary['sha256'] or summary['REMOTE_DEVELOPMENT_COMPLETE'] is not True
                or summary['test_access_authorized'] is not False):
            raise ValueError('The stress audit table differs from its development export')
        name = 'report/stress_audit_native_by_seed.csv'
    else:
        folder = root
        approval = read_sealed(root/'evaluation_approval.json')
        proof = read_sealed(root/'exports/export.json')
        summary = read_sealed(root/'report/summary.json')
        if (approval['registration_sha256'] != clean['sha256'] or approval['request_sha256'] != request['sha256']
                or approval['approved'] is not True or approval['test_fitting'] is not False
                or proof['registration_sha256'] != clean['sha256'] or summary['registration_sha256'] != clean['sha256']
                or proof['request_sha256'] != request['sha256'] or proof['approval_sha256'] != approval['sha256']
                or summary['evaluation_request_sha256'] != request['sha256'] or summary['approval_sha256'] != approval['sha256']
                or proof['report_sha256'] != summary['sha256'] or summary['REMOTE_EXECUTION_COMPLETE'] is not True):
            raise ValueError('The clean OOD table requires the completed, approved E3 export')
        name = 'report/rank_metrics_by_seed.csv'
    path = regular_path(folder/name, folder)
    data = path.read_bytes()
    signature = sha256(data).hexdigest()
    if signature != proof['files'][name]:
        raise ValueError(f'Registered E3 aggregate changed: {path}')
    return path, data, signature, proof['sha256']


def paired_table(rows, units, *, groups=GROUPS):
    roster = defaultdict(set)
    for unit in units:
        roster[unit['dataset']].add(unit['seed'])
    records = {}
    for row in rows:
        if row['rank_group'] not in groups:
            continue
        dataset, group, seed, arm = row['dataset'], row['rank_group'], int(row['seed']), row['arm']
        key = dataset, group, seed, arm
        if key in records or dataset not in BENCHMARKS or seed not in roster[dataset] or arm not in ARMS:
            raise ValueError(f'Unexpected or duplicate native result {key}')
        samples = int(row['samples'])
        errors = int(row['base_wrong']) if samples or row['base_wrong'] else 0
        mf1 = float(row['macro_f1']) if row['macro_f1'] not in (None, '') else None
        if not 0 <= errors <= samples or (samples and (mf1 is None or not 0. <= mf1 <= 1.)) or (not samples and mf1 is not None):
            raise ValueError(f'Invalid native counts or Macro-F1 at {key}')
        records[key] = samples, errors, mf1

    table = []
    for dataset in BENCHMARKS:
        if dataset not in roster:
            continue
        for group in groups:
            paired, samples, errors = {}, 0, 0
            for seed in sorted(roster[dataset]):
                quartet = [records.get((dataset, group, seed, arm)) for arm in ARMS]
                if any(item is None for item in quartet):
                    raise ValueError(f'Missing native readout at {dataset} {group} seed {seed}')
                if len({item[:2] for item in quartet}) != 1:
                    raise ValueError(f'Native readouts differ in coverage at {dataset} {group} seed {seed}')
                count, wrong, _ = quartet[0]
                if count:
                    paired[seed] = {arm: item[2] for arm, item in zip(ARMS, quartet, strict=True)}
                    samples += count
                    errors += wrong
            value = {'benchmark': BENCHMARKS[dataset], 'group': groups[group], 'paired_seeds': len(paired),
                     'registered_seeds': len(roster[dataset]), 'paired_seed_ids': list(paired),
                     'seed_sample_cases': samples, 'base_errors': errors}
            for arm in ARMS:
                scores = [100 * row[arm] for row in paired.values()]
                value[f'{arm}_mf1_mean_pct'] = mean(scores) if scores else None
                value[f'{arm}_mf1_sd_pct'] = stdev(scores) if len(scores) > 1 else None
            effects = [100 * (row['full'] - row['rank1']) for row in paired.values()]
            value.update(delta_mean_pp=mean(effects) if effects else None, delta_sd_pp=stdev(effects) if len(effects) > 1 else None)
            table.append(value)
    return table


def markdown_table(table, mode):
    def fmt(mean_value, sd, *, percent=False):
        if mean_value is None:
            return '—'
        suffix = '%' if percent else ''
        score = f'{mean_value:.2f}' if percent else f'{mean_value:+.2f}'
        if sd is not None:
            score += f'{suffix} ± {sd:.2f}'
        return score.replace('.', ',') + suffix

    lines = [f'# E3A native Macro-F1 · {SCOPES[mode]}', '',
        '| Benchmark | Group | Base MF1 | Affine MF1 | PR Rank-1 MF1 | PR Full MF1 | Δ Full − Rank-1 (pp) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in table:
        scores = [fmt(row[f'{arm}_mf1_mean_pct'], row[f'{arm}_mf1_sd_pct'], percent=True) for arm in ARMS]
        values = [row['benchmark'], row['group'], *scores, fmt(row['delta_mean_pp'], row['delta_sd_pp'])]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines.extend(['', 'Values are means ± sample SD on the same nonempty seed–rank cells for all readouts.',
                  'The delta is computed within each seed. These are native, unmatched comparisons.', '',
                  '| Benchmark | Group | Paired seeds | Seed–sample cases | Base errors |',
                  '|---|---|---:|---:|---:|'])
    for row in table:
        lines.append(f"| {row['benchmark']} | {row['group']} | {row['paired_seeds']}/{row['registered_seeds']} | "
                     f"{row['seed_sample_cases']} | {row['base_errors']} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_yaml')
    parser.add_argument('scope', choices=SCOPES)
    args = parser.parse_args(argv)
    spec, parent = rank_validation.load(args.study_yaml)
    root = protocol.root(spec)
    clean = read_sealed(root/'registration.json')
    units = [{k: unit[k] for k in ('dataset', 'seed')} for unit in clean['units']]
    if clean['specification'] != spec or units != protocol.seed_units(parent):
        raise ValueError('The native table requires the registered two-benchmark E3 roster')
    path, data, signature, proof = source_table(root, args.scope, clean)
    table = paired_table(csv.DictReader(StringIO(data.decode('utf-8-sig'))), units)
    text = markdown_table(table, args.scope)
    target = root/'paper_tables'/args.scope
    with writer_lock(target):
        document, numbers = target/'e3a.md', target/'e3a.csv'
        document.write_bytes(text.encode('utf8'))
        write_csv(numbers, table)
        write_json(target/'manifest.json', sealed({'scope': args.scope, 'registration_sha256': clean['sha256'],
            'source_proof_sha256': proof, 'source_file': str(path), 'source_csv_sha256': signature,
            'files': {p.name: file_hash(p) for p in (document, numbers)}}))
    print(text)
    print(f'Table and manifest saved to {target}')
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
