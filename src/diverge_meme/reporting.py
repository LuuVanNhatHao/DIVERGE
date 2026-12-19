"""Native external comparisons and results-only exports; no automatic winner freeze."""
from __future__ import annotations
import itertools
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile
import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import brier_score_loss

from diverge_v2.metrics import score_records
from diverge_v2.provenance import (sealed, read_sealed, read_csv, write_csv, write_immutable,
    write_json, file_hash, verify_files)
from . import protocol as p
from . import evaluation as e
from .training import verify_training, verify_run, run_root


def percent(value): return f'{100*value:.2f}'.replace('.', ',')+'%'


def paired_summary(left, right):
    if set(left) != set(p.SEEDS) or set(right) != set(p.SEEDS):
        raise ValueError('All five prospectively paired seeds are required')
    delta = np.asarray([left[s]-right[s] for s in p.SEEDS], dtype=float)
    mean, sd = float(delta.mean()), float(delta.std(ddof=1))
    null = [abs(float((delta*np.asarray(signs)).mean())) for signs in itertools.product((-1, 1), repeat=5)]
    probability = sum(x >= abs(mean)-1e-15 for x in null)/len(null)
    half = float(student_t.ppf(.975, 4))*sd/math.sqrt(5)
    return {'paired_seeds': 5, 'mean_delta': mean, 'sample_sd_delta': sd,
        'seed_mean_ci95_lower': mean-half, 'seed_mean_ci95_upper': mean+half,
        'exact_two_sided_sign_permutation_p': probability,
        'wins': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum()),
        'ties': int((abs(delta) <= 1e-12).sum()),
        'seed_uncertainty_is_not_independent_dataset_uncertainty': True}


def metrics(rows, labels, threshold):
    result = score_records(rows, labels, threshold)[0]
    result['auroc'] = result['roc_auc']
    probability = np.asarray([float(r['prob_1']) for r in rows]); truth = np.asarray([int(r['target']) for r in rows])
    index = np.minimum((probability*15).astype(int), 14); ece = 0.
    for b in range(15):
        mask = index == b
        if mask.any(): ece += mask.mean()*abs(probability[mask].mean()-truth[mask].mean())
    result['positive_class_ece'] = float(ece); result['brier'] = float(brier_score_loss(truth, probability))
    return result


def report(path):
    values = p.registered(path); spec, cfg, base, variants, reg = values; root = p.output(spec)
    authorization = e.require_test(values)
    trained = verify_training(path); evaluated = e.receipt(root/'evaluation', reg)
    numerical = e.receipt(root/'numerics', reg)
    if evaluated['approval_sha256'] != authorization['sha256']:
        raise ValueError('Report test authorization differs')
    table = []
    for split in spec['test_splits']:
        for item in reg['runs']:
            folder = root/'evaluation'/split/item['run_id']; e.receipt(folder, reg)
            rows = read_csv(folder/'predictions.csv'); thresholds = read_sealed(folder/'thresholds.json')
            for view in ('clean', 'stress'):
                chosen = [r for r in rows if r['view'] == view]
                for mode, threshold in [('own_development_threshold', thresholds['own_development_threshold']),
                    ('shared_PR_threshold', thresholds['shared_PR_threshold']), ('fixed_05', .5)]:
                    for readout in (['native', 'PR_base_same_checkpoint'] if item['arm'] == 'PR' else ['native']):
                        measured = chosen if readout == 'native' else [{**r, 'prob_0': r['base_prob_0'], 'prob_1': r['base_prob_1']} for r in chosen]
                        table.append({'run_id': item['run_id'], 'arm': item['arm'], 'seed': item['seed'],
                            'split': split, 'view': view, 'readout': readout, 'threshold_mode': mode,
                            'threshold': threshold, **metrics(measured, spec['labels'], threshold)})
    folder = root/'report'; folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder/'metrics.csv', table)
    primary_split = spec['test_splits'][0]; primary = spec['primary_metric']
    scores = [r for r in table if r['split'] == primary_split and r['view'] == 'clean'
              and r['threshold_mode'] == 'own_development_threshold' and r['readout'] == 'native']
    means = []; maps = {}
    for arm in p.ARMS:
        arm_rows = [r for r in scores if r['arm'] == arm]
        maps[arm] = {r['seed']: r[primary] for r in arm_rows}
        if set(maps[arm]) != set(p.SEEDS): raise ValueError('Incomplete primary model coverage')
        for metric in (primary, 'macro_f1', 'accuracy', 'nll', 'positive_class_ece', 'brier'):
            if any(v['arm'] == arm and v['metric'] == metric for v in means): continue
            observed = np.asarray([r[metric] for r in arm_rows], dtype=float)
            mean, sd = float(observed.mean()), float(observed.std(ddof=1))
            rate = metric not in ('nll', 'brier')
            means.append({'arm': arm, 'split': primary_split, 'view': 'clean', 'metric': metric,
                'seeds': 5, 'mean': mean, 'sample_sd': sd,
                'formatted_mean': percent(mean) if rate else f'{mean:.4f}',
                'formatted_sample_sd': percent(sd) if rate else f'{sd:.4f}'})
    comparisons = [{'contrast': 'PR-'+arm, 'metric': primary, **paired_summary(maps['PR'], maps[arm])}
                   for arm in ('AFFINE', 'EVIDENCE_ONLY')]
    adjusted = 0.
    for rank, row in enumerate(sorted(comparisons, key=lambda x: x['exact_two_sided_sign_permutation_p'])):
        adjusted = max(adjusted, min(1., (2-rank)*row['exact_two_sided_sign_permutation_p']))
        row['holm_adjusted_p'] = adjusted; row['holm_reject_005'] = adjusted <= .05
    write_csv(folder/'summary.csv', means); write_csv(folder/'paired_contrasts.csv', comparisons)
    registry = []
    for item in reg['runs']:
        complete = verify_run(values, item)
        registry.append({'run_id': item['run_id'], 'arm': item['arm'], 'seed': item['seed'],
            'completion_sha256': complete['sha256'], 'epochs': {s: v['completed_epochs'] for s, v in complete['stage_records'].items()},
            'final_state_sha256': complete['state_sha256']})
    write_csv(folder/'training_registry.csv', registry)
    limits = ['Native end-to-end comparisons; capacity and correction magnitude are not matched.',
        'Two-sided five-seed sign permutation has minimum attainable p=0.0625; no automatic superiority claim.',
        'Cross-split component sharing is reported; exhaustive near-duplicate/global leakage absence is not established.',
        'Test splits remain separate; seen and unseen Hateful cases are not pooled as independent observations.',
        'Test results cannot select a V3 recipe and still serve as untouched V3 confirmatory evidence.',
        'MAMI uses original image and transcription, task A only; community test-label authenticity remains unverified.']
    document = ['# '+spec['dataset']+' — small external comparison', '',
        '15 fresh models: PR, AFFINE, EVIDENCE_ONLY × 5 seeds. Primary: '+primary+' / '+primary_split+' / clean.', '',
        '| Model | Mean ± sample SD |', '| --- | --- |']
    for arm in p.ARMS:
        row = next(r for r in means if r['arm'] == arm and r['metric'] == primary)
        document.append('| '+arm+' | '+row['formatted_mean']+' ± '+row['formatted_sample_sd']+' |')
    document.extend(['', '## Limits', '']+['- '+x for x in limits])
    (folder/'report.md').write_text('\n'.join(document)+'\n', encoding='utf8')
    result = sealed({'kind': 'small_external_native_comparison', 'dataset': spec['dataset'],
        'registration_sha256': reg['sha256'], 'source_sha256': reg['source']['sha256'],
        'training_verification_sha256': trained['sha256'], 'evaluation_sha256': evaluated['sha256'],
        'numerical_verification_sha256': numerical['sha256'], 'primary_summary': means, 'paired_contrasts': comparisons,
        'label_status': spec['label_status'], 'official_gold_provenance_verified': False,
        'numerical_all_references_qualified': numerical['all_references_qualified'],
        'unqualified_references_preserved': numerical['unqualified_references_preserved'],
        'derivative_failures': numerical['derivative_failures'], 'claim_limits': limits,
        'LOCAL_IMPLEMENTATION_READY': True, 'REMOTE_NATIVE_OUTPUTS_VERIFIED': True,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'independent_confirmatory_verified': False,
        'geometry_specific_superiority_claimed': False, 'V3_implemented': False,
        'files': e.inventory(folder, exclude=('summary.json',))})
    write_immutable(folder/'summary.json', result)
    return result


def export_results(path):
    values = p.registered(path); spec, reg = values[0], values[-1]; root = p.output(spec)
    summary = read_sealed(root/'report/summary.json'); verify_files(root/'report', summary['files'])
    e.receipt(root/'evaluation', reg); e.receipt(root/'numerics', reg)
    folder = root/'exports'; folder.mkdir(parents=True, exist_ok=True)
    target = folder/(spec['dataset']+'_results_only.zip'); marker = root/'export.json'
    if marker.exists():
        old = read_sealed(marker)
        if old['report_sha256'] != summary['sha256'] or file_hash(target) != old['sha256_zip']:
            raise ValueError('Existing export identity differs')
        return old
    files = [f for f in sorted(root.rglob('*')) if f.is_file() and f.suffix in ('.json', '.csv', '.yaml', '.md', '.npz')
        and not set(f.relative_to(root).parts) & {'exports', 'runtime', 'runtime_audit_cache', 'retention'}
        and f.name not in ('export.json', 'retired_bundle.json')]
    def stored_name(file):
        relative = file.relative_to(root)
        if relative.parts[0] == 'runs':
            return 'provenance/models/'+relative.parts[1]+'/'+'__'.join(relative.parts[2:])
        return relative.as_posix()
    manifest = sealed({'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'],
        'files': {stored_name(f): file_hash(f) for f in files},
        'source_paths': {stored_name(f): f.relative_to(root).as_posix() for f in files},
        'checkpoints_included': False, 'training_directories_included': False,
        'raw_predictions_included': True, 'source_files': reg['source']})
    # Stage histories are small evidence tables, not training archives or weights.
    temporary = None
    try:
        with NamedTemporaryFile(dir=folder, suffix='.zip.tmp', delete=False) as stream: temporary = Path(stream.name)
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            import json
            prefix = spec['dataset']+'_results_only/'
            for file in files:
                archive.write(file, prefix+stored_name(file))
            archive.writestr(prefix+'export_inventory.json', json.dumps(manifest, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None: raise IOError('Results ZIP CRC check failed')
        os.replace(temporary, target)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)
    result = sealed({'kind': 'small_external_results_only', 'zip': str(target),
        'bytes': target.stat().st_size, 'sha256_zip': file_hash(target), 'report_sha256': summary['sha256'],
        'raw_predictions_included': True, 'checkpoints_included': False, 'training_directories_included': False,
        'REMOTE_NATIVE_OUTPUTS_VERIFIED': True, 'REMOTE_EXPERIMENT_VERIFIED': False})
    write_immutable(marker, result)
    return result


def retire_controls(path):
    values = p.registered(path); spec, reg = values[0], values[-1]; root = p.output(spec)
    summary = read_sealed(root/'report/summary.json'); export = read_sealed(root/'export.json')
    if export['report_sha256'] != summary['sha256'] or file_hash(Path(export['zip'])) != export['sha256_zip']:
        raise ValueError('Verified results export required before deleting inference controls')
    e.receipt(root/'evaluation', reg); e.receipt(root/'numerics', reg)
    removed = 0
    for item in reg['runs']:
        if item['arm'] == 'PR': continue
        complete = verify_run(values, item); run = run_root(spec, item); file = run/'evaluation_bundle.pt'
        if not file.exists(): continue
        from tools.diverge_core.common import regular_path
        regular_path(file, run)
        proof = sealed({'completion_sha256': complete['sha256'], 'report_sha256': summary['sha256'],
            'registration_sha256': reg['sha256'], 'bundle_sha256': file_hash(file), 'bytes': file.stat().st_size,
            'PR_bundles_preserved': True})
        write_immutable(run/'retired_bundle.json', proof)
        removed += file.stat().st_size; file.unlink()
    return {'deleted_control_bundle_bytes': removed, 'PR_bundles_preserved': 5,
            'results_zip': export['zip'], 'reports_and_predictions_preserved': True}
