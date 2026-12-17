"""Verify current pilot raw outputs on Vast and export results without weights."""
import html
import json
import os
import statistics
import zipfile
from diverge_v2.provenance import (ROOT, root_of, sealed, file_hash, write_json,
    write_csv, read_csv, read_sealed)
from .protocol import registered, receipt, save_receipt, roster, SEEDS, BRANCHES
from .evaluation import policies
from .metrics import measure, check_predictions
from .data import input_panel


def thresholds_for(root, item, policy):
    return json.loads((root/'evaluation/selection'/item['run_id']/'thresholds.json').read_text(encoding='utf-8'))[policy]


def derive_metrics(spec, cfg, reg):
    root = root_of(cfg); output = []; numerics = []
    for phase, role in [('selection', 'development'), ('audit', 'validation_audit')]:
        whole = receipt(root/'evaluation'/phase, reg)
        for item in roster():
            folder = root/'evaluation'/phase/item['run_id']; done = receipt(folder, reg)
            if whole['snapshots'][item['run_id']] != done['sha256']:
                raise ValueError('Evaluation phase points to another snapshot receipt')
            if done['canonical_native_parity'] != 'passed' or not done['parameter_buffer_versions_unchanged']:
                raise ValueError('Canonical native parity and frozen diagnostics are mandatory')
            run_meta = read_sealed(root/'runs'/item['run_id']/'evaluation_bundle.json')
            if done['state_sha256'] != run_meta['state_sha256'] or done['bundle_sha256'] != run_meta['bundle_file_sha256']:
                raise ValueError('Evaluation used a different assembled snapshot')
            selection = receipt(root/'evaluation/selection'/item['run_id'], reg)
            if phase == 'audit' and (done['selected_diagnostics_sha256'] != selection['sha256']
                                    or not done['fit_and_thresholds_locked_before_audit']):
                raise ValueError('Audit did not bind previously locked selection fits')
            reference = read_csv(root/'evaluation'/phase/f'J0__seed_{item["seed"]}'/'predictions_base.csv')
            skipped = {row['policy'] for row in done['unqualified_readouts']}
            expected = {p['policy_id'] for p in policies()}-skipped
            actual = {p.stem.removeprefix('predictions_') for p in folder.glob('predictions_*.csv')}
            if actual != expected:
                raise ValueError('Missing/extra pilot readout output')
            manifest = read_sealed(root/'evaluation'/phase/'panel_manifest.json')
            for name in sorted(expected):
                rows = read_csv(folder/('predictions_'+name+'.csv')); thresholds = thresholds_for(root, item, name)
                check_predictions(rows, thresholds['J0_shared'], cfg)
                if input_panel(rows) != manifest['actual_inputs_sha256'] or done['panel_sha256'] != manifest['sha256']:
                    raise ValueError('Raw outputs do not match the locked actual-input panel')
                output.extend(measure(rows, reference, thresholds, seed=item['seed'], arm=item['arm'],
                    policy=name, role=role, views=spec['views']))
            if phase == 'selection':
                if read_sealed(folder/'selected_snapshot_parity.json')['status'] != 'passed':
                    raise ValueError('Current selection inference must replay the saved selected snapshot')
                summary = json.loads((folder/'numerics/summary.json').read_text(encoding='utf-8'))
                numerics.append({'run_id': item['run_id'], **summary})
    return output, numerics


def epoch_metrics(spec, cfg, reg):
    root = root_of(cfg); output = []
    for item in roster():
        if item['arm'] == 'J0':
            continue
        j0 = root/'evaluation/selection'/f'J0__seed_{item["seed"]}'
        reference = read_csv(j0/'predictions_base.csv')
        t0 = json.loads((j0/'thresholds.json').read_text(encoding='utf-8'))['D8_native']['J0_shared']
        stage = root/'runs'/item['run_id']/'stages/joint'
        history = json.loads((stage/'history.json').read_text(encoding='utf-8'))
        for epoch in history:
            rows = read_csv(stage/f'panel_epoch_{epoch["epoch"]}.csv')
            check_predictions(rows, t0, cfg)
            native = measure(rows, reference, {'J0_shared': t0}, seed=item['seed'], arm=item['arm'],
                policy='D8_native', role='development', views=spec['views'])
            base = [{**r, 'prob_0': r['base_prob_0'], 'prob_1': r['base_prob_1']} for r in rows]
            baselines = measure(base, reference, {'J0_shared': t0}, seed=item['seed'], arm=item['arm'],
                policy='base', role='development', views=spec['views'])
            for adapted, baseline in zip(native, baselines):
                output.append({'seed': item['seed'], 'arm': item['arm'], 'epoch': epoch['epoch'],
                    'view': adapted['view'], 'role': 'development', 'threshold': t0,
                    'Q': baseline['macro_f1'], 'F': adapted['macro_f1'],
                    'G': adapted['macro_f1']-baseline['macro_f1'],
                    'common_J0_base_WC': adapted['common_J0_base_WC'],
                    'common_J0_base_CW': adapted['common_J0_base_CW'],
                    'ordered_fit_inputs_sha256': epoch['exposure']['ordered_inputs_sha256'],
                    'audit_used_for_epoch_selection': False})
    return output


def verify(path):
    spec, cfg, base, variant, reg = registered(path); root = root_of(cfg)
    folder = root/'verification'
    if (folder/'receipt.json').exists():
        result = receipt(folder, reg)
        receipt(root/'evaluation/selection', reg); receipt(root/'evaluation/audit', reg)
        from .workflow import paired_integrity
        paired_integrity(cfg, base, reg)
        return result
    from .workflow import paired_integrity
    paired = paired_integrity(cfg, base, reg)
    metrics, numerical = derive_metrics(spec, cfg, reg)
    epochs = epoch_metrics(spec, cfg, reg)
    write_csv(folder/'metrics.csv', metrics)
    write_csv(folder/'joint_epoch_panel.csv', epochs)
    write_json(folder/'numerics.json', numerical)
    qualified = all(n['status'] == 'passed' for n in numerical)
    return save_receipt(folder, reg, status='passed', paired_training=paired,
        current_raw_outputs_verified=True, raw_metric_rows=len(metrics),
        fresh_numerical_qualified=qualified,
        fresh_reference_unqualified=sum(n['cases']-n['qualified_references'] for n in numerical),
        derivative_failures=sum(n['derivative_failures'] for n in numerical),
        selection_receipt_sha256=receipt(root/'evaluation/selection', reg)['sha256'],
        audit_receipt_sha256=receipt(root/'evaluation/audit', reg)['sha256'],
        thresholds_refitted_during_verification=False, official_test_opened=False,
        scientific_superiority_claimed=False)


def report(path):
    spec, cfg, base, variant, reg = registered(path); root = root_of(cfg)
    verified = verify(path); folder = root/'reports'
    metrics = read_csv(root/'verification/metrics.csv')
    per_seed = []
    for role in ['development', 'validation_audit']:
        for seed in SEEDS:
            for arm in BRANCHES:
                rows = [r for r in metrics if r['role'] == role and int(r['seed']) == seed and r['arm'] == arm
                        and r['threshold_mode'] == 'J0_shared' and r['view'] == 'mean_views']
                by_policy = {r['policy']: r for r in rows}
                q, f = [float(by_policy[p]['macro_f1']) for p in ['base', 'D8_native']]
                per_seed.append({'role': role, 'seed': seed, 'arm': arm, 'Q': q, 'F': f, 'G': f-q,
                    'native_nll': float(by_policy['D8_native']['nll']),
                    'native_brier_binary': float(by_policy['D8_native']['brier_binary']),
                    'common_J0_base_WC': int(by_policy['D8_native']['common_J0_base_WC']),
                    'common_J0_base_CW': int(by_policy['D8_native']['common_J0_base_CW'])})
    contrasts = []
    for role in ['development', 'validation_audit']:
        for seed in SEEDS:
            rows = {r['arm']: r for r in per_seed if r['role'] == role and r['seed'] == seed}
            for a, b in [('J1', 'J0'), ('J2', 'J0'), ('J2', 'J1')]:
                contrasts.append({'role': role, 'seed': seed, 'contrast': a+'-'+b,
                    **{'delta_'+k: rows[a][k]-rows[b][k] for k in ['Q', 'F', 'G']},
                    'descriptive_two_seed_pilot': True, 'significance_claimed': False})
    aggregate = []
    for role in ['development', 'validation_audit']:
        for arm in BRANCHES:
            rows = [r for r in per_seed if r['role'] == role and r['arm'] == arm]
            aggregate.append({'role': role, 'arm': arm, 'seeds': SEEDS,
                **{k+'_mean': statistics.mean(r[k] for r in rows) for k in ['Q', 'F', 'G']},
                **{k+'_sample_sd': statistics.stdev(r[k] for r in rows) for k in ['Q', 'F', 'G']}})
    summary = {'kind': 'pts1_paired_joint_pilot_report', 'registration_sha256': reg['sha256'],
        'verification_sha256': verified['sha256'], 'shared_warmups': 2, 'joint_continuations': 4,
        'snapshots': 6, 'seeds': SEEDS, 'architecture': 'unchanged D8; anchor, vision recipient, utility transfer, coupling off, 10 steps',
        'additional_policy_training_runs': 0, 'policies_are_inference_readouts': True,
        'aggregate': aggregate, 'paired_training': verified['paired_training'],
        'LOCAL_IMPLEMENTATION_READY': True, 'REMOTE_PTS1_EXECUTION_COMPLETE': True,
        'REMOTE_PTS1_NUMERICS_QUALIFIED': verified['fresh_numerical_qualified'],
        'REMOTE_EXPERIMENT_VERIFIED': False,
        'verification_scope': 'PTS-1 development pilot integrity; no independent confirmatory experiment',
        'fresh_reference_unqualified': verified['fresh_reference_unqualified'],
        'derivative_failures': verified['derivative_failures'],
        'historical_MRV_unqualified_references': 24, 'historical_strict_matching_qualified': 0,
        'historical_strict_matching_required': 10, 'historical_gaps_resolved_by_this_pilot': False,
        'geometry_specific_superiority_established': False,
        'source_grouping_status': read_sealed(root/'data_roles.json')['source_grouping_status'],
        'near_duplicate_coverage': read_sealed(root/'data_roles.json')['near_duplicate_audit']['coverage'],
        'domain_holdout_claimed': False, 'independent_confirmation': False,
        'automatic_winner': None, 'architecture_frozen': False, 'phase_c_authorized': False,
        'official_test_opened': False,
        'interpretation': ['Inspect absolute Q and F before interpreting G.',
            'Use joint_epoch_panel.csv to compare common epochs when selected epochs or early stopping differ.',
            'Compare refitted and J0-fixed probes; coordinate drift alone does not prove information loss.',
            'Selection/audit separation does not turn brightness/blur into a validated domain-shift proxy.',
            'No metric gate retraining/matching is included in this small stabilization pilot.']}
    write_csv(folder/'per_seed.csv', per_seed); write_csv(folder/'paired_contrasts.csv', contrasts)
    write_csv(folder/'aggregate.csv', aggregate); write_json(folder/'summary.json', sealed(summary))
    body = ''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in
        ['role', 'arm', 'Q_mean', 'F_mean', 'G_mean'])+'</tr>' for r in aggregate)
    content = ('<!doctype html><meta charset="utf-8"><title>DIVERGE PTS-1</title>'
        '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto}td,th{padding:10px;border:1px solid #ddd}table{border-collapse:collapse}</style>'
        '<h1>DIVERGE PTS-1 paired pilot</h1><p>Two shared warmups, four joint continuations. '
        'Descriptive development evidence; no Phase C test or automatic recipe freeze.</p>'
        '<p>Q = base MF1; F = adapted MF1; G = F − Q. All use the same J0 threshold per seed.</p>'
        '<table><tr><th>Role</th><th>Snapshot</th><th>Q</th><th>F</th><th>G</th></tr>'+body+'</table>'
        '<p>Read per-seed and matched-epoch diagnostics before interpreting these two-seed means. '
        'Historical numerical/matching limitations remain open.</p>')
    (folder/'summary.html').write_bytes(content.encode('utf-8'))
    return {'directory': str(folder), **summary}


def export(path):
    spec, cfg, base, variant, reg = registered(path); root = root_of(cfg)
    report(path); export_root = root/'exports'; export_root.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ['registration.json', 'training_approval.json', 'data_roles.json', 'preflight.json']:
        files[name] = root/name
    for branch in ['evaluation', 'verification', 'reports']:
        for p in (root/branch).rglob('*'):
            if p.is_file() and p.suffix in ('.json', '.csv', '.npz', '.html') and 'runtime' not in p.parts:
                files[p.relative_to(root).as_posix()] = p
    for item in roster():
        run = root/'runs'/item['run_id']
        for name in ['evaluation_bundle.json', 'selected_development.json', 'prediction_parity.json', 'completion.json']:
            files['provenance/'+item['run_id']+'/'+name] = run/name
    for name in reg['plan']['execution_source']['files']:
        files['source/'+name] = ROOT/name
    if any(p.suffix == '.pt' for p in files.values()):
        raise ValueError('Results-only exports cannot contain training/optimizer/model weights')
    archive = export_root/'pts1_results_only.zip'; temporary = export_root/'pts1_results_only.zip.tmp'
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, path in sorted(files.items()):
            info = zipfile.ZipInfo('pts1_results_only/'+name, date_time=(2026, 12, 17, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
        inventory = sealed({'kind': 'pts1_results_only_inventory', 'checkpoints_included': False,
            'files': {name: file_hash(path) for name, path in sorted(files.items())}})
        info = zipfile.ZipInfo('pts1_results_only/inventory.json', date_time=(2026, 12, 17, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, (json.dumps(inventory, indent=2)+'\n').encode('utf-8'))
    os.replace(temporary, archive)
    exported = sealed({'kind': 'pts1_results_only_export', 'zip': str(archive),
        'sha256_zip': file_hash(archive), 'bytes': archive.stat().st_size, 'files': len(files)+1,
        'report_sha256': read_sealed(root/'reports/summary.json')['sha256'],
        'checkpoints_included': False, 'training_directories_included': False,
        'raw_predictions_included': True, 'REMOTE_PTS1_EXECUTION_COMPLETE': True,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'phase_c_authorized': False})
    write_json(export_root/'export.json', exported)
    return exported
