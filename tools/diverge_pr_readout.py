"""Compare frozen PR readouts on train holdouts only, with no threshold refitting."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import statistics as stats
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'

READOUTS = ('geometric', 'evidence', 'base')


def validate_job(job):
    if (set(job) != {'action', 'specification', 'analysis_id', 'roles', 'views', 'seeds', 'print_classification_reports'}
            or job['action'] != 'compare_readouts' or job['roles'] not in (['development'], ['development', 'validation_audit'])
            or job['views'] != ['clean', 'stress'] or job['seeds'] != [7, 13, 42, 44, 46]
            or type(job['print_classification_reports']) is not bool
            or not re.fullmatch('[a-z][a-z0-9_]*', job['analysis_id'])):
        raise ValueError('Use the frozen five-PR readout job; only train development/audit roles are allowed')
    return job


def arguments(path):
    from tools.diverge_core.common import read_yaml, project_path
    return validate_job(read_yaml(project_path(path)))


def capture_readouts(model, loader, runtime, device, *, role, threshold):
    import torch
    from diverge_v2.auxiliary import move
    from diverge_v2.canonical import input_hashes
    from diverge_v2.loss import unchanged_eval
    from bmrga.utils.runtime import progress
    if role not in ('development', 'validation_audit'): raise ValueError('Readout diagnosis is restricted to train holdouts')
    records = {name: [] for name in READOUTS}; batches = 0
    with unchanged_eval(model), torch.no_grad():
        for original in progress(loader, runtime, desc='Paired PR readouts '+role, unit='batch'):
            hashes = input_hashes(original)
            batch = move(original, device, runtime['training']['non_blocking_transfer'])
            # Exactly one native encoder/head pass. Evidence is extracted from
            # this same output, never by changing the trained variant or buffers.
            output = model(**{k: batch[k] for k in ('input_ids', 'attention_mask', 'pixel_values')}, adapt=True)
            batches += 1
            if output.get('legacy'): raise ValueError('This diagnostic requires the original PR geometry checkpoint')
            evidence = output['evidence']['calibrated_class_logits']
            present = output['present']
            if (output['logits'].ndim != 2 or output['logits'].shape[-1] != 2
                    or evidence.shape != (len(output['logits']), 2, 2) or present.shape != (len(output['logits']), 2)
                    or present.dtype != torch.bool or not bool(present.all())):
                raise ValueError('Readout diagnostic requires the actual paired binary PR heads')
            logits = {'geometric': output['logits'], 'evidence': (evidence*present[..., None]).sum(1),
                'base': output['base_logits']}
            if not all(bool(torch.isfinite(value).all()) for value in logits.values()): raise ValueError('Nonfinite frozen readout')
            baseline = logits['base'].float().cpu(); base_prob = baseline.softmax(-1)
            for name, value in logits.items():
                value = value.float().cpu(); probability = value.softmax(-1)
                for i, identity in enumerate(batch['id']):
                    row = {'id': identity, 'view': batch.get('view', ['clean']*len(value))[i], 'role': role,
                        'target': int(batch['labels'][i]), 'input_sha256': hashes[i], 'threshold': float(threshold),
                        'prediction': int(probability[i, 1] >= threshold)}
                    for c in (0, 1):
                        row.update({f'logit_{c}': float(value[i, c]), f'prob_{c}': float(probability[i, c]),
                            f'base_logit_{c}': float(baseline[i, c]), f'base_prob_{c}': float(base_prob[i, c])})
                    records[name].append(row)
    keys = [[(r['id'], r['view'], r['role'], r['input_sha256'], r['target']) for r in records[n]] for n in READOUTS]
    if not keys[0] or len(set(keys[0])) != len(keys[0]) or not all(k == keys[0] for k in keys[1:]):
        raise ValueError('All readouts must cover identical unique ID/view/input/target keys')
    return records, {'batches': batches, 'model_forward_calls': batches,
        'observations': len(keys[0]), 'unique_ids': len({r['id'] for r in records['geometric']})}


def measure(records, labels, threshold, seed, *, print_reports=False):
    from bmrga.engine.metrics import report_and_metrics
    from diverge_closure.metrics import metric
    from diverge_v2.metrics import transitions
    import numpy as np
    metrics, contrasts, reports = [], [], []
    views = ('clean', 'stress'); role = records['geometric'][0]['role']
    for mode, t0 in (('shared_PR_threshold', threshold), ('fixed_05', .5)):
        for view in views:
            selected = {name: [r for r in rows if r['view'] == view] for name, rows in records.items()}
            for name, rows in selected.items():
                values = metric(rows, t0)
                metrics.append({'seed': seed, 'role': role, 'view': view, 'readout': name,
                    'threshold_mode': mode, **values})
                truth = [r['target'] for r in rows]
                probabilities = np.array([[r['prob_0'], r['prob_1']] for r in rows])
                _, report, _, _ = report_and_metrics(truth, probabilities, labels, t0, 4)
                text = f'PR seed={seed} | {role}/{view} | {name} | {mode}={t0:.8f}\n{report}'
                reports.append(text)
                if print_reports and mode == 'shared_PR_threshold' and name != 'base': print(text, flush=True)
            values = {name: metric(rows, t0) for name, rows in selected.items()}
            geometry, evidence = values['geometric'], values['evidence']
            truth = [r['target'] for r in selected['geometric']]
            pred = {name: [r['prob_1'] >= t0 for r in rows] for name, rows in selected.items()}
            contrasts.append({'seed': seed, 'role': role, 'view': view, 'threshold_mode': mode, 'threshold': t0,
                'geometric_macro_f1': geometry['macro_f1'], 'evidence_macro_f1': evidence['macro_f1'],
                'evidence_minus_geometric_f1_pp': 100*(evidence['macro_f1']-geometry['macro_f1']),
                'evidence_minus_geometric_auroc_pp': 100*(evidence['auroc']-geometry['auroc']),
                'evidence_minus_geometric_nll': evidence['nll']-geometry['nll'],
                **{'geometry_to_evidence_'+k: v for k, v in transitions(pred['geometric'], pred['evidence'], truth).items()}})
    return metrics, contrasts, '\n\n'.join(reports)+'\n'


def summarize(metrics, contrasts):
    groups = defaultdict(list); comparisons = defaultdict(list)
    for row in metrics: groups[row['role'], row['view'], row['threshold_mode'], row['readout']].append(row)
    for row in contrasts: comparisons[row['role'], row['view'], row['threshold_mode']].append(row)
    scores, deltas = [], []
    for (role, view, mode, readout), rows in sorted(groups.items()):
        if {int(r['seed']) for r in rows} != {7, 13, 42, 44, 46} or len(rows) != 5:
            raise ValueError('All five original PR seeds are required; never select favorable seeds')
        scores.append({'role': role, 'view': view, 'threshold_mode': mode, 'readout': readout, 'paired_seeds': 5,
            **{k+'_mean': stats.mean(float(r[k]) for r in rows) for k in ('macro_f1', 'accuracy', 'nll', 'brier_binary', 'auroc', 'ece_top_label_fixed_bins')},
            'macro_f1_sample_sd': stats.stdev(float(r['macro_f1']) for r in rows)})
    for (role, view, mode), rows in sorted(comparisons.items()):
        x = [float(r['evidence_minus_geometric_f1_pp']) for r in rows]
        deltas.append({'role': role, 'view': view, 'threshold_mode': mode, 'paired_seeds': 5,
            'evidence_minus_geometric_mean_pp': stats.mean(x), 'sample_sd_delta_pp': stats.stdev(x),
            'evidence_wins': sum(v > 0 for v in x), 'evidence_losses': sum(v < 0 for v in x), 'ties': sum(v == 0 for v in x),
            'exploratory_after_original_test_inspection': True, 'new_confirmatory_p_value_claimed': False})
    return scores, deltas


def run(job, job_path):
    validate_job(job)
    import torch
    from tools.diverge_core.common import (file_hash, read_sealed, sealed, write_immutable, write_json, writer_lock)
    from diverge_v2.provenance import write_csv, read_csv
    from diverge_v2.canonical import parity, state_hash
    from diverge_v2.data import role_loader
    from diverge_external import protocol as p
    from diverge_external.data import prepare_roles
    from diverge_external.training import loaded
    p.remote_only(); spec = p.load(job['specification']); root = p.output(spec)
    with writer_lock(root):
        values = p.registered(job['specification']); spec, cfg, base, _, reg = values
        if reg['sha256'] != '6acfa4b437f124faeb1201f3a3ed94a0b03e11f1f192ad3ed5e075afcbfad442':
            raise ValueError('This readout diagnostic targets the reviewed original MM-Health cohort')
        roles, allocation = prepare_roles(cfg, base, spec, processors=True)
        if allocation['sha256'] != reg['roles_sha256']: raise ValueError('Frozen train roles changed')
        items = [r for r in reg['runs'] if r['arm'] == 'PR']
        if [r['seed'] for r in items] != job['seeds']: raise ValueError('Use all five frozen PR bundles')
        folder = root/'readout_audit'/job['analysis_id']; folder.mkdir(parents=True, exist_ok=True)
        source = {str(Path(__file__).relative_to(ROOT).as_posix()): file_hash(__file__),
            str(Path(job_path).resolve().relative_to(ROOT).as_posix()): file_hash(job_path)}
        registration = sealed({'kind': 'same_PR_checkpoint_readout_diagnostic', 'specification': job,
            'source': source, 'native_registration_sha256': reg['sha256'], 'native_execution_source': p.source(),
            'roles_sha256': allocation['sha256'], 'native_model_and_calibration_frozen': True,
            'thresholds': ['shared frozen PR development threshold', '0.5'], 'threshold_refit': False,
            'official_test_inference_executed': False, 'training_rerun': False,
            'exploratory_after_original_test_inspection': True, 'new_recipe_selection_authorized': False})
        write_immutable(folder/'registration.json', registration)
        all_metrics, all_contrasts, receipts = [], [], {}
        started = time.perf_counter()
        for item in items:
            target = folder/item['run_id']
            if (target/'receipt.json').exists():
                done = p.receipt(target, reg)
                if done['analysis_registration_sha256'] != registration['sha256']: raise ValueError('Readout analysis source/scope changed')
                all_metrics.extend(read_csv(target/'metrics.csv')); all_contrasts.extend(read_csv(target/'contrasts.csv'))
                receipts[item['run_id']] = done['sha256']; continue
            target.mkdir(parents=True, exist_ok=True)
            settings = read_sealed(root/'development'/item['run_id']/'thresholds.json')
            threshold = float(settings['conditions']['native']['selection_refit'])
            metrics, contrasts, reports, proofs = [], [], [], {}
            with loaded(values, item, target) as (model, runtime, device, meta, complete):
                if threshold != float(meta['threshold']) or settings['source_completion_sha256'] != complete['sha256']:
                    raise ValueError('Original PR threshold/checkpoint binding differs')
                before = state_hash(model.state_dict())
                for role in job['roles']:
                    native_receipt = p.receipt(root/role/item['run_id'], reg)
                    if native_receipt['source_completion_sha256'] != complete['sha256']: raise ValueError('Native replay source snapshot differs')
                    expected = read_csv(root/role/item['run_id']/'native_predictions.csv')
                    loader = role_loader(roles[role], cfg, runtime, spec['panel_seed'], spec['panel_epoch'], views=job['views'])
                    records, coverage = capture_readouts(model, loader, runtime, device, role=role, threshold=threshold)
                    del loader
                    proof = parity(expected, records['geometric'], cfg['phase_b']['parity'], precision=runtime['training']['precision'])
                    if proof['status'] != 'passed': raise ValueError('Geometric readout differs from the original frozen native predictions')
                    if coverage['observations'] != len(roles[role])*2: raise ValueError('Whole frozen train holdout coverage is required')
                    proofs[role] = {'native_parity': proof, 'single_forward_coverage': coverage}
                    for name, rows in records.items(): write_csv(target/(role+'_'+name+'_predictions.csv'), rows)
                    a, b, report = measure(records, base['data']['labels'], threshold, item['seed'],
                        print_reports=job['print_classification_reports'])
                    metrics.extend(a); contrasts.extend(b); reports.append(report)
                if state_hash(model.state_dict()) != before or before != complete['state_sha256']:
                    raise ValueError('Readout comparison modified frozen PR parameters/buffers')
            write_csv(target/'metrics.csv', metrics); write_csv(target/'contrasts.csv', contrasts)
            (target/'classification_reports.txt').write_bytes('\n'.join(reports).encode('utf-8'))
            write_json(target/'parity.json', sealed(proofs))
            done = p.save_receipt(target, reg, analysis_registration_sha256=registration['sha256'],
                native_completion_sha256=complete['sha256'], native_state_sha256=before,
                frozen_threshold=threshold, roles=job['roles'], model_state_unchanged=True,
                no_retraining_or_threshold_refit=True, official_test_inference_executed=False)
            receipts[item['run_id']] = done['sha256']; all_metrics.extend(metrics); all_contrasts.extend(contrasts)
            print('Completed same-checkpoint readout audit: '+item['run_id'], flush=True)
        scores, deltas = summarize(all_metrics, all_contrasts)
        write_csv(folder/'scores.csv', scores); write_csv(folder/'paired_deltas.csv', deltas)
        summary = sealed({'kind': 'same_checkpoint_PR_readout_results', 'native_registration_sha256': reg['sha256'],
            'analysis_registration_sha256': registration['sha256'], 'completed_PR_checkpoints': 5,
            'roles': job['roles'], 'views': job['views'], 'snapshots': receipts, 'paired_deltas': deltas,
            'roles_from_official_train_only': True, 'training_rerun': False, 'threshold_refit': False,
            'model_state_unchanged': True, 'official_test_inference_executed': False,
            'readout_same_forward': True, 'separately_trained_EVIDENCE_ONLY_arm_reused': False,
            'exploratory_after_original_test_inspection': True, 'automatic_recipe_change': False,
            'original_experiment_qualification_not_overridden': True, 'initial_completion_seconds': time.perf_counter()-started,
            'REMOTE_READOUT_DIAGNOSTIC_COMPLETE': True})
        # Stable completion summary: resumed runs keep the original duration.
        if (folder/'summary.json').exists():
            existing = read_sealed(folder/'summary.json')
            summary['initial_completion_seconds'] = existing['initial_completion_seconds']
            summary = sealed({k: v for k, v in summary.items() if k != 'sha256'})
        write_immutable(folder/'summary.json', summary)
        lines = ['# Same-checkpoint PR readout audit', '', 'Five frozen PR checkpoints; train holdouts only; no threshold refit.',
            'Evidence here is read from the PR checkpoint, not the separately trained EVIDENCE_ONLY arm.', '',
            '| Role | View | Threshold policy | Evidence − geometric MF1 (pp) | Evidence W/L/T |', '|---|---|---|---:|---|']
        lines += [f'| {r["role"]} | {r["view"]} | {r["threshold_mode"]} | {r["evidence_minus_geometric_mean_pp"]:+.4f} | {r["evidence_wins"]}/{r["evidence_losses"]}/{r["ties"]} |' for r in deltas]
        lines += ['', 'Positive delta favors evidence readout on these fixed checkpoints and inputs. This is an exploratory diagnostic,',
            'not a new confirmatory experiment or permission to change the recipe using observed test results.',
            'NLL/AUROC/Brier/ECE are in scores.csv; per-class reports and frozen-native parity are retained per seed.']
        (folder/'report.md').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
        archive = root/'exports'/(job['analysis_id']+'_results_only.zip'); archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix('.zip.tmp')
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            files = [f for f in folder.rglob('*') if f.is_file() and 'runtime' not in f.relative_to(folder).parts]
            for f in sorted(files):
                if f.suffix in ('.pt', '.pth', '.safetensors'): raise ValueError('Readout exports contain no checkpoints')
                bundle.write(f, job['analysis_id']+'/'+f.relative_to(folder).as_posix())
            for name in source: bundle.write(ROOT/name, job['analysis_id']+'/source/'+name)
            bundle.writestr(job['analysis_id']+'/inventory.json', json.dumps(sealed({'files': {
                f.relative_to(folder).as_posix(): file_hash(f) for f in files}, 'source': source, 'checkpoints_included': False}), indent=2))
        os.replace(temporary, archive)
        exported = {'summary_file': str(folder/'summary.json'), 'summary_sha256': summary['sha256'], 'results_directory': str(folder), 'zip': str(archive),
            'sha256_zip': file_hash(archive), 'checkpoints_included': False,
            'training_rerun': False, 'threshold_refit': False, 'official_test_inference_executed': False,
            'REMOTE_READOUT_DIAGNOSTIC_COMPLETE': True, 'paired_deltas': deltas}
        write_json(root/'exports'/(job['analysis_id']+'_results_only.json'), sealed(exported))
        return exported


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import project_path
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    path = project_path(parser.parse_args(argv).yaml_file)
    print(json.dumps(run(arguments(path), path), indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
