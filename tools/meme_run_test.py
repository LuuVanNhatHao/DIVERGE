"""Separate, explicitly approved early test of the first completed PR run.

This sidecar is outside the frozen cohort source inventory. It neither changes
the 15-model controller/gates nor authorizes a confirmatory conclusion.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from tools.diverge_core.common import (read_yaml, project_path, read_sealed, sealed, file_hash,
    write_json, write_immutable, writer_lock, digest)
from diverge_meme import protocol as p, data, training as t
from diverge_meme.evaluation import inventory, receipt

RUN = 'PR__seed_7'
SPLIT = 'test_unseen'


def helper_source():
    files = [Path(__file__).resolve(), *ROOT.glob('config/meme_run_test_*.yaml')]
    return sealed({'files': {f.relative_to(ROOT).as_posix(): file_hash(f) for f in sorted(files)}})


def load_job(path):
    job = read_yaml(project_path(path)); action = job.get('action')
    expected = {'action', 'specification', 'run_id'}
    if action == 'approve': expected |= {'accept', 'researcher', 'rationale', 'request_sha256'}
    if (set(job) != expected or action not in ('inspect', 'prepare', 'approve', 'evaluate')
            or job['specification'] != 'config/diverge_meme_hateful_memes.yaml' or job['run_id'] != RUN):
        raise ValueError('Use the fixed first-PR-run early-test YAML; the full cohort remains separate')
    return job


def context(job):
    values = p.registered(job['specification']); spec, cfg, base, variants, reg = values
    if spec['dataset'] != 'hateful_memes' or spec['test_splits'][0] != SPLIT:
        raise ValueError('This early test is scoped to Hateful Memes test_unseen')
    item = next(r for r in reg['runs'] if r['run_id'] == RUN)
    if item != reg['runs'][0]: raise ValueError('Only the prospectively first PR run is eligible')
    run = t.run_root(spec, item); complete = t.verify_run(values, item, require_bundle=True)
    if complete is None:
        raise ValueError('PR__seed_7 must finish base, evidence AND joint with completion.json before this test')
    meta = read_sealed(run/'evaluation_bundle.json')
    if (meta['binding'] != complete['binding'] or meta['state_sha256'] != complete['state_sha256']
            or meta['development_predictions_sha256'] != complete['files']['development_predictions.csv']
            or read_sealed(run/'prediction_parity.json')['status'] != 'passed'):
        raise ValueError('First-run strict reload/binding/parity is not qualified')
    folder = p.output(spec)/'early_test_PR_seed7_v1'
    return values, item, complete, meta, folder


def qualified(complete, meta):
    auxiliary = meta.get('auxiliary') or {}; classes = auxiliary.get('local_class', [])
    if (complete['qualified_transfer'] is not True or auxiliary.get('qualified_transfer') is not True
            or len(classes) != 2 or not all(r.get('qualified') is True for r in classes)):
        raise ValueError('Active class/CAR/utility calibration unqualified; early testing cannot substitute a fallback method')


def inspect(job):
    values, item, complete, meta, folder = context(job); spec = values[0]; run = t.run_root(spec, item)
    stages = {}
    for stage in ('base', 'evidence', 'joint'):
        selected = json.loads((run/'stages'/stage/'selected_development.json').read_text(encoding='utf8'))
        stages[stage] = selected
    return {'run_id': RUN, 'complete': True, 'stages': stages,
        'selected_joint_threshold': meta['threshold'],
        'qualified_transfer': complete['qualified_transfer'],
        'class_calibration': (meta.get('auxiliary') or {}).get('local_class'),
        'test_opened_by_inspection': False}


def numerical_check(values, item, folder):
    """Same label-blind panel, FP64 references and literal derivatives as the cohort."""
    import numpy as np
    import torch
    from bmrga.data.partition import TrainingRole
    from diverge_v2.data import role_loader
    from diverge_v2.auxiliary import move
    from diverge_v2.loss import unchanged_eval
    from diverge_v2.reference import numpy_problem, solve_reference, value_gradient
    from diverge_v2.phase_b_verification import independent_derivatives
    from diverge_v2.provenance import write_csv
    spec, cfg, base, variants, reg = values
    if (folder/'receipt.json').exists(): return receipt(folder, reg)
    roles, _ = data.roles(spec, cfg, base, processors=True); panel = roles['development']
    amount = spec['numerical_samples_per_geometry_model']
    indices = sorted(range(len(panel)), key=lambda i: (digest([2026, panel.rows[i]['id']]), panel.rows[i]['id']))[:amount]
    if len(indices) != amount: raise ValueError('Incomplete development numerical panel')
    subset = TrainingRole(panel, indices, 'numerical_development'); rows = []; arrays = {}
    with t.loaded(values, item, folder) as (model, runtime, device, meta):
        with unchanged_eval(model), torch.no_grad():
            for original in role_loader(subset, cfg, runtime, 2026, 0, views=['clean']):
                batch = move(original, device, runtime['training']['non_blocking_transfer'])
                output = model(**{k: batch[k] for k in ('input_ids', 'attention_mask', 'pixel_values')}, adapt=True)
                if not output['solver']['optimization_ran']: raise ValueError('PR geometry optimizer did not run')
                for i, identity in enumerate(original['id']):
                    index = len(rows); prefix = f'sample_{index}__'
                    for name, value in numpy_problem(output['problem'], i).items(): arrays[prefix+name] = np.asarray(value)
                    arrays[prefix+'native_delta'] = output['delta'][i].detach().cpu().double().numpy()
                    rows.append({'sample_index': index, 'id': identity})
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'frozen_problems.npz', **arrays)
        del output, batch
    del model
    checks = []
    with np.load(folder/'frozen_problems.npz', allow_pickle=False) as archive:
        for row in rows:
            prefix = f'sample_{row["sample_index"]}__'
            problem = {k.removeprefix(prefix): archive[k] for k in archive.files if k.startswith(prefix) and k != prefix+'native_delta'}
            for name in ('objective', 'classes'): problem[name] = problem[name].item()
            reference = solve_reference(problem, cfg['reference'])
            derivatives = independent_derivatives(problem, reference['delta'], cfg['phase_b']['verification'])
            native = value_gradient(problem, archive[prefix+'native_delta'].ravel())[0]
            gap = native-reference['objective']
            checks.append({**row, **{k: v for k, v in reference.items() if k != 'delta'}, **derivatives,
                'signed_native_reference_gap': gap,
                'negative_gap': bool(gap < -cfg['reference']['objective_relative_tolerance']*max(1., abs(reference['objective']))),
                'test_used': False})
    if len(checks) != amount: raise ValueError('Incomplete per-run numerical coverage')
    write_csv(folder/'references.csv', checks)
    proof = sealed({'registration_sha256': reg['sha256'], 'run_id': RUN,
        'bundle_metadata_sha256': meta['sha256'], 'cases': len(checks), 'required_cases': amount,
        'derivative_failures': sum(r['derivatives_qualified'] is not True for r in checks),
        'negative_objective_gaps': sum(r['negative_gap'] for r in checks),
        'unqualified_references_preserved': sum(r['qualified'] is not True for r in checks),
        'reference_settings': cfg['reference'], 'derivative_settings': cfg['phase_b']['verification'],
        'files': inventory(folder), 'test_used': False})
    write_immutable(folder/'receipt.json', proof)
    return proof


def numerical_gate(proof, spec, meta):
    if (proof['cases'] != spec['numerical_samples_per_geometry_model'] or proof['cases'] != proof['required_cases']
            or proof['bundle_metadata_sha256'] != meta['sha256'] or proof['derivative_failures']
            or proof['negative_objective_gaps']):
        raise ValueError('Same per-run numerical coverage/derivative/gap criteria are mandatory before early test')


def scope(values, complete, meta, numerical):
    return {'registration_sha256': values[-1]['sha256'], 'run_id': RUN,
        'completion_sha256': complete['sha256'], 'bundle_metadata_sha256': meta['sha256'],
        'helper_source': helper_source(), 'numerical_sha256': numerical['sha256'],
        'split': SPLIT, 'views': ['clean'], 'threshold': meta['threshold'],
        'threshold_source': 'frozen_development_selection', 'test_fitting': False,
        'models': 1, 'full_cohort_gate_unchanged': True, 'full_cohort_verification_substituted': False,
        'test_status': 'early_single_run_diagnostic', 'replicated_or_confirmatory_evidence': False,
        'new_recipe_selected_using_these_test_results_is_exploratory': True,
        'unqualified_references_preserved': numerical['unqualified_references_preserved']}


def prepare(job):
    values, item, complete, meta, folder = context(job); spec, cfg, base, variants, reg = values
    qualified(complete, meta)
    data.validate_prepared(spec, cfg, base, reg, images=True)
    numerical = numerical_check(values, item, folder/'numerics'); numerical_gate(numerical, spec, meta)
    request = sealed({'kind': 'single_completed_run_early_test', 'scope': scope(values, complete, meta, numerical),
                      'automatic_approval': False, 'official_test_opened': False})
    write_immutable(folder/'request.json', request)
    import yaml
    template = {'action': 'approve', 'specification': job['specification'], 'run_id': RUN,
        'request_sha256': request['sha256'], 'accept': False, 'researcher': 'luuvannhathao',
        'rationale': 'Approve one early PR seed-7 clean test_unseen diagnostic; no test fitting; this does not verify the 15-model cohort.'}
    target = folder/'approve.yaml'
    if not target.exists(): target.write_text(yaml.safe_dump(template, sort_keys=False), encoding='utf8')
    return {'run_id': RUN, 'request_sha256': request['sha256'], 'approval_yaml': str(target),
        'numerical_cases': numerical['cases'], 'unqualified_references_preserved': numerical['unqualified_references_preserved'],
        'test_opened': False}


def current_request(job):
    values, item, complete, meta, folder = context(job); qualified(complete, meta)
    numerical = receipt(folder/'numerics', values[-1]); numerical_gate(numerical, values[0], meta)
    request = read_sealed(folder/'request.json')
    if request['scope'] != scope(values, complete, meta, numerical):
        raise ValueError('Early-test request no longer matches the frozen run/source/numerics/threshold')
    return values, item, complete, meta, folder, request


def approve(job):
    values, item, complete, meta, folder, request = current_request(job)
    if (job['accept'] is not True or job['request_sha256'] != request['sha256']
            or any(not isinstance(job[k], str) or not job[k].strip() for k in ('researcher', 'rationale'))):
        raise ValueError('Explicit, named approval of this exact early-test scope is required')
    approval = sealed({'kind': request['kind'], 'request_sha256': request['sha256'],
        'accepted': True, 'researcher': job['researcher'], 'rationale': job['rationale']})
    write_immutable(folder/'approval.json', approval)
    return {'approval_sha256': approval['sha256'], 'run_id': RUN, 'test_opened': False}


def percent(value): return f'{100*value:.2f}'.replace('.', ',')+'%'


def evaluate(job):
    values, item, complete, meta, folder, request = current_request(job)
    spec, cfg, base, variants, reg = values
    # Guard before any official test dataset, processor or model construction.
    approval = read_sealed(folder/'approval.json')
    if approval['accepted'] is not True or approval['request_sha256'] != request['sha256']:
        raise ValueError('Current early-test approval required')
    target = folder/'evaluation'
    if (target/'receipt.json').exists():
        done = receipt(target, reg)
        if done['approval_sha256'] != approval['sha256']: raise ValueError('Saved early test approval differs')
        return read_sealed(target/'summary.json')
    data.validate_prepared(spec, cfg, base, reg, images=True)
    marker = folder/'test_access_started.json'
    if marker.exists():
        if read_sealed(marker)['approval_sha256'] != approval['sha256']: raise ValueError('Test access authorization changed')
    else:
        write_immutable(marker, sealed({'approval_sha256': approval['sha256'], 'request_sha256': request['sha256'],
            'started_utc': datetime.now(timezone.utc).isoformat(), 'run_id': RUN, 'split': SPLIT,
            'early_test_access_started': True, 'full_cohort_verification_substituted': False}))
    from bmrga.models.encoders import load_processors
    from diverge_v2.data import role_loader
    from diverge_v2.canonical import capture, state_hash
    from diverge_v2.metrics import score_records
    from diverge_v2.provenance import write_csv
    tokenizer, processor = load_processors(base)
    original = data.prepared_rows(base, SPLIT)
    role = data.MemeDataset(original, SPLIT, base, tokenizer, processor)
    started = time.perf_counter()
    with t.loaded(values, item, target) as (model, runtime, device, actual_meta):
        if actual_meta != meta: raise ValueError('Loaded early-test bundle identity changed')
        before = state_hash(model.state_dict())
        rows = capture(model, role_loader(role, cfg, runtime, 2026, 0, views=['clean']), runtime,
            device, adapt=True, role=SPLIT, threshold=meta['threshold'])
        expected = {r['id']: int(r['label']) for r in original}
        if (len(rows) != len(original) or {r['id'] for r in rows} != set(expected)
                or any(r['view'] != 'clean' or r['target'] != expected[r['id']] for r in rows)):
            raise ValueError('Early test sample/label/view coverage differs')
        if state_hash(model.state_dict()) != before: raise ValueError('Early test mutated the learned model')
    del model
    result = {}
    for name, scored in [('PR_adapted', rows), ('PR_base_same_checkpoint',
            [{**r, 'prob_0': r['base_prob_0'], 'prob_1': r['base_prob_1']} for r in rows])]:
        metrics = score_records(scored, spec['labels'], meta['threshold'], print_report=True, title='EARLY '+name)[0]
        result[name] = {'metrics': metrics, 'formatted': {'AUROC': percent(metrics['roc_auc']),
            'Macro-F1': percent(metrics['macro_f1']), 'Accuracy': percent(metrics['accuracy'])}}
    write_csv(target/'predictions.csv', rows)
    summary = sealed({'kind': 'early_single_run_test_results', 'run_id': RUN, 'split': SPLIT, 'view': 'clean',
        'samples': len(rows), 'scope': request['scope'], 'approval_sha256': approval['sha256'], 'readouts': result,
        'elapsed_seconds': time.perf_counter()-started, 'test_fitting': False,
        'original_cohort_controller_changed': False, 'full_cohort_verified': False,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'official_test_inference_executed': True})
    write_immutable(target/'summary.json', summary)
    write_immutable(target/'receipt.json', sealed({'registration_sha256': reg['sha256'],
        'approval_sha256': approval['sha256'], 'files': inventory(target)}))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = load_job(parser.parse_args(argv).yaml_file)
    print('DIVERGE first-run check | '+job['action']+' | '+RUN, flush=True)
    if job['action'] == 'inspect': result = inspect(job)
    else:
        spec = p.load(job['specification']); p.remote_only()
        try:
            with writer_lock(p.output(spec)):
                result = {'prepare': prepare, 'approve': approve, 'evaluate': evaluate}[job['action']](job)
        except RuntimeError as error:
            if str(error).startswith('Another writer owns cohort'):
                raise RuntimeError('Pause run_training with Ctrl+C after PR__seed_7 completes, freeing the cohort lock and GPU; completed runs remain resumable') from error
            raise
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
