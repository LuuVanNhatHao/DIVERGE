"""Development-bound numerical checks, then separately approved native test scoring."""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import torch

from bmrga.utils.runtime import progress
from diverge_v2.auxiliary import move
from diverge_v2.canonical import capture, state_hash
from diverge_v2.data import role_loader
from diverge_v2.loss import unchanged_eval
from diverge_v2.reference import numpy_problem, solve_reference, value_gradient
from diverge_v2.phase_b_verification import independent_derivatives
from diverge_v2.provenance import (sealed, read_sealed, file_hash, write_csv,
    write_immutable, verify_files, digest)
from diverge_pts1.data import input_panel
from . import protocol as p
from . import data
from .training import loaded, run_root, verify_training


def receipt(folder, reg):
    record = read_sealed(folder/'receipt.json')
    if record['registration_sha256'] != reg['sha256']:
        raise ValueError('Output belongs to another external registry')
    verify_files(folder, record['files'])
    return record


def inventory(folder, *, exclude=('receipt.json',)):
    return {f.relative_to(folder).as_posix(): file_hash(f) for f in sorted(folder.rglob('*'))
            if f.is_file() and f.suffix in ('.json', '.csv', '.npz') and f.relative_to(folder).as_posix() not in exclude
            and 'runtime' not in f.relative_to(folder).parts}


def numerics(path):
    values = p.registered(path); spec, cfg, base, variants, reg = values; root = p.output(spec)
    verify_training(path)
    folder = root/'numerics'
    if (folder/'receipt.json').exists(): return receipt(folder, reg)
    roles, allocation = data.roles(spec, cfg, base, processors=True)
    panel = roles['development']; amount = spec['numerical_samples_per_geometry_model']
    indices = sorted(range(len(panel)), key=lambda i: (digest([2026, panel.rows[i]['id']]), panel.rows[i]['id']))[:amount]
    if len(indices) != amount: raise ValueError('Insufficient declared development numerical panel')
    from bmrga.data.partition import TrainingRole
    subset = TrainingRole(panel, indices, 'numerical_development'); all_rows = []
    for item in progress([r for r in reg['runs'] if r['arm'] != 'EVIDENCE_ONLY'], base,
                         desc='External frozen FP64 and derivatives', unit='model'):
        target = folder/item['run_id']
        if (target/'receipt.json').exists():
            proof = receipt(target, reg); all_rows.extend(proof['references']); continue
        with loaded(values, item, target) as (model, runtime, device, meta):
            arrays = {}; rows = []; sample = 0
            with unchanged_eval(model), torch.no_grad():
                loader = role_loader(subset, cfg, runtime, 2026, 0, views=['clean'])
                for original in loader:
                    batch = move(original, device, runtime['training']['non_blocking_transfer'])
                    output = model(**{k: batch[k] for k in ('input_ids', 'attention_mask', 'pixel_values')}, adapt=True)
                    if not output['solver']['optimization_ran']:
                        raise ValueError('Declared geometry model did not execute its optimizer')
                    for i, identity in enumerate(original['id']):
                        problem = numpy_problem(output['problem'], i)
                        prefix = f'sample_{sample}__'
                        for key, value in problem.items(): arrays[prefix+key] = np.asarray(value)
                        arrays[prefix+'native_delta'] = output['delta'][i].detach().cpu().double().numpy()
                        rows.append({'sample_index': sample, 'id': identity, 'view': 'clean'})
                        sample += 1
            target.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target/'frozen_problems.npz', **arrays)
            del output, batch
        del model
        # Derivatives need autograd; do not execute them under the inference no_grad context.
        checks = []
        with np.load(target/'frozen_problems.npz', allow_pickle=False) as archive:
            for row in rows:
                prefix = f'sample_{row["sample_index"]}__'
                problem = {k.removeprefix(prefix): archive[k] for k in archive.files
                           if k.startswith(prefix) and k != prefix+'native_delta'}
                for name in ('objective', 'classes'): problem[name] = problem[name].item()
                ref = solve_reference(problem, cfg['reference'])
                derivative = independent_derivatives(problem, ref['delta'], cfg['phase_b']['verification'])
                native = value_gradient(problem, archive[prefix+'native_delta'].ravel())[0]
                gap = native-ref['objective']
                negative = gap < -cfg['reference']['objective_relative_tolerance']*max(1., abs(ref['objective']))
                checks.append({'run_id': item['run_id'], **row, **{k: v for k, v in ref.items() if k != 'delta'},
                    **derivative, 'signed_native_reference_gap': gap, 'negative_gap': bool(negative),
                    'default_unrolled_solver_is_approximate': True, 'official_test_used': False})
        write_csv(target/'references.csv', checks)
        proof = sealed({'registration_sha256': reg['sha256'], 'bundle_metadata_sha256': meta['sha256'],
            'references': checks, 'files': inventory(target)})
        write_immutable(target/'receipt.json', proof); all_rows.extend(checks)
    expected = 2*len(p.SEEDS)*amount
    if len(all_rows) != expected: raise ValueError('Numerical reference coverage is incomplete')
    failures = sum(r['derivatives_qualified'] is not True for r in all_rows)
    unqualified = sum(r['qualified'] is not True for r in all_rows)
    negative = sum(r['negative_gap'] for r in all_rows)
    write_csv(folder/'references.csv', all_rows)
    result = sealed({'registration_sha256': reg['sha256'], 'cases': len(all_rows),
        'required_cases': expected, 'derivative_failures': failures,
        'unqualified_references_preserved': unqualified, 'negative_objective_gaps': negative,
        'all_references_qualified': unqualified == 0, 'settings': cfg['reference'],
        'derivative_settings': cfg['phase_b']['verification'], 'files': inventory(folder),
        'test_selection_used': False})
    write_immutable(folder/'receipt.json', result)
    if failures or negative: raise ValueError('Numerical derivative/gap failures block test authorization')
    return result


def prepare_evaluation(path):
    values = p.registered(path); spec, reg = values[0], values[-1]
    trained = verify_training(path); numerical = receipt(p.output(spec)/'numerics', reg)
    if numerical['cases'] != numerical['required_cases'] or numerical['derivative_failures'] or numerical['negative_objective_gaps']:
        raise ValueError('Complete numerical coverage, literal derivative checks and objective-gap checks are mandatory')
    request = p.request(path, reg, 'evaluation', {'training_verification_sha256': trained['sha256'],
        'numerical_verification_sha256': numerical['sha256'], 'test_splits': spec['test_splits'],
        'view': ['clean', 'stress'], 'primary_view': 'clean', 'primary_metric': spec['primary_metric'],
        'threshold_fitting': 'development_only', 'test_fitting': False,
        'label_status': spec['label_status'], 'official_gold_provenance_verified': False,
        'confirmatory_or_geometry_specific_superiority_claim_authorized': False,
        'unqualified_references_preserved': numerical['unqualified_references_preserved'],
        'native_external_test_inference_authorized': True})
    return {'training_models_verified': 15, 'evaluation_request_sha256': request['sha256'],
        'approval_yaml': str(p.output(spec)/'approve_evaluation.yaml'),
        'unqualified_references_preserved': numerical['unqualified_references_preserved'],
        'official_test_opened': False}


def require_test(values):
    spec, reg = values[0], values[-1]
    req, approval = p.require_approval(spec, reg, 'evaluation')
    trained = read_sealed(p.output(spec)/'training_verification.json')
    numerical = receipt(p.output(spec)/'numerics', reg)
    if (req['scope']['training_verification_sha256'] != trained['sha256']
            or req['scope']['numerical_verification_sha256'] != numerical['sha256']
            or numerical['derivative_failures'] or numerical['negative_objective_gaps']
            or numerical['cases'] != numerical['required_cases']):
        raise ValueError('Test approval predates current training/numerical qualification')
    return approval


def evaluate(path):
    values = p.registered(path); spec, cfg, base, variants, reg = values; root = p.output(spec)
    authorization = require_test(values)  # Before constructing any test dataset, processor or model.
    verify_training(path)
    data.validate_prepared(spec, cfg, base, reg, images=True)
    folder = root/'evaluation'
    if (folder/'receipt.json').exists():
        done = receipt(folder, reg)
        if done['approval_sha256'] != authorization['sha256']: raise ValueError('Saved test authorization differs')
        return done
    from bmrga.models.encoders import load_processors
    tokenizer, processor = load_processors(base)
    proofs = {}
    for split in spec['test_splits']:
        rows = data.prepared_rows(base, split)
        if spec['dataset'] == 'mami': rows = data.mami_gold(Path(base['data']['root']), rows, labels=True)
        role = data.MemeDataset(rows, split, base, tokenizer, processor)
        for item in progress(reg['runs'], base, desc=spec['dataset']+' '+split+' native evaluation', unit='model'):
            target = folder/split/item['run_id']
            if (target/'receipt.json').exists():
                done = receipt(target, reg)
                if done['approval_sha256'] != authorization['sha256']: raise ValueError('Partial test authorization differs')
                proofs[split+'/'+item['run_id']] = done['sha256']; continue
            with loaded(values, item, target) as (model, runtime, device, meta):
                before = state_hash(model.state_dict())
                predictions = capture(model, role_loader(role, cfg, runtime, 2026, 0, views=['clean', 'stress']),
                    runtime, device, adapt=True, role=split, threshold=meta['threshold'])
                panel = sealed({'role': split, 'input_panel_sha256': input_panel(predictions), 'observations': len(predictions)})
                write_immutable(folder/split/'panel.json', panel)
                reference = run_root(spec, {'run_id': f'PR__seed_{item["seed"]}'})
                shared = read_sealed(reference/'evaluation_bundle.json')['threshold']
                if state_hash(model.state_dict()) != before: raise ValueError('Test inference changed learned parameters/buffers')
                write_csv(target/'predictions.csv', predictions)
                metadata = sealed({'registration_sha256': reg['sha256'],
                    'run_id': item['run_id'], 'bundle_metadata_sha256': meta['sha256'],
                    'own_development_threshold': meta['threshold'], 'shared_PR_threshold': shared,
                    'fixed_05': .5, 'test_fitting': False, 'panel_sha256': panel['sha256']})
                write_immutable(target/'thresholds.json', metadata)
            del model
            done = sealed({'registration_sha256': reg['sha256'], 'approval_sha256': authorization['sha256'],
                'files': inventory(target), 'test_fitting': False})
            write_immutable(target/'receipt.json', done); proofs[split+'/'+item['run_id']] = done['sha256']
    done = sealed({'registration_sha256': reg['sha256'], 'approval_sha256': authorization['sha256'],
        'models': 15, 'split_model_receipts': proofs, 'files': inventory(folder), 'test_fitting': False,
        'official_test_inference_executed': True})
    write_immutable(folder/'receipt.json', done)
    return done
