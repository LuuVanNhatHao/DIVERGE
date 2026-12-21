"""Original FP64 references and literal derivatives, before each seed's test access."""
from __future__ import annotations

import numpy as np
import torch

from diverge.datasets.partition import TrainingRole
from diverge.execution import progress
from diverge.core.auxiliary import move
from diverge.core.loss import unchanged_eval
from diverge.core.reference import numpy_problem, solve_reference, value_gradient
from diverge.core.verification import independent_derivatives
from diverge.core.provenance import write_csv
from diverge.core.spectrum import task_spectrum
from diverge.records import digest
from diverge import data, training
from diverge.artifacts import receipt, save_receipt
from diverge.model import evaluate_encoded, primary_policies


def required_policies():
    principal = primary_policies()
    result = {'PR': {'anchor_native': principal['pr'], 'affine_common': principal['affine'],
                    'fixed_common': principal['fixed']},
        'PR_TEXT': {}, 'AFFINE': {'native': {'readout': 'native'}},
        'EVIDENCE_ONLY': {'geometry_plugin': principal['pr']}}
    for arm in ('PR', 'PR_TEXT'):
        for recipient in ('text', 'vision', 'both'):
            result[arm]['recipient_'+recipient] = {'readout': 'geometry', 'objective': 'anchor',
                'recipient': recipient, 'transfer': 'none', 'steps': 10}
    return result


def check_seed(spec, reg, dataset, cfg, base, roles, seed, folder, *, policies=None):
    if (folder/'receipt.json').exists():
        return receipt(folder, reg)
    panel = roles['development']; amount = spec['execution']['numerical_samples']
    indices = sorted(range(len(panel)), key=lambda i: digest([spec['panel_seed'], panel.rows[i]['id']]))[:amount]
    if len(indices) != amount:
        raise ValueError('Insufficient label-blind development numerical coverage')
    subset = TrainingRole(panel, indices, 'numerical_development')
    policies = required_policies() if policies is None else policies
    all_rows = []; spectra = []; required = sum(map(len, policies.values()))*amount
    for arm, variants in policies.items():
        target = folder/arm
        if (target/'receipt.json').exists():
            proof = receipt(target, reg)
            all_rows.extend(proof['references']); spectra.extend(proof['spectra']); continue
        frozen = []
        with training.loaded(spec, reg, dataset, cfg, base, seed, arm, target) as (model, runtime, device, meta):
            with unchanged_eval(model), torch.no_grad():
                for original in data.shift_loader(subset, spec, runtime, 'clean'):
                    batch = move(original, device, runtime['training']['non_blocking_transfer'])
                    encoded = model.encode_modalities(**{k: batch[k] for k in ('input_ids', 'attention_mask', 'pixel_values')})
                    for name, policy in variants.items():
                        output = evaluate_encoded(model, encoded, policy)
                        for i, identity in enumerate(original['id']):
                            frozen.append((identity, name, policy, numpy_problem(output['problem'], i),
                                output['delta'][i].detach().double().cpu().numpy()))
        del model
        arrays = {}; records = []; ranks = []
        for index, (identity, name, policy, problem, native) in enumerate(progress(frozen, base,
                desc='mechanistic study FP64 '+arm, unit='problem')):
            for key, value in problem.items():
                arrays[f'problem_{index}__'+key] = np.asarray(value)
            arrays[f'problem_{index}__native_delta'] = native
            reference = solve_reference(problem, cfg['reference'])
            derivatives = independent_derivatives(problem, reference['delta'], cfg['checks']['verification'])
            gap = value_gradient(problem, native.ravel())[0]-reference['objective']
            negative = gap < -cfg['reference']['objective_relative_tolerance']*max(1., abs(reference['objective']))
            records.append({'arm': arm, 'id': identity, 'policy': name, 'index': index,
                **{k: v for k, v in reference.items() if k != 'delta'}, **derivatives,
                'signed_native_reference_gap': float(gap), 'negative_gap': bool(negative),
                'default_unrolled_solver_is_approximate': True, 'test_used': False})
            for modality in (0, 1):
                ranks.append({'arm': arm, 'id': identity, 'policy': name,
                    **task_spectrum(problem, native, modality, cfg['checks']['spectrum_tolerance'])})
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target/'frozen_problems.npz', **arrays)
        write_csv(target/'references.csv', records); write_csv(target/'task_spectra_fp64.csv', ranks)
        proof = save_receipt(target, reg, bundle_metadata_sha256=meta['sha256'],
            policies=variants, references=records, spectra=ranks,
            reference_settings=cfg['reference'], derivative_settings=cfg['checks']['verification'])
        all_rows.extend(records); spectra.extend(ranks)
    if len(all_rows) != required:
        raise ValueError('Incomplete mechanistic study per-policy reference coverage')
    failures = sum(not r['derivatives_qualified'] for r in all_rows)
    negative = sum(r['negative_gap'] for r in all_rows)
    bad_rank = sum(r['rank_bound_violated'] for r in spectra)
    unqualified = sum(not r['qualified'] for r in all_rows)
    write_csv(folder/'references.csv', all_rows); write_csv(folder/'task_spectra_fp64.csv', spectra)
    result = save_receipt(folder, reg, cases=required, required_cases=required,
        derivative_failures=failures, negative_objective_gaps=negative, rank_bound_failures=bad_rank,
        unqualified_references_preserved=unqualified, all_references_qualified=unqualified == 0,
        acceptance_criteria_weakened=False, test_used=False)
    if failures or negative or bad_rank:
        raise ValueError('mechanistic study derivative/objective-gap/rank failures block test inference; see references.csv')
    return result
