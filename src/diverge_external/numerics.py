"""Fresh FP64 references on archived target-benchmark problems; original tolerances."""
import numpy as np
from scipy.special import softmax, logsumexp
import torch
from tools.diverge_core.common import sealed, write_json, read_sealed, file_hash
from diverge_v2.provenance import root_of, write_csv, read_csv
from . import protocol as p


def archive(cache, rows, cfg, folder, model):
    folder.mkdir(parents=True, exist_ok=True); arrays = {}; manifest = []
    for j, sample in enumerate(cache.problem_samples(rows, cfg['diagnostics']['reference_samples'])):
        prefix = f'problem_{j}__'
        for key, value in sample['problem'].items(): arrays[prefix+key] = np.asarray(value)
        arrays[prefix+'native'] = sample['native']
        manifest.append({'index': j, 'id': sample['row']['id'], 'view': sample['row']['view'],
            'kind': 'legacy' if sample['legacy'] else 'v2'})
    np.savez_compressed(folder/'frozen.npz', **arrays)
    result = sealed({'cases': manifest, 'archive_sha256': file_hash(folder/'frozen.npz'),
        'legacy_proximal': model.geometry.lam if model.legacy else None,
        'legacy_rank': model.geometry.rank if model.legacy else None,
        'label_blind_selection': True, 'fit_role': 'development', 'test_used': False})
    write_json(folder/'archive.json', result); return result


def legacy_value(p, w, lam, rank):
    w = np.asarray(w, dtype=float).ravel(); base = p['base']; delta = w-base
    j, target, baseline = p['jacobian'], p['target'], p['baseline']; mass = target.sum()
    if bool(p['independent']):
        scores = np.stack([baseline+j[:, :rank]@delta[:rank], baseline+j[:, rank:]@delta[rank:]])
        residual = softmax(scores, axis=-1)*mass-target
        value = -(target*(scores-logsumexp(scores, axis=-1, keepdims=True))).sum()
        gradient = np.concatenate([j[:, :rank].T@residual[0], j[:, rank:].T@residual[1]])
        hessian = np.zeros((len(w), len(w)))
        for m, sl in enumerate((slice(None, rank), slice(rank, None))):
            prob = softmax(scores[m]); jac = j[:, sl]
            hessian[sl, sl] = mass*jac.T@(np.diag(prob)-np.outer(prob, prob))@jac
    else:
        scores = baseline+j@delta; prob = softmax(scores)
        value = -(target*(scores-logsumexp(scores))).sum()
        gradient = j.T@(prob*mass-target)
        hessian = mass*j.T@(np.diag(prob)-np.outer(prob, prob))@j
    g, rhs, penalty = p['constraints'], p['rhs'], p['penalty']
    violation = np.maximum(rhs-g@w, 0.); power = int(p['preservation_power'])
    value += .5*lam*(delta@delta)+.5*(penalty*violation**power).sum()
    gradient += lam*delta-g.T@((power/2)*penalty*violation**(power-1))
    second = (power*(power-1)/2)*penalty*np.where(violation > 0, violation**max(0, power-2), 0.)
    hessian += lam*np.eye(len(w))+g.T@(second[:, None]*g)
    return float(value), gradient, hessian


def legacy_check(problem, native, cfg, *, lam, rank):
    from bmrga.utils.optimization import solve_discriminative_reference
    tensor = {k: torch.tensor(v[None], dtype=torch.float64) if isinstance(v, np.ndarray) and v.ndim else
              v.item() if isinstance(v, np.ndarray) else v for k, v in problem.items()}
    _, references = solve_discriminative_reference(tensor, lam, rank,
        max_iterations=cfg['reference']['max_iterations'], tolerance=cfg['reference']['gradient_tolerance'])
    record = references[0]; w = np.asarray(record.pop('weights_fp64'), dtype=float)
    value, gradient, hessian = legacy_value(problem, w, lam, rank)
    x = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    t = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in problem.items()
         if isinstance(v, np.ndarray) and v.dtype.kind not in 'OUS'}
    def literal(weights):
        delta = weights-t['base']; j = t['jacobian']
        scores = (torch.stack([t['baseline']+j[:, :rank]@delta[:rank], t['baseline']+j[:, rank:]@delta[rank:]])
                  if bool(problem['independent']) else t['baseline']+j@delta)
        task = -(t['target']*scores.log_softmax(-1)).sum()
        violation = torch.relu(t['rhs']-t['constraints']@weights)
        return task+.5*lam*delta.square().sum()+.5*(t['penalty']*violation.pow(int(problem['preservation_power']))).sum()
    auto_value = literal(x); auto_gradient = torch.autograd.grad(auto_value, x)[0].numpy()
    auto_hessian = torch.autograd.functional.hessian(literal, x.detach()).numpy()
    settings = cfg['phase_b']['verification']; step = settings['finite_difference_step']; basis = np.eye(len(w))
    finite = np.asarray([(legacy_value(problem, w+step*e, lam, rank)[0]-legacy_value(problem, w-step*e, lam, rank)[0])/(2*step) for e in basis])
    derivatives = (np.allclose(gradient, auto_gradient, atol=settings['gradient_atol'], rtol=settings['gradient_rtol'])
        and np.allclose(gradient, finite, atol=settings['gradient_atol'], rtol=settings['gradient_rtol'])
        and np.allclose(hessian, auto_hessian, atol=settings['hessian_atol'], rtol=settings['hessian_rtol'])
        and np.isclose(value, float(auto_value.detach()), atol=settings['gradient_atol'], rtol=settings['gradient_rtol']))
    residual = float(np.linalg.norm(w-np.clip(w-gradient, problem['lower'], problem['upper'])))
    box = float(max(np.max(problem['lower']-w), np.max(w-problem['upper']), 0.))
    qualified = residual <= cfg['reference']['qualification_tolerance'] and box <= cfg['reference']['box_tolerance']
    return {**record, 'objective': value, 'projected_residual': residual, 'box_violation': box,
        'qualified': bool(qualified), 'derivatives_qualified': bool(derivatives),
        'gradient_autograd_max_error': float(abs(gradient-auto_gradient).max()),
        'gradient_finite_difference_max_error': float(abs(gradient-finite).max()),
        'hessian_autograd_max_error': float(abs(hessian-auto_hessian).max()),
        'signed_native_reference_gap': legacy_value(problem, native, lam, rank)[0]-value}


def check_archive(folder, cfg):
    from diverge_v2.reference import solve_reference, value_gradient
    from diverge_v2.phase_b_verification import independent_derivatives
    info = read_sealed(folder/'archive.json')
    if file_hash(folder/'frozen.npz') != info['archive_sha256']: raise ValueError('Frozen external numerical problems changed')
    output = []
    with np.load(folder/'frozen.npz', allow_pickle=False) as data:
        for case in info['cases']:
            prefix = f'problem_{case["index"]}__'
            problem = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix) and k != prefix+'native'}
            for key in ('objective', 'classes', 'independent', 'preservation_power'):
                if key in problem and problem[key].ndim == 0: problem[key] = problem[key].item()
            native = data[prefix+'native']
            if case['kind'] == 'legacy':
                checked = legacy_check(problem, native, cfg, lam=info['legacy_proximal'], rank=info['legacy_rank'])
            else:
                ref = solve_reference(problem, cfg['reference']); deriv = independent_derivatives(problem, ref['delta'], cfg['phase_b']['verification'])
                checked = {k: v for k, v in ref.items() if k != 'delta'}
                checked.update(**deriv, signed_native_reference_gap=value_gradient(problem, native.ravel())[0]-ref['objective'])
            output.append({**case, **checked, 'default_10_steps_need_not_converge': True})
    if not output: raise ValueError('Current external iterative-reference coverage is empty')
    return output


def verify(path):
    values = p.registered(path); spec, cfg, base, doc, reg = values
    from bmrga.utils.runtime import progress
    from .training import verify_training
    training = verify_training(path); root = root_of(cfg); parent = p.receipt(root/'development', reg)
    target = root/'numerical'
    if (target/'receipt.json').exists(): return p.receipt(target, reg)
    roles = read_sealed(root/'data_roles.json')
    expected_cases = min(cfg['diagnostics']['reference_samples'], 2*len(roles['roles']['development']))
    summaries = []
    for item in progress(reg['runs'], base, desc='MM-Health FP64 references and derivatives', unit='model'):
        folder = root/'development'/item['run_id']/'numerics'
        iterative = item['variant']['kind'] in ('geometry', 'legacy_independent')
        if iterative:
            records = check_archive(folder, cfg)
            if len(records) != expected_cases: raise ValueError('Iterative reference sampling coverage differs from the locked label-blind budget')
            write_csv(target/item['run_id']/'references.csv', records)
            row = {'run_id': item['run_id'], 'cases': len(records),
                'qualified_references': sum(r['qualified'] for r in records),
                'derivative_failures': sum(not r['derivatives_qualified'] for r in records)}
            row['status'] = 'passed' if row['cases'] == row['qualified_references'] and not row['derivative_failures'] else 'unqualified_cases_preserved'
        else: row = {'run_id': item['run_id'], 'cases': 0, 'qualified_references': 0, 'derivative_failures': 0, 'status': 'not_applicable_no_iterative_solver'}
        summaries.append(row)
    write_csv(target/'summary.csv', summaries)
    return p.save_receipt(target, reg, development_receipt_sha256=parent['sha256'], training_verification_sha256=training['sha256'],
        iterative_models=sum(r['cases'] > 0 for r in summaries), cases=sum(r['cases'] for r in summaries),
        qualified_references=sum(r['qualified_references'] for r in summaries), derivative_failures=sum(r['derivative_failures'] for r in summaries),
        status='passed' if all(r['status'] in ('passed', 'not_applicable_no_iterative_solver') for r in summaries) else 'unqualified_cases_preserved',
        acceptance_criteria_weakened=False, test_used=False)
