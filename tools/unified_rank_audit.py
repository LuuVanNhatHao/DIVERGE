"""FP64 audit of initial rank, transverse gradients and box-constrained solves."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from diverge.core.geometry import objective_gradient, project, solve
from diverge.rank_geometry import restrict_to_axis, spectrum
from diverge.records import digest, write_immutable, sealed


def torch_problem(problem):
    value = {key: torch.as_tensor(item, dtype=torch.float64).unsqueeze(0)
             for key, item in problem.items() if isinstance(item, np.ndarray)}
    return {**value, 'classes': problem['classes'], 'objective': problem['objective'], 'exact_target_mass': True}


def check_transfer_references(cases, cfg, amount):
    from diverge.core.reference import solve_reference, value_gradient
    from diverge.core.verification import independent_derivatives

    if len(cases) != 2*amount or {item[1] for item in cases} != {'fixed','none'}:
        raise ValueError('The declared fixed/no-transfer numerical cases are incomplete')
    results = []
    for identity, name, problem, native in cases:
        reference = solve_reference(problem,cfg['reference'])
        derivatives = independent_derivatives(problem,reference['delta'],cfg['checks']['verification'])
        gap = value_gradient(problem,native.ravel())[0]-reference['objective']
        negative = gap < -cfg['reference']['objective_relative_tolerance']*max(1.,abs(reference['objective']))
        results.append({'id': identity,'arm': name, 'signed_native_reference_gap': gap,'negative_gap': negative,
                        **derivatives,**{key:value for key,value in reference.items() if key != 'delta'}})
    return results


def snapshot(problem, delta, axis, tolerance, eta, box_tolerance):
    free = problem['lower'][0, 1] < problem['upper'][0, 1]
    j = problem['j'][0, 1] * free
    a = problem['a0'][0, 1] + problem['j'][0, 1] @ delta[0, 1]
    probability = a.softmax(-1)
    centered = j - (probability[:, None]*j).sum(0)
    factor = probability.sqrt()[:, None]*centered
    mass = problem['targets'][0, 1].sum()
    hessian = problem['omega'][0, 1]*mass*(factor.T @ factor)
    eigenvalues = torch.linalg.eigvalsh(hessian)
    cutoff = max(tolerance, tolerance*float(eigenvalues.abs().amax()))
    objective, gradient, _ = objective_gradient(problem, delta)
    g = gradient[0, 1]*free
    u = axis[0, 1]
    orthogonal = g-u*torch.dot(u, g)
    step = project(delta-eta*gradient, problem)-delta
    step_v = step[0, 1]
    transverse_step = step_v-u*torch.dot(u, step_v)
    displacement = delta[0, 1]-u*torch.dot(u, delta[0, 1])
    active = free & ((delta[0, 1]-problem['lower'][0, 1]).abs() <= box_tolerance)
    active |= free & ((delta[0, 1]-problem['upper'][0, 1]).abs() <= box_tolerance)
    residual = step.flatten().norm()/eta
    scaled = residual/max(1., float(delta.norm()))
    return {'task_rank': int((eigenvalues > cutoff).sum()), 'rank_cutoff': cutoff,
        'task_eigenvalues': eigenvalues.tolist(), 'free_coordinates': int(free.sum()),
        'active_box_coordinates': int(active.sum()), 'orthogonal_gradient_l2': float(orthogonal.norm()),
        'relative_orthogonal_gradient': float(orthogonal.norm()/g.norm().clamp_min(1e-30)),
        'orthogonal_projected_step_l2': float(transverse_step.norm()),
        'orthogonal_displacement_l2': float(displacement.norm()), 'scaled_projected_residual': float(scaled),
        'objective': float(objective[0]), 'coupling_gamma': float(problem['gamma'][0]),
        'box_violation': float(torch.maximum(problem['lower']-delta, delta-problem['upper']).clamp_min(0).amax())}


def audit_case(problem, native_full, native_rank1, cfg):
    p = torch_problem(problem)
    tolerance = cfg['checks']['spectrum_tolerance']
    axes, initial = spectrum(p, tolerance)
    reduced = restrict_to_axis(p, axes)
    steps = cfg['solver']['steps']
    full, _ = solve(p, cfg['solver'], steps=steps)
    line, _ = solve(reduced, cfg['solver'], steps=steps)
    line = line*axes
    stages = []
    for count in sorted({0, steps//2, steps}):
        update = solve(p, cfg['solver'], steps=count)[0]
        stages.append({'solver_iteration': count, **snapshot(p, update, axes, tolerance,
            cfg['reference']['residual_eta'], cfg['reference']['box_tolerance'])})
    production_full = torch.as_tensor(native_full, dtype=torch.float64).unsqueeze(0)
    production_line = torch.as_tensor(native_rank1, dtype=torch.float64).unsqueeze(0)
    if production_line.shape[-1] == 1:
        production_line = production_line*axes
    if production_line.shape != full.shape:
        raise ValueError('The restricted solver endpoint has an incompatible metric dimension')
    production = snapshot(p, production_full, axes, tolerance, cfg['reference']['residual_eta'],
                          cfg['reference']['box_tolerance'])
    production_restricted = snapshot(p, production_line, axes, tolerance, cfg['reference']['residual_eta'],
                                     cfg['reference']['box_tolerance'])

    def logits(delta):
        anchor = p['a0']+torch.einsum('bmar,bmr->bma', p['j'], delta)
        return cfg['geometry']['temperature']*anchor.reshape(1, 2, p['classes'], -1).logsumexp(-1).sum(1)

    return {'initial_rank': initial[0]['rank'], 'initial_rank_group': initial[0]['rank_group'],
        'full_rank1_update_l2_fp64': float((full-line).norm()),
        'full_rank1_logit_linf_fp64': float((logits(full)-logits(line)).abs().amax()),
        'production_full_vs_fp64_update_l2': float((production_full-full).norm()),
        'production_rank1_vs_fp64_update_l2': float((production_line-line).norm()),
        'production_full_scaled_projected_residual': production['scaled_projected_residual'],
        'production_rank1_full_space_scaled_residual': production_restricted['scaled_projected_residual'],
        'registered_solver_tolerance': cfg['solver']['tolerance'],
        'registered_reference_tolerance': cfg['reference']['qualification_tolerance'],
        'full_rank1_objective_difference_fp64': float(objective_gradient(p, full)[0][0]
                                                      -objective_gradient(p, line)[0][0]),
        'points': stages,
        'rank1_endpoint': snapshot(p, line, axes, tolerance, cfg['reference']['residual_eta'],
                                  cfg['reference']['box_tolerance'])}


def audit_cases(cases, cfg, precision):
    grouped = {}
    for identity, arm, problem, native in cases:
        key = identity, arm
        if key in grouped:
            raise ValueError('Duplicate frozen numerical problem')
        grouped[key] = problem, native
    rows = []
    for (identity, arm), (problem, native) in grouped.items():
        if arm != 'full':
            continue
        line = grouped[identity, 'rank1'][1]
        audit = audit_case(problem, native, line, cfg)
        for point in audit.pop('points'):
            rows.append({'id': identity, 'production_precision': precision,
                **{k: v for k, v in audit.items() if k != 'rank1_endpoint'}, **point,
                'rank1_endpoint': audit['rank1_endpoint']})
    return rows


def save_cases(folder, cases):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays, metadata = {}, []
    for index, (identity, arm, problem, native) in enumerate(cases):
        prefix = f'case_{index}'
        for key, value in problem.items():
            if isinstance(value, np.ndarray):
                arrays[f'{prefix}_{key}'] = value
        arrays[f'{prefix}_native'] = native
        metadata.append({'id': identity, 'arm': arm, 'prefix': prefix,
                         'objective': problem['objective'], 'classes': problem['classes']})
    target = folder/'frozen_problems.npz'
    temporary = None
    try:
        with NamedTemporaryFile(dir=folder, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        if target.exists():
            with np.load(target, allow_pickle=False) as old:
                if set(old.files) != set(arrays) or any(not np.array_equal(old[key], value) for key,value in arrays.items()):
                    raise ValueError('Frozen numerical archive differs from its checkpoint replay')
        else:
            os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    write_immutable(folder/'frozen_problems.json', sealed({'cases': metadata,
        'problem_identity_sha256': digest(metadata), 'target_mass_policy': 'literal_archived_targets'}))
