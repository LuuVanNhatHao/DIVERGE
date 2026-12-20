"""Inference interventions around unchanged V2 kernels; training recipe never mutates."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn

from diverge_direction.model import RecipientModel
from diverge_v2.geometry import make_problem, objective_gradient, project, projected_residual, solve

Model = RecipientModel


def policy_id(policy):
    from tools.diverge_core.common import digest
    return digest(policy)


def common_state(state):
    """Explicit warmup transplant scope; retain each child's genuine recipe/control."""
    return {k: v for k, v in state.items() if k != '_direction_recipe' and not k.startswith('control.')}


def transplant_warmup(model, parent_state):
    from diverge_v2.canonical import state_hash
    native = model.state_dict()
    shared = common_state(parent_state)
    expected = common_state(native)
    if shared.keys() != expected.keys() or any(shared[k].shape != expected[k].shape for k in shared):
        raise ValueError('Warmup state is incompatible with the declared joint branch')
    native.update(shared)
    # Never rewrite the immutable _direction_recipe to bypass a checkpoint guard.
    model.load_state_dict(native, strict=True)
    if state_hash(common_state(model.state_dict())) != state_hash(shared):
        raise ValueError('Common warmup parameters/buffers did not transplant exactly')
    return state_hash(shared)


def donor_message(output, donor_probability, gate):
    """Change the outgoing donor distribution only; base/local recipient evidence stays fixed."""
    evidence = output['evidence']
    if donor_probability.shape != evidence['p'].shape or gate.shape != evidence['gate'].shape:
        raise ValueError('Donor message/gate coverage differs from the paired recipient batch')
    if (not torch.isfinite(donor_probability).all() or (donor_probability < 0).any()
            or not torch.allclose(donor_probability.sum(-1), torch.ones_like(gate), atol=1e-6)
            or not torch.isfinite(gate).all() or (gate < 0).any() or (gate > 1).any()):
        raise ValueError('Donor messages must be normalized probabilities with gates in [0,1]')
    q = (1-gate[..., None])*evidence['p']+gate[..., None]*donor_probability.flip(1)
    changed = {**evidence, 'q': q, 'targets': (q[..., None]*evidence['h']).flatten(2), 'gate': gate}
    return {**output, 'evidence': changed}


def remake_problem(model, output, objective):
    return make_problem(output['coefficients'], output['evidence']['targets'],
        output['present'].to(output['base_logits'].dtype)*model.cfg['geometry']['omega'],
        output['proximal'], output['radius'], output['gamma'], objective=objective,
        normalization_floor=model.cfg['geometry']['coupling_normalization_floor'],
        exact_target_mass=model.cfg['phase_b']['literal_target_mass'])


def geometry_output(model, output, problem, delta, state=None):
    logits = (torch.stack(model.geometry.readout(output['coefficients'], delta), 1)
              *output['present'][..., None]).sum(1)
    value, gradient, terms = objective_gradient(problem, delta)
    violation = torch.maximum((problem['lower']-delta).clamp_min(0).flatten(1).amax(-1),
                              (delta-problem['upper']).clamp_min(0).flatten(1).amax(-1))
    solver = {**(state or output['solver']), 'objective': value, 'gradient_norm': gradient.flatten(1).norm(dim=-1),
        'residual': projected_residual(problem, delta, model.cfg['solver']['residual_eta']),
        'hard_violation': violation, **terms}
    return {**output, 'problem': problem, 'logits': logits, 'delta': delta,
        'weights': problem['base']+delta, 'solver': solver, 'geometry_explains_logits': True}


def amplitude(model, output, alpha):
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('V2.5 primary amplitude must be finite and in [0,1]')
    if alpha == 1:
        return output
    if output['geometry_explains_logits']:
        delta = output['delta']*alpha
        projected = project(delta, output['problem'])
        if not torch.equal(delta, projected):
            raise ValueError('Amplitude scaling unexpectedly left the original trust box')
        return geometry_output(model, output, output['problem'], delta)
    return {**output, 'logits': output['base_logits']+alpha*(output['logits']-output['base_logits']),
        'amplitude_scope': 'post_geometry_score_space_only'}


def evaluate_encoded(model, encoded, policy, *, head=None, donor=None):
    """All options are explicit inference interventions, never edits of model.variant."""
    kind = policy.get('readout', 'native')
    if kind == 'native':
        return amplitude(model, model.classify_embeddings(encoded, adapt=True, control_scale=[1., 1.]),
                         policy.get('alpha', 1.))
    transfer = policy.get('transfer', model.variant['transfer'])
    recipient = policy.get('recipient', model.variant['recipient'])
    output = model.classify_embeddings(encoded, adapt=False, recipient_override=recipient,
        transfer_override=transfer, coupling_override='none', control_scale=[1., 1.])
    if kind in ('base', 'evidence', 'unimodal_text', 'unimodal_vision'):
        if kind == 'evidence':
            logits = (output['evidence']['calibrated_class_logits']*output['present'][..., None]).sum(1)
        elif kind.startswith('unimodal_'):
            m = 0 if kind.endswith('text') else 1
            logits = output['evidence']['calibrated_class_logits'][:, m]
        else:
            logits = output['base_logits']
        return {**output, 'logits': logits, 'geometry_explains_logits': kind == 'base'}
    mode = policy.get('donor_mode', 'native')
    if mode != 'native':
        if mode == 'uniform_message':
            message = torch.full_like(output['evidence']['p'], 1/model.classes)
        elif mode in ('shuffle_fixed_gate', 'shuffle_recompute_gate'):
            if donor is None:
                raise ValueError('A full-panel label-blind donor derangement is required')
            message = donor['p']
        else:
            raise ValueError('Unknown donor-only intervention')
        if mode == 'shuffle_recompute_gate':
            output = model.classify_embeddings(encoded, adapt=False, recipient_override=recipient,
                transfer_override=transfer, coupling_override='none', donor_context=donor,
                control_scale=[1., 1.])
        else:
            output = donor_message(output, message, output['evidence']['gate'])
    if kind == 'geometry':
        problem = remake_problem(model, output, policy.get('objective', 'anchor'))
        steps = policy.get('steps', model.cfg['solver']['steps'])
        delta, state = solve(problem, model.cfg['solver'], steps=steps)
        state = {**state, 'optimization_ran': steps > 0}
        return amplitude(model, geometry_output(model, output, problem, delta, state), policy.get('alpha', 1.))
    if kind not in ('common_scalar', 'common_gate') or head is None:
        raise ValueError('Unknown readout or missing trained common-snapshot control head')
    features = model.control_features(output['local'], output['evidence']).detach()
    correction = head(features)
    if kind == 'common_scalar':
        logits = output['base_logits']+torch.cat((-correction, correction), -1)*.5
        result = {**output, 'logits': logits, 'geometry_explains_logits': False}
    else:
        raw = torch.tanh(correction.reshape_as(output['delta']))*output['radius'][..., None]
        problem = remake_problem(model, output, 'anchor')
        result = geometry_output(model, output, problem, project(raw, problem))
        result['solver'] = {**result['solver'], 'optimization_ran': False, 'steps': 0}
    return amplitude(model, result, policy.get('alpha', 1.))


def make_head(features, outputs, hidden):
    return nn.Sequential(nn.Linear(features, hidden), nn.GELU(), nn.Linear(hidden, outputs))


def primary_policies():
    return {'pr': {'readout': 'geometry', 'objective': 'anchor', 'recipient': 'vision', 'transfer': 'directed', 'steps': 10},
        'affine': {'readout': 'geometry', 'objective': 'affine_class', 'recipient': 'vision', 'transfer': 'directed', 'steps': 10},
        'scalar': {'readout': 'common_scalar', 'recipient': 'vision', 'transfer': 'directed'},
        'gate': {'readout': 'common_gate', 'recipient': 'vision', 'transfer': 'directed'},
        'fixed': {'readout': 'geometry', 'objective': 'anchor', 'recipient': 'vision', 'transfer': 'fixed', 'steps': 10}}


def intervention_policies(spec, arm):
    policies = {'native': {'readout': 'native'}, 'base': {'readout': 'base'},
        'evidence': {'readout': 'evidence'}}
    if arm in ('PR', 'PR_TEXT'):
        for recipient in ('text', 'vision', 'both'):
            policies['recipient_'+recipient] = {'readout': 'geometry', 'objective': 'anchor',
                'recipient': recipient, 'transfer': 'none', 'steps': 10}
    if arm == 'EVIDENCE_ONLY':
        policies['geometry_plugin'] = primary_policies()['pr']
    if arm != 'PR':
        return policies
    policies.update(primary_policies())
    policies['none'] = {**policies['pr'], 'transfer': 'none'}
    policies['uniform_donor'] = {**policies['pr'], 'donor_mode': 'uniform_message'}
    for permutation in range(spec['controls']['donor_permutations']):
        for scope in ('fixed_gate', 'recompute_gate'):
            policies[f'donor_shuffle_{scope}_{permutation}'] = {**policies['pr'],
                'donor_mode': 'shuffle_'+scope, 'permutation': permutation}
    for steps in spec['dose']['solver_steps']:
        policies['solver_'+str(steps)] = {**policies['pr'], 'steps': steps}
    for steps in spec['dose']['trajectory_amplitudes_at_steps']:
        for alpha in spec['dose']['amplitudes']:
            policies[f'pr_k{steps}_a{alpha:g}'] = {**policies['pr'], 'steps': steps, 'alpha': alpha}
    return policies
