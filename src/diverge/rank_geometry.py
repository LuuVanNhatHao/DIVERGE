"""Rank-conditioned readouts with a line-constrained anchor objective."""

from dataclasses import dataclass

import torch

from diverge.core.geometry import solve
from diverge.core.loss import unchanged_eval
from diverge.core.reference import numpy_problem
from diverge.execution import progress
from diverge.model import remake_problem
from diverge.records import digest


ARMS = ('base', 'affine', 'rank1', 'full')
GROUPS = ('G0', 'G1', 'G2')
COMPARATORS = ('rank1', 'affine')


def spectrum(problem, tolerance):
    """Vision task Hessian at zero, with fixed coordinates masked out."""
    a = problem['a0'][:, 1].detach().to(device='cpu', dtype=torch.float64)
    j = problem['j'][:, 1].detach().to(device='cpu', dtype=torch.float64)
    free = (problem['lower'][:, 1] < problem['upper'][:, 1]).cpu()
    j = j * free[:, None, :]
    probability = a.softmax(-1)
    centered = j - (probability[..., None] * j).sum(1, keepdim=True)
    factor = probability.sqrt()[..., None] * centered
    weight = problem['omega'][:, 1].cpu().double() * problem['targets'][:, 1].cpu().double().sum(-1)
    hessian = weight[:, None, None] * (factor.transpose(-2, -1) @ factor)
    values, vectors = torch.linalg.eigh(hessian)
    if not torch.isfinite(values).all():
        raise FloatingPointError('Nonfinite initial task spectrum')
    cutoff = (tolerance * values.abs().amax(-1)).clamp_min(tolerance)
    ranks = (values > cutoff[:, None]).sum(-1)
    if (ranks > free.sum(-1).clamp_max(a.shape[-1] - 1)).any():
        raise ValueError('Task rank exceeds the registered analytic bound')
    direction = vectors[:, :, -1] * free
    # At exactly zero curvature the eigensolver may choose a fixed coordinate.
    # Use the first free coordinate for this descriptive rank-zero case.
    fallback = free & (free.cumsum(-1) == 1)
    direction = torch.where(direction.norm(dim=-1, keepdim=True) > 0, direction, fallback)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    pivot = direction.gather(1, direction.abs().argmax(-1, keepdim=True))
    direction = torch.where(pivot < 0, -direction, direction)
    axes = torch.stack((torch.zeros_like(direction), direction), 1).to(problem['base'])
    positive = values.clamp_min(0)
    denominator = positive.square().sum(-1)
    top = positive[:, -1]
    ratio = torch.where(top > 0, positive[:, -2] / top, 0.) if values.shape[-1] > 1 else top * 0
    effective = torch.where(denominator > 0, positive.sum(-1).square() / denominator, 0.)
    rows = [{'rank': int(rank), 'rank_group': GROUPS[min(int(rank), 2)],
             'rank_cutoff': float(cut), 'effective_rank': float(er), 'lambda2_over_lambda1': float(rel)}
            for rank, cut, er, rel in zip(ranks, cutoff, effective, ratio, strict=True)]
    return axes, rows


def restrict_to_axis(problem, axes):
    """Use the original loss with delta = t*u and the exact line/box interval."""
    movable = axes != 0
    safe = torch.where(movable, axes, 1.)
    lo, hi = problem['lower'] / safe, problem['upper'] / safe
    left = torch.where(axes > 0, lo, hi).masked_fill(~movable, -torch.inf).amax(-1, keepdim=True)
    right = torch.where(axes > 0, hi, lo).masked_fill(~movable, torch.inf).amin(-1, keepdim=True)
    zero = torch.zeros_like(left)
    # Round the interval inward by one ULP before casting t*u to the solver dtype.
    left = torch.nextafter(torch.where(torch.isfinite(left), left, zero), zero)
    right = torch.nextafter(torch.where(torch.isfinite(right), right, zero), zero)
    reduced = {key: (problem[key] @ axes.unsqueeze(-1)) for key in ('j', 'class_j', 'maps')}
    proximal = problem['lam'] * axes.square().sum(-1)
    return {**problem, **reduced, 'lower': left, 'upper': right, 'base': zero, 'lam': proximal}


@dataclass
class Readouts:
    rows: list
    geometry: object
    coefficients: list
    present: torch.Tensor
    base: torch.Tensor
    updates: dict
    unscaled: dict
    native: torch.Tensor | None

    def render(self, name, scale=1., indices=None):
        select = slice(None) if indices is None else indices
        rows = self.rows if indices is None else [self.rows[i] for i in indices]
        base = self.base[select]
        if name == 'base' or scale == 0.:
            logits = base
        elif name == 'native_replay':
            if self.native is None:
                raise ValueError('Native replay is available only on checkpoint parity panels')
            logits = self.native[select]
        elif scale == 1.:
            logits = self.unscaled[name][select]
        else:
            coefficients = [{key: value[select] for key, value in side.items()} for side in self.coefficients]
            logits = (torch.stack(self.geometry.readout(coefficients, self.updates[name][select] * scale), 1)
                      * self.present[select, :, None]).sum(1)
        change = logits - base
        dose = (change - change.mean(-1, keepdim=True)).norm(dim=-1)
        values, probabilities, base_probabilities, doses = (logits.tolist(), logits.softmax(-1).tolist(),
                                                              base.softmax(-1).tolist(), dose.tolist())
        return [{**row, 'logit_0': l[0], 'logit_1': l[1], 'prob_0': p[0], 'prob_1': p[1],
                 'base_logit_0': b[0], 'base_logit_1': b[1], 'base_prob_0': q[0], 'base_prob_1': q[1],
                 'centered_logit_delta_l2': d} for row, l, p, b, q, d in
                zip(rows, values, probabilities, base.tolist(), base_probabilities, doses, strict=True)]

    def group_indices(self, group):
        return [index for index, row in enumerate(self.rows) if row['rank_group'] == group]


def readouts(panel, model, runtime, device, *, steps, tolerance, box_tolerance, numerical=0, panel_seed=0,
             replay_native=False):
    sample_indices = set(sorted(range(len(panel.rows)), key=lambda i: digest([panel_seed, panel.rows[i]['id']]))[:numerical])
    if len(sample_indices) != numerical:
        raise ValueError('The declared label-blind reference coverage is required')
    batches = panel.batches(runtime['training']['eval_batch_size'], device)
    part = {arm: [] for arm in ARMS[1:]}
    unscaled = {arm: [] for arm in ARMS[1:]}
    rows, base, present, coeff, references, native = [], [], [], [], [], []
    with unchanged_eval(model), torch.no_grad():
        for start, stop, encoded in progress(batches, runtime, desc='E3 shared PR readouts', unit='batch'):
            output = model.classify_embeddings(encoded, adapt=False, recipient_override='vision',
                transfer_override='directed', coupling_override='none', control_scale=[1., 1.])
            if replay_native:
                native.append(model.classify_embeddings(encoded, adapt=True, control_scale=[1., 1.])['logits'].cpu())
            anchor = remake_problem(model, output, 'anchor')
            axes, ranks = spectrum(anchor, tolerance)
            problems = {'full': anchor, 'rank1': restrict_to_axis(anchor, axes),
                        'affine': {**anchor, 'objective': 'affine_class'}}
            for arm, problem in problems.items():
                raw, _ = solve(problem, model.cfg['solver'], steps=steps)
                update = raw * axes if arm == 'rank1' else raw
                violation = torch.maximum(anchor['lower'] - update, update - anchor['upper']).amax()
                if not torch.isfinite(update).all() or violation.item() > box_tolerance or (update[:, 0] != 0).any():
                    raise FloatingPointError(f'E3 {arm} update left the registered vision trust box')
                part[arm].append(update.cpu())
                logits = (torch.stack(model.geometry.readout(output['coefficients'], update), 1)
                          * output['present'][..., None]).sum(1)
                unscaled[arm].append(logits.cpu())
                for index in range(start, stop):
                    if index in sample_indices:
                        local = index - start
                        references.append((panel.rows[index]['id'], arm, numpy_problem(problem, local),
                                           raw[local].double().cpu().numpy()))
            rows.extend({**row, **rank} for row, rank in zip(panel.rows[start:stop], ranks, strict=True))
            base.append(output['base_logits'].cpu())
            present.append(output['present'].cpu())
            coeff.append([{key: item[key].cpu() for key in ('q', 'offset', 'base')} for item in output['coefficients']])
    coefficients = [{key: torch.cat([item[side][key] for item in coeff]) for key in ('q', 'offset', 'base')}
                    for side in range(2)]
    readout = Readouts(rows, model.geometry, coefficients, torch.cat(present), torch.cat(base),
                       {arm: torch.cat(values) for arm, values in part.items()},
                       {arm: torch.cat(values) for arm, values in unscaled.items()}, torch.cat(native) if native else None)
    return readout, references
