"""Coupled BMRGA optimization with feasible unrolling and an explicit step bound.

The production solver is finite projected gradient, not an exact QP layer.
All geometry forward operations run in FP32; low-level math helpers retain their
input dtype so independent double-precision verification is possible.
"""
from __future__ import annotations

import logging
import torch
from torch import nn
from torch.nn import functional as F
from ..utils.config import validate_geometry_settings, GEOMETRY_MODES


class BMRGAGeometry(nn.Module):
    def __init__(self, dim: int, classes: int, subprototypes: int, rank: int,
                 params: dict, mode: str = 'bmrga'):
        super().__init__()
        if any(type(x) is not int for x in (dim, classes, subprototypes, rank)):
            raise ValueError('Geometry dimensions must be integers')
        if dim < 2 or classes not in (2, 3, 4) or not 2 <= subprototypes <= 16 or not 1 <= rank <= dim:
            raise ValueError('Require dim>=2, classes=2..4, subprototypes=2..16, rank=1..dim')
        if mode not in GEOMETRY_MODES:
            raise ValueError(f'Geometry mode must be one of {GEOMETRY_MODES}')
        validate_geometry_settings(params)
        self.classes, self.k, self.rank, self.dim = classes, subprototypes, rank, dim
        self.mode = mode
        self.steps = params['qp_steps']
        self.step = float(params['qp_step_size'])
        self.step_policy = params['qp_step_policy']
        self.step_safety = float(params['qp_step_safety'])
        self.lipschitz_floor = float(params['qp_lipschitz_floor'])
        self.stationarity_tolerance = float(params['qp_stationarity_tolerance'])
        self.lam = float(params['proximal_strength'])
        self.beta = 0. if mode == 'no_preservation' else float(params['preservation_strength'])
        self.margin_tol = float(params['margin_tolerance'])
        self.stability_thresh = float(params['margin_stability_threshold'])
        self.radius = float(params['trust_radius'])
        self.rel_scale = float(params['relational_scale'])
        self.rel_reg = float(params['relation_regularizer'])
        self.temperature = float(params['prototype_softmin_temperature'])
        self.eps = float(params['metric_epsilon'])
        self.base_offset = float(params['base_weight_offset'])
        prototype_std = float(params['prototype_init_std'])
        self.prototypes_t = nn.Parameter(torch.randn(classes, subprototypes, dim) * prototype_std)
        self.prototypes_v = nn.Parameter(torch.randn(classes, subprototypes, dim) * prototype_std)
        self.basis_t = nn.Parameter(torch.empty(dim, rank))
        self.basis_v = nn.Parameter(torch.empty(dim, rank))
        nn.init.orthogonal_(self.basis_t)
        nn.init.orthogonal_(self.basis_v)
        self.raw_base_t = nn.Parameter(torch.full((rank,), float(params['base_weight_init'])))
        self.raw_base_v = nn.Parameter(torch.full((rank,), float(params['base_weight_init'])))
        self.anchors = classes * subprototypes
        self.relation = None
        self.gate = None
        if mode not in ('static', 'no_joint', 'no_relation'):
            mapping = nn.Sequential(nn.Linear(2 * dim, dim // 2), nn.GELU(),
                                    nn.Linear(dim // 2, self.anchors**2 + self.anchors))
            nn.init.zeros_(mapping[-1].weight)
            nn.init.zeros_(mapping[-1].bias)
            if mode == 'conditional_gating':
                self.gate = mapping
                # Every nonlinear output feature participates in every metric
                # coordinate. No unused trainable padding matches the budget.
                rows = torch.arange(1, self.anchors**2 + self.anchors + 1, dtype=torch.float32)
                columns = torch.arange(1, 2 * rank + 1, dtype=torch.float32)
                mixing = torch.cos(rows[:, None] * columns[None, :] * (2. ** .5))
                self.register_buffer('gate_mixing', F.normalize(mixing, dim=0))
            else:
                self.relation = mapping
        logging.info('BMRGA geometry | mode=%s | steps=%d | policy=%s | max step=%g | safety=%g',
                     mode, self.steps, self.step_policy, self.step, self.step_safety)
        logging.info('Geometry trainable parameters=%d | conditional gate budget matches full BMRGA exactly',
                     sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad))

    @staticmethod
    def _finite(name, *tensors):
        if any(not torch.isfinite(value).all() for value in tensors):
            raise FloatingPointError(f'Nonfinite {name} in BMRGA geometry')

    @staticmethod
    def _expand_base(base, batch):
        if base.ndim == 1:
            return base.unsqueeze(0).expand(batch, -1)
        if base.ndim == 2 and base.shape[0] == batch:
            return base
        raise ValueError('Base weights must have shape [rank] or [batch,rank]')

    def _anchors(self, z, prototypes, basis):
        """D(w)=Qw+offset for M=(d/r) Uhat diag(w) Uhat^T+eps I."""
        proto = F.normalize(prototypes, dim=-1)
        basis = F.normalize(basis, dim=0)
        diff = z[:, None, None, :] - proto[None, :, :, :]
        projection = torch.einsum('bckd,dr->bckr', diff, basis)
        q = projection.square() * (self.dim / self.rank)
        offset = self.eps * diff.square().sum(dim=-1)
        return q.flatten(1, 2), offset.flatten(1, 2)

    def _margin_data(self, q, offset, base):
        batch = q.shape[0]
        base = self._expand_base(base, batch)
        qc = q.reshape(batch, self.classes, self.k, self.rank).mean(dim=2)
        bc = offset.reshape(batch, self.classes, self.k).mean(dim=2)
        baseline = torch.einsum('bcr,br->bc', qc, base) + bc
        winner = baseline.argmin(dim=1)
        own = F.one_hot(winner, self.classes).bool()
        margins = baseline - baseline.gather(1, winner[:, None])
        separation = margins.masked_fill(own, float('inf')).min(dim=1).values
        selected = (separation >= self.stability_thresh).to(q.dtype)
        coeff = qc - qc.gather(1, winner[:, None, None].expand(-1, 1, self.rank))
        # Offsets cancel between the baseline and adapted mean-distance margins.
        target = torch.einsum('bcr,br->bc', coeff, base) - self.margin_tol
        return {'coeff': coeff, 'target': target, 'selected': selected,
                'winner': winner, 'baseline_margin': margins}

    def _margin_grad(self, q, offset, w, w0):
        """Legacy helper, label-free; consistent with the joint squared hinges."""
        data = self._margin_data(q, offset, w0)
        violation = F.relu(data['target'] - torch.einsum('bcr,br->bc', data['coeff'], w))
        violation = violation * data['selected'][:, None]
        scale = self.beta / (self.classes - 1)
        gradient = -scale * torch.einsum('bcr,bc->br', data['coeff'], violation)
        penalty = 0.5 * scale * violation.square().sum(dim=1)
        return gradient, penalty, data['selected']

    def _build_problem(self, qt, bt, qv, bv, relation, bias, wt0, wv0):
        batch = qt.shape[0]
        expected_q = (batch, self.anchors, self.rank)
        if tuple(qt.shape) != expected_q or tuple(qv.shape) != expected_q:
            raise ValueError(f'Anchor coefficient tensors must have shape {expected_q}')
        if tuple(bt.shape) != expected_q[:2] or tuple(bv.shape) != expected_q[:2]:
            raise ValueError('Anchor offsets do not match anchor coefficients')
        if tuple(relation.shape) != (batch, self.anchors, self.anchors) or tuple(bias.shape) != expected_q[:2]:
            raise ValueError('Relation matrix/bias shapes do not match the anchors')
        wt0, wv0 = self._expand_base(wt0, batch), self._expand_base(wv0, batch)
        if tuple(wt0.shape) != (batch, self.rank) or tuple(wv0.shape) != (batch, self.rank):
            raise ValueError('Base weights do not match metric rank')
        self._finite('problem inputs', qt, bt, qv, bv, relation, bias, wt0, wv0)
        if (wt0 < 0).any() or (wv0 < 0).any():
            raise ValueError('Base metric weights must be nonnegative')
        margin_t = self._margin_data(qt, bt, wt0)
        margin_v = self._margin_data(qv, bv, wv0)
        gt, gv = margin_t['coeff'], margin_v['coeff']
        a = torch.cat((qt, -torch.bmm(relation, qv)), dim=-1)
        c = bt - torch.bmm(relation, bv.unsqueeze(-1)).squeeze(-1) - bias
        g = torch.cat((torch.cat((gt, torch.zeros_like(gt)), dim=-1),
                       torch.cat((torch.zeros_like(gv), gv), dim=-1)), dim=1)
        h = torch.cat((margin_t['target'], margin_v['target']), dim=1)
        gamma = self.beta / (self.classes - 1) * torch.cat((
            margin_t['selected'][:, None].expand(-1, self.classes),
            margin_v['selected'][:, None].expand(-1, self.classes)), dim=1)
        base = torch.cat((wt0, wv0), dim=-1)
        lower, upper = (base - self.radius).clamp_min(0), base + self.radius
        curvature_t = (gt * margin_t['selected'][:, None, None]).square().sum(dim=(1, 2))
        curvature_v = (gv * margin_v['selected'][:, None, None]).square().sum(dim=(1, 2))
        lipschitz = a.square().sum(dim=(1, 2)) + self.lam + self.beta / (self.classes - 1) * torch.maximum(curvature_t, curvature_v)
        self._finite('problem coefficients/curvature', a, c, g, h, gamma, lipschitz)
        return {'A': a, 'c': c, 'G': g, 'h': h, 'gamma': gamma,
                'base': base, 'lower': lower, 'upper': upper,
                'lipschitz_bound': lipschitz, 'margin_t': margin_t, 'margin_v': margin_v,
                'qt': qt, 'bt': bt, 'qv': qv, 'bv': bv, 'relation': relation, 'bias': bias}

    def _objective_and_grad(self, problem, weights):
        residual = torch.bmm(problem['A'], weights.unsqueeze(-1)).squeeze(-1) + problem['c']
        delta = weights - problem['base']
        violation = F.relu(problem['h'] - torch.bmm(problem['G'], weights.unsqueeze(-1)).squeeze(-1))
        weighted = problem['gamma'] * violation
        objective = 0.5 * residual.square().sum(dim=-1) + 0.5 * self.lam * delta.square().sum(dim=-1)
        objective = objective + 0.5 * (weighted * violation).sum(dim=-1)
        gradient = torch.bmm(problem['A'].transpose(1, 2), residual.unsqueeze(-1)).squeeze(-1)
        gradient = gradient + self.lam * delta - torch.bmm(problem['G'].transpose(1, 2), weighted.unsqueeze(-1)).squeeze(-1)
        return objective, gradient

    @staticmethod
    def _project(weights, problem):
        return torch.maximum(torch.minimum(weights, problem['upper']), problem['lower'])

    def _solve(self, problem, return_trace=False):
        # Keep the curvature bound attached: differentiating a detached step would
        # not give the derivative of the actual parameter-dependent algorithm.
        requested = torch.full_like(problem['lipschitz_bound'], self.step)
        step = (torch.minimum(requested, self.step_safety / problem['lipschitz_bound'].clamp_min(self.lipschitz_floor))
                if self.step_policy == 'lipschitz' else requested)
        weights = problem['base']
        objective, gradient = self._objective_and_grad(problem, weights)
        self._finite('initial objective/gradient', objective, gradient)
        initial_objective = objective
        trace = [weights] if return_trace else []
        objective_trace = [objective] if return_trace else []
        iterations = 0 if self.mode in ('static','no_joint','conditional_gating') else self.steps
        for _ in range(iterations):
            weights = self._project(weights - step[:, None] * gradient, problem)
            objective, gradient = self._objective_and_grad(problem, weights)
            self._finite('unrolled weights/objective/gradient', weights, objective, gradient)
            if return_trace:
                trace.append(weights)
                objective_trace.append(objective)
        # Unit-step infinity-norm projected mapping: zero iff box KKT holds.
        projected_residual = (weights - self._project(weights - gradient, problem)).abs().amax(dim=-1)
        constraint = torch.maximum(F.relu(problem['lower'] - weights), F.relu(weights - problem['upper'])).amax(dim=-1)
        return {'weights': weights, 'initial_objective': initial_objective,
                'objective': objective, 'gradient': gradient, 'step_size': step,
                'lipschitz_bound': problem['lipschitz_bound'],
                'projected_residual': projected_residual, 'constraint_violation': constraint,
                'iterations': iterations, 'trace': trace, 'objective_trace': objective_trace}

    def _ablation_problem(self, problem):
        """Change only the selected experimental control; default is untouched."""
        if self.mode in ('static','no_joint'):
            # With alignment removed, the feasible base minimizes the remaining
            # nonnegative proximal/preservation terms exactly. These controls
            # are mathematically equivalent under this formulation.
            problem={**problem,'A':torch.zeros_like(problem['A']),
                     'c':torch.zeros_like(problem['c'])}
        elif self.mode in ('text_to_vision','image_to_text'):
            lower,upper=problem['lower'].clone(),problem['upper'].clone()
            frozen=slice(0,self.rank) if self.mode=='text_to_vision' else slice(self.rank,None)
            lower[:,frozen]=problem['base'][:,frozen]
            upper[:,frozen]=problem['base'][:,frozen]
            problem={**problem,'lower':lower,'upper':upper}
        elif self.mode=='independent':
            at,av=problem['A'].split(self.rank,dim=-1)
            bt,bv=problem['base'].split(self.rank,dim=-1)
            zeros=torch.zeros_like(at)
            # F_t(w_t;w_v0)+F_v(w_v;w_t0), with each prox/hinge
            # counted once. No opposing adapted iterate enters either solve.
            a=torch.cat((torch.cat((at,zeros),dim=-1),torch.cat((zeros,av),dim=-1)),dim=1)
            c=torch.cat((problem['c']+torch.bmm(av,bv.unsqueeze(-1)).squeeze(-1),
                         problem['c']+torch.bmm(at,bt.unsqueeze(-1)).squeeze(-1)),dim=1)
            problem={**problem,'A':a,'c':c}
        return problem

    def _class_logits(self, distances):
        shape = (distances.shape[0], self.classes, self.k)
        return self.temperature * torch.logsumexp(-distances.reshape(shape) / self.temperature, dim=-1)

    def forward(self, text: torch.Tensor, vision: torch.Tensor, *, return_solver_state=False):
        if text.ndim != 2 or text.shape != vision.shape or text.shape[0] < 1 or text.shape[-1] != self.dim:
            raise ValueError(f'Expected matching nonempty [batch,{self.dim}] embeddings')
        if text.device != vision.device:
            raise ValueError('Text and vision must be on the same device')
        if any(parameter.dtype != torch.float32 for parameter in self.parameters()):
            raise TypeError('Keep geometric parameters in FP32; use autocast for encoder operations')
        with torch.autocast(device_type=text.device.type, enabled=False):
            self._finite('encoder representations', text, vision)
            text, vision = F.normalize(text.float(), dim=-1), F.normalize(vision.float(), dim=-1)
            qt, bt = self._anchors(text, self.prototypes_t, self.basis_t)
            qv, bv = self._anchors(vision, self.prototypes_v, self.basis_v)
            wt0 = F.softplus(self.raw_base_t) + self.base_offset
            wv0 = F.softplus(self.raw_base_v) + self.base_offset
            identity = torch.eye(self.anchors, device=text.device, dtype=torch.float32).unsqueeze(0)
            relation=identity.expand(text.shape[0],-1,-1)
            bias=text.new_zeros((text.shape[0],self.anchors))
            if self.relation is not None:
                raw_relation = self.relation(torch.cat((text, vision), dim=-1))
                relation = relation + self.rel_scale * torch.tanh(raw_relation[:, :self.anchors**2].reshape(-1, self.anchors, self.anchors))
                bias = self.rel_scale * torch.tanh(raw_relation[:, self.anchors**2:])
            regularizer = ((relation - identity).square().mean() + bias.square().mean()) * self.rel_reg
            problem = self._build_problem(qt, bt, qv, bv, relation, bias, wt0, wv0)
            problem = self._ablation_problem(problem)
            solution = self._solve(problem, return_trace=return_solver_state)
            if self.gate is not None:
                features=torch.tanh(self.gate(torch.cat((text,vision),dim=-1)))
                displacement=self.radius*torch.tanh(features@self.gate_mixing)
                weights=self._project(problem['base']+displacement,problem)
                regularizer=(weights-problem['base']).square().mean()*self.rel_reg
                objective,gradient=self._objective_and_grad(problem,weights)
                solution.update(weights=weights,objective=objective,gradient=gradient,
                    projected_residual=(weights-self._project(weights-gradient,problem)).abs().amax(dim=-1),
                    constraint_violation=torch.maximum(F.relu(problem['lower']-weights),F.relu(weights-problem['upper'])).amax(dim=-1),
                    trace=[weights] if return_solver_state else [],
                    objective_trace=[objective] if return_solver_state else [])
            wt, wv = solution['weights'].split(self.rank, dim=-1)
            dt = torch.einsum('bar,br->ba', qt, wt) + bt
            dv = torch.einsum('bar,br->ba', qv, wv) + bv
            base_dt = torch.einsum('bar,br->ba', qt, problem['base'][:, :self.rank]) + bt
            base_dv = torch.einsum('bar,br->ba', qv, problem['base'][:, self.rank:]) + bv
            text_logits, vision_logits = self._class_logits(dt), self._class_logits(dv)
            base_text, base_vision = self._class_logits(base_dt), self._class_logits(base_dv)
            logits = text_logits + vision_logits
            violation = F.relu(problem['h'] - torch.bmm(problem['G'], solution['weights'].unsqueeze(-1)).squeeze(-1))
            selected = torch.cat((problem['margin_t']['selected'][:, None].expand(-1, self.classes),
                                  problem['margin_v']['selected'][:, None].expand(-1, self.classes)), dim=-1)
            diagnostics = {
                'delta_t': (wt - problem['base'][:, :self.rank]).abs().mean().detach(),
                'delta_v': (wv - problem['base'][:, self.rank:]).abs().mean().detach(),
                'preservation_penalty': (0.5 * problem['gamma'] * violation.square()).sum(dim=-1).mean().detach(),
                'selected_t': problem['margin_t']['selected'].mean().detach(),
                'selected_v': problem['margin_v']['selected'].mean().detach(),
                'max_preservation_violation': (violation * selected).max().detach(),
                'objective_initial': solution['initial_objective'].mean().detach(),
                'objective_final': solution['objective'].mean().detach(),
                'max_projected_residual': solution['projected_residual'].max().detach(),
                'converged_fraction': (solution['projected_residual'] <= self.stationarity_tolerance).float().mean().detach(),
                'constraint_violation': solution['constraint_violation'].max().detach(),
                'step_size_min': solution['step_size'].min().detach(),
                'step_size_max': solution['step_size'].max().detach(),
                'lipschitz_bound_max': solution['lipschitz_bound'].max().detach(),
                'class_rank_change_t': (text_logits.argsort(dim=-1) != base_text.argsort(dim=-1)).any(dim=-1).float().mean().detach(),
                'class_rank_change_v': (vision_logits.argsort(dim=-1) != base_vision.argsort(dim=-1)).any(dim=-1).float().mean().detach(),
                'anchor_rank_change_t': (dt.argsort(dim=-1) != base_dt.argsort(dim=-1)).any(dim=-1).float().mean().detach(),
                'anchor_rank_change_v': (dv.argsort(dim=-1) != base_dv.argsort(dim=-1)).any(dim=-1).float().mean().detach(),
                'joint_decision_change_fraction': (logits.argmax(dim=-1) != (base_text + base_vision).argmax(dim=-1)).float().mean().detach(),
            }
            with torch.no_grad():
                diagnostics['relation_spectral_norm'] = torch.linalg.matrix_norm(relation, ord=2).mean()
                diagnostics['relation_deviation_spectral_norm'] = torch.linalg.matrix_norm(relation - identity, ord=2).mean()
                diagnostics['relation_bias_norm'] = torch.linalg.vector_norm(bias, dim=-1).mean()
                diagnostics['basis_min_singular_t'] = torch.linalg.svdvals(F.normalize(self.basis_t, dim=0)).min()
                diagnostics['basis_min_singular_v'] = torch.linalg.svdvals(F.normalize(self.basis_v, dim=0)).min()
            optimization_ran=self.mode not in ('static','no_joint','conditional_gating')
            diagnostics['optimization_ran']=text.new_tensor(float(optimization_ran))
            if not optimization_ran:
                for key in ('objective_initial','objective_final','max_projected_residual',
                            'converged_fraction','step_size_min','step_size_max','lipschitz_bound_max'):
                    diagnostics.pop(key)
            self._finite('scores/regularizer', logits, regularizer)
            output = {'logits': logits, 'relation_regularizer': regularizer,
                      'text_logits': text_logits, 'vision_logits': vision_logits,
                      'weights_t': wt, 'weights_v': wv, 'diagnostics': diagnostics}
            if return_solver_state:
                if not optimization_ran:
                    for key in ('gradient','projected_residual','step_size','lipschitz_bound'):
                        solution.pop(key)
                output['solver_state'] = {**solution, 'problem': problem,'optimization_ran':optimization_ran,
                                          'objective_kind':'reference_only' if self.gate is not None else 'mode_objective',
                                          'base_text_logits': base_text, 'base_vision_logits': base_vision,
                                          'anchor_distances_t': dt, 'anchor_distances_v': dv}
            return output
