"""Coupled BMRGA optimization with feasible unrolling and an explicit step bound.

The production solver is finite projected gradient, not an exact QP layer.
All geometry forward operations run in FP32; low-level math helpers retain their
input dtype so independent double-precision verification is possible.
"""
from __future__ import annotations

import logging
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..utils.config import validate_geometry_settings, reliability_settings, GEOMETRY_MODES
from .reliability import estimate_reliability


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
        self.inference_only=params.get('inference_only',False)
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
        self.regularization_space = params.get('regularization_space','legacy')
        self.reliability = reliability_settings(params)
        self.preservation_mode = params.get('preservation_mode','legacy_mean')
        self.drift_budget_fraction = float(params.get('drift_budget_fraction',.45))
        self.relation_mode = params.get('relation_mode','learned')
        self.gate_parameterization = params.get('gate_parameterization','legacy')
        self.configured_displacement_scale=float(params.get('displacement_scale',1.))
        if params.get('calibrate_displacement',False):
            if mode!='conditional_gating':raise ValueError('Epoch displacement calibration requires the solver-free conditional gate')
            self.register_buffer('_displacement_scale',torch.tensor(self.configured_displacement_scale))
        self.adaptive_inference = dict(params.get('adaptive_inference',{
            'enabled':False,'max_steps':max(1,self.steps),'tolerance':self.stationarity_tolerance}))
        self.revised = self.reliability['enabled'] or self.preservation_mode=='anchor_drift'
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
        if mode=='conditional_gating' or (mode not in ('static','no_joint','no_relation') and self.relation_mode=='learned'):
            mapping = nn.Sequential(nn.Linear(2 * dim, dim // 2), nn.GELU(),
                                    nn.Linear(dim // 2, self.anchors**2 + self.anchors))
            nn.init.zeros_(mapping[-1].weight)
            nn.init.zeros_(mapping[-1].bias)
            if mode == 'conditional_gating':
                self.gate = mapping
                if params.get('gate_output_init_std',0.)>0:
                    nn.init.normal_(mapping[-1].weight,std=float(params['gate_output_init_std']))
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
        logging.info('Geometry preservation=%s | confidence conditioning=%s | relation=%s | adaptive inference=%s',
                     self.preservation_mode,self.reliability['enabled'],self.relation_mode,self.adaptive_inference['enabled'])

    @staticmethod
    def _finite(name, *tensors):
        # Reduce on the device and synchronize once, rather than once per tensor.
        if tensors and not torch.stack([torch.isfinite(value).all() for value in tensors]).all():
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

    def _proxy(self, text_logits, vision_logits):
        settings={key:self.reliability[key] for key in ('temperature_text','temperature_vision','eps')}
        return estimate_reliability(text_logits,vision_logits,settings)

    def _drift_data(self, q, offset, base):
        """Two linear hinges per anchor bound actual softmin logit changes."""
        base=self._expand_base(base,len(q))
        logits=self._class_logits(torch.einsum('bar,br->ba',q,base)+offset)
        top=logits.topk(2,dim=-1)
        margin=top.values[:,0]-top.values[:,1]
        selected=((margin>=self.stability_thresh)&(margin>0)).to(q.dtype)
        budget=self.drift_budget_fraction*margin
        qb=torch.einsum('bar,br->ba',q,base)
        return {'coeff':torch.cat((-q,q),dim=1),
            'target':torch.cat((-qb-budget[:,None],qb-budget[:,None]),dim=1),
            'selected':selected,'winner':top.indices[:,0],
            'baseline_margin':margin,'drift_budget':budget}

    def _curvature(self, problem):
        """Valid conditional Hessian bound, recomputed after revised ablations."""
        if 'lambda_vector' not in problem:
            return problem['A'].square().sum((1,2))+self.lam+(problem['gamma']*problem['G'].square().sum(-1)).sum(-1)
        return (problem['omega']*problem['A'].square().sum((1,2))+
            problem['lambda_vector'].amax(-1)+(problem['gamma']*problem['G'].square().sum(-1)).sum(-1))

    def _build_problem(self, qt, bt, qv, bv, relation, bias, wt0, wv0, *, reliability=None):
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
        if self.revised:
            return self._build_revised_problem(qt,bt,qv,bv,relation,bias,wt0,wv0,reliability)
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
                'preservation_selected':torch.cat((margin_t['selected'][:,None].expand(-1,self.classes),
                    margin_v['selected'][:,None].expand(-1,self.classes)),dim=-1),
                'qt': qt, 'bt': bt, 'qv': qv, 'bv': bv, 'relation': relation, 'bias': bias}

    def _build_revised_problem(self, qt, bt, qv, bv, relation, bias, wt0, wv0, reliability):
        """All coefficients are constructed once, independently of the iterates."""
        if reliability is None:
            reliability=self._proxy(self._class_logits(torch.einsum('bar,br->ba',qt,wt0)+bt),
                self._class_logits(torch.einsum('bar,br->ba',qv,wv0)+bv))
        if not isinstance(reliability,dict):raise ValueError('Conditional confidence must be a tensor mapping')
        score_validity=[]
        for key in ('reliability_t','reliability_v','normalized_js_divergence'):
            value=reliability.get(key)
            if (not isinstance(value,torch.Tensor) or value.shape!=(len(qt),) or value.device!=qt.device or
                    not value.is_floating_point()):
                raise ValueError(f'Conditional {key} must be finite paired [batch] scores in [0,1]')
            score_validity.append((torch.isfinite(value)&(value>=0)&(value<=1)).all())
        if not torch.stack(score_validity).all():
            raise ValueError('Conditional reliability_t/reliability_v/normalized_js_divergence scores must be finite and in [0,1]')
        qt_score=reliability['reliability_t'].to(qt.dtype);qv_score=reliability['reliability_v'].to(qt.dtype)
        settings=self.reliability; enabled=settings['enabled'];one=torch.ones_like(qt_score)
        def coefficients(q):
            rho=settings['rho_min']+(settings['rho_max']-settings['rho_min'])*(1-q) if enabled and settings['asymmetric_trust_regions'] else one*self.radius
            lam=settings['lambda_min']+settings['proximal_alpha']*q if enabled and settings['reliability_proximal'] else one*self.lam
            beta=settings['beta_min']+settings['preservation_gamma']*q if enabled and settings['reliability_preservation'] else one*self.beta
            strength=settings.get('strength',1.)
            rho=(1-strength)*self.radius+strength*rho
            lam=(1-strength)*self.lam+strength*lam
            beta=(1-strength)*self.beta+strength*beta
            if self.mode=='no_preservation':beta=torch.zeros_like(beta)
            return rho,lam,beta
        rt,lt,betat=coefficients(qt_score);rv,lv,betav=coefficients(qv_score)
        omega=one
        if enabled and settings['reliability_alignment']:
            disagreement=reliability['normalized_js_divergence'].to(qt.dtype)
            omega=((settings['omega_min']+(1-settings['omega_min'])*torch.maximum(qt_score,qv_score))*
                (1-qt_score*qv_score*disagreement)).clamp(0,1)
            omega=(1-settings.get('strength',1.))+settings.get('strength',1.)*omega
        if self.relation_mode=='disabled':omega=torch.zeros_like(omega)
        margins=[(self._drift_data if self.preservation_mode=='anchor_drift' else self._margin_data)(q,b,w)
                 for q,b,w in ((qt,bt,wt0),(qv,bv,wv0))]
        mt,mv=margins;gt,gv=mt['coeff'],mv['coeff']
        g=torch.cat((torch.cat((gt,torch.zeros_like(gt)),dim=-1),torch.cat((torch.zeros_like(gv),gv),dim=-1)),dim=1)
        selection=torch.cat((mt['selected'][:,None].expand(-1,gt.shape[1]),mv['selected'][:,None].expand(-1,gv.shape[1])),dim=1)
        scale=1. if self.preservation_mode=='anchor_drift' else 1./(self.classes-1)
        gamma=scale*torch.cat((betat[:,None].expand(-1,gt.shape[1]),betav[:,None].expand(-1,gv.shape[1])),dim=1)*selection
        base=torch.cat((wt0,wv0),dim=-1)
        radius=torch.cat((rt[:,None].expand(-1,self.rank),rv[:,None].expand(-1,self.rank)),dim=-1)
        problem={'A':torch.cat((qt,-torch.bmm(relation,qv)),dim=-1),
            'c':bt-torch.bmm(relation,bv.unsqueeze(-1)).squeeze(-1)-bias,'G':g,
            'h':torch.cat((mt['target'],mv['target']),dim=1),'gamma':gamma,'base':base,
            'lower':(base-radius).clamp_min(0),'upper':base+radius,'omega':omega,
            'lambda_vector':torch.cat((lt[:,None].expand(-1,self.rank),lv[:,None].expand(-1,self.rank)),dim=-1),
            'rho_t':rt,'rho_v':rv,'lambda_t':lt,'lambda_v':lv,'beta_t':betat,'beta_v':betav,
            'preservation_selected':selection,'margin_t':mt,'margin_v':mv,
            'qt':qt,'bt':bt,'qv':qv,'bv':bv,'relation':relation,'bias':bias}
        problem['lipschitz_bound']=self._curvature(problem)
        self._finite('revised problem coefficients',*(problem[key] for key in ('A','c','G','h','gamma','omega','lambda_vector','lower','upper','lipschitz_bound')))
        if (problem['lambda_vector']<=0).any() or (gamma<0).any() or (omega<0).any():
            raise ValueError('Revised inner objective requires positive proximal and nonnegative hinge/alignment coefficients')
        return problem

    def _objective_and_grad(self, problem, weights):
        residual = torch.bmm(problem['A'], weights.unsqueeze(-1)).squeeze(-1) + problem['c']
        delta = weights - problem['base']
        violation = F.relu(problem['h'] - torch.bmm(problem['G'], weights.unsqueeze(-1)).squeeze(-1))
        weighted = problem['gamma'] * violation
        if 'lambda_vector' in problem:
            objective=.5*problem['omega']*residual.square().sum(-1)+.5*(problem['lambda_vector']*delta.square()).sum(-1)
            alignment_residual=problem['omega'][:,None]*residual
            proximal=problem['lambda_vector']*delta
        else:
            objective = 0.5 * residual.square().sum(dim=-1) + 0.5 * self.lam * delta.square().sum(dim=-1)
            alignment_residual=residual;proximal=self.lam*delta
        objective = objective + 0.5 * (weighted * violation).sum(dim=-1)
        gradient = torch.bmm(problem['A'].transpose(1, 2), alignment_residual.unsqueeze(-1)).squeeze(-1)
        gradient = gradient + proximal - torch.bmm(problem['G'].transpose(1, 2), weighted.unsqueeze(-1)).squeeze(-1)
        return objective, gradient

    @staticmethod
    def _project(weights, problem):
        return torch.maximum(torch.minimum(weights, problem['upper']), problem['lower'])

    def _solve(self, problem, return_trace=False, *, steps=None, adaptive=False):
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
        if steps is not None and (type(steps) is not int or steps < 0):
            raise ValueError('Inference solver steps must be a nonnegative integer')
        if type(adaptive) is not bool:raise ValueError('Adaptive stopping must be boolean')
        if adaptive and (self.training or torch.is_grad_enabled() or steps is not None):
            raise ValueError('Adaptive stopping is inference-only and incompatible with an explicit fixed step budget')
        budget=self.adaptive_inference['max_steps'] if adaptive else (self.steps if steps is None else steps)
        budget = 0 if self.mode in ('static','no_joint','conditional_gating') else budget
        per_sample_iterations=torch.zeros(len(weights),device=weights.device,dtype=torch.long)
        all_iterates_finite=torch.ones((),device=weights.device,dtype=torch.bool)
        iterations=0
        for _ in range(budget):
            active=(weights-self._project(weights-gradient,problem)).abs().amax(-1)>self.adaptive_inference['tolerance'] if adaptive else torch.ones(len(weights),device=weights.device,dtype=torch.bool)
            if adaptive and not active.any():break
            proposed=self._project(weights - step[:, None] * gradient, problem)
            weights = torch.where(active[:,None],proposed,weights) if adaptive else proposed
            per_sample_iterations=per_sample_iterations+active.to(torch.long)
            iterations+=1
            objective, gradient = self._objective_and_grad(problem, weights)
            # Retain the finite status of every intermediate iterate/derivative
            # without a Python scalar extraction (and CUDA synchronization) at
            # each step. No invalid state can escape the final check.
            all_iterates_finite=all_iterates_finite & torch.stack(
                [torch.isfinite(value).all() for value in (weights,objective,gradient)]).all()
            if return_trace:
                trace.append(weights)
                objective_trace.append(objective)
        if budget and not all_iterates_finite:
            raise FloatingPointError('Nonfinite unrolled weights/objective/gradient in BMRGA geometry')
        # Unit-step infinity-norm projected mapping: zero iff box KKT holds.
        projected_residual = (weights - self._project(weights - gradient, problem)).abs().amax(dim=-1)
        constraint = torch.maximum(F.relu(problem['lower'] - weights), F.relu(weights - problem['upper'])).amax(dim=-1)
        return {'weights': weights, 'initial_objective': initial_objective,
                'objective': objective, 'gradient': gradient, 'step_size': step,
                'lipschitz_bound': problem['lipschitz_bound'],
                'projected_residual': projected_residual, 'constraint_violation': constraint,
                'iterations': iterations,'iterations_per_sample':per_sample_iterations,
                'stopping_mode':'adaptive_inference' if adaptive else 'fixed_budget',
                'trace': trace, 'objective_trace': objective_trace}

    def _ablation_problem(self, problem,*,reliability=None):
        """Change only the selected experimental control; default is untouched."""
        if self.mode in ('static','no_joint'):
            # With alignment removed, the feasible base minimizes the remaining
            # nonnegative proximal/preservation terms exactly. These controls
            # are mathematically equivalent under this formulation.
            problem={**problem,'A':torch.zeros_like(problem['A']),
                     'c':torch.zeros_like(problem['c'])}
        elif self.mode=='reliability_one_way':
            proxy=reliability if reliability is not None else self._proxy(
                self._class_logits(torch.einsum('bar,br->ba',problem['qt'],problem['base'][:,:self.rank])+problem['bt']),
                self._class_logits(torch.einsum('bar,br->ba',problem['qv'],problem['base'][:,self.rank:])+problem['bv']))
            freeze_t=proxy['reliability_t']>=proxy['reliability_v']
            freeze_v=proxy['reliability_v']>=proxy['reliability_t']
            frozen=torch.cat((freeze_t[:,None].expand(-1,self.rank),freeze_v[:,None].expand(-1,self.rank)),dim=-1)
            problem={**problem,'lower':torch.where(frozen,problem['base'],problem['lower']),
                'upper':torch.where(frozen,problem['base'],problem['upper'])}
            if self.revised:
                problem['rho_t']=torch.where(freeze_t,torch.zeros_like(problem['rho_t']),problem['rho_t'])
                problem['rho_v']=torch.where(freeze_v,torch.zeros_like(problem['rho_v']),problem['rho_v'])
        elif self.mode in ('text_to_vision','image_to_text'):
            lower,upper=problem['lower'].clone(),problem['upper'].clone()
            frozen=slice(0,self.rank) if self.mode=='text_to_vision' else slice(self.rank,None)
            lower[:,frozen]=problem['base'][:,frozen]
            upper[:,frozen]=problem['base'][:,frozen]
            problem={**problem,'lower':lower,'upper':upper}
            if self.revised:
                problem['rho_t' if self.mode=='text_to_vision' else 'rho_v']=torch.zeros_like(problem['rho_t'])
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
        if self.relation_mode=='disabled':
            problem={**problem,'A':torch.zeros_like(problem['A']),'c':torch.zeros_like(problem['c'])}
            if 'omega' in problem:problem['omega']=torch.zeros_like(problem['omega'])
        if self.revised:problem={**problem,'lipschitz_bound':self._curvature(problem)}
        return problem

    def _class_logits(self, distances):
        shape = (distances.shape[0], self.classes, self.k)
        return self.temperature * torch.logsumexp(-distances.reshape(shape) / self.temperature, dim=-1)

    @torch.no_grad()
    def _metric_spectrum_diagnostics(self, basis, weights):
        """Spectrum of eps*I+V*V.T using only the rank-by-rank Gram matrix.

        V=sqrt(d/r)*Uhat*diag(sqrt(w)). Its nonzero eigenvalues equal those
        of V.T*V, including multiplicities; append d-r exact zero eigenvalues
        before adding eps. For r<d, lambda_min(M)=eps algebraically. This is
        a structural identity, not an eigensolver measurement of a dense M.
        Tiny negative Gram eigenvalues caused by FP32 roundoff are clamped to
        zero, and their magnitude is retained explicitly as a diagnostic.
        """
        normalized = F.normalize(basis.detach(), dim=0)
        factor = normalized.unsqueeze(0)*weights.detach().clamp_min(0).sqrt().unsqueeze(1)
        gram = (self.dim/self.rank)*torch.bmm(factor.transpose(1, 2), factor)
        eigenvalues = torch.linalg.eigvalsh(gram)
        negative_roundoff = F.relu(-eigenvalues[:, 0])
        lowrank = eigenvalues.clamp_min(0)
        spectrum = lowrank+self.eps
        if self.rank < self.dim:
            complement = spectrum.new_full((len(weights), self.dim-self.rank), self.eps)
            spectrum = torch.cat((spectrum, complement), dim=-1)
        probabilities = spectrum/spectrum.sum(-1, keepdim=True)
        lowrank_mass = lowrank.sum(-1, keepdim=True)
        lowrank_probabilities = lowrank/lowrank_mass.clamp_min(torch.finfo(lowrank.dtype).tiny)
        entropy = -(lowrank_probabilities*lowrank_probabilities.clamp_min(torch.finfo(lowrank.dtype).tiny).log()).sum(-1)
        result = {
            'metric_min_eigenvalue': spectrum.amin(-1),
            'metric_min_eigenvalue_structural': weights.new_full((len(weights),), float(self.rank < self.dim)),
            'metric_entropy_rank': (-(probabilities*probabilities.log()).sum(-1)).exp(),
            'metric_participation_rank': spectrum.sum(-1).square()/spectrum.square().sum(-1),
            'metric_lowrank_entropy_rank': torch.where(lowrank_mass.squeeze(-1)>0, entropy.exp(), torch.zeros_like(entropy)),
            'metric_gram_negative_roundoff': negative_roundoff,
        }
        self._finite('checkpoint metric spectrum diagnostics', *result.values())
        return result

    @torch.no_grad()
    def _prototype_separation_diagnostics(self, prototypes, batch):
        """Euclidean spread of normalized prototypes in this checkpoint.

        These are static within/between-class separation measurements. They
        do not imply prototype stability or alignment across seeds/checkpoints.
        """
        normalized = F.normalize(prototypes.detach(), dim=-1)
        count = normalized.shape[1]
        within = (normalized[:, :, None]-normalized[:, None, :]).square().sum(-1).sqrt()
        upper = torch.triu(torch.ones(count, count, dtype=torch.bool, device=within.device), diagonal=1)
        distances = within[:, upper]
        flat = normalized.flatten(0, 1)
        between = (flat[:, None]-flat[None, :]).square().sum(-1).sqrt()
        classes = torch.arange(self.classes, device=flat.device).repeat_interleave(count)
        different = classes[:, None] != classes[None, :]
        # A singleton set has zero within-class spread by definition; it has
        # no pairwise observations. Record that count to distinguish the case
        # from measured collapse of two or more prototypes.
        minimum = distances.min() if distances.numel() else within.new_zeros(())
        mean = distances.mean() if distances.numel() else within.new_zeros(())
        return {
            'prototype_min_within_distance': minimum.expand(batch),
            'prototype_mean_within_distance': mean.expand(batch),
            'prototype_within_pair_count': within.new_full((batch,), distances.numel()),
            'prototype_min_between_distance': between[different].min().expand(batch),
        }

    def forward(self, text: torch.Tensor, vision: torch.Tensor, *, return_solver_state=False,
                return_research_state=False, intervention='full', solver_steps=None,
                relation_override=None, reference_options=None,adaptive_stopping=None,displacement_scale=None):
        if self.inference_only and (self.training or torch.is_grad_enabled()):
            raise ValueError('inference_only geometry requires eval mode and disabled gradients')
        if not isinstance(text,torch.Tensor) or not isinstance(vision,torch.Tensor):
            raise TypeError('Geometry requires paired text and vision embedding tensors')
        if not text.is_floating_point() or not vision.is_floating_point():
            raise TypeError('Geometry embedding tensors must be floating point')
        interventions = {'full', 'base', 'no_preservation', 'identity_relation',
                         'text_to_vision', 'image_to_text', 'override_relation', 'reference',
                         'bias_only','linear_only','equal_budgets','disable_alignment'}
        if intervention not in interventions:
            raise ValueError(f'Unknown same-checkpoint intervention: {intervention!r}')
        if solver_steps is not None and (type(solver_steps) is not int or solver_steps < 0):
            raise ValueError('Inference solver steps must be a nonnegative integer')
        if (intervention == 'override_relation') != (relation_override is not None):
            raise ValueError('An explicit relation override is required only for override_relation')
        if intervention == 'reference' and (reference_options is None or solver_steps is not None):
            raise ValueError('Reference intervention requires reference_options and no fixed solver_steps')
        if intervention != 'reference' and reference_options is not None:
            raise ValueError('Reference options belong only to the reference intervention')
        if intervention == 'reference' and (torch.is_grad_enabled() or self.mode in ('static', 'no_joint', 'conditional_gating')):
            raise ValueError('Reference optimization is inference-only and requires an optimizing geometry mode')
        if self.gate is not None and intervention not in ('full', 'base'):
            raise ValueError('Conditional gating supports only full/base within-checkpoint analysis')
        if displacement_scale is not None and (type(displacement_scale) not in (int,float) or not math.isfinite(displacement_scale) or displacement_scale<0):
            raise ValueError('Intervention displacement_scale must be finite and nonnegative')
        if adaptive_stopping is not None and type(adaptive_stopping) is not bool:
            raise ValueError('adaptive_stopping must be boolean or null')
        adaptive=(self.adaptive_inference['enabled'] and not self.training and not torch.is_grad_enabled()) if adaptive_stopping is None else adaptive_stopping
        if adaptive and (self.training or torch.is_grad_enabled() or solver_steps is not None or intervention in ('base','reference')):
            raise ValueError('Adaptive stopping requires inference with no fixed steps/base/reference override')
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
            base_text_logits=self._class_logits(torch.einsum('bar,r->ba',qt,wt0)+bt)
            base_vision_logits=self._class_logits(torch.einsum('bar,r->ba',qv,wv0)+bv)
            reliability=self._proxy(base_text_logits,base_vision_logits)
            identity = torch.eye(self.anchors, device=text.device, dtype=torch.float32).unsqueeze(0)
            relation=identity.expand(text.shape[0],-1,-1)
            bias=text.new_zeros((text.shape[0],self.anchors))
            if self.relation is not None:
                raw_relation = self.relation(torch.cat((text, vision), dim=-1))
                relation = relation + self.rel_scale * torch.tanh(raw_relation[:, :self.anchors**2].reshape(-1, self.anchors, self.anchors))
                bias = self.rel_scale * torch.tanh(raw_relation[:, self.anchors**2:])
            if intervention == 'identity_relation':
                relation, bias = identity.expand(text.shape[0], -1, -1), torch.zeros_like(bias)
            elif intervention=='bias_only':relation=identity.expand(text.shape[0],-1,-1)
            elif intervention=='linear_only':bias=torch.zeros_like(bias)
            elif intervention == 'override_relation':
                if not isinstance(relation_override, (tuple, list)) or len(relation_override) != 2:
                    raise ValueError('Relation override must contain exactly an R matrix and b vector')
                relation, bias = (torch.as_tensor(value, device=text.device, dtype=torch.float32)
                                  for value in relation_override)
                if relation.shape == (self.anchors, self.anchors):
                    relation = relation.unsqueeze(0).expand(text.shape[0], -1, -1)
                if bias.shape == (self.anchors,):
                    bias = bias.unsqueeze(0).expand(text.shape[0], -1)
                if relation.shape != (text.shape[0], self.anchors, self.anchors) or bias.shape != (text.shape[0], self.anchors):
                    raise ValueError('Relation override must match the batch and anchor dimensions')
                self._finite('intervention relation/bias', relation, bias)
            regularizer = ((relation - identity).square().mean() + bias.square().mean()) * self.rel_reg
            problem = self._build_problem(qt, bt, qv, bv, relation, bias, wt0, wv0,reliability=reliability)
            problem = self._ablation_problem(problem,reliability=reliability)
            if intervention=='disable_alignment':
                problem={**problem,'A':torch.zeros_like(problem['A']),'c':torch.zeros_like(problem['c'])}
                if 'omega' in problem:problem['omega']=torch.zeros_like(problem['omega'])
                problem['lipschitz_bound']=self._curvature(problem)
            elif intervention=='equal_budgets':
                radius=(problem['upper']-problem['base']).reshape(-1,2,self.rank).mean(1)
                radius=torch.cat((radius,radius),dim=-1)
                problem={**problem,'lower':(problem['base']-radius).clamp_min(0),'upper':problem['base']+radius}
                if self.revised:
                    problem['rho_t']=radius[:,:self.rank].mean(-1);problem['rho_v']=radius[:,self.rank:].mean(-1)
                problem['lipschitz_bound']=self._curvature(problem)
            if intervention == 'no_preservation':
                problem = {**problem, 'gamma': torch.zeros_like(problem['gamma'])}
                if self.revised:
                    problem.update(beta_t=torch.zeros_like(problem['beta_t']),beta_v=torch.zeros_like(problem['beta_v']))
                problem['lipschitz_bound']=self._curvature(problem)
            elif intervention in ('text_to_vision', 'image_to_text'):
                lower, upper = problem['lower'].clone(), problem['upper'].clone()
                frozen = slice(0, self.rank) if intervention == 'text_to_vision' else slice(self.rank, None)
                lower[:, frozen] = problem['base'][:, frozen]
                upper[:, frozen] = problem['base'][:, frozen]
                problem = {**problem, 'lower': lower, 'upper': upper}
                if self.revised:
                    problem['rho_t' if intervention=='text_to_vision' else 'rho_v']=torch.zeros_like(problem['rho_t'])
            solution = self._solve(problem, return_trace=return_solver_state,
                                   steps=0 if intervention in ('base', 'reference') else solver_steps,adaptive=adaptive)
            reference_records = None
            if intervention == 'reference':
                from ..utils.optimization import solve_reference
                reference = solve_reference(problem, self.lam, reference_options)
                weights = torch.as_tensor(reference['weights'], device=text.device, dtype=torch.float32)
                objective, gradient = self._objective_and_grad(problem, weights)
                solution.update(weights=weights, objective=objective, gradient=gradient,
                    projected_residual=(weights-self._project(weights-gradient, problem)).abs().amax(dim=-1),
                    constraint_violation=torch.maximum(F.relu(problem['lower']-weights), F.relu(weights-problem['upper'])).amax(dim=-1),
                    trace=[weights] if return_solver_state else [],
                    objective_trace=[objective] if return_solver_state else [], iterations=None,
                    stopping_mode='numerical_reference',iterations_per_sample=torch.tensor(
                        [record['iterations'] for record in reference['records']],device=text.device,dtype=torch.long))
                reference_records = reference['records']
            if self.gate is not None and intervention != 'base':
                features=self.gate(torch.cat((text,vision),dim=-1))
                if self.gate_parameterization=='legacy':features=torch.tanh(features)
                radius=self.radius if not self.revised and self.gate_parameterization=='legacy' else problem['upper']-problem['base']
                displacement=radius*torch.tanh(features@self.gate_mixing)
                weights=self._project(problem['base']+displacement,problem)
                regularizer=(weights-problem['base']).square().mean()*self.rel_reg
                objective,gradient=self._objective_and_grad(problem,weights)
                solution.update(weights=weights,objective=objective,gradient=gradient,
                    projected_residual=(weights-self._project(weights-gradient,problem)).abs().amax(dim=-1),
                    constraint_violation=torch.maximum(F.relu(problem['lower']-weights),F.relu(weights-problem['upper'])).amax(dim=-1),
                    trace=[weights] if return_solver_state else [],
                    objective_trace=[objective] if return_solver_state else [])
            # Validation calibration changes deployed inference, never the next
            # epoch's training objective. Explicit intervention scales are fixed.
            scale=((self.configured_displacement_scale if self.training else
                getattr(self,'_displacement_scale',self.configured_displacement_scale))
                if displacement_scale is None else displacement_scale)
            if isinstance(scale,torch.Tensor) or scale!=1.:
                solution['unscaled_weights']=solution['weights']
                weights=self._project(problem['base']+scale*(solution['weights']-problem['base']),problem)
                objective,gradient=self._objective_and_grad(problem,weights)
                solution.update(weights=weights,objective=objective,gradient=gradient,
                    projected_residual=(weights-self._project(weights-gradient,problem)).abs().amax(-1),
                    constraint_violation=torch.maximum(F.relu(problem['lower']-weights),F.relu(weights-problem['upper'])).amax(-1))
                if self.gate is None:solution['stopping_mode']='post_solve_displacement_match'
                if self.gate is not None:regularizer=(weights-problem['base']).square().mean()*self.rel_reg
            wt, wv = solution['weights'].split(self.rank, dim=-1)
            if self.regularization_space == 'metric_displacement':
                regularizer=(solution['weights']-problem['base']).square().mean()*self.rel_reg
            dt = torch.einsum('bar,br->ba', qt, wt) + bt
            dv = torch.einsum('bar,br->ba', qv, wv) + bv
            base_dt = torch.einsum('bar,br->ba', qt, problem['base'][:, :self.rank]) + bt
            base_dv = torch.einsum('bar,br->ba', qv, problem['base'][:, self.rank:]) + bv
            text_logits, vision_logits = self._class_logits(dt), self._class_logits(dv)
            base_text, base_vision = self._class_logits(base_dt), self._class_logits(base_dv)
            logits = text_logits + vision_logits
            violation = F.relu(problem['h'] - torch.bmm(problem['G'], solution['weights'].unsqueeze(-1)).squeeze(-1))
            selected = problem['preservation_selected']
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
                'mean_projected_residual': solution['projected_residual'].mean().detach(),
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
            # Spectra are audit measurements, not required to classify or train.
            # Existing YAML research/solver flags route these explicit requests.
            if return_research_state or return_solver_state:
                with torch.no_grad():
                    diagnostics['relation_spectral_norm'] = torch.linalg.matrix_norm(relation, ord=2).mean()
                    diagnostics['relation_deviation_spectral_norm'] = torch.linalg.matrix_norm(relation - identity, ord=2).mean()
                    diagnostics['relation_bias_norm'] = torch.linalg.vector_norm(bias, dim=-1).mean()
                    diagnostics['basis_min_singular_t'] = torch.linalg.svdvals(F.normalize(self.basis_t, dim=0)).min()
                    diagnostics['basis_min_singular_v'] = torch.linalg.svdvals(F.normalize(self.basis_v, dim=0)).min()
            has_solver_objective = self.mode not in ('static','no_joint','conditional_gating')
            optimization_ran = has_solver_objective and (intervention == 'reference' or solution['iterations'] > 0)
            diagnostics['optimization_ran']=text.new_tensor(float(optimization_ran))
            diagnostics['solver_iterations_mean']=solution['iterations_per_sample'].float().mean()
            diagnostics['adaptive_stopping']=text.new_tensor(float(solution['stopping_mode']=='adaptive_inference'))
            diagnostics.update({key:value.mean().detach() for key,value in reliability.items() if value.ndim==1})
            if self.revised:
                diagnostics.update({key:problem[key].mean().detach() for key in ('omega','rho_t','rho_v','lambda_t','lambda_v','beta_t','beta_v')})
                diagnostics['strong_convexity_lower_bound']=problem['lambda_vector'].amin().detach()
            if not has_solver_objective:
                for key in ('objective_initial','objective_final','max_projected_residual',
                            'mean_projected_residual',
                            'converged_fraction','step_size_min','step_size_max','lipschitz_bound_max'):
                    diagnostics.pop(key)
            self._finite('scores/regularizer', logits, regularizer)
            output = {'logits': logits, 'relation_regularizer': regularizer,
                      'text_logits': text_logits, 'vision_logits': vision_logits,
                      'base_logits': base_text+base_vision,
                      'base_text_logits': base_text, 'base_vision_logits': base_vision,
                      'weights_t': wt, 'weights_v': wv,
                      'base_weights_t':problem['base'][:,:self.rank],'base_weights_v':problem['base'][:,self.rank:],
                      'reliability_t':reliability['reliability_t'],'reliability_v':reliability['reliability_v'],
                      'diagnostics': diagnostics}
            if return_research_state:
                displacement = (solution['weights']-problem['base']).abs()
                radii = torch.maximum((problem['upper']-problem['base']).abs(),
                                      (problem['lower']-problem['base']).abs())
                bound_t = torch.einsum('bar,br->ba', qt.abs(), radii[:, :self.rank])
                bound_v = torch.einsum('bar,br->ba', qv.abs(), radii[:, self.rank:])
                class_bound = bound_t.reshape(-1, self.classes, self.k).amax(-1)+bound_v.reshape(-1, self.classes, self.k).amax(-1)
                p_t = F.softmax(-dt.reshape(-1, self.classes, self.k)/self.temperature, dim=-1)
                p_v = F.softmax(-dv.reshape(-1, self.classes, self.k)/self.temperature, dim=-1)
                per_sample = {'delta_t': displacement[:, :self.rank].mean(-1),
                    'delta_v': displacement[:, self.rank:].mean(-1),
                    'preservation_penalty': (0.5*problem['gamma']*violation.square()).sum(-1),
                    'selected_t': problem['margin_t']['selected'], 'selected_v': problem['margin_v']['selected'],
                    'objective_initial': solution['initial_objective'], 'objective_final': solution['objective'],
                    'projected_residual': solution['projected_residual'],
                    'constraint_violation': solution['constraint_violation'],
                    'step_size': solution['step_size'], 'lipschitz_bound': solution['lipschitz_bound'],
                    'max_preservation_violation': (violation*selected).amax(-1),
                    'logit_perturbation_bound': class_bound.amax(-1),
                    'anchor_bound_violation': torch.maximum(
                        F.relu((dt-base_dt).abs()-bound_t).amax(-1),
                        F.relu((dv-base_dv).abs()-bound_v).amax(-1)),
                    'assignment_entropy_t': -(p_t*F.log_softmax(-dt.reshape(-1, self.classes, self.k)/self.temperature, dim=-1)).sum(-1).mean(-1),
                    'assignment_entropy_v': -(p_v*F.log_softmax(-dv.reshape(-1, self.classes, self.k)/self.temperature, dim=-1)).sum(-1).mean(-1)}
                per_sample.update({key:value for key,value in reliability.items() if value.ndim==1})
                per_sample['executed_iterations']=solution['iterations_per_sample']
                if self.revised:
                    per_sample.update({key:problem[key] for key in ('omega','rho_t','rho_v','lambda_t','lambda_v','beta_t','beta_v')})
                    per_sample['strong_convexity_lower_bound']=problem['lambda_vector'].amin(-1)
                for suffix,initial,current,margin in (('t',base_text,text_logits,problem['margin_t']),('v',base_vision,vision_logits,problem['margin_v'])):
                    winner=initial.argmax(-1);own=F.one_hot(winner,self.classes).bool()
                    before=initial.gather(1,winner[:,None]).squeeze(1)-initial.masked_fill(own,float('-inf')).amax(-1)
                    after=current.gather(1,winner[:,None]).squeeze(1)-current.masked_fill(own,float('-inf')).amax(-1)
                    per_sample[f'base_classifier_margin_{suffix}']=before
                    per_sample[f'adapted_base_winner_margin_{suffix}']=after
                    per_sample[f'classifier_margin_change_{suffix}']=after-before
                    per_sample[f'base_winner_changed_{suffix}']=current.argmax(-1)!=winner
                    if 'drift_budget' in margin:
                        per_sample[f'drift_budget_{suffix}']=margin['drift_budget']
                for suffix, basis, weights, prototypes in (
                        ('t', self.basis_t, wt, self.prototypes_t),
                        ('v', self.basis_v, wv, self.prototypes_v)):
                    spectrum = self._metric_spectrum_diagnostics(basis, weights)
                    separation = self._prototype_separation_diagnostics(prototypes, text.shape[0])
                    per_sample.update({f'{key}_{suffix}': value for key, value in {**spectrum, **separation}.items()})
                # A sufficient, label-free certificate for all feasible metrics:
                # l0[b]-l0[c] > B[b]+B[c] for every competitor c. B is the
                # class-specific trust-box logit bound, not the actual shift.
                base_logits = base_text+base_vision
                base_winner = base_logits.argmax(-1)
                own = F.one_hot(base_winner, self.classes).bool()
                gaps = base_logits.gather(1, base_winner[:, None])-base_logits
                slack = gaps-class_bound.gather(1, base_winner[:, None])-class_bound
                per_sample['argmax_base_margin'] = gaps.masked_fill(own, float('inf')).amin(-1)
                per_sample['argmax_certificate_slack'] = slack.masked_fill(own, float('inf')).amin(-1)
                per_sample['argmax_stability_certified'] = per_sample['argmax_certificate_slack'] > 0
                per_sample['logit_bound_violation'] = F.relu((logits-base_logits).abs()-class_bound).amax(-1)
                per_sample.update({f'class_logit_bound_{index}': class_bound[:, index] for index in range(self.classes)})
                output['research_state'] = {'relation': relation.detach(), 'bias': bias.detach(),
                    'per_sample': {key: value.detach() for key, value in per_sample.items()},
                    'class_logit_bounds': class_bound.detach(), 'reference_records': reference_records,
                    'intervention': intervention, 'iterations': solution['iterations'],
                    'stopping_mode':solution['stopping_mode'],
                    'optimization_ran': optimization_ran}
            if return_solver_state:
                if not has_solver_objective:
                    for key in ('gradient','projected_residual','step_size','lipschitz_bound'):
                        solution.pop(key)
                output['solver_state'] = {**solution, 'problem': problem,'optimization_ran':optimization_ran,
                                          'objective_kind':'reference_only' if self.gate is not None else 'mode_objective',
                                          'base_text_logits': base_text, 'base_vision_logits': base_vision,
                                          'anchor_distances_t': dt, 'anchor_distances_v': dv}
            return output
