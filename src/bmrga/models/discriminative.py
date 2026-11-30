"""Task-oriented, coupled metric correction using a strongly convex surrogate.

The finite unrolled projected-gradient solver is approximate. The objective is
soft-target CE, not a quadratic program. Final predictions use exact prototype
logits; the evidence head never contributes an additive classification logit.
"""
from __future__ import annotations

import logging
import torch
from torch.nn import functional as F

from .metric import PrototypeMetric
from .evidence import EvidenceHeads, evidence_features,entropy_reliability
from ..utils.discriminative_config import MODES,validate_discriminative_geometry


class DiscriminativeGeometry(PrototypeMetric):
    """Discriminative correction with shared PSD/prototype primitives."""
    def __init__(self, dim, classes, subprototypes, rank, params, mode='bmrga'):
        if mode not in MODES:
            raise ValueError(f'Discriminative geometry mode must be one of {MODES}')
        validate_discriminative_geometry(params)
        options=params['discriminative']
        super().__init__(dim, classes, subprototypes, rank, params)
        self.mode, self.options, self.stage = mode, options, 'joint'
        self.steps=params['qp_steps']
        self.step=float(params['qp_step_size'])
        self.step_safety=float(params['qp_step_safety'])
        self.lipschitz_floor=float(params['qp_lipschitz_floor'])
        self.stationarity_tolerance=float(params['qp_stationarity_tolerance'])
        self.step_policy=params['qp_step_policy']
        self.backtracking=params.get('backtracking')
        self.lam=float(params['proximal_strength'])
        self.radius=float(params['trust_radius'])
        self.beta = 0. if mode == 'no_preservation' else float(params['preservation_strength'])
        self.evidence_temperature=float(options.get('evidence_temperature',1.))
        self.heads = (None if mode == 'static' else EvidenceHeads(dim, classes, self.anchors,
            options['evidence_hidden_dim'], options['correctness_hidden_dim'],
            correctness=mode not in ('no_car', 'jde_only', 'entropy_reliability'),
            evidence_scope={'text_evidence':'text','image_evidence':'vision'}.get(mode,'joint'),direct_correction=mode=='direct_logit'))
        if mode=='fixed_evidence':
            prior=options.get('fixed_evidence')
            if prior is None or len(prior)!=classes:
                raise ValueError('Fixed evidence requires an explicit train-only prior or uniform distribution')
        self.register_buffer('_displacement_scale', torch.tensor(float(options['displacement_scale'])))
        if self.heads is not None:
            # Equal parameter budget: Full and conditional gating use the same
            # trained evidence/CAR heads. This fixed dense readout has no padding
            # or dormant trainable parameters; all evidence features contribute.
            rows = torch.arange(1, options['evidence_hidden_dim']+classes+3, dtype=torch.float32)
            cols = torch.arange(1, 2*rank+1, dtype=torch.float32)
            self.register_buffer('gate_readout', F.normalize(torch.cos(rows[:, None]*cols[None, :]*2**.5), dim=0))
        logging.info('Discriminative geometry | mode=%s | rank=%d | fixed proximal=%g | radius=%g',
                     mode, rank, self.lam, self.radius)
        self.configure_stage('joint')

    @property
    def has_car(self):
        return self.heads is not None and self.heads.correctness is not None

    def configure_stage(self, stage):
        if stage not in ('base', 'evidence', 'joint', 'car'):
            raise ValueError('Unknown discriminative training stage')
        self.stage = stage
        for name, parameter in self.named_parameters():
            is_head = name.startswith('heads.')
            is_car = name.startswith('heads.correctness.')
            is_correction=name.startswith('heads.correctness_readout.')
            parameter.requires_grad_(
                (not is_head) if stage == 'base' else
                (is_head and not is_car and not is_correction) if stage == 'evidence' and self.heads is not None else
                (not is_head) if stage == 'evidence' else
                is_car if stage == 'car' else not is_car)

    def _linearization(self, q, offset, base):
        distances = torch.einsum('bar,br->ba', q, base) + offset
        logits = self._class_logits(distances)
        responsibilities = (-distances.reshape(-1, self.classes, self.k)/self.temperature).softmax(-1)
        jacobian = -(responsibilities[..., None]*q.reshape(-1, self.classes, self.k, self.rank)).sum(2)
        return logits, jacobian, distances

    def build_problem(self, qt, qv, ot, ov, base_t, base_v, target, reliability,
                      *, independent=False, beta=None, radius_scale=1.):
        lt, jt, _ = self._linearization(qt, ot, base_t)
        lv, jv, _ = self._linearization(qv, ov, base_v)
        base = torch.cat((base_t, base_v), -1)
        drift_t, drift_v = self._drift_data(qt, ot, base_t), self._drift_data(qv, ov, base_v)
        gt, ht, st = (drift_t[key] for key in ('coeff','target','selected'))
        gv, hv, sv = (drift_v[key] for key in ('coeff','target','selected'))
        zeros_t, zeros_v = torch.zeros_like(gt), torch.zeros_like(gv)
        constraints = torch.cat((torch.cat((gt, zeros_t), -1), torch.cat((zeros_v, gv), -1)), 1)
        strength = self.beta if beta is None else beta
        penalty = strength*torch.cat(((reliability[:, 0]*st)[:, None].expand(-1, gt.shape[1]),
                                      (reliability[:, 1]*sv)[:, None].expand(-1, gv.shape[1])), 1)
        jacobian = torch.cat((jt, jv), -1)
        lower,upper=(base-self.radius*radius_scale).clamp_min(0),base+self.radius*radius_scale
        power=self.options['preservation_power']
        maximum_violation=F.relu(torch.cat((ht,hv),1)-torch.minimum(constraints*lower[:,None],constraints*upper[:,None]).sum(-1))
        curvature=penalty*(power*(power-1)/2)*maximum_violation.pow(power-2)
        # ||H_softmax||_2 <= 1/2 and ||A||_2^2 <= ||A||_F^2.
        # The attached bound also covers the block-diagonal independent control.
        bound = self.lam + .5*target.sum(-1)*jacobian.square().sum((1, 2)) + (curvature[..., None]*constraints.square()).sum((1, 2))
        result={'base': base, 'lower': lower,'upper': upper, 'baseline': lt+lv, 'jacobian': jacobian,
                'target': target, 'constraints': constraints, 'rhs': torch.cat((ht, hv), 1),
                'penalty': penalty, 'preservation_power':power,'lipschitz_bound': bound, 'independent': independent,
                'anchor_q_t':qt,'anchor_q_v':qv,'anchor_offset_t':ot,'anchor_offset_v':ov}
        if self.mode=='alignment':
            # Matched identity-relation anchor alignment, not a historical run.
            # The remaining box/proximal/CAR/drift contract is unchanged.
            alignment=torch.cat((qt,-qv),-1)
            result.update(alignment_matrix=alignment,alignment_offset=ot-ov,
                lipschitz_bound=self.lam+alignment.square().sum((1,2))+
                    (curvature[...,None]*constraints.square()).sum((1,2)))
        return result

    def objective_and_grad(self, problem, weights):
        delta = weights-problem['base']
        j = problem['jacobian']
        if 'alignment_matrix' in problem:
            residual=torch.einsum('bar,br->ba',problem['alignment_matrix'],weights)+problem['alignment_offset']
            ce=.5*residual.square().sum(-1)
            gradient=torch.einsum('bar,ba->br',problem['alignment_matrix'],residual)
        elif problem['independent']:
            jt, jv = j.split(self.rank, -1)
            dt, dv = delta.split(self.rank, -1)
            scores = torch.stack((problem['baseline']+torch.einsum('bcr,br->bc', jt, dt),
                                  problem['baseline']+torch.einsum('bcr,br->bc', jv, dv)), 1)
            residual = scores.softmax(-1)*problem['target'].sum(-1)[:, None, None]-problem['target'][:, None]
            ce = -(problem['target'][:, None]*scores.log_softmax(-1)).sum((1, 2))
            gradient = torch.cat((torch.einsum('bcr,bc->br', jt, residual[:, 0]),
                                  torch.einsum('bcr,bc->br', jv, residual[:, 1])), -1)
        else:
            scores = problem['baseline']+torch.einsum('bcr,br->bc', j, delta)
            ce = -(problem['target']*scores.log_softmax(-1)).sum(-1)
            gradient = torch.einsum('bcr,bc->br', j, scores.softmax(-1)*problem['target'].sum(-1,keepdim=True)-problem['target'])
        violation = F.relu(problem['rhs']-torch.einsum('bar,br->ba', problem['constraints'], weights))
        power=problem['preservation_power']
        weighted = (power/2)*problem['penalty']*violation.pow(power-1)
        value = ce+.5*self.lam*delta.square().sum(-1)+.5*(problem['penalty']*violation.pow(power)).sum(-1)
        gradient = gradient+self.lam*delta-torch.einsum('bar,ba->br', problem['constraints'], weighted)
        return value, gradient

    def _local_curvature(self,problem,weights):
        """Pointwise estimate, not a bound along the entire proposed step.

        Backtracking checks the actual objective. Inactive quartic hinges need
        not impose their worst curvature anywhere else in the trust box.
        """
        violation=F.relu(problem['rhs']-torch.einsum('bar,br->ba',problem['constraints'],weights))
        power=problem['preservation_power']
        curvature=(power*(power-1)/2)*problem['penalty']*violation.pow(power-2)
        if power==2:curvature=curvature*(violation>0)
        primary=(problem['alignment_matrix'].square().sum((1,2)) if 'alignment_matrix' in problem else
                 .5*problem['target'].sum(-1)*problem['jacobian'].square().sum((1,2)))
        return self.lam+primary+(curvature[...,None]*problem['constraints'].square()).sum((1,2))

    def _backtracking_step(self,problem,weights,value,gradient):
        settings=self.backtracking
        local=self._local_curvature(problem,weights)
        step=torch.minimum(torch.full_like(local,self.step),self.step_safety/local.clamp_min(self.lipschitz_floor))
        reductions=torch.zeros_like(local,dtype=torch.long)
        # Acceptance is discrete. Keep the selected step/iterate attached for
        # differentiation of the finite algorithm on a fixed branch. Rejected
        # trial objectives do not build a second-order autograd graph.
        for trial in range(settings['max_trials']):
            with torch.no_grad():
                candidate=self._project(weights-step[:,None]*gradient,problem)
                proposed,_=self.objective_and_grad(problem,candidate)
                tolerance=settings['roundoff_factor']*torch.finfo(weights.dtype).eps*(1+value.abs())
                limit=value+settings['armijo']*(gradient*(candidate-weights)).sum(-1)+tolerance
                accepted=torch.isfinite(proposed)&torch.isfinite(candidate).all(-1)&(proposed<=limit)
            if bool(accepted.all()):
                return self._project(weights-step[:,None]*gradient,problem),step,reductions,local
            if trial+1<settings['max_trials']:
                reductions=reductions+(~accepted).to(torch.long)
                step=torch.where(accepted,step,step*settings['contraction'])
        raise RuntimeError('DGO backtracking exhausted max_trials without sufficient decrease; retain diagnostics and inspect the frozen problem')

    def solve(self, problem, steps, *, trace=False):
        if type(steps) is not int or steps<0:raise ValueError('DGO steps must be a nonnegative integer')
        step = torch.minimum(torch.full_like(problem['lipschitz_bound'], self.step),
                             self.step_safety/problem['lipschitz_bound'].clamp_min(self.lipschitz_floor))
        weights = problem['base']
        initial, _ = self.objective_and_grad(problem, weights)
        history = [initial] if trace else []
        weight_trace = [weights] if trace else []
        previous=weights
        step_trace=[step] if trace else []
        backtracks=torch.zeros_like(step,dtype=torch.long)
        backtrack_trace=[backtracks] if trace else []
        local=problem['lipschitz_bound']
        local_trace=[local] if trace else []
        for _ in range(steps):
            value, gradient = self.objective_and_grad(problem, weights)
            previous=weights
            if self.step_policy=='backtracking':
                weights,step,reductions,local=self._backtracking_step(problem,weights,value,gradient)
                backtracks=backtracks+reductions
            else:
                reductions=torch.zeros_like(backtracks)
                weights = self._project(weights-step[:, None]*gradient, problem)
            if trace:
                history.append(self.objective_and_grad(problem, weights)[0])
                weight_trace.append(weights)
                step_trace.append(step);backtrack_trace.append(reductions);local_trace.append(local)
        value, gradient = self.objective_and_grad(problem, weights)
        # A unit-step projected mapping avoids false zero residuals when the
        # conservative solver step rounds an FP32 update back to the same w.
        residual = weights-self._project(weights-gradient, problem)
        stalled=((weights==previous).all(-1)&(residual.norm(dim=-1)>self.stationarity_tolerance)
                 if steps else torch.zeros(weights.shape[0],device=weights.device,dtype=torch.bool))
        self._finite('DGO solve', weights, value, gradient, residual, step, local)
        return weights, {'initial_objective': initial, 'objective': value, 'gradient': gradient,
                         'projected_residual': residual.norm(dim=-1), 'step_size': step,
                         'precision_stalled':stalled,'trace': history, 'weight_trace': weight_trace, 'iterations': steps,
                         'step_policy':self.step_policy,'backtracks':backtracks,'local_lipschitz_bound':local,
                         'step_trace':step_trace,'backtrack_trace':backtrack_trace,'local_bound_trace':local_trace}

    def forward(self, text, vision, *, return_solver_state=False, return_research_state=False,
                intervention='full', solver_steps=None, relation_override=None, reference_options=None,
                adaptive_stopping=None, displacement_scale=None, evidence_override=None,
                reliability_override=None, radius_scale=1., evidence_temperature=None):
        if relation_override is not None or adaptive_stopping:
            raise ValueError('DGO has no affine relation or adaptive-stopping policy')
        if reference_options is not None:
            raise ValueError('Use the independent smooth-convex reference in discriminative diagnostics, not the historical QP reference')
        if intervention not in ('full', 'base', 'disable_adaptation', 'disable_preservation', 'uniform_evidence',
                                'uniform_reliability', 'entropy_reliability', 'independent',
                                'text_side_only', 'vision_side_only'):
            raise ValueError(f'Unsupported discriminative intervention: {intervention}')
        if type(radius_scale) not in (int, float) or not 0 < radius_scale < float('inf'):
            raise ValueError('radius_scale must be finite and positive')
        text, vision = F.normalize(text.float(), dim=-1), F.normalize(vision.float(), dim=-1)
        qt, ot = self._anchors(text, self.prototypes_t, self.basis_t)
        qv, ov = self._anchors(vision, self.prototypes_v, self.basis_v)
        bt = self._expand_base(F.softplus(self.raw_base_t)+self.base_offset, text.shape[0])
        bv = self._expand_base(F.softplus(self.raw_base_v)+self.base_offset, text.shape[0])
        lt, _, dt = self._linearization(qt, ot, bt)
        lv, _, dv = self._linearization(qv, ov, bv)
        base_logits = lt+lv
        evidence = self.heads(evidence_features(text, vision, lt, lv, dt, dv)) if self.heads is not None else {}
        temperature=self.evidence_temperature if evidence_temperature is None else evidence_temperature
        if type(temperature) not in (int,float) or not 0<temperature<float('inf'):
            raise ValueError('Evidence temperature must be finite and positive')
        target = (evidence['evidence_logits']/temperature).softmax(-1) if evidence else base_logits.softmax(-1)
        reliability = (evidence['correctness_logits'].sigmoid() if self.has_car else base_logits.new_ones((len(text),2)))
        if self.mode=='fixed_evidence':
            target=base_logits.new_tensor(self.options['fixed_evidence']).expand_as(base_logits)
        if self.mode=='entropy_reliability':
            reliability=torch.stack([entropy_reliability(scores) for scores in (lt,lv)],-1)
        if intervention == 'uniform_evidence':
            target = torch.full_like(target, 1/self.classes)
        if intervention == 'uniform_reliability':
            reliability = torch.ones_like(reliability)
        if intervention == 'entropy_reliability':
            reliability = torch.stack([entropy_reliability(scores) for scores in (lt,lv)],-1)
        if evidence_override is not None:
            if evidence_override.shape != target.shape or not torch.isfinite(evidence_override).all() or (evidence_override < 0).any() or not torch.allclose(evidence_override.sum(-1), torch.ones_like(target[:, 0])):
                raise ValueError('Evidence override must be a normalized nonnegative distribution')
            target = evidence_override
        if reliability_override is not None:
            if reliability_override.shape != reliability.shape or not torch.isfinite(reliability_override).all() or (reliability_override < 0).any() or (reliability_override > 1).any():
                raise ValueError('Reliability override must lie in [0,1] with shape [batch,2]')
            reliability = reliability_override
        problem = self.build_problem(qt, qv, ot, ov, bt, bv, target, reliability,
            independent=self.mode == 'independent' or intervention == 'independent',
            beta=0. if intervention == 'disable_preservation' else self.beta, radius_scale=radius_scale)
        if intervention in ('text_side_only','vision_side_only'):
            fixed=slice(self.rank,None) if intervention=='text_side_only' else slice(None,self.rank)
            # Fix the other metric throughout optimization, rather than solving
            # jointly and discarding half of the solution afterwards.
            mask=torch.ones_like(problem['base'])
            mask[:,fixed]=0.
            problem['lower']=mask*problem['lower']+(1-mask)*problem['base']
            problem['upper']=mask*problem['upper']+(1-mask)*problem['base']
        steps = self.steps if solver_steps is None else solver_steps
        if type(steps) is not int or steps < 0:
            raise ValueError('solver_steps must be a nonnegative integer')
        enabled = self.stage == 'joint' and self.mode not in ('static', 'jde_only','direct_logit') and intervention not in ('base', 'disable_adaptation')
        gate = self.mode in ('conditional_gating', 'displacement_matched_gating')
        if enabled and gate:
            features = torch.cat((evidence['evidence_hidden'], evidence['evidence_logits'], reliability), -1)
            delta = torch.tanh(features@self.gate_readout)*self.radius
            scale = self._displacement_scale if displacement_scale is None else displacement_scale
            weights = self._project(problem['base']+scale*delta, problem)
            _, state = self.solve(problem, 0, trace=return_solver_state)
            state.update(objective=self.objective_and_grad(problem, weights)[0], iterations=0)
        else:
            weights, state = self.solve(problem, steps if enabled else 0, trace=return_solver_state)
        wt, wv = weights.split(self.rank, -1)
        if intervention == 'text_side_only':
            wv = bv
        elif intervention == 'vision_side_only':
            wt = bt
        weights = torch.cat((wt, wv), -1)
        if enabled and gate:
            value,gradient=self.objective_and_grad(problem,weights)
            residual=weights-self._project(weights-gradient,problem)
            state.update(objective=value,gradient=gradient,projected_residual=residual.norm(dim=-1))
        text_logits = self._class_logits(torch.einsum('bar,br->ba', qt, wt)+ot)
        vision_logits = self._class_logits(torch.einsum('bar,br->ba', qv, wv)+ov)
        logits = text_logits+vision_logits
        direct_delta=None
        if self.mode=='direct_logit' and self.stage=='joint' and intervention not in ('base','disable_adaptation'):
            correction=evidence['direct_correction_logits']
            direct_delta=correction-correction.mean(-1,keepdim=True)
            scale=self._displacement_scale if displacement_scale is None else displacement_scale
            logits=base_logits+scale*direct_delta
        if evidence and (self.mode == 'jde_only' and self.stage != 'base' or self.stage == 'evidence'):
            logits = evidence['evidence_logits']
        linearized = problem['baseline']+torch.einsum('bcr,br->bc', problem['jacobian'], weights-problem['base'])
        self._finite('DGO output', logits, target, reliability, weights)
        violation = torch.maximum(F.relu(problem['lower']-weights), F.relu(weights-problem['upper'])).amax(-1)
        output = {'logits': logits, 'base_logits': base_logits, 'base_text_logits': lt, 'base_vision_logits': lv,
                  'text_logits': text_logits, 'vision_logits': vision_logits,
                  'relation_regularizer': logits.new_zeros(()), 'weights_t': wt, 'weights_v': wv,
                  'base_weights_t': bt, 'base_weights_v': bv, 'reliability_t': reliability[:, 0],
                  'reliability_v': reliability[:, 1], 'evidence_logits': evidence.get('evidence_logits'),
                  'correctness_logits': evidence.get('correctness_logits'), 'training_stage': self.stage,
                  'direct_logit_correction':direct_delta,'geometry_mode':self.mode,
                  'diagnostics': {'delta_t': (wt-bt).abs().mean(), 'delta_v': (wv-bv).abs().mean(),
                    'constraint_violation': violation.max(), 'linearization_error': (text_logits+vision_logits-linearized).abs().mean(),
                    'max_projected_residual': state['projected_residual'].max(),
                    'inner_objective': state['objective'].mean(), 'min_metric_weight': weights.min(),
                    'precision_stalled_fraction':state['precision_stalled'].float().mean(),
                    'min_step_size':state['step_size'].min(),'max_lipschitz_bound':problem['lipschitz_bound'].max(),
                    'mean_backtracks':state['backtracks'].float().mean(),
                    'mean_gradient_norm':state['gradient'].norm(dim=-1).mean(),
                    'converged_fraction':(state['projected_residual']<=self.stationarity_tolerance).float().mean(),
                    'max_local_curvature':state['local_lipschitz_bound'].max()}}
        if return_research_state:
            output['observable_features']=evidence_features(text,vision,lt,lv,dt,dv)
        if return_solver_state:
            output['solver_state'] = {**state, 'problem': problem, 'weights': weights,
                'optimization_ran': enabled and not gate and steps>0,
                'objective_kind':'identity_anchor_alignment' if self.mode=='alignment' else
                    'direct_logit_control_no_solver' if self.mode=='direct_logit' else 'soft_target_ce_surrogate'}
        if return_research_state:
            optimization_ran=enabled and not gate and steps>0
            coupling=None
            if optimization_ran and self.mode!='alignment':
                jt,jv=problem['jacobian'].split(self.rank,-1)
                probabilities=linearized.softmax(-1)
                centered=jv-torch.einsum('bc,bcr->br',probabilities,jv)[:,None]
                cross=torch.einsum('bcr,bcs->brs',jt,probabilities[...,None]*centered)*target.sum(-1)[:,None,None]
                coupling=(torch.zeros_like(cross) if problem['independent'] else cross).square().sum((1,2)).sqrt()
            output['research_state'] = {'evidence': target, 'reliability': reliability,
                'modulation_direction':delta if enabled and gate else direct_delta,
                'linearized_logits': linearized, 'linearization_error': (text_logits+vision_logits-linearized).abs().amax(-1),
                'ce_cross_hessian_norm':coupling,
                'max_anchor_drift_violation':F.relu(problem['rhs']-torch.einsum('bar,br->ba',problem['constraints'],weights)).amax(-1),
                'optimization_ran': optimization_ran, 'iterations': state['iterations']}
            if optimization_ran and self.mode=='alignment':
                cross=-torch.einsum('bar,bas->brs',qt,qv)
                output['research_state']['alignment_cross_hessian_norm']=cross.square().sum((1,2)).sqrt()
        return output
