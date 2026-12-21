"""Shared encoders with version-separated PR-DGO and functional controls."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn

from diverge.encoders import DualEncoders
from diverge.execution import autocast_context
from diverge.records import digest
from diverge.core.evidence import (
    LocalEvidence,
    DirectedEstimators,
    CalibrationState,
    local_features,
    recipient_targets,
    js_divergence,
)
from diverge.core.geometry import (
    PrototypeGeometry,
    make_problem,
    solve,
    objective_gradient,
    projected_residual,
    finite,
)


def principal_variant(cfg):
    return {'kind': 'geometry', 'objective': 'anchor', 'transfer': cfg['transfer']['policy'],
            'anchor_mix': cfg['geometry']['anchor_mix'], 'coupling': 'conditional' if cfg['geometry']['coupling_maximum']>0 else 'none',
            'coupling_maximum': cfg['geometry']['coupling_maximum'],
            'dynamic': cfg['dynamic']['policy'], 'nonharm': cfg['training']['loss']['nonharm'],
            'degraded': cfg['degradation']['train_enabled']}


class RecipientClassifier(nn.Module):
    def __init__(self, cfg, base_cfg, variant=None, *, encoders=None):
        super().__init__()
        self.cfg, self.base_cfg = copy.deepcopy(cfg), copy.deepcopy(base_cfg)
        recipe = {**principal_variant(cfg), 'recipient': 'vision', 'direction': 'both'}
        self.variant = recipe if variant is None else copy.deepcopy(variant)
        if set(self.variant) != set(recipe):
            raise ValueError('Incomplete recipient recipe')
        if self.variant['recipient'] not in ('both', 'text', 'vision'):
            raise ValueError('Unknown recipient')
        if self.variant['direction'] not in ('both', 'text_to_vision', 'vision_to_text'):
            raise ValueError('Unknown transfer direction')
        self.cfg['training']['loss']['nonharm']=self.variant['nonharm']
        self.cfg['degradation']['train_enabled']=self.variant['degraded']
        self.precision = base_cfg['training']['precision']
        g, e = cfg['geometry'], cfg['evidence'];self.classes, self.k = g['classes'], g['prototypes']
        actual = copy.deepcopy(base_cfg)
        actual['model'].update(embed_dim=g['dim'], num_classes=g['classes'],
                               subprototypes_per_class=g['prototypes'], metric_rank=g['rank'])
        self.encoders = DualEncoders(actual) if encoders is None else encoders
        self.calibration = CalibrationState()
        self.register_buffer('class_support', torch.zeros((2, self.classes), dtype=torch.long))
        self.control = None
        self.geometry = PrototypeGeometry(g['dim'], self.classes, self.k, g['rank'], g)
        feature_dim = g['dim'] + 2*self.classes + self.classes*self.k + 2
        self.local_heads = nn.ModuleList([LocalEvidence(feature_dim, self.classes, self.k, e['hidden']) for _ in range(2)])
        self.estimators = DirectedEstimators(feature_dim, self.classes, e['car_hidden'], e['utility_hidden'])
        control_dim = 2*feature_dim + 4*self.classes + 4*self.classes*self.k + 7
        kind = self.variant['kind']
        if kind in ('direct_logit','metric_gate'):
            outputs = self.classes if kind=='direct_logit' else 2*g['rank']
            self.control = nn.Sequential(nn.Linear(control_dim,e['control_hidden']), nn.GELU(), nn.Linear(e['control_hidden'],outputs))
        elif kind=='bias':self.control = nn.Linear(1,self.classes,bias=False)
        elif kind=='scalar':
            if self.classes!=2:raise ValueError('Scalar binary correction requires C=2')
            self.control = nn.Sequential(nn.Linear(2,e['control_hidden']), nn.GELU(), nn.Linear(e['control_hidden'],1))
        elif kind not in ('geometry','static','evidence_only'):
            raise ValueError('Unimplemented DIVERGE control kind')
        self.register_buffer('posthoc_control_scale', torch.ones(2))
        self.stage = 'base'
        self.configure_stage('base')
        self.register_buffer('_direction_recipe', torch.tensor(list(bytes.fromhex(digest(self.variant))), dtype=torch.uint8))

    def configure_support(self, counts):
        values = torch.as_tensor(counts, device=self.class_support.device, dtype=torch.long)
        if values.shape != (self.classes,) or (values<0).any():raise ValueError('Fit-role class support is invalid')
        self.class_support.copy_(values[None].expand_as(self.class_support))

    def auxiliary_parameters(self):
        return {'car': list(self.estimators.car.parameters()), 'utility': list(self.estimators.utility_heads.parameters())}

    def configure_stage(self, stage):
        if stage not in ('base','evidence','joint'):raise ValueError('Unknown DIVERGE curriculum stage')
        self.stage = stage
        self.requires_grad_(False)
        if stage in ('base','joint'):self.geometry.requires_grad_(True)
        if stage in ('evidence','joint'):self.local_heads.requires_grad_(True)
        if stage=='joint' and self.control is not None:self.control.requires_grad_(True)
        if stage in ('base','joint'):
            for name,param in self.encoders.named_parameters():
                frozen = (name.startswith('text.') and self.base_cfg['model']['freeze_text'] or
                          name.startswith('vision.') and self.base_cfg['model']['freeze_vision'])
                param.requires_grad_(not frozen)
        for parameter in self.auxiliary_parameters()['car'] + self.auxiliary_parameters()['utility']:
            parameter.requires_grad_(False)
        self.train(self.training)
        return self

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self,'stage') and self.stage=='evidence':self.encoders.eval()
        if getattr(self,'estimators',None) is not None:self.estimators.eval()
        return self

    def encode_modalities(self, input_ids, attention_mask, pixel_values):
        if input_ids is None or attention_mask is None or pixel_values is None:
            raise ValueError('Raw missing-modality encoding is unsupported; provide both inputs or use explicit encoded masks')
        with autocast_context(self.precision,input_ids.device):
            text,vision = self.encoders(input_ids,attention_mask,pixel_values)
        return {'text':text,'vision':vision}

    def _budgets(self, evidence, intervention):
        g=self.cfg['geometry'];d=self.cfg['dynamic'];r=evidence['reliability'];gate=evidence['gate']
        radius=torch.full_like(r,g['radius']);lam=torch.full_like(r,g['proximal'])
        dynamic='fixed' if intervention=='fixed_budgets' else self.variant['dynamic']
        if dynamic in ('radius','both'):radius=d['radius_min']+(d['radius_max']-d['radius_min'])*gate*(1-r)
        if dynamic in ('cost','both'):lam=d['proximal_min']+(d['proximal_max']-d['proximal_min'])*r
        coupling=self.variant['coupling']
        gamma=torch.zeros_like(r[:,0])
        if intervention not in ('zero_coupling','independent') and coupling=='constant':gamma=gamma+self.variant['coupling_maximum']
        if intervention not in ('zero_coupling','independent') and coupling=='conditional':
            agreement=1-js_divergence(evidence['p'][:,0],evidence['p'][:,1])/math.log(2)
            gamma=self.variant['coupling_maximum']*(gate[:,0]*gate[:,1]).sqrt()*agreement.clamp(0,1)
        qualified=bool(self.calibration.car_available.all() and self.calibration.utility_available.all() and self.calibration.class_available.all())
        disabled=dynamic!='fixed' and not qualified
        if disabled:
            radius=torch.full_like(r,g['radius']);lam=torch.full_like(r,g['proximal'])
        return radius,lam,gamma,disabled

    @staticmethod
    def control_features(local, evidence):
        return torch.cat((local[0]['features'],local[1]['features'],evidence['p'].flatten(1),
            evidence['raw_h'].flatten(1),evidence['q'].flatten(1),evidence['h'].flatten(1),
            evidence['reliability'],evidence['utility'],evidence['gate'],
            js_divergence(evidence['p'][:,0],evidence['p'][:,1])[:,None]),-1)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        expected = torch.tensor(list(bytes.fromhex(digest(self.variant))), dtype=torch.uint8)
        actual = state_dict.get('_direction_recipe')
        if actual is None or not torch.equal(actual.detach().cpu(), expected):
            raise ValueError('Checkpoint recipient, direction or objective differs from the model')
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def classify_embeddings(self, encoded, *, adapt=None, solver_steps=None, intervention='full',
                            donor_indices=None, reliability_override=None, utility_override=None,
                            h_override=None, q_override=None, radius_override=None,
                            proximal_override=None, control_scale=None, solver_on_static=False,anchor_mix_override=None,
                            donor_context=None, recipient_override=None, direction_override=None, transfer_override=None, coupling_override=None):
        supported={'full','base','disable_adaptation','no_transfer','base_anchors','uniform_anchors',
            'uniform_evidence','uniform_reliability','entropy_reliability','text_to_vision','vision_to_text',
            'fixed_budgets','zero_coupling','text_side_only','vision_side_only','independent','disable_preservation'}
        if intervention not in supported:raise ValueError('Unknown DIVERGE inference intervention')
        if not {'text','vision'}.issubset(encoded) or encoded['text'] is None or encoded['vision'] is None:
            raise ValueError('Explicit encoded tensors and optional [B,2] presence mask are required')
        text,vision=encoded['text'].float(),encoded['vision'].float()
        if text.shape!=vision.shape or text.ndim!=2:raise ValueError('Paired embeddings must share [B,d]')
        present=encoded.get('present',torch.ones((len(text),2),dtype=torch.bool,device=text.device))
        if present.shape!=(len(text),2) or present.dtype!=torch.bool or not present.any(-1).all():
            raise ValueError('Presence mask must retain at least one observed modality per sample')
        if not present.all() and self.variant['kind'] in ('direct_logit','metric_gate','scalar','bias'):
            raise ValueError('This control requires both observed modalities; missing-input inference is unsupported')
        enabled=self.stage=='joint' if adapt is None else adapt
        enabled=enabled and intervention not in ('base','disable_adaptation') and solver_steps!=0
        with torch.autocast(device_type=text.device.type,enabled=False):
            if intervention=='disable_preservation':raise ValueError('Preservation is not a component of principal DIVERGE')
            coefficients=self.geometry.coefficients(text,vision)
            local=[self.local_heads[m](local_features(z,coefficients[m])) for m,z in enumerate((text,vision))]
            transfer='none' if intervention=='no_transfer' else (transfer_override or self.variant['transfer'])
            alpha=self.variant['anchor_mix']
            if anchor_mix_override is not None:
                if not math.isfinite(anchor_mix_override) or not 0<=anchor_mix_override<=1:raise ValueError('Anchor mixture override must be in [0,1]')
                alpha=float(anchor_mix_override)
            if intervention=='base_anchors':alpha=0.
            if intervention=='uniform_anchors':
                alpha=1.
                h_override=torch.full_like(coefficients[0]['h0'][:,None].expand(-1,2,-1,-1),1/self.k)
            if intervention=='uniform_evidence':
                q_override=torch.full((len(text),2,self.classes),1/self.classes,device=text.device,dtype=text.dtype)
            if intervention=='uniform_reliability':reliability_override=torch.ones((len(text),2),device=text.device)
            if intervention=='entropy_reliability':
                probability=torch.stack([x['logits'].softmax(-1) for x in coefficients],1)
                reliability_override=(1+ (probability*probability.clamp_min(1e-12).log()).sum(-1)/math.log(self.classes)).clamp(0,1)
            direction = direction_override or self.variant['direction']
            if intervention in ('text_to_vision', 'vision_to_text'): direction = intervention
            if direction not in ('both','text_to_vision','vision_to_text'): raise ValueError('Unknown direction policy')
            allowed = None if direction == 'both' else text.new_tensor([0.,1.] if direction == 'text_to_vision' else [1.,0.])
            evidence=recipient_targets(local,coefficients,self.estimators,self.calibration,
                {**self.cfg['evidence'],**self.cfg['transfer']},self.class_support>=self.cfg['evidence']['minimum_class_support'],
                transfer=transfer,present=present,alpha_h=alpha,donor_indices=donor_indices,
                reliability_override=reliability_override,utility_override=utility_override,
                h_override=h_override,q_override=q_override,allowed_directions=allowed,donor_context=donor_context)
            radius,lam,gamma,dynamic_disabled=self._budgets(evidence,intervention)
            if radius_override is not None:radius=torch.as_tensor(radius_override,device=text.device,dtype=text.dtype).expand_as(radius)
            if proximal_override is not None:lam=torch.as_tensor(proximal_override,device=text.device,dtype=text.dtype).expand_as(lam)
            radius=radius*present.to(radius.dtype)
            gamma=gamma*present.all(-1).to(gamma.dtype)
            omega=present.to(text.dtype)*self.cfg['geometry']['omega']
            recipient = recipient_override or self.variant['recipient']
            if intervention == 'text_side_only': recipient = 'text'
            if intervention == 'vision_side_only': recipient = 'vision'
            if recipient not in ('both','text','vision'): raise ValueError('Unknown recipient policy')
            radius = radius * text.new_tensor({'both':[1.,1.], 'text':[1.,0.], 'vision':[0.,1.]}[recipient])
            if coupling_override is not None:
                if coupling_override != 'none': raise ValueError('Only coupling removal is a diagnostic override')
                gamma = torch.zeros_like(gamma)
            problem=make_problem(coefficients,evidence['targets'],omega,lam,radius,gamma,
                objective=self.variant['objective'],normalization_floor=self.cfg['geometry']['coupling_normalization_floor'],
                exact_target_mass=self.cfg.get('checks',{}).get('literal_target_mass',False))
            base_scores=torch.stack([x['logits'] for x in coefficients],1)
            base_logits=(base_scores*present[...,None]).sum(1)
            kind=self.variant['kind'];delta=torch.zeros_like(problem['base'])
            mismatch=kind=='static' and solver_on_static
            if mismatch:kind='geometry'
            scale=self.posthoc_control_scale if control_scale is None else torch.as_tensor(control_scale,device=text.device,dtype=text.dtype)
            ran=enabled and kind=='geometry'
            if ran:
                options=self.cfg['solver']
                if problem['objective']=='exact_class':options={**options,'policy':'backtracking'}
                delta,state=solve(problem,options,steps=solver_steps)
            else:
                value,gradient,terms=objective_gradient(problem,delta)
                state={'objective':value,'residual':projected_residual(problem,delta,self.cfg['solver']['residual_eta']),
                       'steps':0,'hard_violation':torch.zeros_like(value),'gradient_norm':gradient.flatten(1).norm(dim=-1),**terms}
            control_raw_delta=None
            if enabled and kind=='metric_gate':
                raw=self.control(self.control_features(local,evidence)).reshape_as(delta)
                control_raw_delta=torch.tanh(raw)*radius[...,None]
                delta=control_raw_delta*scale[None,:,None]
                delta=torch.maximum(torch.minimum(delta,problem['upper']),problem['lower'])
                value,gradient,terms=objective_gradient(problem,delta)
                state.update(objective=value,residual=projected_residual(problem,delta,self.cfg['solver']['residual_eta']),
                             gradient_norm=gradient.flatten(1).norm(dim=-1),**terms)
            scores=self.geometry.readout(coefficients,delta)
            logits=(torch.stack(scores,1)*present[...,None]).sum(1)
            geometry_readout=True;correction=None
            if enabled and kind=='direct_logit':
                correction=self.control(self.control_features(local,evidence))
                correction=correction-correction.mean(-1,keepdim=True)
                logits=base_logits+scale[0]*correction;geometry_readout=False
            elif enabled and kind=='evidence_only':
                logits=(evidence['calibrated_class_logits']*present[...,None]).sum(1);geometry_readout=False
            elif enabled and kind=='bias':
                correction=self.control(torch.ones((len(text),1),device=text.device))
                logits=base_logits+correction-correction.mean(-1,keepdim=True);geometry_readout=False
            elif enabled and kind=='scalar':
                correction=self.control(torch.stack((base_logits[:,1]-base_logits[:,0],js_divergence(evidence['p'][:,0],evidence['p'][:,1])),-1))
                logits=base_logits+torch.cat((-correction,correction),-1)*.5;geometry_readout=False
            weights=problem['base']+delta
            finite('model output',logits,weights,evidence['targets'])
            return {'logits':logits,'base_logits':base_logits,'base_modality_logits':base_scores,
                'adapted_modality_logits':torch.stack(scores,1),
                'local':local,'evidence':evidence,'coefficients':coefficients,'problem':problem,'delta':delta,
                'weights':weights,'radius':radius,'proximal':lam,'gamma':gamma,'present':present,
                'solver':{**state,'optimization_ran':ran},'control_correction':correction,
                'control_raw_delta':control_raw_delta,
                'dynamic_extension_disabled':dynamic_disabled,'dynamic_status':'unqualified_auxiliary_snapshot' if dynamic_disabled else 'declared_policy',
                'train_inference_mismatch':mismatch or recipient != self.variant['recipient'] or direction != self.variant['direction'],
                'recipient_policy':recipient,'direction_policy':direction,
                'geometry_explains_logits':geometry_readout,'training_stage':self.stage}


    def forward(self,input_ids,attention_mask,pixel_values,**options):
        return self.classify_embeddings(self.encode_modalities(input_ids,attention_mask,pixel_values),**options)
