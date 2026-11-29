"""Small mathematical and frozen-state witnesses; no epochs or models downloaded."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.parameter_audit import FrozenEncoderAudit,parameter_counts
from bmrga.engine.interventions import InterventionConfig,intervention_changes
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config


class ScientificCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(913)
        self.cfg=read_config('config/archive/mirage_news_alignment.yaml')
        self.params=copy.deepcopy(self.cfg['geometry'])

    def model(self,mode='bmrga',**overrides):
        return BMRGAGeometry(16,2,2,8,self.params|overrides,mode)

    def test_reliability_one_way_freezes_more_confident_side_and_backpropagates(self):
        model=self.model('reliability_one_way')
        text=torch.randn(4,16,requires_grad=True);vision=torch.randn(4,16,requires_grad=True)
        out=model(text,vision,return_solver_state=True)
        freeze_t=out['reliability_t']>=out['reliability_v']
        freeze_v=out['reliability_v']>=out['reliability_t']
        self.assertTrue(torch.equal(out['weights_t'][freeze_t],out['base_weights_t'][freeze_t]))
        self.assertTrue(torch.equal(out['weights_v'][freeze_v],out['base_weights_v'][freeze_v]))
        out['logits'].square().mean().backward()
        for value in (text.grad,vision.grad):
            self.assertIsNotNone(value);self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(float(out['solver_state']['constraint_violation'].max()),0.)

    def test_strength_zero_matches_symmetric_coefficients_without_changing_preservation(self):
        reliable=copy.deepcopy(self.params['reliability']);reliable['strength']=0.
        left=self.model(reliability=reliable)
        disabled=copy.deepcopy(reliable);disabled['enabled']=False
        right=self.model(reliability=disabled);right.load_state_dict(left.state_dict())
        text,vision=torch.randn(2,16),torch.randn(2,16)
        a=left(text,vision,return_solver_state=True);b=right(text,vision,return_solver_state=True)
        for key in ('A','c','gamma','lambda_vector','lower','upper'):
            torch.testing.assert_close(a['solver_state']['problem'][key],b['solver_state']['problem'][key])
        torch.testing.assert_close(a['logits'],b['logits'])

    def test_canonical_interventions_rebuild_the_same_checkpoint_problem(self):
        model=self.model().eval()
        # The default relation initializes at identity: use nonzero parameters to
        # distinguish removing its bias from removing its learned linear part.
        with torch.no_grad():
            model.relation[-1].bias.copy_(torch.linspace(-.8,.7,model.relation[-1].bias.numel()))
        text,vision=torch.randn(2,16),torch.randn(2,16)
        with torch.inference_mode():
            full=model(text,vision,return_solver_state=True,return_research_state=True)
            for mode in ('disable_adaptation','disable_preservation','identity_relation','bias_only',
                         'linear_only','text_side_only','vision_side_only','equal_budgets','disable_alignment'):
                changed=model(text,vision,**InterventionConfig(mode).geometry_kwargs(),
                              return_solver_state=True,return_research_state=True)
                problem=changed['solver_state']['problem']
                self.assertTrue(torch.isfinite(changed['logits']).all(),mode)
                self.assertEqual(float(changed['solver_state']['constraint_violation'].max()),0.,mode)
                difference=intervention_changes(full,changed,.5)
                self.assertEqual(len(difference['delta_logits']),2)
                if mode=='bias_only':
                    torch.testing.assert_close(changed['research_state']['relation'],torch.eye(4).expand(2,-1,-1))
                    torch.testing.assert_close(changed['research_state']['bias'],full['research_state']['bias'])
                if mode=='linear_only':self.assertEqual(changed['research_state']['bias'].count_nonzero(),0)
                if mode=='disable_preservation':self.assertEqual(problem['gamma'].count_nonzero(),0)
                if mode=='disable_alignment':self.assertEqual(problem['A'].count_nonzero(),0)
                if mode=='text_side_only':torch.testing.assert_close(changed['weights_v'],changed['base_weights_v'])
                if mode=='vision_side_only':torch.testing.assert_close(changed['weights_t'],changed['base_weights_t'])

    def test_calibrated_gate_scale_applies_only_inference_and_remains_feasible(self):
        model=self.model('conditional_gating',calibrate_displacement=True,gate_output_init_std=.02)
        with torch.no_grad():model._displacement_scale.fill_(0.)
        text,vision=torch.randn(2,16),torch.randn(2,16)
        training=model(text,vision)
        self.assertGreater(float((training['weights_t']-training['base_weights_t']).detach().abs().sum()),0.)
        model.eval()
        with torch.inference_mode():
            deployed=model(text,vision)
            scaled=model(text,vision,displacement_scale=100.,return_solver_state=True)
        torch.testing.assert_close(deployed['weights_t'],deployed['base_weights_t'])
        self.assertEqual(float(scaled['solver_state']['constraint_violation'].max()),0.)
        self.assertIn('_displacement_scale',model.state_dict())

    def test_parameter_audit_counts_and_detects_weights_buffers_and_unfreezing(self):
        model=nn.Module();model.encoders=nn.Module()
        model.encoders.text=nn.Linear(3,4);model.encoders.text.register_buffer('counter',torch.zeros(()))
        model.encoders.vision=nn.Linear(3,4)
        model.encoders.text_proj=nn.Linear(4,2);model.encoders.vision_proj=nn.Linear(4,2)
        model.geometry=nn.Linear(4,2)
        model.encoders.text.requires_grad_(False);model.encoders.vision.requires_grad_(False)
        cfg={'model':{'freeze_text':True,'freeze_vision':True},'logging':{'tqdm':False,'tqdm_mininterval':0.}}
        counts=parameter_counts(model)
        self.assertEqual(counts['parameters_total'],62)
        self.assertEqual(counts['parameters_encoders_trainable'],0)
        self.assertEqual(counts['parameters_projections'],20)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs',prefix='.parameter-audit-') as directory:
            audit=FrozenEncoderAudit(model,cfg,Path(directory)/'parameter_audit.yaml');audit.verify(0)
            with torch.no_grad():model.encoders.text.counter.add_(1)
            with self.assertRaisesRegex(RuntimeError,'frozen encoder'):audit.verify(1)
            with torch.no_grad():model.encoders.text.counter.zero_()
            model.encoders.text.weight.requires_grad_(True)
            with self.assertRaisesRegex(RuntimeError,'Trainable parameter set'):audit.verify(1)


if __name__=='__main__':unittest.main()
