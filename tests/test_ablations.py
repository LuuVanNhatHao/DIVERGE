"""Tiny mathematical controls; these checks are not empirical ablation scores."""
from __future__ import annotations
import copy
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import ALIGNMENT_GEOMETRY_MODES as GEOMETRY_MODES,read_config
from bmrga.models.network import BMRGANet
from bmrga.engine.runner import _optimizer
import test_training_engine as training_fixtures


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)
        cls.params=read_config('config/archive/mirage_news_alignment.yaml')['geometry']

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def model(self,mode,classes=2,rank=8):
        torch.manual_seed(71)
        result=BMRGAGeometry(16,classes,2,rank,copy.deepcopy(self.params),mode)
        mapping=result.gate if result.gate is not None else result.relation
        if mapping is not None:
            with torch.no_grad():
                mapping[-1].weight.normal_(0,.02)
                mapping[-1].bias.normal_(0,.02)
        return result

    def test_every_control_forward_backward_and_feasible_metrics(self):
        for classes in (2,3,4):
            for mode in GEOMETRY_MODES:
                with self.subTest(classes=classes,mode=mode):
                    model=self.model(mode,classes)
                    t=torch.randn(2,16,requires_grad=True)
                    v=torch.randn(2,16,requires_grad=True)
                    out=model(t,v,return_solver_state=True)
                    loss=F.cross_entropy(out['logits'],torch.tensor([0,1]))+out['relation_regularizer']
                    loss.backward()
                    self.assertEqual(out['logits'].shape,(2,classes))
                    self.assertTrue(torch.isfinite(loss))
                    for name,param in model.named_parameters():
                        self.assertIsNotNone(param.grad,name)
                        self.assertTrue(torch.isfinite(param.grad).all(),name)
                        self.assertGreater(param.grad.abs().sum().item(),0.,name)
                    for value in (t,v):
                        self.assertIsNotNone(value.grad)
                        self.assertTrue(torch.isfinite(value.grad).all())
                    state=out['solver_state'];problem=state['problem']
                    self.assertTrue((state['weights']>=problem['lower']-1e-7).all())
                    self.assertTrue((state['weights']<=problem['upper']+1e-7).all())
                    self.assertTrue((state['weights']>=0).all())
                    if mode in ('static','no_joint','conditional_gating'):
                        self.assertFalse(state['optimization_ran'])
                        self.assertNotIn('converged_fraction',out['diagnostics'])
                    else:
                        self.assertEqual(state['iterations'],self.params['qp_steps'])

    def test_no_joint_is_exactly_static_and_preservation_control_is_explicit(self):
        static=self.model('static');no_joint=self.model('no_joint')
        self.assertEqual(set(static.state_dict()),set(no_joint.state_dict()))
        t,v=torch.randn(2,16),torch.randn(2,16)
        left=static(t,v,return_solver_state=True)
        right=no_joint(t,v,return_solver_state=True)
        self.assertTrue(torch.equal(left['logits'],right['logits']))
        self.assertEqual(left['solver_state']['objective'].abs().max().item(),0.)
        out=self.model('no_preservation')(t,v,return_solver_state=True)
        self.assertEqual(out['solver_state']['problem']['gamma'].count_nonzero().item(),0)
        no_relation=self.model('no_relation')
        self.assertIsNone(no_relation.relation)
        out=no_relation(t,v,return_solver_state=True)
        self.assertTrue(torch.equal(out['solver_state']['problem']['relation'],torch.eye(4).expand(2,-1,-1)))
        self.assertEqual(out['relation_regularizer'].item(),0.)

    def test_one_direction_freezes_opposite_geometry_and_responds_to_perturbation(self):
        t,v=torch.randn(2,16),torch.randn(2,16)
        for mode,frozen,moving in (('text_to_vision','weights_t','weights_v'),
                                   ('image_to_text','weights_v','weights_t')):
            model=self.model(mode)
            out=model(t,v,return_solver_state=True)
            base=model.raw_base_t if frozen=='weights_t' else model.raw_base_v
            self.assertTrue(torch.equal(out[frozen],(F.softplus(base)+model.base_offset).expand(2,-1)))
            changed=model(t+.3*torch.randn_like(t),v) if mode=='text_to_vision' else model(t,v+.3*torch.randn_like(v))
            self.assertGreater((changed[moving]-out[moving]).abs().max().item(),1e-7)
            self.assertTrue(torch.equal(out[frozen],changed[frozen]))

    def test_independent_problem_has_no_optimization_cross_block(self):
        t,v=torch.randn(2,16),torch.randn(2,16)
        coupled=self.model('bmrga')(t,v,return_solver_state=True)['solver_state']['problem']
        independent=self.model('independent')(t,v,return_solver_state=True)['solver_state']['problem']
        for problem,expected_zero in ((coupled,False),(independent,True)):
            a=problem['A'];cross=(a.transpose(1,2)@a)[:,:8,8:]
            self.assertEqual(cross.count_nonzero().item()==0,expected_zero)
        # The first simultaneous step agrees from the common base; subsequent
        # steps differ when adapted opposing weights are (not) fed back.
        self.assertEqual(independent['A'].shape[1],2*coupled['A'].shape[1])

    def test_conditional_gate_matches_active_parameter_budget(self):
        for classes in (2,3,4):
            for rank in (8,16):
                with self.subTest(classes=classes,rank=rank):
                    full=self.model('bmrga',classes,rank)
                    gate=self.model('conditional_gating',classes,rank)
                    self.assertEqual(sum(p.numel() for p in full.parameters()),sum(p.numel() for p in gate.parameters()))
                    self.assertTrue((gate.gate_mixing.abs().sum(dim=1)>0).all())
                    out=gate(torch.randn(2,16),torch.randn(2,16))
                    (out['logits'].square().mean()+out['relation_regularizer']).backward()
                    for param in gate.gate.parameters():
                        self.assertTrue(torch.isfinite(param.grad).all())
                        self.assertGreater(param.grad.abs().sum().item(),0.)
        print('Ablations: all nine modes/C2-4 backward; one-way response; exact active gate parameter counts C2-4/r8,16')

    def test_network_routes_yaml_mode_with_common_encoders_and_optimizer(self):
        cfg=read_config('config/archive/mirage_news_alignment.yaml')
        cfg['model'].update(embed_dim=16,metric_rank=8,subprototypes_per_class=2)
        totals=[]
        for mode in ('bmrga','conditional_gating'):
            cfg['model']['geometry_mode']=mode
            with patch('bmrga.models.network.DualEncoders',side_effect=lambda _:training_fixtures.FixtureEncoders(16)):
                model=BMRGANet(cfg)
            self.assertEqual(model.geometry.mode,mode)
            optimizer=_optimizer(cfg,model)
            self.assertEqual({id(p) for group in optimizer.param_groups for p in group['params']},
                             {id(p) for p in model.parameters() if p.requires_grad})
            out=model(torch.ones(2,8,dtype=torch.long),torch.ones(2,8,dtype=torch.long),torch.randn(2,3,16,16))
            (F.cross_entropy(out['logits'],torch.tensor([0,1]))+out['relation_regularizer']).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            totals.append(sum(p.numel() for p in model.parameters()))
        self.assertEqual(*totals)


if __name__=='__main__':
    unittest.main(verbosity=2)
