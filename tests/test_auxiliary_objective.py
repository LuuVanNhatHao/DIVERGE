"""Tiny supervised-objective and output-contract tests; no epochs or downloads."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from bmrga.engine.runner import _classification_numerator
from bmrga.models.fusion import FusionBaseline
from bmrga.models.network import BMRGANet
from bmrga.utils.config import FUSION_MODES


class ObjectiveBranches(nn.Module):
    """Four real trainable branches solely for a loss/accumulation identity."""
    def __init__(self):
        super().__init__()
        self.branches=nn.ModuleDict({name:nn.Linear(2,3) for name in
            ('logits','base_logits','base_text_logits','base_vision_logits')})

    def forward(self,features):
        return {name:branch(features) for name,branch in self.branches.items()}


class AuxiliaryObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def cfg(self,classes=3,**coefficients):
        return {'model':{'num_classes':classes},'training':{'auxiliary_losses':coefficients}}

    def outputs(self):
        torch.manual_seed(712)
        return {name:torch.randn(4,3,requires_grad=True) for name in
            ('logits','base_logits','base_text_logits','base_vision_logits')}

    def test_omitted_and_zero_coefficients_equal_the_exact_legacy_weighted_ce(self):
        outputs=self.outputs();labels=torch.tensor([0,2,1,2]);weights=torch.tensor([.2,1.7,2.5])
        # Legacy model fixtures need no auxiliary keys when supervision is off.
        legacy={'logits':outputs['logits']}
        expected=F.cross_entropy(legacy['logits'],labels,weight=weights,reduction='sum')
        absent=self.cfg();absent['training'].pop('auxiliary_losses')
        for cfg in (absent,self.cfg(eta_base=0.,eta_modality=0.)):
            self.assertTrue(torch.equal(_classification_numerator(legacy,labels,cfg,weights),expected))

    def test_auxiliary_terms_share_weights_and_backpropagate_to_each_real_branch(self):
        outputs=self.outputs();labels=torch.tensor([0,2,1,2]);weights=torch.tensor([.2,1.7,2.5])
        cfg=self.cfg(eta_base=.35,eta_modality=.2)
        ce=lambda name:F.cross_entropy(outputs[name],labels,weight=weights,reduction='sum')
        expected=ce('logits')+.35*ce('base_logits')+.2*(ce('base_text_logits')+ce('base_vision_logits'))
        actual=_classification_numerator(outputs,labels,cfg,weights)
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
        actual.backward()
        for name,logits in outputs.items():
            self.assertIsNotNone(logits.grad,name)
            self.assertTrue(torch.isfinite(logits.grad).all(),name)
            self.assertGreater(float(logits.grad.abs().sum()),0.,name)

    def test_partial_weighted_accumulation_matches_combined_auxiliary_objective(self):
        torch.manual_seed(713)
        whole=ObjectiveBranches();split=copy.deepcopy(whole)
        features=torch.tensor([[.1,.2],[.4,-.3],[-.7,.5],[.6,.8]])
        labels=torch.tensor([0,2,1,2]);weights=torch.tensor([.2,1.7,2.5])
        cfg=self.cfg(eta_base=.35,eta_modality=.2);denominator=weights[labels].sum()
        outputs=whole(features)
        loss=_classification_numerator(outputs,labels,cfg,weights)/denominator+.2*outputs['logits'].square().mean()
        loss.backward()
        total=0.
        for start,end in ((0,1),(1,4)):
            outputs=split(features[start:end]);count=end-start
            partial=_classification_numerator(outputs,labels[start:end],cfg,weights)/denominator
            partial=partial+.2*outputs['logits'].square().mean()*(count/len(labels))
            partial.backward();total+=float(partial.detach())
        self.assertAlmostEqual(total,float(loss.detach()),places=6)
        for (name,left),(other,right) in zip(whole.named_parameters(),split.named_parameters()):
            self.assertEqual(name,other)
            torch.testing.assert_close(left.grad,right.grad,rtol=1e-6,atol=1e-6)

    def test_enabled_auxiliary_fields_must_be_actual_paired_finite_logits(self):
        outputs=self.outputs();labels=torch.tensor([0,2,1,2])
        for field in ('base_logits','base_text_logits','base_vision_logits'):
            coefficient={'eta_base':1.} if field=='base_logits' else {'eta_modality':1.}
            for invalid in (None,torch.zeros(3,3),torch.zeros(4,3,dtype=torch.long)):
                changed=dict(outputs);changed[field]=invalid
                with self.subTest(field=field),self.assertRaisesRegex(ValueError,field):
                    _classification_numerator(changed,labels,self.cfg(**coefficient))
            changed=dict(outputs);changed[field]=torch.full((4,3),float('nan'))
            with self.assertRaises(FloatingPointError):
                _classification_numerator(changed,labels,self.cfg(**coefficient))

    def test_invalid_auxiliary_coefficients_fail_explicitly(self):
        outputs=self.outputs();labels=torch.tensor([0,2,1,2])
        for coefficients in ({'eta_base':-1.},{'eta_modality':float('nan')},
                             {'eta_base':True},{'eta_modality':float('inf')},{'unknown':1.}):
            with self.subTest(coefficients=coefficients),self.assertRaises(ValueError):
                _classification_numerator(outputs,labels,self.cfg(**coefficients))

    def test_conventional_heads_expose_genuine_or_explicitly_unavailable_outputs(self):
        required={'logits','base_logits','text_logits','vision_logits','base_text_logits','base_vision_logits',
                  'weights_t','weights_v','base_weights_t','base_weights_v','reliability_t','reliability_v',
                  'diagnostics','relation_regularizer'}
        for classes in (2,3,4):
            for mode in FUSION_MODES[1:]:
                with self.subTest(classes=classes,mode=mode):
                    head=FusionBaseline(4,classes,mode,hidden_dim=4,dropout=0.,attention_heads=2).eval()
                    before={name:value.clone() for name,value in head.state_dict().items()}
                    text,vision=torch.randn(2,4),torch.randn(2,4)
                    options={'text_tokens':torch.randn(2,3,4),'vision_tokens':torch.randn(2,2,4),
                             'text_mask':torch.tensor([[1,1,0],[1,1,1]])} if mode=='cross_attention' else {}
                    result=head(text,vision,**options)
                    self.assertTrue(required.issubset(result))
                    self.assertIs(result['base_logits'],result['logits'])
                    for name in ('weights_t','weights_v','base_weights_t','base_weights_v','reliability_t','reliability_v'):
                        self.assertIsNone(result[name],name)
                    for name,value in head.state_dict().items():self.assertTrue(torch.equal(value,before[name]),name)
                    labels=torch.tensor([0,1]);cfg=self.cfg(classes,eta_base=.25)
                    expected=1.25*F.cross_entropy(result['logits'],labels,reduction='sum')
                    torch.testing.assert_close(_classification_numerator(result,labels,cfg),expected)
                    if mode=='late_fusion':
                        self.assertIs(result['base_text_logits'],result['text_logits'])
                        self.assertIs(result['base_vision_logits'],result['vision_logits'])
                        self.assertTrue(torch.equal(result['logits'],(result['text_logits']+result['vision_logits'])/2))
                    else:
                        with self.assertRaises(ValueError):
                            _classification_numerator(result,labels,self.cfg(classes,eta_modality=.2))

    def test_network_forwards_explicit_adaptive_stopping_inside_the_fp32_head_boundary(self):
        class CaptureHead(nn.Module):
            def forward(self,text,vision,**options):
                self.observed=(text.dtype,vision.dtype,options)
                return {'logits':text[:,:2]+vision[:,:2]}
        network=BMRGANet.__new__(BMRGANet);nn.Module.__init__(network)
        network.fusion_mode='bmrga';network.geometry=CaptureHead()
        text=torch.randn(2,4,dtype=torch.bfloat16,requires_grad=True)
        vision=torch.randn(2,4,dtype=torch.bfloat16,requires_grad=True)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            result=network.classify_embeddings({'text':text,'vision':vision},adaptive_stopping=True)
        self.assertEqual(network.geometry.observed[:2],(torch.float32,torch.float32))
        self.assertTrue(network.geometry.observed[2]['adaptive_stopping'])
        result['logits'].sum().backward()
        self.assertTrue(torch.isfinite(text.grad).all());self.assertTrue(torch.isfinite(vision.grad).all())
        network.fusion_mode='concat_mlp'
        with self.assertRaisesRegex(ValueError,'BMRGA'):
            network.classify_embeddings({'text':text,'vision':vision},adaptive_stopping=True)


if __name__=='__main__':unittest.main(verbosity=2)
