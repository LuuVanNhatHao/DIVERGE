"""M08-M13/M16/M28: observable isolation, active gates and fair controls."""
from __future__ import annotations
import copy
import math
import unittest
from unittest.mock import patch
import torch

from diverge_v2_helpers import configuration,encoders,batch
from diverge_v2.model import DIVERGEv2,principal_variant
from diverge_v2.registry import development_arms
from diverge_v2.loss import teacher_targets,main_numerator


class PrototypeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def model(self,arm='A6'):
        torch.manual_seed(11);cfg,base=configuration()
        model=DIVERGEv2(cfg,base,development_arms(cfg)[arm],encoders=encoders(base))
        model.configure_support([4,4]);model.configure_stage('joint')
        return model,cfg,base

    def test_M08_local_heads_are_recipient_specific(self):
        model,_,_=self.model();data=batch();encoded=model.encode_modalities(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        a=model.classify_embeddings(encoded)
        changed={**encoded,'vision':encoded['vision']+2.}
        b=model.classify_embeddings(changed)
        for key in ('class_logits','anchor_logits'):
            torch.testing.assert_close(a['local'][0][key],b['local'][0][key],atol=0,rtol=0)

    def test_M09_M10_M11_directed_gate_and_reliability_change_actual_solution(self):
        model,cfg,_=self.model()
        for field in ('class_available','car_available','utility_available'):getattr(model.calibration,field).fill_(True)
        with torch.no_grad():
            model.local_heads[0].classifier.weight.zero_();model.local_heads[0].classifier.bias.copy_(torch.tensor([2.,-2.]))
            model.local_heads[1].classifier.weight.zero_();model.local_heads[1].classifier.bias.copy_(torch.tensor([-2.,2.]))
        data=batch();encoded=model.encode_modalities(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        first=model.classify_embeddings(encoded,reliability_override=torch.ones(2,2),utility_override=torch.ones(2,2))
        none=model.classify_embeddings(encoded,reliability_override=torch.zeros(2,2),utility_override=torch.ones(2,2))
        self.assertGreater(first['evidence']['gate'].min().item(),0)
        self.assertEqual(none['evidence']['gate'].sum().item(),0)
        self.assertGreater((first['evidence']['targets']-none['evidence']['targets']).norm().item(),.1)
        self.assertGreater((first['delta']-none['delta']).norm().item(),1e-5)
        negative=model.classify_embeddings(encoded,utility_override=-torch.ones(2,2))
        self.assertEqual(negative['evidence']['gate'].sum().item(),0)
        model.calibration.car_available.copy_(torch.tensor([True,False]))
        one_way=model.classify_embeddings(encoded,reliability_override=torch.ones(2,2),utility_override=torch.ones(2,2))
        self.assertEqual(one_way['evidence']['gate'][:,0].sum().item(),0)
        self.assertTrue((one_way['evidence']['gate'][:,1]>0).all())
        model.calibration.car_available.fill_(True)
        missing=model.classify_embeddings({**encoded,'present':torch.tensor([[True,False],[True,True]])},utility_override=torch.ones(2,2))
        self.assertEqual(missing['evidence']['gate'][0].sum().item(),0)
        model.variant['dynamic']='both'
        dynamic=model.classify_embeddings(encoded,reliability_override=torch.ones(2,2)*.3,utility_override=torch.ones(2,2))
        self.assertTrue((dynamic['radius']>=cfg['dynamic']['radius_min']).all())
        self.assertTrue((dynamic['radius']<=cfg['dynamic']['radius_max']).all())
        zero=model.classify_embeddings(encoded,reliability_override=torch.ones(2,2)*.3,utility_override=-torch.ones(2,2))
        torch.testing.assert_close(zero['radius'],torch.full_like(zero['radius'],cfg['dynamic']['radius_min']))
        model.calibration.utility_available.zero_()
        unsupported=model.classify_embeddings(encoded)
        self.assertTrue(unsupported['dynamic_extension_disabled'])
        torch.testing.assert_close(unsupported['radius'],torch.full_like(unsupported['radius'],cfg['geometry']['radius']))

    def test_M09_conditional_coupling_and_missing_modality_constraints(self):
        model,_,_=self.model();data=batch()
        for field in ('class_available','car_available','utility_available'):getattr(model.calibration,field).fill_(True)
        encoded=model.encode_modalities(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        model.variant.update(coupling='conditional',coupling_maximum=.25)
        positive=model.classify_embeddings(encoded,reliability_override=torch.ones(2,2),utility_override=torch.ones(2,2))
        self.assertTrue((positive['gamma']>0).all());self.assertTrue((positive['gamma']<=.25).all())
        zero=model.classify_embeddings(encoded,utility_override=-torch.ones(2,2))
        independent=model.classify_embeddings(encoded,utility_override=-torch.ones(2,2),intervention='zero_coupling')
        torch.testing.assert_close(zero['delta'],independent['delta'],atol=0,rtol=0)
        model.variant['coupling']='constant'
        missing=model.classify_embeddings({**encoded,'present':torch.tensor([[True,False],[True,True]])})
        self.assertEqual(missing['gamma'][0].item(),0)
        self.assertEqual(missing['delta'][0,1].abs().sum().item(),0)

    def test_M07_same_class_prototype_permutation_preserves_final_readout(self):
        model,_,_=self.model();data=batch()
        encoded=model.encode_modalities(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        output=model.classify_embeddings(encoded);delta=output['delta']
        permutation=torch.tensor([1,0,3,2])
        coefficients=[{**x,'q':x['q'][:,permutation],'offset':x['offset'][:,permutation]} for x in output['coefficients']]
        scores=model.geometry.readout(coefficients,delta)
        torch.testing.assert_close(sum(scores),output['logits'],atol=1e-6,rtol=1e-6)

    def test_M03_h_intervention_preserves_q_and_gate(self):
        model,_,_=self.model();data=batch();encoded=model.encode_modalities(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        original=model.classify_embeddings(encoded)
        altered=model.classify_embeddings(encoded,h_override=original['evidence']['raw_h'].flip(-1))
        torch.testing.assert_close(original['evidence']['q'],altered['evidence']['q'],atol=0,rtol=0)
        torch.testing.assert_close(original['evidence']['gate'],altered['evidence']['gate'],atol=0,rtol=0)
        torch.testing.assert_close(altered['evidence']['targets'].reshape(2,2,2,2).sum(-1),altered['evidence']['q'])
        uniform=model.classify_embeddings(encoded,intervention='uniform_anchors')
        torch.testing.assert_close(uniform['evidence']['h'],torch.full_like(uniform['evidence']['h'],.5))
        torch.testing.assert_close(uniform['evidence']['q'],original['evidence']['q'],atol=0,rtol=0)

    def test_M03_M12_calibrated_class_CE_and_weighted_denominator(self):
        model,cfg,base=self.model();model.configure_stage('evidence');data=batch()
        with torch.no_grad():
            model.calibration.class_temperature.copy_(torch.tensor([.5,2.]))
            for head in model.local_heads:
                head.classifier.weight.zero_();head.classifier.bias.copy_(torch.tensor([1.,0.]))
                head.conditional.weight.zero_();head.conditional.bias.zero_()
        output=model(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        weights=torch.tensor([1.,2.]);teacher=teacher_targets(model,data)
        value=main_numerator(output,data['labels'],teacher,cfg,weights,legacy_cfg=base)
        expected=0.
        for label,weight in ((0,1.),(1,2.)):
            ce=sum(math.log1p(math.exp((-1 if label==0 else 1)/temperature)) for temperature in (.5,2.))
            expected+=weight*(.5*ce+.5*math.log(2))
        self.assertAlmostEqual(value.item(),expected,places=6)

    def test_M12_M13_outer_gradient_ownership_and_detached_clean_teacher(self):
        model,cfg,base=self.model();data=batch();teacher=teacher_targets(model,data)
        for parameter in model.estimators.parameters():parameter.requires_grad_(True)
        self.assertFalse(teacher.requires_grad)
        output=model(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        main_numerator(output,data['labels'],teacher,cfg,legacy_cfg=base).backward()
        groups={'prototype':model.geometry.prototypes_t,'basis':model.geometry.basis_t,'base':model.geometry.raw_base_t,
                'local_class':model.local_heads[0].classifier.weight,'anchor_head':model.local_heads[0].conditional.weight,
                'encoder':model.encoders.text.tokens.weight,'projection':model.encoders.text_proj[0].weight}
        for name,p in groups.items():
            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name);self.assertGreater(p.grad.norm().item(),0,name)
        self.assertTrue(all(p.grad is None for p in model.estimators.parameters()))
        with self.assertRaises(TypeError):model(**data)
        with patch.object(model.encoders,'forward',side_effect=AssertionError('Must reject before encoder')):
            with self.assertRaises(ValueError):model(None,None,data['pixel_values'])

    def test_M16_M28_functional_controls_bypass_solver_and_receive_gradients(self):
        data=batch()
        for arm in ('A0','A10','A11'):
            with self.subTest(arm=arm):
                model,cfg,base=self.model(arm)
                with patch('diverge_v2.model.solve',side_effect=AssertionError('Control must not invoke solver')):
                    output=model(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
                    loss=main_numerator(output,data['labels'],teacher_targets(model,data),cfg,legacy_cfg=base);loss.backward()
                self.assertFalse(output['solver']['optimization_ran'])
                if model.control is not None:
                    self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in model.control.parameters()))
                if arm=='A10':self.assertFalse(output['geometry_explains_logits'])

    def test_M14_base_evidence_joint_freezing(self):
        model,_,_=self.model()
        model.configure_stage('base')
        self.assertTrue(model.geometry.prototypes_t.requires_grad)
        self.assertFalse(any(p.requires_grad for p in model.local_heads.parameters()))
        model.configure_stage('evidence')
        self.assertFalse(any(p.requires_grad for p in model.geometry.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.encoders.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.local_heads.parameters()))
        model.configure_stage('joint')
        self.assertTrue(all(p.requires_grad for p in model.geometry.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.estimators.parameters()))


if __name__=='__main__':unittest.main()
