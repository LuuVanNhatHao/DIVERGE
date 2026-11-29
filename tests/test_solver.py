"""Tiny solver/configuration contracts; no encoders, datasets or epochs loaded."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.geometry import BMRGAGeometry
from bmrga.models.network import BMRGANet
from bmrga.utils.config import read_config,validate_config,validate_geometry_settings
from bmrga.utils import config as config_module


class SolverContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(217)
        self.cfg=read_config('config/archive/mirage_news_alignment.yaml')

    def model(self,**changes):
        return BMRGAGeometry(8,2,2,4,copy.deepcopy(self.cfg['geometry'])|changes)

    def test_zero_configured_steps_require_explicit_inference_intent_and_no_gradients(self):
        cfg=copy.deepcopy(self.cfg);cfg['geometry']['qp_steps']=0
        with self.assertRaisesRegex(ValueError,'inference_only'):validate_config(cfg)
        cfg['geometry']['inference_only']=True;cfg['experiments']['enabled']=False
        validated=validate_config(cfg,purpose='inference')
        with self.assertRaisesRegex(ValueError,'cannot train'):validate_config(cfg,purpose='training')
        model=BMRGAGeometry(8,2,2,4,validated['geometry']);inputs=(torch.randn(2,8),torch.randn(2,8))
        with self.assertRaisesRegex(ValueError,'eval mode'):model(*inputs)
        model.eval()
        with self.assertRaisesRegex(ValueError,'disabled gradients'):model(*inputs)
        with torch.inference_mode():result=model(*inputs,return_solver_state=True)
        self.assertTrue(torch.equal(result['logits'],result['base_logits']))
        self.assertEqual(result['solver_state']['iterations'],0)
        self.assertFalse(result['solver_state']['optimization_ran'])

    def test_zero_budget_cannot_silently_enable_adaptive_iterations(self):
        params=copy.deepcopy(self.cfg['geometry']);params.update(qp_steps=0,inference_only=True)
        params['adaptive_inference']['enabled']=True
        with self.assertRaisesRegex(ValueError,'adaptive'):validate_geometry_settings(params)

    def test_config_rejects_misspelled_or_missing_geometry_fields(self):
        params=copy.deepcopy(self.cfg['geometry']);params['unused_typo']=.2
        with self.assertRaisesRegex(ValueError,'unused_typo'):validate_geometry_settings(params)
        del params['unused_typo'];del params['proximal_strength']
        with self.assertRaisesRegex(ValueError,'proximal_strength'):validate_geometry_settings(params)

    def test_model_contract_fails_before_pretrained_loading(self):
        for key,value in [('text_id',''),('vision_id','  '),('metric_rank',999),
                          ('subprototypes_per_class',True),('embed_dim',0)]:
            cfg=copy.deepcopy(self.cfg);cfg['model'][key]=value
            with self.subTest(field=key),patch('bmrga.models.network.DualEncoders',side_effect=AssertionError('encoder construction must not start')):
                with self.assertRaises(ValueError):BMRGANet(cfg)
        cfg=copy.deepcopy(self.cfg);cfg['training']['precision']='int8'
        with patch('bmrga.models.network.DualEncoders',side_effect=AssertionError('invalid precision loaded encoders')):
            with self.assertRaisesRegex(ValueError,'precision'):BMRGANet(cfg)

    def test_safe_yaml_parser_backends_preserve_published_and_archived_configuration_values(self):
        for name in ('mirage_news','mm_health','archive/mirage_news_symmetric','archive/mm_health_symmetric'):
            path=ROOT/'config'/f'{name}.yaml'
            expected=yaml.safe_load(path.read_text(encoding='utf8'))
            self.assertEqual(read_config(path),expected)
            fallback=SimpleNamespace(load=yaml.load,SafeLoader=yaml.SafeLoader)
            with patch.object(config_module,'yaml',fallback):
                self.assertEqual(read_config(path),expected)

    def test_yaml_loader_rejects_python_object_tags(self):
        with tempfile.TemporaryDirectory(prefix='.yaml-safety-',dir=ROOT/'outputs') as directory:
            path=Path(directory)/'unsafe.yaml'
            path.write_text('!!python/object:builtins.object {}',encoding='utf8')
            with self.assertRaises(yaml.YAMLError):read_config(path)

    def test_optional_paper_reporting_contract_fails_before_artifact_reads(self):
        cfg=copy.deepcopy(self.cfg)
        self.assertIn('paper_reporting',cfg,'Canonical benchmarks must declare their paper-export protocol')
        for key,value in (('matched_seed',7),('full_method','ours'),('expected_seeds',[7,7]),
                ('expected_seeds',[{'invalid':'seed'}]),('confidence',1.),('consistency_atol',-1.),
                ('include_published','yes'),('score_scale',True),('source_configs',[])):
            invalid=copy.deepcopy(cfg);invalid['paper_reporting'][key]=value
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,'paper_reporting'):
                validate_config(invalid)

    def test_dataset_regime_and_training_budget_validation_are_centralized(self):
        for mutate in ('dataset','regime','inference_family'):
            cfg=copy.deepcopy(self.cfg)
            if mutate=='dataset':cfg['experiments']['scientific']['reporting']['dataset']='mm_health'
            elif mutate=='regime':cfg['project']['encoder_regime']='frozen'
            else:cfg['geometry'].update(inference_only=True,qp_steps=0)
            with self.subTest(control=mutate),self.assertRaises(ValueError):validate_config(cfg)
        legacy=read_config('config/archive/mirage_news_symmetric.yaml')
        legacy['geometry']['proximal_strength']=0.
        validate_config(legacy,purpose='general')
        with self.assertRaisesRegex(ValueError,'strictly positive'):validate_config(legacy,purpose='training')

    def test_registered_ablation_cannot_change_encoder_or_projection_protocol(self):
        for dotted,value in (('model.text_id','another/text-model'),('model.text_revision','another-revision'),
                ('model.freeze_text',True),('model.embed_dim',128),('model.image_size',448),
                ('training.learning_rate',.001),('geometry.unused_typo',1.)):
            cfg=copy.deepcopy(self.cfg);cfg['experiments']['variants']['invalid']={dotted:value}
            with self.subTest(override=dotted),self.assertRaises(ValueError):validate_config(cfg)

    def test_normal_forward_avoids_spectral_decompositions_and_full_traces(self):
        model=self.model().eval();inputs=(torch.randn(2,8),torch.randn(2,8))
        with torch.inference_mode(),patch('torch.linalg.svdvals',side_effect=AssertionError('optional SVD called')), \
                patch('torch.linalg.matrix_norm',side_effect=AssertionError('optional matrix spectrum called')):
            ordinary=model(*inputs)
        self.assertNotIn('basis_min_singular_t',ordinary['diagnostics'])
        with torch.inference_mode():requested=model(*inputs,return_solver_state=True,return_research_state=True)
        self.assertIn('basis_min_singular_t',requested['diagnostics'])
        self.assertTrue(torch.equal(ordinary['logits'],requested['logits']))
        self.assertEqual(len(requested['solver_state']['trace']),model.steps+1)

    def test_intermediate_nonfinite_states_cannot_be_hidden_by_a_finite_endpoint(self):
        model=BMRGAGeometry(4,2,2,2,copy.deepcopy(self.cfg['geometry']))
        base=torch.full((2,4),.5)
        problem={'A':torch.eye(4).expand(2,-1,-1),'c':torch.full((2,4),-.8),'base':base,
            'lower':torch.zeros_like(base),'upper':torch.ones_like(base),
            'G':torch.zeros(2,0,4),'h':torch.zeros(2,0),'gamma':torch.zeros(2,0),
            'omega':torch.ones(2),'lambda_vector':torch.ones_like(base)}
        problem['lipschitz_bound']=model._curvature(problem)
        ordinary=model._solve(problem,steps=3)
        self.assertEqual(ordinary['trace'],[]);self.assertEqual(ordinary['objective_trace'],[])
        self.assertTrue(torch.isfinite(ordinary['objective']).all())
        original=model._objective_and_grad
        for broken in ('objective','gradient'):
            calls=[]
            def evaluate(problem,weights):
                objective,gradient=original(problem,weights);calls.append(1)
                if len(calls)==2:
                    if broken=='objective':objective=torch.full_like(objective,float('nan'))
                    else:gradient=torch.full_like(gradient,float('inf'))
                return objective,gradient
            with self.subTest(state=broken),patch.object(model,'_objective_and_grad',side_effect=evaluate):
                with self.assertRaisesRegex(FloatingPointError,'unrolled'):model._solve(problem,steps=3)
            self.assertEqual(len(calls),4,'Every fixed-budget iterate is checked without discarding intermediate failures')

    def test_forward_rejects_ignored_options_before_encoding(self):
        cfg=copy.deepcopy(self.cfg);cfg['model'].update(embed_dim=8,metric_rank=4,subprototypes_per_class=2)
        with patch('bmrga.models.network.DualEncoders',return_value=nn.Identity()):model=BMRGANet(cfg)
        with patch.object(model,'encode_modalities',side_effect=AssertionError('must fail before encoding')):
            with self.assertRaisesRegex(TypeError,'solver_step'):
                model(torch.ones(2,2,dtype=torch.long),torch.ones(2,2,dtype=torch.long),torch.zeros(2,3,2,2),solver_step=0)

    def test_reliability_one_way_uses_the_already_declared_base_proxy_once(self):
        model=BMRGAGeometry(8,2,2,4,copy.deepcopy(self.cfg['geometry']),mode='reliability_one_way')
        with patch.object(model,'_proxy',wraps=model._proxy) as proxy:
            output=model(torch.randn(2,8),torch.randn(2,8))
        proxy.assert_called_once()
        freeze_t=output['reliability_t']>=output['reliability_v']
        freeze_v=output['reliability_v']>=output['reliability_t']
        self.assertTrue(torch.equal(output['weights_t'][freeze_t],output['base_weights_t'][freeze_t]))
        self.assertTrue(torch.equal(output['weights_v'][freeze_v],output['base_weights_v'][freeze_v]))


if __name__=='__main__':unittest.main()
