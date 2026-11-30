"""DIVERGE lineage, calibration, controls and independent reporting tests."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config,validate_model_settings
from bmrga.experiments.diverge import build_plan,run_configuration,ordered_variants
from bmrga.engine.metrics import correctness_calibration_metrics
from bmrga.engine.correctness import group_calibration_partition,_fit,predict
from bmrga.engine.diverge_diagnostics import conditions,diagnostic_roster,logit_budget
from bmrga.reporting.diverge_statistics import paired_analysis,holm_family,required_pairs
from bmrga.reporting.diverge_metrics import binary_scores,transitions,cohort
from bmrga.reporting.diverge_loading import verify_inventory
from bmrga.models.encoders import _adapter_pool,_load_auto,DualEncoders


class DivergeProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_complete_registry_and_capacity(self):
        from bmrga.models.discriminative import DiscriminativeGeometry
        from bmrga.experiments.diverge_retention import CheckpointRetirement
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17);full=DiscriminativeGeometry(8,2,2,4,cfg['geometry'])
            torch.manual_seed(17);direct=DiscriminativeGeometry(8,2,2,4,cfg['geometry'],'direct_logit')
        for name,value in full.state_dict().items():torch.testing.assert_close(value,direct.state_dict()[name],atol=0,rtol=0)
        for dataset in ('mirage_news','mm_health'):
            cfg=read_config(ROOT/'config'/f'diverge_{dataset}.yaml');plan=build_plan(cfg)
            self.assertEqual(len(plan),45)
            self.assertEqual(len({(r['training_variant'],r['seed']) for r in plan}),45)
            selected=[r for r in plan if r['seed']==cfg['experiments']['diverge']['pilot_seed'] and
                      r['training_variant'] in cfg['experiments']['diverge']['pilot_variants']]
            self.assertEqual(selected[0]['training_variant'],'full')
            self.assertEqual({r['training_variant'] for r in selected},{'full','static','independent','conditional_gating','displacement_matched_gating','direct_logit'})
            counts={name:sum(r['training_variant']==name for r in plan) for name in cfg['experiments']['diverge']['variants']}
            self.assertEqual({name for name,count in counts.items() if count==5},{'full','static','independent','conditional_gating'})
            # Exercise the real cleanup manager with the full production plan;
            # one-seed retention fixtures cannot expose Cartesian-roster bugs.
            self.assertEqual(len(CheckpointRetirement(cfg,plan,'registry_check_no_io').items),45)
            historical=read_config(ROOT/'config/archive'/f'diverge_{dataset}_matching.yaml')
            historical_plan=build_plan(historical)
            self.assertEqual(len(historical_plan),145)
            self.assertEqual(len(CheckpointRetirement(historical,historical_plan,'registry_check_no_io').items),145)
            self.assertTrue(all(r['compute_estimate_seconds'] is None for r in plan))
            direct=run_configuration(cfg,'direct_logit',42,'protocol')
            match=direct['project']['capacity_matching']
            self.assertEqual(match['reference_head_parameters'],100708)
            self.assertEqual(match['control_head_parameters'],100712)
            self.assertEqual(direct['geometry']['discriminative']['evidence_hidden_dim'],64)
            self.assertTrue(cfg['experiments']['diverge']['cleanup_checkpoints'])
            self.assertEqual(set(cfg['experiments']['diverge']['retention']['keep_best_variants']),
                {'full','original_frozen','alternative_ft','alternative_frozen'})
            for variant in ('no_joint_base','no_unimodal','utility_0_10','utility_0_25','rank_8','rank_32'):
                effective=run_configuration(cfg,variant,42,'protocol')
                self.assertEqual(effective['data'],cfg['data'])
                self.assertEqual(effective['training']['curriculum']['stages'],cfg['training']['curriculum']['stages'])
            conventional=run_configuration(cfg,'text_only',42,'protocol')
            self.assertEqual(conventional['training']['auxiliary_losses']['eta_modality'],0.)
            self.assertFalse(conventional['evaluation']['discriminative']['enabled'])

    def test_dependency_cycle_and_sensitivity_deduplication(self):
        with self.assertRaises(ValueError):ordered_variants({'a':{'depends_on':['b']},'b':{'depends_on':['a']}})
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        extra,inventory=conditions(cfg)
        self.assertEqual(len(extra),12)
        self.assertEqual(len(inventory['configuration_to_condition']),13)
        # Four additional rank/utility retrainings make 17 distinct scientific
        # settings. Default/grid/OFAT overlap is reused, not duplicated.
        self.assertEqual(len(extra)+1+4,17)
        roster=diagnostic_roster(['d','c','a','b'],[0,1,0,1],4,42)
        changed=diagnostic_roster(['b','a','c','d'],[1,0,1,0],4,42)
        self.assertEqual(roster,changed)

    def test_new_control_protocol_rejected_before_weight_loading(self):
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        for mode in ('direct_logit','entropy_reliability','text_evidence','image_evidence','fixed_evidence','alignment'):
            model={**cfg['model'],'geometry_mode':mode}
            with self.assertRaisesRegex(ValueError,'versioned DIVERGE'):
                validate_model_settings(model,geometry=cfg['geometry'],project={'mechanism_version':'discriminative_utility_1'})
            with self.assertRaisesRegex(ValueError,'requires objective'):
                validate_model_settings(model,geometry=read_config(ROOT/'config/archive/mirage_news_alignment.yaml')['geometry'],project=cfg['project'])
        model={**cfg['model'],'geometry_mode':'fixed_evidence'}
        geometry=copy.deepcopy(cfg['geometry']);geometry['discriminative']['fixed_evidence']=[1.]
        with self.assertRaisesRegex(ValueError,'one probability per configured class'):
            validate_model_settings(model,geometry=geometry,project=cfg['project'])

    def test_correctness_metrics_independent_bin_edges(self):
        y=np.array([0,1,1,0]);p=np.array([0.,1.,.5,.5])
        actual=correctness_calibration_metrics(y,p,15)
        self.assertAlmostEqual(actual['brier'],.125)
        self.assertAlmostEqual(actual['ece'],0.)
        self.assertEqual(actual['bins'][-1]['samples'],1)
        self.assertEqual(sum(row['samples'] for row in actual['bins']),4)
        self.assertEqual(actual['incorrect'],2)
        self.assertEqual(actual['mean_probability'],.5)
        self.assertEqual(actual['signed_calibration_bias'],0.)
        self.assertAlmostEqual(actual['error_average_precision'],5/6)
        absent=correctness_calibration_metrics(np.zeros(2,dtype=int),np.array([0.,1.]))
        self.assertIsNone(absent['auroc']);self.assertIsNone(absent['average_precision'])
        no_errors=correctness_calibration_metrics([1,1],[.9,.9])
        self.assertIsNone(no_errors['error_average_precision'])
        self.assertEqual(no_errors['error_ap_status'],'undefined_no_errors')
        with self.assertRaises(ValueError):correctness_calibration_metrics([0,1],[0.,float('nan')])

    def test_grouped_estimator_partition_and_no_fake_fallback(self):
        groups=['same','same','other','third']
        fit,cal=group_calibration_partition(groups,.5,7)
        self.assertFalse(set(np.asarray(groups)[fit])&set(np.asarray(groups)[cal]))
        settings={'regularization_c':1.,'max_iterations':1000,'tolerance':1e-7,'partition_seed':7}
        x=np.asarray([[-2.],[-1.],[1.],[2.]])
        estimator=_fit(x,np.array([0,0,1,1]),settings)
        self.assertEqual(estimator['status'],'complete')
        scores=predict(estimator,x)
        self.assertTrue(np.isfinite(scores).all());np.testing.assert_allclose(scores.sum(1),1.)
        unavailable=_fit(x,np.ones(4),settings)
        self.assertEqual(unavailable['status'],'unavailable_single_fit_class')
        with self.assertRaises(ValueError):predict(unavailable,x)

    def test_paired_variance_signflip_power_and_missing_family(self):
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml');settings=cfg['diverge']['statistics'];seeds=[7,13,42,44,46]
        left=dict(zip(seeds,[.9,.91,.92,.93,.94]));right=dict(zip(seeds,[.89,.89,.89,.89,.89]))
        row=paired_analysis(left,right,seeds,settings)
        self.assertAlmostEqual(row['p_exact_sign_flip'],.0625)
        self.assertLess(row['variance_identity_discrepancy'],1e-14)
        incomplete=paired_analysis({7:.8},{7:.7},seeds,settings)
        family=holm_family([copy.deepcopy(row) for _ in range(5)]+[incomplete])
        self.assertTrue(all(value['holm_p'] is None for value in family))
        self.assertEqual(required_pairs(.5,1,.05/6,.8,1000)['required_n'],52)
        self.assertEqual(required_pairs(.5,2,.05/6,.8,1000)['required_n'],198)
        missing=cohort({7:.5},seeds)
        self.assertIsNone(missing['mean']);self.assertEqual(missing['n'],1)

    def test_metric_counts_and_undefined_transition_denominators(self):
        rows=[{'target':0,'prediction':0,'prob_1':.2,'base_prediction':1},
              {'target':1,'prediction':0,'prob_1':.3,'base_prediction':0}]
        scores=binary_scores(rows);self.assertEqual(scores['tn'],1);self.assertEqual(scores['fn'],1)
        self.assertAlmostEqual(scores['macro_f1'],1/3)
        transition=transitions(rows);self.assertEqual(transition['WC'],1);self.assertEqual(transition['CW'],0)
        self.assertEqual(transition['ratio_status'],'infinite')
        self.assertIsNone(transitions([])['ECR'])

    def test_stage_losses_and_direct_control_have_real_gradients(self):
        from torch.nn import functional as F
        from bmrga.engine.discriminative_loss import discriminative_numerator
        from bmrga.models.discriminative import DiscriminativeGeometry
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml');labels=torch.tensor([0,1])
        scores={key:torch.tensor([[2.,-1.],[-.5,.1]],requires_grad=True) for key in
                ('logits','base_logits','base_text_logits','base_vision_logits','evidence_logits')}
        output={**scores,'training_stage':'joint'}
        full=discriminative_numerator(output,labels,cfg)
        changed=copy.deepcopy(cfg);changed['training']['auxiliary_losses']['eta_base']=0.
        without=discriminative_numerator(output,labels,changed)
        expected=cfg['training']['auxiliary_losses']['eta_base']*F.cross_entropy(scores['base_logits'],labels,reduction='sum')
        torch.testing.assert_close(full-without,expected)
        output['training_stage']='base'
        torch.testing.assert_close(discriminative_numerator(output,labels,changed),discriminative_numerator(output,labels,cfg))
        changed=copy.deepcopy(cfg);changed['training']['auxiliary_losses']['eta_modality']=0.
        for stage in ('base','joint'):
            output['training_stage']=stage
            expected=cfg['training']['auxiliary_losses']['eta_modality']*sum(F.cross_entropy(scores[key],labels,reduction='sum') for key in ('base_text_logits','base_vision_logits'))
            torch.testing.assert_close(discriminative_numerator(output,labels,cfg)-discriminative_numerator(output,labels,changed),expected)
        options=copy.deepcopy(cfg['geometry']);options['discriminative'].update(evidence_hidden_dim=4,correctness_hidden_dim=3)
        head=DiscriminativeGeometry(8,2,2,4,options,'direct_logit');head.configure_stage('joint')
        result=head(torch.randn(2,8),torch.randn(2,8))
        self.assertFalse(result['diagnostics']['delta_t'].item())
        loss=discriminative_numerator(result,labels,cfg);loss.backward()
        self.assertGreater(head.heads.correctness_readout.weight.grad.abs().sum().item(),0.)
        self.assertTrue(all(p.grad is None for p in head.heads.correctness.parameters()))

    def test_explicit_alternative_encoders_without_downloads(self):
        from transformers import RobertaConfig,RobertaModel,ViTConfig,ViTModel
        text=RobertaModel(RobertaConfig(vocab_size=32,hidden_size=8,num_attention_heads=2,num_hidden_layers=1,intermediate_size=16),add_pooling_layer=False)
        vision=ViTModel(ViTConfig(hidden_size=8,num_attention_heads=2,num_hidden_layers=1,intermediate_size=16,image_size=8,patch_size=4))
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        cfg['model'].update(embed_dim=8,gradient_checkpointing=False,text_pooling='masked_mean',vision_pooling='cls',freeze_text=True,freeze_vision=True)
        encoders=DualEncoders(cfg,text_model=text,vision_model=vision)
        t,v=encoders(torch.tensor([[1,2,3,0],[2,3,0,0]]),torch.tensor([[1,1,1,0],[1,1,0,0]]),torch.rand(2,3,8,8))
        self.assertEqual(t.shape,(2,8));self.assertEqual(v.shape,(2,8))
        (t.square().sum()+v.square().sum()).backward()
        self.assertTrue(all(p.grad is None for p in text.parameters()));self.assertTrue(all(p.grad is None for p in vision.parameters()))
        self.assertFalse(text.training);self.assertFalse(vision.training)
        hidden=torch.tensor([[[1.,2.],[3.,4.]]]);mask=torch.tensor([[1,0]])
        torch.testing.assert_close(_adapter_pool({'last_hidden_state':hidden},mask,2,'masked_mean'),hidden[:,0])

    def test_artifact_hash_tampering_fails_closed(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);path=root/'predictions.csv';path.write_text('observed')
            checksum=hashlib.sha256(path.read_bytes()).hexdigest()
            verify_inventory(root,{'predictions.csv':checksum},{})
            path.write_text('changed')
            with self.assertRaises(ValueError):verify_inventory(root,{'predictions.csv':checksum},{})
            with self.assertRaises(ValueError):verify_inventory(root,{'../escape.csv':checksum},{})

    def test_car_model_only_handoff_keeps_optimizer_checkpoint_separate(self):
        from types import SimpleNamespace
        from bmrga.engine.correctness_selection import update_selection,write_handoff,load_handoff
        car=nn.Linear(2,2);model=SimpleNamespace(geometry=SimpleNamespace(heads=SimpleNamespace(correctness=car)))
        first=update_selection(None,model,{'validation_car_brier':.4,'validation_car_text_brier':.3,'validation_car_vision_brier':.5},1)
        with torch.no_grad():car.weight.add_(.1)
        second=update_selection(first,model,{'validation_car_brier':.35,'validation_car_text_brier':.3,'validation_car_vision_brier':.4},2)
        self.assertEqual(second['epoch'],2)
        cfg={'training':{'curriculum':{'stage':'evidence','initialization_sha256':'synthetic_base'},'checkpoint':{'resume':False}}}
        best={'config':cfg,'model':{'geometry.raw_base_t':torch.ones(2)},'data_fingerprints':{'fixture':'synthetic_test'}}
        last={**copy.deepcopy(best),'car_selection':second}
        with tempfile.TemporaryDirectory() as temporary:
            binding=write_handoff(Path(temporary)/'car.pt',best,last,'synthetic_parent')
            with torch.no_grad():car.weight.zero_()
            load_handoff(model,binding,'synthetic_parent')
            torch.testing.assert_close(car.weight,second['state_dict']['weight'],atol=0,rtol=0)
            with self.assertRaises(ValueError):load_handoff(model,binding,'wrong_parent')
            last['model']['geometry.raw_base_t'].add_(1.)
            with self.assertRaises(ValueError):write_handoff(Path(temporary)/'invalid.pt',best,last,'synthetic_parent')


if __name__=='__main__':unittest.main()
