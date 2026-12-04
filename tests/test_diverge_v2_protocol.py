"""M14/M15/M18-M23/M26/M27: strict scientific interfaces and uncertainty."""
from __future__ import annotations

import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from scipy.stats import ttest_1samp

from diverge_v2_helpers import ROOT,configuration,encoders,batch
from diverge_v2.config import load,validate
from diverge_v2.model import DIVERGEv2,principal_variant
from diverge_v2.registry import build_plan,register,development_arms
from diverge_v2.metrics import choose_threshold,transitions
from diverge_v2.matching import fit_scales,match_control,budgets
from diverge_v2.calibration import platt_fit,utility_fit,temperature_fit
from diverge_v2.statistics import paired,holm
from diverge_v2.controller import selected_runs,audit
from diverge_v2.provenance import digest,file_hash,source_manifest,read_sealed
from diverge_v2 import checkpoint
from diverge_v2.training import UpdateBudget,_optimizer,_aux_optimizers
from bmrga.engine.runner import _scheduler,_grad_scaler


class V2ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.created_outputs=not (ROOT/'outputs').exists();(ROOT/'outputs').mkdir(exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        if cls.created_outputs and not any((ROOT/'outputs').iterdir()):(ROOT/'outputs').rmdir()

    def test_M21_exact_counts_aliases_and_no_implicit_training(self):
        cfg,base=load('config/diverge_v2_mirage_news.yaml')
        self.assertEqual(build_plan(cfg,base,'development')['run_count'],24)
        principal=principal_variant(cfg)
        self.assertEqual(build_plan(cfg,base,'core',candidate=principal)['run_count'],55)
        self.assertEqual(build_plan(cfg,base,'external',candidate=principal)['run_count'],35)
        local={**principal,'transfer':'none'}
        plan=build_plan(cfg,base,'core',candidate=local)
        self.assertEqual(plan['run_count'],50);self.assertEqual(plan['aliases']['B6'],'B8')
        with self.assertRaises(ValueError):build_plan(cfg,base,'core')
        with self.assertRaises(ValueError):selected_runs(plan,['not_registered'])
        self.assertEqual(len(selected_runs(plan,seeds=[7])),10)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs',prefix='.v2-plan-') as directory:
            cfg['output_root']=directory;cfg['protocol_id']='plan_fixture'
            with patch('diverge_v2.model.DIVERGEv2',side_effect=AssertionError('Plan may not initialize model')):
                with contextlib.redirect_stdout(io.StringIO()):a=register(cfg,base,'development');b=register(cfg,base,'development')
            self.assertEqual(a,b)
            self.assertFalse(list(Path(directory).rglob('*.pt')))

    def test_M21_locked_run_evaluate_dispatch_and_development_rejection(self):
        from diverge_v2 import controller
        cfg,base=configuration();cfg['execution']['minimum_free_gib']=1e-6
        plan=build_plan(cfg,base,'core',candidate=principal_variant(cfg));plan['sha256']='unit_plan'
        calls=[]
        def fitted(*args,**kwargs):calls.append('train');return {'sha256':'unit_training'}
        def matched(*args,**kwargs):calls.append('matching')
        def evaluated(*args,**kwargs):calls.append('evaluate');return {'sha256':'unit_evaluation'}
        def retired(*args,**kwargs):calls.append('retire')
        with patch.object(controller,'_authorized',side_effect=AssertionError('Reject before touching a plan')):
            with self.assertRaises(ValueError):controller.execute(cfg,base,'development',evaluate_after=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs',prefix='.v2-dispatch-') as directory:
            cfg['output_root']=directory
            with patch.object(controller,'_authorized',return_value=(plan,{'roles_sha256':'unit_roles'})),\
                patch('bmrga.models.encoders.load_processors',return_value=(None,None)),\
                patch.object(controller,'prepare_roles',return_value=({}, {'sha256':'unit_roles'})),\
                patch('diverge_v2.training.train_run',side_effect=fitted),\
                patch.object(controller,'_match',side_effect=matched),\
                patch('diverge_v2.evaluation.evaluate_run',side_effect=evaluated),\
                patch('diverge_v2.retention.retire',side_effect=retired):
                result=controller.execute(cfg,base,'core',run_ids=['B8__seed_42'],resume=True,evaluate_after=True)
            self.assertEqual(calls,['train','matching','evaluate','retire'])
            self.assertEqual(len(result['runs']),1);self.assertEqual(result['action'],'run-evaluate')

    def test_M23_config_rejects_silent_protocol_changes(self):
        cfg,base=load('config/diverge_v2_mirage_news.yaml');validate(cfg,base)
        for section,key,value in [('geometry','proximal',0),('solver','contraction',1),
            ('evidence','hidden',False),('roles','calibration_A_fraction',1),('execution','official_test_after_run',True),
            ('degradation','text_policy','invented_transform'),('solver','steps',True)]:
            invalid=copy.deepcopy(cfg);invalid[section][key]=value
            with self.subTest(section=section,key=key),self.assertRaises(ValueError):validate(invalid,base)
        health,hbase=load('config/diverge_v2_mm_health.yaml');hbase['data']['raw_label_mapping']={'0':'reliable','1':'unreliable'}
        with self.assertRaises(ValueError):validate(health,hbase)

    def test_M19_matching_zero_targets_and_unqualified_multicriterion_control(self):
        cfg,_=configuration();options=cfg['diagnostics']
        evaluate=lambda s:{'logit_l2':{'mean':[2*s[0]]}}
        matched=fit_scales(evaluate,{'logit_l2':{'mean':[1.]}},options,role='development',dimensions=1)
        self.assertTrue(matched['qualified']);self.assertAlmostEqual(matched['scales'][0],.5,places=4)
        zero=fit_scales(evaluate,{'logit_l2':{'mean':[0.]}},options,role='development',dimensions=1)
        self.assertTrue(zero['qualified']);self.assertEqual(zero['scales'],[0.])
        def gate(s):return {'weight_mae':{'mean':list(s)},'anchor_l2':{'mean':list(s)},'logit_l2':{'mean':[sum(s)]}}
        infeasible=fit_scales(gate,{'weight_mae':{'mean':[1.,1.]},'anchor_l2':{'mean':[3.,3.]},'logit_l2':{'mean':[2.]}},options,role='development',dimensions=2)
        self.assertFalse(infeasible['qualified']);self.assertEqual(infeasible['status'],'outside_tolerance')
        with self.assertRaises(ValueError):fit_scales(evaluate,{},options,role='test',dimensions=1)

    def test_M19_cached_matching_equals_native_strong_heads(self):
        cfg,base=configuration();data=batch()
        for arm in ('A10','A11'):
            model=DIVERGEv2(cfg,base,development_arms(cfg)[arm],encoders=encoders(base))
            model.configure_support([2,2]);model.configure_stage('joint');model.eval()
            with torch.no_grad():
                encoded=model.encode_modalities(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
                native=model.classify_embeddings(encoded,adapt=True)
            rows=[{'id':identity,'view':'clean','role':'development','target':i} for i,identity in enumerate(data['id'])]
            reference={'sample_keys_sha256':digest([(r['id'],r['view']) for r in rows]),'role':'development',
                'test_fitting':False,'budget_distribution':budgets(native)}
            with tempfile.TemporaryDirectory(dir=ROOT/'outputs',prefix='.v2-matching-') as directory:
                receipt=match_control(model,encoded,rows,cfg,base,.5,reference,Path(directory),completion_sha256='fixture',smoke=True)
                self.assertTrue(receipt['qualified']);self.assertEqual(receipt['evidence_status'],'smoke')
                self.assertTrue(read_sealed(Path(directory)/'matching.json')['qualified'])

    def test_M20_threshold_roles_ties_and_transition_direction(self):
        cfg,base=configuration();settings={**base['training']['threshold'],'min':.2,'max':.8,'num_steps':3}
        rows=[{'role':'development','view':v,'target':i,'prob_1':.5} for v in ('clean','stress') for i in (0,1)]
        for policy,expected in [('closest_to_0.5',.5),('lowest',.2),('highest',.8)]:
            self.assertAlmostEqual(choose_threshold(rows,{**settings,'tie_break':policy},base)[0],expected)
        with self.assertRaises(ValueError):choose_threshold([{**r,'role':'test'} for r in rows],settings,base)
        result=transitions([0,1,0,0],[0,0,1,0],[0,0,1,1])
        self.assertEqual([result[k] for k in ('CC','CW','WC','WW')],[1,0,2,1])
        self.assertEqual(result['net_accuracy_gain'],.5)

    def test_M22_paired_statistics_and_fixed_holm_family(self):
        values=np.array([.01,.02,-.01,.03,0.]);measured=paired(values)
        self.assertAlmostEqual(measured['paired_t_p'],ttest_1samp(values,0).pvalue)
        self.assertEqual(paired([1.,1.,1.,1.,1.])['exact_sign_flip_p'],.0625)
        adjusted=holm([{'control':'B2','paired_t_p':.01,'eligible_for_holm':True}],['B2','B9','B10'],.05)
        row=next(r for r in adjusted if r['control']=='B2')
        self.assertAlmostEqual(row['holm_adjusted_p'],.03);self.assertEqual(row['holm_family_size'],3)
        self.assertFalse(next(r for r in adjusted if r['control']=='B9')['eligible_for_holm'])

    def test_M27_calibration_failures_are_explicit_and_no_role_leak(self):
        cfg,_=configuration();options=cfg['calibration']
        self.assertFalse(platt_fit([0.,1.],[1,1],options)['qualified'])
        self.assertFalse(utility_fit([1.,1.],[0.,1.],options)['qualified'])
        self.assertFalse(temperature_fit(np.ones((2,2)),np.array([1,1]),options)['qualified'])
        from diverge_v2.auxiliary import cache_role
        class Forbidden:
            split='test';role='reliability_fit'
        with self.assertRaises(ValueError):cache_role(None,Forbidden(),cfg,{},0,0,'cpu',views=['clean'])
        self.assertTrue(platt_fit([-3.,-1.,1.,3.],[0,0,1,1],options)['qualified'])
        fitted=utility_fit([-.5,-.1,.1,.5],[-.8,0.,.4,1.2],options)
        self.assertTrue(fitted['qualified']);self.assertAlmostEqual(fitted['slope'],2.,places=4)

    def test_M14_M23_optimizer_rng_resume_and_source_rejection(self):
        cfg,base=configuration();model=DIVERGEv2(cfg,base,encoders=encoders(base));model.configure_stage('joint')
        optimizer=_optimizer(model,base,'joint');scheduler=_scheduler(optimizer,base,3);scaler=_grad_scaler('fp32',torch.device('cpu'))
        auxiliary=_aux_optimizers(model,base);data=batch()
        from diverge_v2.loss import teacher_targets,main_numerator
        output=model(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        (main_numerator(output,data['labels'],teacher_targets(model,data),cfg,legacy_cfg=base)/2).backward()
        budget=UpdateBudget(2);budget.step(optimizer,'unit');scheduler.step()
        binding={'numerical_sha256':source_manifest()['numerical_sha256'],'mechanism':'diverge_v2'}
        state=checkpoint.state(model,optimizer,scheduler,scaler,auxiliary,binding=binding,stage='joint',epoch=1,
            history=[{'epoch':1,'mean_macro_f1':.5}],early={'bad_epochs':0},threshold=.4,auxiliary=None,updates={'total':1})
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs',prefix='.v2-state-') as directory:
            path=Path(directory)/'last.pt';checkpoint.save(path,state)
            expected=torch.rand(3);scheduler.step()
            saved=checkpoint.load(path,model,binding,optimizer=optimizer,scheduler=scheduler,scaler=scaler,aux_optimizers=auxiliary,resume=True)
            torch.testing.assert_close(torch.rand(3),expected,atol=0,rtol=0)
            self.assertEqual(saved['epoch'],1);self.assertEqual(len(saved['history']),1)
            self.assertEqual(scheduler.state_dict(),state['scheduler'])
            self.assertEqual(len(optimizer.state_dict()['state']),len(state['optimizer']['state']))
            with self.assertRaises(ValueError):checkpoint.load(path,model,{**binding,'numerical_sha256':'invalid'})
            bad=copy.deepcopy(state);bad['mechanism']='diverge_v1';checkpoint.save(path,bad)
            with self.assertRaises(ValueError):checkpoint.load(path,model,binding)

    def test_M15_v1_wrapper_exact_path_and_immutable_inventory(self):
        cfg,base=configuration();variant=development_arms(cfg)['A1']
        model=DIVERGEv2(cfg,base,variant,encoders=encoders(base));model.configure_stage('joint');model.eval()
        text=torch.randn(2,8);vision=torch.randn(2,8)
        with torch.no_grad():
            expected=model.geometry(text,vision,return_solver_state=True,return_research_state=True)
            actual=model.classify_embeddings({'text':text,'vision':vision},adapt=True)
        torch.testing.assert_close(actual['logits'],expected['logits'],atol=0,rtol=0)
        for name in ('weights_t','weights_v','base_text_logits','base_vision_logits'):
            torch.testing.assert_close(actual[name],expected[name],atol=0,rtol=0)
        production,original=load('config/diverge_v2_mirage_news.yaml')
        result=audit(production,original)
        self.assertTrue(result['v1_preserved']);self.assertEqual(result['source']['legacy_inventory_sha256'],
            '0602f968523ef0e8e7410e7c4cf5972f93c2e2f6a933212a63cac56b8a7b31ea')


if __name__=='__main__':unittest.main()
