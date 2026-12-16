"""Bounded recipient-study contracts; no real data or pretrained encoders."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from diverge_v2_helpers import configuration,encoders,batch
from diverge_v2.config import load
from diverge_v2.model import DIVERGEv2,principal_variant
from diverge_v2.provenance import (root_of,digest,sealed,write_json,write_csv,read_sealed,
    config_identity,bound_source,source_manifest,numerical_environment,file_hash)
from diverge_direction.model import RecipientModel
from diverge_direction import protocol as p


def tiny():
    small,base=configuration();cfg,_=load('config/diverge_direction_45.yaml')
    for name in ('geometry','evidence','solver'):cfg[name]=copy.deepcopy(small[name])
    cfg['calibration']['minimum_samples']=2
    cfg['execution']['require_cuda']=False
    cfg['roles']['auxiliary_views']=['clean']
    cfg['training']['auxiliary_epochs']=1
    cfg['diagnostics'].update(reference_samples=1,max_cached_samples=8,solver_steps=[0,1,3],matching_iterations=2)
    base['training']['threshold']['num_steps']=3
    return cfg,base


def ready(model):
    model.configure_support([10,10]);model.configure_stage('joint')
    for name in ('car_available','utility_available','class_available'):
        getattr(model.calibration,name).fill_(True)
    return model


class DirectionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        directory=Path(__file__).resolve().parents[1]/'outputs/tmp_direction'
        directory.mkdir(parents=True,exist_ok=True)
        tempfile.tempdir=str(directory)

    def test_exact_registry_roster_and_parent_source_unchanged(self):
        study,cfg,base=p.load('config/diverge_direction_45_study.yaml')
        plan=p.plan(study,cfg,base)
        self.assertEqual(len(plan['runs']),45)
        self.assertEqual(len({r['numerical_recipe_sha256'] for r in plan['runs']}),9)
        self.assertEqual(plan['seed_roster'],[7,13,42,44,46])
        self.assertEqual(len(plan['contrasts']),11)
        self.assertIn(['D8','D5'],plan['contrasts'])
        self.assertEqual(plan['arms']['D6']['recipient'],'vision')
        self.assertEqual(source_manifest()['training_sha256'],'8379f0675555613b49b61cd4de493ec343c0a5b326aa6eb1f416e2d1c6695c00')
        self.assertEqual(source_manifest()['evaluation_sha256'],'8e2b46438066f83dc35aa9747ef78b9143a2c71325c97eaa465efa4c9947ba3c')

    def test_native_D0_is_exact_parent_algebra(self):
        cfg,base=tiny();variant=p.arms(cfg)['D0']
        torch.manual_seed(4);model=ready(RecipientModel(cfg,base,variant,encoders=encoders(base)))
        parent=ready(DIVERGEv2(cfg,base,{k:v for k,v in variant.items() if k in principal_variant(cfg)},encoders=encoders(base)))
        parent.load_state_dict({k:v for k,v in model.state_dict().items() if k!='_direction_recipe'});model.eval();parent.eval()
        inputs={'text':torch.randn(2,8),'vision':torch.randn(2,8)}
        kw={'adapt':True,'utility_override':torch.ones(2,2),'reliability_override':torch.full((2,2),.5)}
        left=model.classify_embeddings(inputs,**kw);right=parent.classify_embeddings(inputs,**kw)
        for name in ('logits','delta','gamma','radius'):torch.testing.assert_close(left[name],right[name],rtol=0,atol=0)

    def test_all_policies_and_absolute_recipient_override(self):
        cfg,base=tiny();inputs={'text':torch.randn(2,8),'vision':torch.randn(2,8)}
        for arm,variant in p.arms(cfg).items():
            model=ready(RecipientModel(cfg,base,variant,encoders=encoders(base)))
            out=model.classify_embeddings(inputs,adapt=True,utility_override=torch.ones(2,2),reliability_override=torch.full((2,2),.5))
            self.assertTrue(torch.isfinite(out['logits']).all(),arm)
            if variant['recipient']=='vision':self.assertEqual(out['delta'][:,0].abs().max(),0)
            if variant['recipient']=='text':self.assertEqual(out['delta'][:,1].abs().max(),0)
            if arm in ('D3','D6','D7','D8'):self.assertEqual(out['gamma'].abs().max(),0)
            if arm=='D3':self.assertEqual(out['evidence']['gate'][:,0].abs().max(),0)
            if arm in ('D1','D5','D8'):
                changed=model.classify_embeddings(inputs,adapt=True,recipient_override='text')
                self.assertEqual(changed['delta'][:,1].abs().max(),0)
                self.assertTrue(changed['train_inference_mismatch'])
                self.assertEqual(changed['radius'][:,0].min(),cfg['geometry']['radius'])
            self.assertTrue(any(x.requires_grad for x in model.encoders.text.parameters()))
            self.assertTrue(any(x.requires_grad for x in model.encoders.vision.parameters()))

    def test_direction_policy_composes_with_other_interventions(self):
        cfg,base=tiny();model=ready(RecipientModel(cfg,base,p.arms(cfg)['D3'],encoders=encoders(base)))
        out=model.classify_embeddings({'text':torch.randn(2,8),'vision':torch.randn(2,8)},
            adapt=True,intervention='uniform_reliability',utility_override=torch.ones(2,2))
        self.assertEqual(out['evidence']['gate'][:,0].abs().max(),0)
        self.assertEqual(out['gamma'].abs().max(),0)

    def test_strict_approvals_freeze_and_extension_drift(self):
        study,cfg,base=p.load('config/diverge_direction_45_study.yaml')
        with tempfile.TemporaryDirectory() as directory:
            cfg=copy.deepcopy(cfg);cfg['output_root']=directory
            p.prepare(study,cfg,base)
            with self.assertRaises(ValueError):p.approve(study,cfg,base,'training',accept=False,researcher='fixture',rationale='fixture')
            p.approve(study,cfg,base,'training',accept=True,researcher='fixture',rationale='SYNTHETIC METADATA ONLY')
            first=p.freeze(study,cfg,base);self.assertEqual(first,p.freeze(study,cfg,base))
            self.assertEqual(p.registered(study,cfg,base)['unique_runs'],45)
            changed=copy.deepcopy(p.extension_source(study));changed['sha256']='f'*64
            with patch.object(p,'extension_source',return_value=changed),self.assertRaises(ValueError):p.registered(study,cfg,base)

    def test_every_job_parses_and_approval_templates_reject_implicit_acceptance(self):
        from tools.diverge_direction import arguments
        root=Path(__file__).resolve().parents[1]
        for path in sorted((root/'config/diverge_direction_jobs').glob('*.yaml')):
            job=arguments(path)
            if job['action'].startswith('approve_'):self.assertIs(job['accept'],False)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'bad.yaml';f.write_text('action: train\nstudy: x\nunknown: true\n')
            with self.assertRaises(ValueError):arguments(f)

    def test_missing_contrasts_stay_in_family(self):
        from diverge_direction.reporting import paired_contrasts
        rows=[{'arm':arm,'seed':s,'primary_macro_f1':.6+.01*i+(.03 if arm=='D1' else 0)}
              for arm in ('D0','D1') for i,s in enumerate(p.SEEDS)]
        result=paired_contrasts(rows,[('D1','D0'),('D8','D5')],p.SEEDS,{'confidence':.95,'alpha':.05})
        self.assertTrue(all(r['holm_family_size']==2 for r in result))
        self.assertFalse(next(r for r in result if r['control']=='D8-D5')['eligible_for_holm'])

    def test_evaluation_checks_authorization_before_reading_test(self):
        from diverge_direction.evaluation import evaluate_run
        cfg,base=tiny()
        with tempfile.TemporaryDirectory() as d:
            cfg['output_root']=d
            item={'run_id':'fixture','variant':p.arms(cfg)['D8']}
            with patch('diverge_direction.evaluation.official_dataset') as dataset:
                with self.assertRaises(FileNotFoundError):evaluate_run(cfg,base,item,{'phase':'core'},Path(d)/'run',None,None,smoke=True)
                dataset.assert_not_called()

    def test_control_matching_cannot_override_recipient_or_fake_qualification(self):
        from diverge_v2.matching import match_control,budgets
        from diverge_v2.canonical import classify,state_hash
        cfg,base=tiny();model=ready(RecipientModel(cfg,base,p.arms(cfg)['D5'],encoders=encoders(base)))
        inputs={'text':torch.randn(2,8),'vision':torch.randn(2,8)}
        rows=[{'id':str(i),'view':'clean','role':'development','target':i,'input_sha256':str(i)} for i in range(2)]
        out=classify(model,inputs,base,adapt=True)
        reference={'role':'development','test_fitting':False,
            'sample_keys_sha256':digest([(r['id'],r['view']) for r in rows]),
            'input_keys_sha256':digest([(r['id'],r['view'],r['input_sha256']) for r in rows]),
            'budget_distribution':budgets(out)}
        reference['budget_distribution']['logit_l2']['mean']=[1000000.]
        before=state_hash(model.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            result=match_control(model,inputs,rows,cfg,base,.5,reference,Path(directory),completion_sha256='fixture',smoke=True)
            self.assertFalse(result['qualified']);self.assertFalse(result['test_fitting'])
            self.assertEqual(result['fit_role'],'development')
        self.assertEqual(state_hash(model.state_dict()),before)
        scaled=classify(model,inputs,base,adapt=True,control_scale=[100.,100.])
        self.assertEqual(scaled['delta'][:,0].abs().max(),0)
        self.assertTrue((scaled['delta']<=scaled['problem']['upper']).all())
        self.assertTrue((scaled['delta']>=scaled['problem']['lower']).all())

    def test_cached_batch_one_keeps_recipe_metadata(self):
        from diverge_v2.canonical import classify
        cfg,base=tiny();base['training']['eval_batch_size']=1
        model=ready(RecipientModel(cfg,base,p.arms(cfg)['D8'],encoders=encoders(base)))
        out=classify(model,{'text':torch.randn(2,8),'vision':torch.randn(2,8)},base,adapt=True)
        self.assertEqual(out['recipient_policy'],'vision');self.assertEqual(len(out['logits']),2)
        self.assertEqual(out['delta'][:,0].abs().max(),0)

    def test_partial_numerical_coverage_cannot_authorize_ood(self):
        from diverge_direction.execution import require_numerics
        study,cfg,base=p.load('config/diverge_direction_45_study.yaml')
        with tempfile.TemporaryDirectory() as directory:
            cfg['output_root']=directory;plan=p.plan(study,cfg,base)
            write_json(root_of(cfg)/'numerical_verification/direction_latest.json',sealed({
                'plan_sha256':plan['sha256'],'extension_source_sha256':plan['extension_source_sha256'],
                'covered_run_ids':[plan['runs'][0]['run_id']]}))
            with self.assertRaises(ValueError):require_numerics(cfg,plan)

    def test_raw_metric_verification_rejects_wrong_decisions(self):
        from diverge_direction.reporting import checked_metric
        rows=[{'id':'a','target':0,'prob_0':.8,'prob_1':.2,'threshold':.5,'prediction':1},
              {'id':'b','target':1,'prob_0':.1,'prob_1':.9,'threshold':.5,'prediction':1}]
        with self.assertRaises(ValueError):checked_metric(rows,['real','fake'],.5)

    def test_metric_verification_checks_calibration_not_only_f1(self):
        from diverge_direction.reporting import metrics_agree
        self.assertFalse(metrics_agree({'macro_f1':.8,'nll':.3},{'macro_f1':'.8','nll':'.7'}))
        self.assertTrue(metrics_agree({'macro_f1':.8,'nll':.3},{'macro_f1':'.8','nll':'.3'}))

    def test_full_local_execution_is_blocked(self):
        with patch.object(p.sys,'platform','win32'),self.assertRaises(RuntimeError):p.remote_only()

    def test_numerics_applicability_is_35_solver_runs_not_10_gate_runs(self):
        from diverge_direction.execution import require_numerics
        study,cfg,base=p.load('config/diverge_direction_45_study.yaml')
        with tempfile.TemporaryDirectory() as directory:
            cfg['output_root']=directory;plan=p.plan(study,cfg,base)
            applicable=[r['run_id'] for r in plan['runs'] if r['variant']['kind']=='geometry']
            self.assertEqual(len(applicable),35)
            inventory={name+'/diagnostics/frozen_problems.npz':'fixture' for name in applicable}
            value=sealed({'plan_sha256':plan['sha256'],'extension_source_sha256':plan['extension_source_sha256'],
                'covered_run_ids':applicable,'result':{'input_files':inventory,'derivative_failures':0,'cases':35}})
            write_json(root_of(cfg)/'numerical_verification/direction_latest.json',value)
            with patch('diverge_direction.execution.file_hash',return_value='fixture'):
                self.assertEqual(require_numerics(cfg,plan)['sha256'],value['sha256'])

    def test_shared_initialization_is_paired_across_recipient_policies(self):
        from diverge_v2.canonical import state_hash
        cfg,base=tiny();hashes=[]
        for arm in ('D0','D1','D4','D8'):
            torch.manual_seed(7)
            model=RecipientModel(cfg,base,p.arms(cfg)[arm],encoders=encoders(base))
            hashes.append(state_hash({k:v for k,v in model.state_dict().items() if not k.startswith('control.') and k!='_direction_recipe'}))
        self.assertEqual(len(set(hashes)),1)


if __name__=='__main__':unittest.main()
