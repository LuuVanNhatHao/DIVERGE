"""Two synthetic pairs; no real encoders, data, or optimizer updates."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from diverge_refinement import protocol as p,numerics as n,workflow as w,development as d
from diverge_v2.provenance import ROOT,read_sealed,write_json,sealed


def problem(objective='anchor'):
    rng=np.random.default_rng(24)
    return {'a0':rng.normal(size=(2,6)),'j':rng.normal(size=(2,6,4)),
        'class_j':rng.normal(size=(2,2,4)),'base':np.zeros((2,4)),
        'lower':np.full((2,4),-.45),'upper':np.full((2,4),.45),
        'targets':np.array([[.1,.2,.15,.3,.2,.05],[.2,.1,.1,.1,.2,.3]]),
        'omega':np.array([1.,.8]),'lam':np.ones(2),'gamma':np.asarray(0.),
        'maps':rng.normal(size=(2,2,4)),'classes':2,'objective':objective}


class RefinementContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.scratch=ROOT/'outputs/tmp_refinement';cls.scratch.mkdir(parents=True,exist_ok=True)
        tempfile.tempdir=str(cls.scratch)

    def test_fp64_spectrum_matches_independent_autograd_task_hessian(self):
        for kind in ('anchor','affine_class'):
            case=problem(kind);delta=np.zeros((2,4))
            for m in range(2):
                x=torch.zeros(4,dtype=torch.float64,requires_grad=True)
                j=torch.tensor(case['j'][m],dtype=torch.float64);a=torch.tensor(case['a0'][m],dtype=torch.float64)
                target=torch.tensor(case['targets'][m],dtype=torch.float64)
                cj=torch.tensor(case['class_j'][m],dtype=torch.float64)
                def literal(v):
                    scores=a+j@v;t=target
                    if kind=='affine_class':scores=a.reshape(2,3).logsumexp(-1)+cj@v;t=t.reshape(2,3).sum(-1)
                    return -case['omega'][m]*(t*scores.log_softmax(-1)).sum()
                expected=torch.linalg.eigvalsh(torch.autograd.functional.hessian(literal,x)).detach().numpy()
                actual=n.task_spectrum(case,delta,m,1e-7)
                np.testing.assert_allclose(actual['eigenvalues_fp64'],expected,atol=1e-12,rtol=1e-11)
                self.assertFalse(actual['rank_bound_violated'])

    def test_rank_bounds_saturation_and_frozen_coordinates(self):
        case=problem('affine_class');case['a0']*=80
        case['upper'][0]=case['lower'][0]=0
        text=n.task_spectrum(case,np.zeros((2,4)),0,1e-7)
        vision=n.task_spectrum(case,np.zeros((2,4)),1,1e-7)
        self.assertEqual((text['free_coordinates'],text['task_rank_fp64']),(0,0))
        self.assertLessEqual(vision['task_rank_fp64'],1)
        self.assertFalse(vision['rank_bound_violated'])
        self.assertEqual(vision['tolerance_unchanged'],1e-7)

    def test_failed_reference_retry_keeps_settings_and_failure(self):
        case=problem();settings={'residual_eta':1.,'qualification_tolerance':1e-7,'box_tolerance':1e-8}
        original={'objective_kind':'anchor','reference_delta':json.dumps(np.full((2,4),2.).tolist()),
                  'qualified':'False','native_comparable':'True'}
        retry={'qualified':False,'scaled_residual':3e-7,'hard_violation':0.,'message':'not qualified'}
        with patch('diverge_v2.reference.solve_reference',return_value=retry) as solver:
            result=n.reference_replay(case,original,settings)
        self.assertFalse(result['replayed_qualified']);self.assertFalse(result['retry_qualified'])
        self.assertEqual(solver.call_args.args[1],settings)
        self.assertEqual(settings['qualification_tolerance'],1e-7)

    def test_registry_collapses_only_true_uniform_transfer_aliases(self):
        registry=p.policies([10,20,100])
        self.assertEqual(len(registry),21)
        self.assertEqual(sum(r['eligible_recipe'] for r in registry),18)
        self.assertEqual(len({r['policy_id'] for r in registry}),21)
        self.assertTrue(all(r['transfer']=='none' for r in registry if r.get('target')=='uniform'))
        self.assertEqual({r['transfer'] for r in registry if r.get('target')=='learned' and r.get('objective')=='anchor'}, {'none','fixed','directed'})

    def test_rank_rejects_test_data_missing_seeds_and_prefers_fewer_tied_steps(self):
        rows=[]
        for steps in [10,20]:
            for seed in [7,13,42,44,46]:rows.append({'policy_id':f'a{steps}','seed':seed,'role':'development',
                'official_test_used':False,'mean_macro_f1':.9,'worst_view_macro_f1':.8,
                'solver_steps':steps,'eligible_recipe':True})
        self.assertEqual(p.rank_candidates(rows,[7,13,42,44,46])[0]['policy_id'],'a10')
        with self.assertRaises(ValueError):p.rank_candidates(rows[:-1],[7,13,42,44,46])
        bad=copy.deepcopy(rows);bad[0]['role']='test:test2_bbc_dalle'
        with self.assertRaises(ValueError):p.rank_candidates(bad,[7,13,42,44,46])
        with self.assertRaises(ValueError):p.require_development([{'id':'x','view':'clean','role':'test'}])

    def test_two_pair_policy_forward_and_state_are_unchanged(self):
        from test_diverge_direction import tiny,ready
        from diverge_v2_helpers import encoders
        from diverge_direction.model import RecipientModel
        from diverge_direction.protocol import arms
        cfg,base=tiny();base['training']['eval_batch_size']=2
        torch.manual_seed(9);model=ready(RecipientModel(cfg,base,arms(cfg)['D8'],encoders=encoders(base)))
        encoded={'text':torch.randn(2,8),'vision':torch.randn(2,8)}
        snapshot={k:v.clone() for k,v in model.state_dict().items()};variant=copy.deepcopy(model.variant)
        policy={'kind':'geometry','objective':'anchor','target':'uniform','transfer':'none','solver_steps':3}
        expected=d.forward(model,encoded,base,policy,{})['logits']
        for transfer in ['fixed','directed']:
            actual=d.forward(model,encoded,base,{**policy,'transfer':transfer},{})['logits']
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        affine=d.forward(model,encoded,base,{**policy,'objective':'affine_class'},{})
        self.assertEqual(affine['problem']['objective'],'affine_class')
        self.assertEqual(model.variant,variant)
        for name,value in model.state_dict().items():torch.testing.assert_close(value,snapshot[name],rtol=0,atol=0)

    def test_freeze_requires_exact_request_and_never_authorizes_test(self):
        with tempfile.TemporaryDirectory() as scratch:
            dest=Path(scratch);inv=sealed({'test_fixture':True});write_json(dest/'investigation.json',inv)
            req=sealed({'kind':'development_only_retraining_recipe_request','selection_role':'development',
                'official_test_used_for_selection':False,'independent_test_authorized':False,
                'investigation_sha256':inv['sha256'],'evidence_sha256':dict.fromkeys(['audit','numerics','development','matching'],'known')})
            write_json(dest/'recipe_request.json',req)
            ctx=(None,None,None,None,None,dest,None,None,None)
            job={'accept':True,'researcher':'researcher','rationale':'Review exact development recipe','request_sha256':req['sha256']}
            with patch.object(w,'context',return_value=ctx),patch.object(w,'read_result',return_value={'sha256':'known'}):
                with self.assertRaises(ValueError):w.freeze_recipe('fixture',{**job,'accept':False})
                with self.assertRaises(ValueError):w.freeze_recipe('fixture',{**job,'request_sha256':'wrong'})
                result=w.freeze_recipe('fixture',job)
                self.assertTrue(result['approved']);self.assertFalse(result['independent_test_authorized'])

    def test_completed_study_source_closure_is_unchanged(self):
        from diverge_direction.protocol import load,extension_source
        study,_,_=load('config/diverge_direction_45_study.yaml')
        source=extension_source(study)
        self.assertEqual(source['sha256'],'9d58adbaca3230c865bee8d6f76359b0712ec4266caf337fde0045aecc3ca492')
        self.assertEqual(source['parent_training_sha256'],'8379f0675555613b49b61cd4de493ec343c0a5b326aa6eb1f416e2d1c6695c00')
        self.assertEqual(source['parent_evaluation_sha256'],'8e2b46438066f83dc35aa9747ef78b9143a2c71325c97eaa465efa4c9947ba3c')

    def test_development_scoring_and_threshold_fit_reject_official_roles(self):
        from test_diverge_direction import tiny
        _,base=tiny()
        rows=[{'id':str(i),'view':view,'target':i,'role':'development'} for view in ['clean','stress'] for i in range(2)]
        logits=torch.tensor([[3.,-3.],[-3.,3.]]*2)
        result=d.score({'logits':logits},rows,{'policy_id':'fixture','eligible_recipe':False},7,base)
        self.assertEqual(result['mean_macro_f1'],1.)
        self.assertFalse(result['official_test_used'])
        with self.assertRaises(ValueError):d.score({'logits':logits},[{**r,'role':'test:ood'} for r in rows],{'policy_id':'fixture'},7,base)

    def test_original_canonical_parity_checks_base_fields_and_identity(self):
        from test_diverge_direction import tiny
        from diverge_v2.diagnostics import _records
        from diverge_v2.provenance import write_csv
        cfg,_=tiny()
        rows=[{'id':str(i),'view':'clean','target':i,'role':'development','input_sha256':str(i)} for i in range(2)]
        output={'logits':torch.tensor([[3.,-3.],[-3.,3.]]),'base_logits':torch.tensor([[2.,-2.],[-2.,2.]])}
        expected=_records(rows,output['logits'],.5,'full')
        for i,row in enumerate(expected):
            for c in range(2):row.update({f'base_prob_{c}':float(output['base_logits'].softmax(-1)[i,c]),f'base_logit_{c}':float(output['base_logits'][i,c])})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_csv(root/'development_predictions.csv',expected)
            self.assertEqual(d.original_parity(output,rows,root,{'threshold':.5,'precision':'fp32'},cfg)['status'],'passed')
            rows[0]['input_sha256']='changed'
            with self.assertRaises(ValueError):d.original_parity(output,rows,root,{'threshold':.5,'precision':'fp32'},cfg)

    def test_audit_real_joint_layout_and_resume_with_metadata_only_fixture(self):
        from diverge_v2.provenance import file_hash,write_csv
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);origin=root/'old';dest=root/'new';report=origin/'reports/example'
            run=origin/'core/D0__seed_7';binding={'plan_sha256':'known'}
            investigation=sealed({'fixture':True});write_json(dest/'investigation.json',investigation)
            history=[{'epoch':1,'mean_macro_f1':.9},{'epoch':2,'mean_macro_f1':.8}]
            selected={'epoch':1,'threshold':.5,'score':{'mean_macro_f1':.9}}
            for folder in [run/'stages/base',run/'stages/evidence',run]:
                write_json(folder/'history.json',history);write_json(folder/'selected_development.json',selected)
            write_json(run/'evaluation_bundle.json',sealed({'binding':binding,'selected_epoch':1,'threshold':.5}))
            write_json(run/'direction_initialization.json',sealed({'shared_initial_state_sha256':'paired'}))
            for name in ['prediction_parity.json','diagnostic_prediction_parity.json']:
                write_json(run/name,sealed({'status':'passed','decision_disagreements':0}))
            files={p.relative_to(run).as_posix():file_hash(p) for p in run.rglob('*.json')}
            complete=sealed({'binding':binding,'files':files,'selected_development':selected['score']})
            write_json(run/'completion.json',complete)
            evaluated=sealed({'measured':True});write_json(run/'evaluation/manifest.json',evaluated)
            write_json(report/'provenance.json',{'completed_training':{'D0__seed_7':complete['sha256']},'evaluations':{'D0__seed_7':evaluated['sha256']}})
            write_csv(report/'matching_audit.csv',[{'qualified':'False'}])
            index={'files':{p.name:file_hash(p) for p in report.iterdir()}}
            plan={'sha256':'known','runs':[{'run_id':'D0__seed_7','seed':7}]}
            (run/'evaluation_bundle.pt').write_bytes(b'fixture')
            ctx=(None,None,None,{},origin,dest,plan,index,report)
            with patch.object(w,'context',return_value=ctx),patch('diverge_v2.phase_b_retention.available_bundle',return_value=run/'evaluation_bundle.pt'),patch('bmrga.utils.runtime.progress',side_effect=lambda rows,*a,**k:rows):
                result=w.audit('fixture')
                self.assertEqual(result['status'],'passed');self.assertEqual(result['completed_runs'],1)
                self.assertEqual(w.audit('fixture')['sha256'],result['sha256'])
