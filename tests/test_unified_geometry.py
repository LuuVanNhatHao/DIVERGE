"""Bounded regression checks for canonical E1/E3 predictions and paired inference."""

from collections import defaultdict
from contextlib import contextmanager
import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src'),str(ROOT/'tests')]

import numpy as np
import torch

from diverge import panels, protocol
from diverge.artifacts import save_receipt
from diverge.core.canonical import state_hash
from diverge.core.geometry import solve
from diverge.core.provenance import write_csv
from diverge.core.reference import numpy_problem
from diverge.model import make_head
from diverge.rank_geometry import restrict_to_axis, spectrum
from diverge.records import ROOT, digest, read_sealed, sealed, write_immutable
from test_diverge_study import tiny_model, tiny_panel
from test_rank_validation import problem
from tools import unified_geometry as workflow, unified_geometry_records as records
from tools import unified_geometry_report as report, unified_rank_audit as audit


def fixture(seeds=(7,), splits=('test2',)):
    model, cfg, runtime = tiny_model()
    model.cfg['solver']['steps'] = cfg['solver']['steps'] = 2
    parent = protocol.load('config/study.yaml')
    parent['controls'].update(head_epochs=1, head_batch_size=2)
    parent['statistics'].update(bootstrap_iterations=4)
    units = [{'dataset': 'mirage_news', 'seed': seed, 'checkpoint_sha256': f'checkpoint{seed}',
              'bundle_file_sha256': f'bundle{seed}', 'threshold': .5, 'precision': 'fp32',
              'state_sha256': state_hash(model.state_dict())} for seed in seeds]
    reg = sealed({'dataset': 'mirage_news', 'seeds': list(seeds), 'units': units, 'solver_steps': 2,
        'test_splits': list(splits), 'test_counts': dict.fromkeys(splits,2), 'labels': ['real','fake'],
        'dose': parent['dose'], 'statistics': parent['statistics'], 'estimands': report.estimands(),
        'test_scope': 'retrospective_previously_inspected_benchmarks', 'numerical_samples': 2,
        'panel_seed': 1, 'spectrum_tolerance': 1e-7})
    return model, cfg, runtime, parent, reg, units


def heads(model, panel):
    with torch.no_grad():
        output = model.classify_embeddings(panel.encoded,adapt=False)
        dimension = model.control_features(output['local'],output['evidence']).shape[-1]
    return {'common_scalar':make_head(dimension,1,4), 'common_gate':make_head(dimension,2*model.cfg['geometry']['rank'],4)}


def shared_fixture():
    model,cfg,runtime,parent,reg,units = fixture()
    panel = tiny_panel()
    shared = records.SharedReadouts(panel,model,runtime,torch.device('cpu'),heads(model,panel),
                                   steps=2,tolerance=1e-7,numerical=0,panel_seed=1)
    return shared,reg,units[0]


class CanonicalTests(unittest.TestCase):
    def test_shared_readouts_and_parquet_roundtrip_preserve_identity(self):
        shared,reg,unit = shared_fixture()
        rows = records.encode_records(shared,unit,reg,points=[],stage='selection')
        self.assertEqual(len(rows),2*len(records.READOUTS))
        self.assertEqual(set(records.validate_records(rows,unit,reg)),
                         {('policy_selection','clean',str(i),name) for i in range(2) for name in records.READOUTS})
        for name in ('full','affine'):
            measured = records.select(rows,name)
            expected = shared.geometry.render(name)
            self.assertEqual([r['prob_1'] for r in measured],[r['prob_1'] for r in expected])
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            path = Path(directory)/'canonical.parquet'
            records.write_records(path,rows,unit,reg,expected_count=2)
            restored = panels.read_predictions(path)
            self.assertEqual(restored,rows)
            records.validate_records(restored,unit,reg,expected_count=2)
            records.write_records(path,restored,unit,reg)
        with self.assertRaisesRegex(ValueError,'policy_selection'):
            altered = copy.deepcopy(shared)
            altered.rows[0]['role'] = 'validation_audit'
            records.fit_points(altered,reg['labels'],.5,reg['dose'])

    def test_mismatched_checkpoint_threshold_base_rank_and_membership_fail(self):
        shared,reg,unit = shared_fixture()
        original = records.encode_records(shared,unit,reg,points=[],stage='selection')
        for key,value in (('checkpoint_sha256','another'),('threshold',.7),('base_prob_1',.333),
                          ('prediction',9),('readout_config_json','{}'),('rank_group','G9')):
            rows = copy.deepcopy(original)
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                records.validate_records(rows,unit,reg)
        with self.assertRaisesRegex(ValueError,'incomplete sample'):
            records.validate_records(original[1:],unit,reg)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            records.validate_records([*original,original[0]],unit,reg)
        with self.assertRaisesRegex(ValueError,'membership'):
            records.validate_records(original,unit,reg,expected_count=3)

    def test_missing_checkpoint_plan_never_dispatches_training(self):
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            unit,missing = workflow.checkpoint_unit(Path(directory),{},'mirage_news',7,{}, {})
            self.assertIsNone(unit)
            self.assertEqual(len(missing),4)
            contract = {'dataset':'mirage_news','cohort_root':'outputs/source','seeds':[7],
                        'controls':{},'test_splits':['test2'],'native_threshold':'selected',
                        'test_scope':'retrospective'}
            observed = workflow.plan(Path(directory),contract,[],missing)
            self.assertEqual(observed['new_pr_training_runs'],0)
            self.assertFalse(observed['automatic_recovery'])
            with patch('diverge.training.train_branch',side_effect=AssertionError('No training')):
                with self.assertRaises(FileNotFoundError):
                    workflow.prepare(Path(directory),contract,[],missing,'config/study.yaml')


def synthetic_rows(unit,reg,split,records_in_domain):
    output = []
    for index,(target,prediction,group) in enumerate(records_in_domain):
        base = .8 if target else .2
        probability = .8 if prediction else .2
        for name in records.READOUTS:
            value = base if name == 'base' else probability
            output.append({'role':'test:'+split,'view':'clean','id':str(index),'group_id':split+str(index),
                'target':target,'prob_1':value,'prob_0':1-value,'base_prob_1':base,'base_prob_0':1-base,
                'logit_0':0.,'logit_1':value,'base_logit_0':0.,'base_logit_1':base,'centered_logit_delta_l2':.1,
                'readout':name,'mode':'native','pair':'native','rank_group':group})
    return output


class StatisticalTests(unittest.TestCase):
    def test_domain_mean_pooled_and_rank_subgroups_are_separate_metrics(self):
        _,_,_,_,reg,units = fixture(splits=('test2','test3'))
        # Six records with an uneven class/rank allocation expose nonlinear F1 aggregation.
        first = [(0,0,'G0'),(0,0,'G1')]
        second = [(1,1,'G2'),(1,0,'G2'),(1,0,'G2'),(0,0,'G0')]
        rows = synthetic_rows(units[0],reg,'test2',first)+synthetic_rows(units[0],reg,'test3',second)
        table = report.seed_metrics(rows,units[0],reg)
        cells = {(r['aggregation'],r['rank_group']):r for r in table if r['readout']=='full' and r['domain']=='all_domains'}
        self.assertNotAlmostEqual(cells['domain_mean','all']['macro_f1'],cells['pooled','all']['macro_f1'])
        weighted = sum(cells['pooled',g]['macro_f1']*cells['pooled',g]['samples'] for g in records.RANKS)/6
        self.assertNotAlmostEqual(weighted,cells['pooled','all']['macro_f1'])
        for aggregation in ('domain_mean','pooled'):
            spec = {'mode':'native','control':'affine','contrast':'all','aggregation':aggregation,'metric':'macro_f1','scope':'overall'}
            self.assertAlmostEqual(report.statistics.effect(report.effect_terms(rows,units[0],reg,spec)),0.)

    def test_matched_statistics_use_the_qualified_seed_intersection(self):
        _,_,_,_,registration,units = fixture(seeds=(7,13))
        spec = next(r for r in report.estimands() if r['mode']=='matched' and r['scope']=='rank'
                    and r['contrast']=='G1' and r['metric']=='macro_f1' and r['control']=='rank1')
        reg = {**registration,'estimands':[spec]}
        row = {'role':'test:test2','view':'clean','id':'a','group_id':'a','target':0,'base_prob_1':.8}
        from diverge import statistics
        cells = [statistics.cell([{**row,'prob_1':.2}],.5,'macro_f1',1.),
                 statistics.cell([{**row,'prob_1':.8}],.5,'macro_f1',-1.)]
        case = { (spec['estimand'],7):cells }
        paired = [{**spec,'seed':7,'effect':.5,'included':True,'reasons':[]},
                  {**spec,'seed':13,'effect':.1,'included':False,'reasons':['failed_matching']}]
        observed = report.inference(case,paired,reg)[0]
        self.assertEqual(observed['seed_ids'],[7])
        self.assertEqual(observed['effects'],[.5])
        self.assertIsNone(observed['sample_sd'])
        self.assertFalse(observed['qualified'])
        self.assertIsNone(observed['raw_p'])
        self.assertAlmostEqual(observed['mean_effect'],.5)
        paired[0]['effect'] = .2
        with self.assertRaisesRegex(ValueError,'effects differ'):
            report.inference(case,paired,reg)


class RankAuditTests(unittest.TestCase):
    def test_exact_rank_one_equivalence_requires_the_box_to_preserve_the_axis(self):
        _,cfg,_,_,_,_ = fixture()
        cfg['solver'].update(policy='safe_fixed',steps=3)
        p = problem()
        for key,value in list(p.items()):
            if isinstance(value,torch.Tensor):
                p[key] = value[:1].clone()
        p['j'][:,1,:,0] = torch.tensor([-1.,-.5,.5,1.],dtype=torch.float64)
        p['j'][:,1,:,1] = p['j'][:,1,:,0]
        p['class_j'] = p['j'].reshape(1,2,2,2,2).mean(-2)
        p['maps'] = p['class_j']
        p['lower'][:,1] = -2.
        p['upper'][:,1] = 2.
        axis,rank = spectrum(p,1e-7)
        self.assertEqual(rank[0]['rank'],1)
        full,_ = solve(p,cfg['solver'])
        reduced = restrict_to_axis(p,axis)
        line = solve(reduced,cfg['solver'])[0]*axis
        torch.testing.assert_close(full,line,atol=1e-12,rtol=1e-12)
        result = audit.audit_case(numpy_problem(p,0),full[0].numpy(),line[0].numpy(),cfg)
        self.assertLess(result['full_rank1_update_l2_fp64'],1e-12)
        p['lower'][:,1,0] = -.001
        p['upper'][:,1,0] = .001
        full,_ = solve(p,cfg['solver'])
        line = solve(restrict_to_axis(p,axis),cfg['solver'])[0]*axis
        result = audit.audit_case(numpy_problem(p,0),full[0].numpy(),line[0].numpy(),cfg)
        self.assertGreater(result['full_rank1_update_l2_fp64'],1e-4)
        self.assertGreater(result['points'][-1]['active_box_coordinates'],0)
        self.assertGreater(result['points'][-1]['orthogonal_displacement_l2'],1e-4)
        # Frozen solver archives retain Rank-1 in its one-dimensional coordinates.
        restricted_native = solve(restrict_to_axis(p,axis),cfg['solver'])[0][0].numpy()
        replay = audit.audit_case(numpy_problem(p,0),full[0].numpy(),restricted_native,cfg)
        self.assertAlmostEqual(replay['production_rank1_vs_fp64_update_l2'],0.,places=12)


class WorkflowTests(unittest.TestCase):
    def test_small_end_to_end_exports_shared_reports_and_resumes(self):
        model,cfg,runtime,parent,reg,units = fixture()
        cfg['solver']['steps'] = 2
        model.cfg['solver']['steps'] = 2
        state = model,runtime,torch.device('cpu')

        @contextmanager
        def load(*args):
            yield state

        def encode(role,name,*args,**kwargs):
            return tiny_panel(name)

        def qualified(cases,*args):
            return [{'qualified':True,'derivatives_qualified':True,'negative_gap':False} for _ in cases]

        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            write_immutable(root/'registration.json',reg)
            job = {'accept':True,'request_sha256':reg['sha256'],'researcher':'fixture','rationale':'reviewed'}
            workflow.approval(root,reg,'development',job)
            context = parent,root,{},cfg,runtime
            with patch.object(workflow,'loaded',side_effect=load), patch.object(workflow,'roles',return_value=dict.fromkeys(
                    ('fit','development','policy_selection','validation_audit'))), patch.object(workflow,'encoded',side_effect=encode), patch(
                    'diverge.rank_validation.check_runtime'), patch('diverge.rank_validation.inputs',return_value=({'test2':object()},[])), patch(
                    'diverge.rank_reporting.check_references',side_effect=qualified), patch.object(audit,'check_transfer_references',side_effect=qualified):
                planned = workflow.prepare_evaluation(root,reg,context,ROOT/'config/study.yaml')
                self.assertFalse(planned['test_inference_dispatched'])
                request = read_sealed(root/'evaluation_request.json')
                consent = workflow.approval(root,reg,'evaluation',{**job,'request_sha256':request['sha256']})
                # The raw loader's group mapping is supplied by the source dataset on Vast.
                class Role:
                    pass
                with patch('diverge.rank_validation.inputs',return_value=({'test2':Role()},[])):
                    exported = workflow.run_evaluation(root,reg,context)
                    self.assertEqual(workflow.run_evaluation(root,reg,context),exported)
            self.assertEqual(report.verify(root,reg,consent),exported)
            self.assertTrue(exported['REMOTE_EXECUTION_COMPLETE'])
            self.assertFalse(exported['REMOTE_EXPERIMENT_VERIFIED'])
            report.check_report_tables(root,reg)
            effects = root/'report/paired_statistics.csv'
            original = effects.read_bytes()
            values = list(csv.DictReader(original.decode().splitlines()))
            values[0]['mean_effect'] = '999'
            write_csv(effects,values)
            with self.assertRaises(ValueError):
                report.check_report_tables(root,reg)


if __name__ == '__main__':
    unittest.main()
