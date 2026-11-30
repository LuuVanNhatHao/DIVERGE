"""Independent reporting algebra on in-memory cases; no benchmark evidence.

These fixtures never create measured receipts or persist fabricated results.
The only dataset fixture is a temporary, at-most-three-row clean-protocol case.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config
from bmrga.engine.diverge_diagnostics import conditions,logit_budget,profile_solver
from bmrga.engine.discriminative_diagnostics import DiscriminativeEvaluator
from bmrga.reporting.diverge_tables import build_tables,dataset_table
from bmrga.reporting.diverge_validation import verify_paired_table_identity


class DivergeReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_mixed_seed_policy_keeps_single_seed_results_explicit(self):
        from bmrga.reporting.diverge_tables import comparisons
        from bmrga.reporting.diverge import presentations
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        predictions={split:[{'id':split+'_0','target':0,'prediction':0,'prob_1':.1},
                            {'id':split+'_1','target':1,'prediction':1,'prob_1':.9}] for split in cfg['data']['test_splits']}
        run={'identity':{},'manifest':{},'predictions':predictions}
        runs={('mirage_news',variant,42):run for variant in ('static','direct_logit')}
        rows=comparisons(runs,cfg,['static','direct_logit'])
        direct=next(row for row in rows if row['method']=='direct_logit')
        static=next(row for row in rows if row['method']=='static')
        self.assertEqual(direct['uncertainty_unit'],'single_seed_exploratory')
        self.assertEqual(direct['expected_seeds'],[42])
        self.assertEqual(direct['macro_f1_mean_pct'],100.)
        self.assertIsNone(direct['macro_f1_sd_pct'])
        self.assertFalse(direct['comparable'])
        self.assertIsNone(static['macro_f1_mean_pct'])
        self.assertEqual(static['seed_count'],1)
        table=next(iter(presentations({'T2':rows},2).values()))[1]
        self.assertTrue(any('[single seed]' in str(row[0]) for row in table))

    def test_all_twelve_builders_on_nonempty_in_memory_cases(self):
        configurations=[read_config(ROOT/'config'/f'diverge_{dataset}.yaml') for dataset in ('mirage_news','mm_health')]
        temporary=tempfile.TemporaryDirectory(prefix='.diverge-reporting-',dir=ROOT/'outputs');self.addCleanup(temporary.cleanup)
        runs={}
        for cfg in configurations:
            cfg['experiments']['diverge']['seeds']=[7,13]
            cfg['experiments']['diverge'].pop('multiseed_variants',None)
            dataset=cfg['data']['dataset'];extra,_=conditions(cfg)
            cfg['data']['prepared_dir']=str(Path(temporary.name)/dataset/'no_prepared_manifests')
            cfg['training']['curriculum']['partition_file']=str(Path(temporary.name)/dataset/'no_partition.yaml')
            names={'base','full','matched_logit','uniform_evidence','shuffled_evidence','text_evidence','vision_evidence',
                'uniform_reliability','entropy_reliability','disable_preservation','text_side_only','vision_side_only',
                'independent','jde_only',*(f'pgd_{steps}' for steps in cfg['diverge']['diagnostics']['solver_steps']),*(name for name,_ in extra)}
            budget_names={raw+'_budget_matched':raw for raw in cfg['evaluation']['discriminative']['settings']['evidence_matching']['conditions']}
            names.update(budget_names)
            for variant in cfg['experiments']['diverge']['variants']:
                for seed in (7,13):
                    predicted=[0,0,1,1] if variant=='full' and seed==7 else [0,1,1,1] if variant=='full' else [0,0,0,1] if seed==7 else [0,1,0,1]
                    predictions={};diagnostics={}
                    for split in cfg['data']['test_splits']:
                        ordinary=[];records=[];correctness=[]
                        seal=hashlib.sha256(f'synthetic_role_fixture:{dataset}:{variant}:{seed}:{split}'.encode()).hexdigest()
                        for index,target in enumerate((0,0,1,1)):
                            sample=f'{split}_{index}';base_pred=(0,1,0,1)[index];pair=hashlib.sha256(sample.encode()).hexdigest()
                            row={'id':sample,'split':split,'target':target,'prediction':predicted[index],
                                 'prob_1':.8 if predicted[index] else .2,'group_pair_sha256':pair}
                            ordinary.append(row)
                            for condition in names:
                                decision=base_pred if condition in ('base','matched_logit','pgd_0') else predicted[index]
                                records.append({**row,'sample_id':sample,'condition':condition,'prediction':decision,
                                    'prob_1':.8 if decision else .2,'base_prediction':base_pred,
                                    'pred_text_base':base_pred,'pred_vision_base':base_pred})
                                if condition in budget_names:
                                    records[-1].update(diagnostic_only=True,raw_condition=budget_names[condition],
                                        postprocessing_kind='validation_fit_post_geometry_logit_scaling',
                                        geometry_weights_explain_final_logits=False,validation_reference_sha256=seal,
                                        evidence_matching_status='outside_tolerance',evidence_matching_informative=False)
                            for modality in ('text','vision'):
                                correct=int(base_pred==target)
                                for estimator,quality in (('actual_car',.9),('calibrated_confidence',.7),('linear_correctness_probe',.8)):
                                    correctness.append({'sample_id':sample,'split':split,'modality':modality,'estimator_id':estimator,
                                        'base_pred':base_pred,'correctness_label':correct,
                                        'calibrated_probability':quality if correct else 1-quality})
                        predictions[split]=ordinary
                        diagnostics[split]={'predictions.csv':records,'correctness_probabilities.csv':correctness,
                            'evidence_matching.csv':[{'condition':name,'raw_condition':raw,'selection_split':'validation',
                                'test_refitting':False,'validation_reference_sha256':seal} for name,raw in budget_names.items()]}
                    runs[dataset,variant,seed]={'definition':{'run_id':f'{variant}_{seed}'},'root':ROOT/'outputs/nonexistent_test_only',
                        'identity':{'dataset':dataset,'data_protocol':cfg['data'].get('split_protocol','official'),
                            'label_mapping':'unit_fixture','source_sha256':'unit_fixture','comparison_id':'unit_fixture',
                            'checkpoint_sha256':f'unit_fixture_{variant}_{seed}','evidence_status':'synthetic_test'},
                        'manifest':{'train_validation_fingerprints':{'fixture':'same_authorized_membership'}},
                        'summary':[{}],'predictions':predictions,'diagnostics':diagnostics,'validation':None}
                    if variant in ('direct_logit','displacement_matched_gating'):
                        target=[.003908062992365376] if variant=='direct_logit' else [.00010769833326339722,.0001289779305458069]
                        runs[dataset,variant,seed]['manifest']['validation_calibration']={
                            'kind':'validation_displacement_match','status':'outside_tolerance','scale':0.,
                            'reference_checkpoint_sha256':f'unit_fixture_full_{seed}',
                            'target':target,'achieved':[0.]*len(target),'relative_errors':[1.]*len(target)}
        tables,support=build_tables(runs,configurations,{})
        self.assertEqual(set(tables),{'T1','T2','T3','T4','T5','T6','T7','T8','S1','S2','S3','S4'})
        self.assertTrue(all(tables.values()))
        per_seed=next(row for row in support['intervention_seed_metrics.csv'] if row['benchmark']=='mirage_news'
            and row['variant']=='full' and row['seed']==7 and row['condition']=='full' and row['scope']=='ood_split_mean')
        self.assertEqual(per_seed['N'],16)
        self.assertEqual((per_seed['WC'],per_seed['CW']),(8,0))
        self.assertEqual(per_seed['macro_f1'],1.)
        self.assertEqual(per_seed['delta_vs_base_pp'],50.)
        self.assertEqual(per_seed['evidence_status'],'synthetic_test')
        budget=next(row for row in support['intervention_seed_metrics.csv'] if row['benchmark']=='mirage_news'
            and row['variant']=='full' and row['seed']==7 and row['condition']=='uniform_evidence_budget_matched'
            and row['scope']=='ood_split_mean')
        self.assertTrue(budget['diagnostic_only']);self.assertFalse(budget['geometry_weights_explain_final_logits'])
        self.assertEqual(budget['evidence_matching_statuses'],['outside_tolerance'])
        self.assertFalse(next(row for row in tables['T7'] if row['benchmark']=='mirage_news'
            and row['intervention']=='uniform_evidence_budget_matched')['matching_claim_eligible'])
        solver=next(row for row in support['solver_seed_metrics.csv'] if row['benchmark']=='mirage_news'
            and row['variant']=='full' and row['seed']==7 and row['solver_steps']==0)
        self.assertEqual(solver['macro_f1'],.5)
        self.assertIsNone(solver['projected_residual_mean'])
        self.assertTrue(all(row['status']=='pass' for row in verify_paired_table_identity(tables)))
        direct=next(row for row in tables['T5'] if row['variant']=='direct_logit')
        self.assertLess(direct['mirage_news_paired_delta_pp'],0.)
        self.assertFalse(direct['matching_claim_eligible'])
        self.assertEqual(direct['mirage_news_matching_seed_statuses'],{7:'outside_tolerance',13:'outside_tolerance'})
        # Scores and numerical paired statistics are preserved, with explicit qualification.
        direct_stats=next(row for row in tables['S1'] if row['benchmark']=='mirage_news' and row['control']=='direct_logit')
        self.assertFalse(direct_stats['matching_claim_eligible'])
        self.assertEqual(direct_stats['n'],2)
        direct_comparison=next(row for row in tables['T3'] if row['method']=='direct_logit')
        self.assertIsNotNone(direct_comparison['macro_f1_mean_pct'])
        self.assertFalse(direct_comparison['comparable'])
        self.assertIsNone(direct_comparison['rank_style'])
        full=next(row for row in tables['T5'] if row['variant']=='full')
        self.assertEqual(full['mirage_news_paired_delta_pp'],0.)
        overall=next(row for row in tables['T6'] if row['benchmark']=='mirage_news' and row['class']=='overall')
        self.assertEqual(overall['N'],32);self.assertEqual(overall['N'],sum(overall[key] for key in ('CC','CW','WC','WW')))
        self.assertAlmostEqual(overall['net_gain_pp'],37.5)
        self.assertEqual(len(tables['S4']),12)
        car=next(row for row in tables['S4'] if row['benchmark']=='mm_health' and row['modality']=='text' and row['estimator']=='actual_car')
        self.assertAlmostEqual(car['brier_mean'],.01)
        delta=next(row for row in support['calibration_seed_metrics.csv'] if row.get('kind')=='paired_absolute_improvement_positive_favors_car'
                   and row['benchmark']=='mm_health' and row['modality']=='text' and row['reference']=='calibrated_confidence' and row['metric']=='brier')
        self.assertAlmostEqual(delta['mean'],.08)
        from bmrga.reporting.diverge import presentations
        from bmrga.reporting.export import _tex
        rendered=presentations(tables,2)
        _,t2=next(value for name,value in rendered.items() if name.startswith('T2 '))
        text=lambda cell:cell['text'] if isinstance(cell,dict) else cell
        for row in t2:
            self.assertEqual('±' in text(row[2]),row[0]=='DIVERGE (Full)')
        _,s3=next(value for name,value in rendered.items() if name.startswith('S3 '))
        self.assertTrue(any(isinstance(cell,dict) and cell.get('bold') for row in s3 for cell in row))
        self.assertIn(r'\infty',_tex('∞'));self.assertIn(r'\ddagger',_tex('‡'))
        # Missing a declared seed must produce NA, not a partial-cohort mean.
        runs.pop(('mm_health','direct_logit',13))
        repeated,_=build_tables(runs,configurations,{})
        self.assertIsNone(next(row for row in repeated['T5'] if row['variant']=='direct_logit')['mm_health_mf1_mean_pct'])
        runs.pop(('mirage_news','full',13))
        partial,partial_support=build_tables(runs,configurations,{})
        t4=next(row for row in partial['T4'] if row['benchmark']=='mirage_news' and row['configuration']=='full')
        self.assertIsNone(t4['diverge_mean_pct'])
        self.assertEqual(json.loads(t4['diverge_seed_values']),{'7':1.})
        self.assertTrue(any(row['seed']==7 and row['benchmark']=='mirage_news' for row in partial_support['intervention_seed_metrics.csv']))
        car=next(row for row in partial['S4'] if row['benchmark']=='mirage_news' and row['modality']=='text' and row['estimator']=='actual_car')
        self.assertIsNone(car['brier_mean'])
        self.assertAlmostEqual(json.loads(car['brier_seed_values'])['7'],.01)

    def test_t1_real_clean_schema_and_prediction_membership(self):
        from test_clean_protocol import CleanProtocolTests
        fixture=CleanProtocolTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        cfg=fixture.cfg;cfg['project']['evidence_status']='synthetic_test'
        cfg['training']['curriculum']['partition_file']=str(fixture.fixture.root/'no_partition.yaml')
        original=fixture.manifests();original['train'].append(fixture.row('train','excluded-copy','test-real',0))
        cleaned,audit=fixture.clean(original)
        prepared=Path(cfg['data']['prepared_dir']);prepared.mkdir(parents=True,exist_ok=True)
        for split,rows in cleaned.items():(prepared/(split+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf8')
        (prepared/'preparation_config.yaml').write_text(yaml.safe_dump({'data':cfg['data']}),encoding='utf8')
        (prepared/'cleaning_report.yaml').write_text(yaml.safe_dump(audit),encoding='utf8')
        table=dataset_table([cfg],{});train=next(row for row in table if row['partition']=='train')
        self.assertEqual((train['official_parent_entries'],train['retained'],train['excluded']),(3,2,1))
        self.assertEqual(train['status'],'engineering_manifest_statistics_not_benchmark_evidence')
        test=cleaned['test'];run={'predictions':{'test':[{'id':row['id'],'target':row['label'],'group_pair_sha256':row['pair_sha256']} for row in test]}}
        dataset_table([cfg],{},{('mm_health','full',7):run})
        run['predictions']['test'][0]['target']=1
        with self.assertRaisesRegex(ValueError,'membership/labels'):dataset_table([cfg],{},{('mm_health','full',7):run})
        audit['excluded_counts']['train']=0
        (prepared/'cleaning_report.yaml').write_text(yaml.safe_dump(audit),encoding='utf8')
        with self.assertRaises(ValueError):dataset_table([cfg],{})

    def test_logit_budget_preserves_saturated_raw_scores(self):
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        base=np.asarray([[1000.,-1000.],[-1000.,1000.]])
        final=base+np.asarray([[.25,-.25],[-.5,.5]])
        result=logit_budget(base,np.full((2,2),.5),final,cfg)
        self.assertAlmostEqual(result['target_mean'],.75/np.sqrt(2.))
        # A clipped-probability reconstruction is demonstrably different.
        from scipy.special import softmax
        clipped=np.log(softmax(base,axis=-1).clip(cfg['geometry']['qp_lipschitz_floor'],1.))
        self.assertGreater(abs(logit_budget(clipped,np.full((2,2),.5),final,cfg)['target_mean']-result['target_mean']),100.)

    def test_profile_peak_resets_do_not_erase_evaluation_high_watermark(self):
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml');cfg['evaluation']['profile'].update(warmup_batches=1,measured_batches=2)
        model=SimpleNamespace(geometry=SimpleNamespace(solve=lambda problem,steps:None),
            classify_embeddings=lambda encoded,**kwargs:{'solver_state':{'problem':{}}})
        encoded={'text':torch.ones(2,8),'vision':torch.ones(2,8)}
        with patch('torch.cuda.synchronize'),patch('torch.cuda.reset_peak_memory_stats') as reset,patch('torch.cuda.get_device_name',return_value='mocked_bookkeeping_only'),\
             patch('torch.cuda.max_memory_allocated',side_effect=[900,200]),patch('torch.cuda.max_memory_reserved',side_effect=[1000,300]):
            result=profile_solver(model,encoded,cfg,torch.device('cuda'),10)
        reset.assert_called_once();self.assertEqual(result['pre_reset_peak_allocated_bytes'],900)
        self.assertEqual(result['peak_allocated_bytes'],200)
        evaluator=DiscriminativeEvaluator.__new__(DiscriminativeEvaluator)
        evaluator.peak_allocated_bytes=evaluator.peak_reserved_bytes=0
        evaluator._memory({'memory':{'peak_allocated_bytes':900,'peak_reserved_bytes':1000}})
        evaluator._memory({'memory':{'peak_allocated_bytes':200,'peak_reserved_bytes':300}})
        self.assertEqual(evaluator.peak_allocated_bytes,900)


if __name__=='__main__':unittest.main()
