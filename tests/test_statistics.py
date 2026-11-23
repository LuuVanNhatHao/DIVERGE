"""Independent tiny count/ranking/seed witnesses, never benchmark results."""
from dataclasses import replace
from pathlib import Path
import math
import sys
import unittest

import numpy as np
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.reporting import ExperimentKey,EvidenceRecord
from bmrga.reporting.statistics import (aggregate_metric,confusion_metrics,probability_metrics,
    paired_seed_comparison,holm_adjust)


def record(seed,split,value,**changes):
    key=ExperimentKey('mirage_news','full','fine_tuned','reliability_anchor_drift',seed,split,
        f'{seed:064x}',protocol_sha256='c'*64)
    if changes:key=replace(key,**changes)
    return EvidenceRecord(key,{'macro_f1':value},{})


class ReportingStatisticsTests(unittest.TestCase):
    def test_binary_confusion_formulas_and_declared_zero_division(self):
        values=confusion_metrics([[1,1],[0,2]])
        self.assertEqual(values['samples'],4);self.assertEqual(values['accuracy'],.75)
        self.assertAlmostEqual(values['positive_f1'],.8)
        self.assertAlmostEqual(values['negative_f1'],2/3)
        self.assertAlmostEqual(values['macro_f1'],(.8+2/3)/2)
        self.assertEqual(values['positive_recall'],1.)
        self.assertEqual(values['class_1_recall'],1.)
        self.assertIsNone(values['roc_auc']);self.assertIsNone(values['pr_auc'])
        zero=confusion_metrics([[2,0],[0,0]])
        self.assertEqual(zero['positive_f1'],0.);self.assertEqual(zero['macro_f1'],.5)

    def test_same_confusion_matrix_does_not_determine_ranking_metrics(self):
        targets=[0,0,1,1]
        a=np.array([.2,.8,.7,.9]);b=np.array([.2,.9,.7,.8])
        first=probability_metrics(targets,np.column_stack((1-a,a)))
        second=probability_metrics(targets,np.column_stack((1-b,b)))
        self.assertEqual(first['confusion_matrix'],second['confusion_matrix'])
        self.assertEqual(first['macro_f1'],second['macro_f1'])
        self.assertEqual(first['roc_auc'],.75);self.assertEqual(second['roc_auc'],.5)
        self.assertNotEqual(first['pr_auc'],second['pr_auc'])

    def test_locked_threshold_compares_serialized_float32_probability_in_float64(self):
        values=probability_metrics([0],np.array([[.3,.7]],dtype=np.float32),threshold=.7)
        self.assertEqual(values['predictions'],[0]);self.assertIsNone(values['roc_auc'])
        self.assertIsNone(values['pr_auc']);self.assertEqual(values['ranking_status'],'undefined_missing_target_class')

    def test_invalid_count_and_probability_inputs_fail_explicitly(self):
        for value in ([[0,0],[0,0]],[[-1,2],[0,1]],[[1.,0.],[0.,1.]],[[True,False],[False,True]]):
            with self.subTest(value=value),self.assertRaises(ValueError):confusion_metrics(value)
        for value in ([[.2,.2]],[[float('nan'),0.]],[[1.1,-.1]]):
            with self.subTest(value=value),self.assertRaises(ValueError):probability_metrics([0],value)

    def test_ood_aggregation_uses_one_mean_per_seed_before_sample_sd(self):
        splits=['a','b','c','d'];values=[.2,.4,.6,.8]
        rows=[record(seed,split,value+offset) for seed,offset in [(7,0.),(13,.1)] for split,value in zip(splits,values)]
        result=aggregate_metric(rows,'macro_f1',splits=splits,expected_seeds=[7,13])
        self.assertEqual(result['completed_seeds'],2);self.assertAlmostEqual(result['mean'],.55)
        self.assertAlmostEqual(result['sample_sd'],np.std([.5,.6],ddof=1))
        self.assertNotAlmostEqual(result['sample_sd'],np.std([.2,.4,.6,.8,.3,.5,.7,.9],ddof=1))
        self.assertEqual(result['seed_ids'],[7,13]);self.assertEqual(result['status'],'measured')

    def test_missing_domain_never_becomes_an_extra_seed_or_zero_score(self):
        rows=[record(7,'a',.2),record(7,'b',.4),record(13,'a',.9)]
        result=aggregate_metric(rows,'macro_f1',splits=['a','b'],expected_seeds=[7,13])
        self.assertEqual(result['completed_seeds'],1);self.assertAlmostEqual(result['mean'],.3)
        self.assertIsNone(result['sample_sd']);self.assertIsNone(result['ci_lower'])
        self.assertEqual(result['missing_by_seed'],{'13':['b']})

    def test_aggregation_rejects_duplicate_checkpoint_protocol_and_roster_mixes(self):
        base=record(7,'a',.7)
        cases=[[base,base],[base,record(7,'b',.8,checkpoint_sha256='d'*64)],
            [base,record(13,'a',.8,protocol_sha256='d'*64)],
            [base,record(13,'a',.8,mechanism_version='symmetric_legacy')]]
        for rows in cases:
            with self.subTest(rows=rows),self.assertRaises(ValueError):aggregate_metric(rows,'macro_f1',splits=['a','b'])
        with self.assertRaises(ValueError):aggregate_metric([base],'macro_f1',splits=['a'],expected_seeds=[13])

    def test_paired_difference_statistics_match_independent_t_formula(self):
        seeds=[7,13,42,44,46];left=dict(zip(seeds,[.8,.7,.9,.75,.85]));right=dict(zip(seeds,[.6,.65,.6,.55,.8]))
        measured=paired_seed_comparison(left,right,expected_seeds=seeds)
        differences=np.array([left[seed]-right[seed] for seed in seeds]);mean=differences.mean();sd=differences.std(ddof=1)
        se=sd/math.sqrt(5);half=student_t.ppf(.975,4)*se
        self.assertAlmostEqual(measured['delta_reference_minus_control'],mean)
        self.assertAlmostEqual(measured['delta_sample_sd'],sd)
        self.assertAlmostEqual(measured['effect_size_dz'],mean/sd)
        self.assertAlmostEqual(measured['ci_lower'],mean-half);self.assertAlmostEqual(measured['ci_upper'],mean+half)
        self.assertAlmostEqual(measured['p_paired_t'],2*student_t.sf(abs(mean/se),4))
        self.assertEqual(measured['reference_wins'],5)

    def test_incomplete_matched_cohort_has_only_descriptive_differences(self):
        measured=paired_seed_comparison({7:.8,13:.7,42:.9},{7:.6,13:.65},expected_seeds=[7,13,42])
        self.assertEqual(measured['paired_seeds'],2);self.assertEqual(measured['status'],'incomplete_matched_cohort')
        self.assertIsNotNone(measured['delta_reference_minus_control'])
        for field in ('ci_lower','ci_upper','p_paired_t','effect_size_dz'):self.assertIsNone(measured[field])

    def test_single_seed_and_zero_variance_inference_are_unavailable(self):
        for result in (paired_seed_comparison({7:.8},{7:.7}),
                paired_seed_comparison({7:.8,13:.8},{7:.7,13:.7})):
            for field in ('ci_lower','ci_upper','p_paired_t','effect_size_dz'):self.assertIsNone(result[field])
        self.assertIsNone(paired_seed_comparison({7:.8},{7:.7})['delta_sample_sd'])

    def test_holm_uses_only_a_complete_prespecified_family(self):
        names=list('abcdefgh');pvalues=[.01,.02,.04,.05,.1,.2,.4,.8]
        rows=[{'reference':'full','control':name,'p_paired_t':p} for name,p in zip(names,pvalues)]
        result=holm_adjust(rows,expected_controls=names)
        expected=np.minimum(1.,np.maximum.accumulate(np.arange(8,0,-1)*pvalues))
        np.testing.assert_allclose([row['p_holm'] for row in result],expected)
        partial=holm_adjust(rows[:-1],expected_controls=names)
        self.assertTrue(all(row['p_holm'] is None for row in partial))
        rows[0]['p_paired_t']=None
        self.assertTrue(all(row['p_holm'] is None for row in holm_adjust(rows,expected_controls=names)))


if __name__=='__main__':unittest.main()
