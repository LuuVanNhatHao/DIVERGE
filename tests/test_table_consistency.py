"""Conditional cross-table identities and actual prediction provenance witnesses."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.reporting import ExperimentKey,EvidenceRecord,EvidenceBundle
from bmrga.reporting.statistics import probability_metrics
from bmrga.reporting.validation import TABLE_NAMES,validate_bundle,validate_tables


def scope(**updates):
    row={'dataset':'mirage_news','method':'full','encoder_regime':'fine_tuned',
        'mechanism_version':'reliability_anchor_drift','protocol_sha256':'c'*64,'scope':'ood_mean',
        'aggregation':'equal_ood_split_mean_then_seed_mean','seed_ids':json.dumps([7,13]),
        'checkpoint_identities':json.dumps({'7':'a'*64,'13':'b'*64}),'completed_seeds':2,
        'expected_seeds':2,'intervention':'full','solver_budget':None,'evidence_type':'measured','status':'measured'}
    return row|updates


def tables():
    result={name:[{'status':'not_applicable'}] for name in TABLE_NAMES}
    result.update(T2=[scope(accuracy_mean=.8)],T4=[scope(accuracy_mean=.8,macro_f1_mean=.75)],
        T5=[scope(macro_f1_mean=.75)],T6=[scope(base_macro_f1_mean=.65,adapted_macro_f1_mean=.75,
            beneficial_rate_mean=4.,harmful_rate_mean=1.,net_gain_mean=3.)],
        T7=[scope(adapted_macro_f1_mean=.75),scope(intervention='disable_adaptation',solver_budget=0,adapted_macro_f1_mean=.65)])
    return result


def evidence():
    key=ExperimentKey('mirage_news','full','fine_tuned','reliability_anchor_drift',42,'test1_nyt_mj','a'*64,protocol_sha256='c'*64)
    samples=tuple({'id':str(index),'sample_id':str(index),'target':index,'prediction':index,
        'prob_0':probabilities[0],'prob_1':probabilities[1],
        'checkpoint_sha256':'a'*64,'decision_threshold':.5,'group_pair_sha256':str(index+1)*64}
        for index,probabilities in enumerate(((.8,.2),(.3,.7))))
    metrics=probability_metrics([0,1],[[.8,.2],[.3,.7]])
    return EvidenceRecord(key,metrics,{'threshold_source':'validation','threshold':.5},samples)


class TableConsistencyTests(unittest.TestCase):
    def test_required_full_base_and_transition_equalities_are_checked(self):
        report=validate_tables(tables())
        self.assertEqual(report['status'],'passed');self.assertFalse(report['errors'])
        names={row['check'] for row in report['checks']}
        self.assertIn('T2.OOD_ACC==T4.Full_OOD_ACC',names)
        self.assertIn('T6.Base_MF1==T7.Disable_Adaptation_MF1',names)
        self.assertIn('T6.W_to_C-C_to_W==Net_Gain',names)

    def test_real_mismatches_fail_without_rounding_or_adjusting_values(self):
        measured=tables();measured['T6'][0]['adapted_macro_f1_mean']=.750001
        report=validate_tables(measured)
        self.assertEqual(report['status'],'failed')
        self.assertTrue(any('T5.Full_MF1' in row['check'] for row in report['errors']))
        with self.assertRaises(ValueError):validate_tables(measured,raise_on_error=True)
        self.assertEqual(measured['T6'][0]['adapted_macro_f1_mean'],.750001)

    def test_distinct_seeds_checkpoints_regimes_and_mechanisms_are_not_forced_equal(self):
        for change in ({'seed_ids':json.dumps([7,42]),'checkpoint_identities':json.dumps({'7':'a'*64,'42':'d'*64})},
                {'checkpoint_identities':json.dumps({'7':'d'*64,'13':'e'*64})},
                {'encoder_regime':'frozen'},{'mechanism_version':'symmetric_legacy'},{'protocol_sha256':'d'*64},
                {'aggregation':'pooled_instances'}):
            measured=tables();measured['T4'][0].update(change,accuracy_mean=.123,macro_f1_mean=.321)
            report=validate_tables(measured)
            self.assertFalse(report['errors'],report)
            self.assertTrue(any(row['check']=='T2.OOD_ACC==T4.Full_OOD_ACC' for row in report['skipped']))

    def test_published_rows_never_acquire_a_matched_experimental_scope(self):
        measured=tables();measured['T2'].append(scope(evidence_type='published',accuracy_mean=99.))
        report=validate_tables(measured)
        self.assertFalse(report['errors'])

    def test_seed_count_mismatch_and_single_seed_sd_are_invalid(self):
        for change in ({'completed_seeds':5},{'seed_ids':'[7]','checkpoint_identities':json.dumps({'7':'a'*64}),
                'completed_seeds':1,'accuracy_sd':0.}):
            measured=tables();measured['T2'][0].update(change)
            self.assertEqual(validate_tables(measured)['status'],'failed')

    def test_missing_measurements_are_incomplete_rather_than_zero(self):
        measured={name:[{'status':'unexecuted'}] for name in TABLE_NAMES}
        report=validate_tables(measured)
        self.assertEqual(report['status'],'incomplete');self.assertFalse(report['errors'])

    def test_binary_metrics_are_recomputed_from_actual_probabilities(self):
        item=evidence();report=validate_bundle(EvidenceBundle(records=[item]))
        self.assertEqual(report['status'],'passed');self.assertFalse(report['errors'])
        changed=replace(item,metrics={**item.metrics,'macro_f1':.123})
        self.assertEqual(validate_bundle(EvidenceBundle(records=[changed]))['status'],'failed')

    def test_confusion_totals_and_saved_decisions_cannot_disagree_with_samples(self):
        item=evidence()
        wrong=replace(item,metrics={**item.metrics,'confusion_matrix':[[1,0],[1,0]]})
        self.assertEqual(validate_bundle(EvidenceBundle(records=[wrong]))['status'],'failed')
        samples=[dict(row) for row in item.samples];samples[1]['prediction']=0
        wrong=replace(item,samples=tuple(samples))
        self.assertEqual(validate_bundle(EvidenceBundle(records=[wrong]))['status'],'failed')

    def test_one_checkpoint_cannot_be_relabelled_as_another_mechanism_or_seed(self):
        item=evidence()
        for change in ({'mechanism_version':'symmetric_legacy'},{'seed':7},{'encoder_regime':'frozen'}):
            other=replace(item,key=replace(item.key,**change))
            self.assertEqual(validate_bundle(EvidenceBundle(records=[item,other]))['status'],'failed')
        self.assertEqual(validate_bundle(EvidenceBundle(records=[item,item]))['status'],'failed')

    def test_threshold_provenance_and_sample_checkpoint_are_not_optional_claims(self):
        item=evidence()
        for wrong in (replace(item,provenance={'threshold':.5,'threshold_source':'test'}),
                replace(item,samples=tuple({**row,'checkpoint_sha256':'b'*64} for row in item.samples))):
            self.assertEqual(validate_bundle(EvidenceBundle(records=[wrong]))['status'],'failed')

    def test_invalid_p_values_for_incomplete_paired_rosters_are_rejected(self):
        measured=tables();measured['S1']=[scope(reference='full',control='static',paired_seeds=2,
            expected_seeds=5,p_paired_t=.01)]
        self.assertEqual(validate_tables(measured)['status'],'failed')
        measured['S1'][0].update(expected_seeds=2,reference_mean=.8,control_mean=.7,
            delta_reference_minus_control=-.1,comparison_direction='control_minus_reference')
        self.assertEqual(validate_tables(measured)['status'],'failed')

    def test_cleaning_table_never_substitutes_original_counts_for_retained(self):
        measured=tables();measured['T1']=[{'status':'measured','dataset':'mm_health',
            'original_samples':4,'retained_samples':3,'class_0_support':2,'class_1_support':2}]
        self.assertEqual(validate_tables(measured)['status'],'failed')


if __name__=='__main__':unittest.main()
