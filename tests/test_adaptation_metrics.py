"""Scientific reporting on tiny explicit fixtures, never benchmark results."""
from __future__ import annotations
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.adaptation_metrics import (standardize_sample_record,adaptation_utility,
    stratified_utility,generator_robustness)
from bmrga.experiments.scientific_tables import write_scientific_tables,TABLE_FIELDS


SPLITS=['test2_bbc_dalle','test3_cnn_dalle','test4_bbc_sdxl','test5_cnn_sdxl']


class AdaptationMetricTests(unittest.TestCase):
    def raw(self,index=0,*,base=(.3,.7),adapted=(.1,.9),target=1,run='full__seed_42',split='test'):
        row={'run_name':run,'dataset':'mirage_news','data_protocol':'official','seed':42,'split':split,
            'id':str(index),'target':target,'threshold':.8,'checkpoint_sha256':'a'*64,
            'group_pair_sha256':hashlib.sha256(f'{split}/{index}'.encode()).hexdigest()}
        row.update({f'prob_{i}':value for i,value in enumerate(adapted)})
        if base is not None:row.update({f'base_prob_{i}':value for i,value in enumerate(base)})
        return row

    def canonical(self,**kwargs):
        return standardize_sample_record(self.raw(**kwargs),2,variant='full',regime='fine_tuned')

    def test_locked_threshold_transitions_are_not_argmax_flips(self):
        row=self.canonical()
        self.assertEqual(row['transition_type'],'WC')
        self.assertEqual(row['base_prediction'],0);self.assertEqual(row['adapted_prediction'],1)
        self.assertEqual(json.loads(row['base_probability']),[.3,.7])
        # Both argmaxes are class1. Utility follows threshold0.8 instead.
        metrics=adaptation_utility([row],2)
        self.assertEqual(metrics['wc'],1);self.assertEqual(metrics['net_gain'],100.)
        self.assertEqual(metrics['delta_accuracy_pp'],100.)

    def test_four_boolean_cells_partition_support_and_accuracy_change(self):
        rows=[]
        for index,(base,adapted,target) in enumerate(((0,0,0),(0,1,0),(0,1,1),(0,0,1))):
            probability=lambda label:(.1,.9) if label else (.9,.1)
            rows.append(self.canonical(index=index,base=probability(base),adapted=probability(adapted),target=target))
        result=adaptation_utility(rows,2)
        self.assertEqual([result[key] for key in ('cc','cw','wc','ww')],[1,1,1,1])
        self.assertEqual(result['beneficial_rate'],25.);self.assertEqual(result['harmful_rate'],25.)
        self.assertEqual(result['net_gain'],0.);self.assertEqual(result['base_accuracy'],.5)
        self.assertAlmostEqual(result['adapted_macro_f1'],.5)
        with self.assertRaisesRegex(ValueError,'repeats'):adaptation_utility(rows+rows[:1],2)
        changed=copy.deepcopy(rows);changed[0]['checkpoint_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'mix'):adaptation_utility(changed,2)

    def test_missing_geometry_is_explicit_and_observed_diagnostics_are_retained(self):
        absent=self.canonical(base=None)
        self.assertIsNone(absent['base_probability']);self.assertIsNone(absent['text_displacement'])
        self.assertIsNone(absent['transition_type'])
        self.assertEqual(adaptation_utility([absent],2)['status'],'not_applicable_to_configured_head')
        observed=standardize_sample_record(self.raw(),2,diagnostics={'delta_t':.1,'delta_v':.2,
            'base_classifier_margin_t':1.2,'adapted_base_winner_margin_t':.9,
            'reliability_t':.8,'objective_initial':2.,'objective_final':1.},
            modality={'text_prob_0':.2,'text_prob_1':.8,'vision_prob_0':.4,'vision_prob_1':.6})
        self.assertEqual(observed['text_displacement'],.1);self.assertEqual(observed['base_margin_t'],1.2)
        self.assertEqual(observed['adapted_margin_t'],.9)
        self.assertEqual(json.loads(observed['text_probability']),[.2,.8])

    def test_probability_vectors_and_saved_decisions_are_validated(self):
        row=self.raw();row['prediction']=0
        with self.assertRaisesRegex(ValueError,'locked'):standardize_sample_record(row,2)
        row=self.raw();row['prob_1']=.4
        with self.assertRaises(ValueError):standardize_sample_record(row,2)
        row=self.raw();row.pop('base_prob_1')
        with self.assertRaisesRegex(ValueError,'Partial'):standardize_sample_record(row,2)
        row=self.raw();row['adapted_probability']=np.array([.2,.8]);row.pop('prob_0');row.pop('prob_1')
        self.assertEqual(standardize_sample_record(row,2)['adapted_prediction'],1)

    def test_stratification_never_mixes_runs_and_uses_declared_split_metadata(self):
        rows=[self.canonical(index=0),self.canonical(index=0,run='control__seed_42')]
        for row in rows:row.update(reliability_t=.9,reliability_v=.2,decision_margin_base=-.4,disagreement=.7)
        settings={'split_metadata':{'test':{'publisher':'BBC','image_generator':'DALL_E'}},
            'reliability_edges':[0.,.5,1.],'margin_edges':[0.,1.,None],'disagreement_edges':[0.,.5,1.]}
        result=stratified_utility(rows,2,settings)
        self.assertEqual(len(result),12)
        self.assertTrue(all(row['samples']==1 for row in result))
        self.assertTrue(any(row['dimension']=='publisher' and row['stratum']=='BBC' for row in result))
        self.assertTrue(any(row['stratum']=='text=1;vision=0' for row in result))

    def summary(self):
        values=[.2,.8,.7,.9]
        return [{'run_name':'full__seed_42','variant':'full','regime':'fine_tuned','dataset':'mirage_news',
            'data_protocol':'official','seed':42,'split':split,'threshold':.8,'checkpoint_sha256':'a'*64,
            'macro_f1':value,'accuracy':value,'positive_f1':value,'positive_recall':value/2,
            'parameters_total':1000,'parameters_trainable':1000,'parameters_head':40,'parameters_projection':100,
            'roc_auc':.9,'class_0_f1_score':value,'class_1_f1_score':value}
            for split,value in zip(SPLITS,values)]

    def test_generator_metrics_are_equal_split_means_at_matched_seed(self):
        rows=self.summary();other=copy.deepcopy(rows[0]);other['seed']=7;other['macro_f1']=1.;rows.append(other)
        mapping={'DALL_E':SPLITS[:2],'SDXL':SPLITS[2:]}
        row=generator_robustness(rows,seed=42,generator_splits=mapping)[0]
        self.assertAlmostEqual(row['DALL_E_MF1'],.5);self.assertAlmostEqual(row['SDXL_MF1'],.8)
        self.assertAlmostEqual(row['generator_gap_pp'],30.)
        self.assertAlmostEqual(row['DALL_E_fake_recall'],.25)
        incomplete=generator_robustness(rows[1:4],seed=42,generator_splits=mapping)[0]
        self.assertIsNone(incomplete['DALL_E_MF1']);self.assertIsNone(incomplete['worst_generator_mf1'])

    def settings(self):
        return {'dataset':'mirage_news','classes':2,'ood_splits':SPLITS,
            'generator_splits':{'DALL_E':SPLITS[:2],'SDXL':SPLITS[2:]},
            'matched_seed':42,'high_confidence_threshold':.8}

    def test_all_twelve_tables_report_unexecuted_evidence_without_fabricated_scores(self):
        entries=[{'id':'full__seed_42','variant':'full','regime':'fine_tuned','seed':42,'status':'unexecuted'}]
        with tempfile.TemporaryDirectory(prefix='.scientific-tables-',dir=ROOT/'outputs') as temporary:
            manifest=write_scientific_tables(temporary,summary_rows=[],entries=entries,settings=self.settings())
            self.assertEqual(set(manifest['tables']),set(TABLE_FIELDS))
            self.assertEqual(manifest['status'],'partial')
            self.assertEqual(len(manifest['files']),12)
            with (Path(temporary)/'table_T2.csv').open(newline='') as handle:rows=list(csv.DictReader(handle))
            self.assertEqual(rows[0]['status'],'unexecuted');self.assertNotIn('accuracy_mean',rows[0])

    def test_measured_table7_difference_is_relative_to_same_checkpoint_full(self):
        entries=[{'id':'full__seed_42','variant':'full','regime':'fine_tuned','seed':42,'status':'complete'}]
        samples=[]
        for split in SPLITS:
            for condition in ('full','identity_relation'):
                for index,target in enumerate((0,1,0,1)):
                    before=(.9,.1) if index<2 else (.1,.9)
                    prediction=target if condition=='full' else 0
                    after=(.9,.1) if prediction==0 else (.1,.9)
                    row=self.canonical(index=index,base=before,adapted=after,target=target,split=split)
                    row.update(condition=condition,reliability_t=.9,reliability_v=.9,base_margin_t=1.,base_margin_v=1.,
                        adapted_margin_t=.8,adapted_margin_v=.8,text_displacement=.1,vision_displacement=.2,
                        preservation_violation=0.,argmax_flip=False)
                    samples.append(row)
        with tempfile.TemporaryDirectory(prefix='.scientific-tables-',dir=ROOT/'outputs') as temporary:
            summary=self.summary()
            for row in summary:
                row.update(accuracy=1.,macro_f1=1.,positive_f1=1.,positive_recall=1.,
                    class_0_f1_score=1.,class_1_f1_score=1.,roc_auc=1.)
            write_scientific_tables(temporary,summary_rows=summary,entries=entries,
                research_tables={'per_sample_predictions':samples},settings=self.settings())
            with (Path(temporary)/'table_T7.csv').open(newline='') as handle:rows=list(csv.DictReader(handle))
            matched=next(row for row in rows if row['scope']=='ood_mean' and row['condition']=='identity_relation')
            self.assertAlmostEqual(float(matched['delta_macro_f1_vs_full_pp_mean']),100.*(1/3-1))
            self.assertEqual(float(matched['adapted_accuracy_mean']),.5)
            with (Path(temporary)/'table_S4.csv').open(newline='') as handle:geometry=list(csv.DictReader(handle))
            self.assertEqual(float(geometry[0]['high_confidence_margin_sign_preserved_t_mean']),100.)

    def test_reporting_rejects_scenarios_and_foreign_design_overwrite(self):
        rows=self.summary();rows[0]['measurement_type']='scenario'
        with tempfile.TemporaryDirectory(prefix='.scientific-tables-',dir=ROOT/'outputs') as temporary:
            with self.assertRaisesRegex(ValueError,'scenario'):write_scientific_tables(temporary,summary_rows=rows,entries=[],settings=self.settings())
            write_scientific_tables(temporary,summary_rows=[],entries=[],settings=self.settings())
            changed=self.settings();changed['matched_seed']=7
            with self.assertRaises(FileExistsError):write_scientific_tables(temporary,summary_rows=[],entries=[],settings=changed)


if __name__=='__main__':unittest.main(verbosity=2)
