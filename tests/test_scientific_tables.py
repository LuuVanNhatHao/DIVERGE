"""Reporting from tiny attributable fixture predictions, never paper scores."""
from __future__ import annotations
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from sklearn.metrics import accuracy_score,f1_score
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.experiments import research_results
from bmrga.experiments.scientific_tables import write_scientific_tables,TABLE_FIELDS
from bmrga.experiments.seed_statistics import seed_contrasts
from bmrga.utils.io import write_csv


def read_csv(path):
    with path.open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))


class ScientificTableTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.scientific-tables-',dir=ROOT)
        self.addCleanup(self.temporary.cleanup);self.root=Path(self.temporary.name)
        self.splits=['test1_nyt_mj','test2_bbc_dalle','test3_cnn_dalle','test4_bbc_sdxl','test5_cnn_sdxl']
        self.settings={'dataset':'mirage_news','classes':2,'ood_splits':self.splits[1:],
            'generator_splits':{'DALL_E':self.splits[1:3],'SDXL':self.splits[3:]},
            'matched_seed':7,'high_confidence_threshold':.8,'required_interventions':['full','disable_adaptation'],
            'required_solver_steps':[0,5],'required_families':['main','sensitivity']}
        self.entries=[];self.summary=[];self.artifacts={name:[] for name in (
            'dataset_statistics','per_sample_predictions','solver_sweep','sensitivity_summary','seed_statistics','family_status')}
        for variant in ('full','static'):
            for seed in (7,13):
                self.add_run(variant,seed)
        self.add_run('rank_8',7,family='sensitivity')
        stats={'enabled':True,'confidence':.95,'reference':'full','primary_controls':['static'],
            'primary_scope':'ood_mean','primary_metric':'macro_f1','scopes':['ood_mean'],
            'metrics':['accuracy','macro_f1']}
        # API defaults are explicit in production; fixture asks its real helper
        # for genuine paired training-seed comparisons of its predictions.
        self.artifacts['seed_statistics']=seed_contrasts([row for row in self.summary if row['family']=='main'],stats)
        for split in self.splits:
            self.artifacts['dataset_statistics'].append({'dataset':'mirage_news','data_protocol':'official',
                'split':split,'samples':4,'class_0_support':2,'class_1_support':2})
        self.artifacts['family_status']=[{'family':'main','status':'complete'},{'family':'sensitivity','status':'complete'}]

    def add_run(self,variant,seed,family='main'):
        run=f'{variant}__seed_{seed}';checksum=('%064x'%(seed+(100 if variant=='static' else 200 if variant=='rank_8' else 0)))
        entry={'id':run,'variant':variant,'seed':seed,'regime':'fine_tuned','family':family,'status':'complete'}
        self.entries.append(entry)
        true=[0,1,0,1];base=[0,0,0,1]
        prediction=([0,1,0,1] if seed==7 else [0,1,1,1]) if variant!='static' else [1,1,0,0]
        for split in self.splits:
            classf1=f1_score(true,prediction,labels=[0,1],average=None,zero_division=0)
            summary={'dataset':'mirage_news','data_protocol':'official','run_name':run,'variant':variant,
                'seed':seed,'regime':'fine_tuned','family':family,'split':split,'checkpoint_sha256':checksum,'threshold':.5,
                'accuracy':accuracy_score(true,prediction),'macro_f1':f1_score(true,prediction,average='macro'),
                'positive_f1':classf1[1],'roc_auc':.75,'class_0_f1_score':classf1[0],'class_1_f1_score':classf1[1],
                'class_1_recall':sum(y==1 and p==1 for y,p in zip(true,prediction))/2,
                'parameters_total':100,'parameters_trainable':100,'parameters_head':20,'parameters_projection':10}
            self.summary.append(summary)
            for condition,pred in [('full',prediction),('disable_adaptation',base)] if variant=='full' else [('full',prediction)]:
                for index,(target,adapted,before) in enumerate(zip(true,pred,base)):
                    self.artifacts['per_sample_predictions'].append({'run_name':run,'variant':variant,'regime':'fine_tuned',
                        'family':family,'seed':seed,'checkpoint_sha256':checksum,'split':split,'condition':condition,
                        'id':f'{split}-{index}','target':target,'prediction':adapted,'base_prediction':before,
                        'threshold':.5,'group_pair_sha256':f'{index+1:064x}','text_displacement':.1,'vision_displacement':.2,
                        'preservation_violation':0.,'reliability_t':.9,'reliability_v':.9,'base_margin_t':1.,'base_margin_v':1.,
                        'adapted_margin_t':.5,'adapted_margin_v':.5,'argmax_flip':adapted!=before})
            if variant=='full':
                for steps in (0,5):
                    self.artifacts['solver_sweep'].append({**summary,'condition':f'solver_{steps}','steps':steps,
                        'objective_initial':2.,'objective_final':.5,'objective_reduction_percent':75.,
                        'reference_mean_float64_objective':.5,'relative_optimality_gap':0.,'projected_residual':0.,
                        'max_projected_residual':0.,'converged_fraction':1.,'constraint_violation':0.,
                        'latency_ms_per_sample':.01,'peak_vram_gib':0.})
            if family=='sensitivity':
                self.artifacts['sensitivity_summary'].append({**summary,'overrides':json.dumps({'model.metric_rank':8}),
                    'net_gain_pp':25.,'harmful_fraction':0.,'family':'sensitivity'})

    def write(self,folder='report'):
        return write_scientific_tables(self.root/folder,summary_rows=self.summary,entries=self.entries,
            research_tables=self.artifacts,settings=self.settings)

    def test_all_twelve_artifacts_have_real_fields_and_correct_destination(self):
        result=self.write()
        self.assertEqual(set(result['tables']),set(TABLE_FIELDS))
        self.assertTrue((self.root/'report'/'scientific_tables_manifest.yaml').is_file())
        for table,fields in TABLE_FIELDS.items():
            rows=read_csv(self.root/'report'/f'table_{table}.csv')
            if table=='T3':self.assertEqual(rows[0]['status'],'not_applicable');continue
            self.assertEqual(result['tables'][table]['missing_fields'],[],table)
            for field in fields:self.assertTrue(any(row.get(field) not in ('',None) for row in rows),(table,field))
        utility=next(row for row in read_csv(self.root/'report'/'table_T6.csv')
            if row['variant']=='full' and row['scope']=='ood_mean')
        # Accuracy gain and macro-F1 gain are computed independently.
        self.assertNotEqual(float(utility['net_gain_mean']),float(utility['delta_macro_f1_pp_mean']))
        self.assertTrue(all(row['variant']=='rank_8' for row in read_csv(self.root/'report'/'table_S3.csv')))

    def test_unexecuted_families_and_conditions_are_not_zero_scores(self):
        self.settings['required_families'].append('confirmatory')
        self.settings['required_interventions'].append('mean_relation')
        result=self.write()
        self.assertEqual(result['status'],'partial');self.assertIn('confirmatory',result['missing_families'])
        self.assertTrue(result['missing_interventions'])
        empty=write_scientific_tables(self.root/'empty',summary_rows=[],entries=self.entries,research_tables={},settings=self.settings)
        self.assertEqual(empty['status'],'partial')
        rows=read_csv(self.root/'empty'/'table_T6.csv')
        self.assertTrue(all(row['status']=='blocked_missing_artifact' for row in rows))
        self.assertTrue(all('adapted_accuracy_mean' not in row for row in rows))

    def test_interventions_cannot_change_threshold_or_checkpoint(self):
        row=next(row for row in self.artifacts['per_sample_predictions'] if row['condition']=='disable_adaptation')
        row['checkpoint_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'mix checkpoints|changed the Full checkpoint'):self.write()

    def test_summary_cannot_disagree_with_actual_predictions(self):
        self.summary[0]['accuracy']=.123
        with self.assertRaisesRegex(ValueError,'summary metrics disagree'):self.write()

    def test_scenario_numbers_are_rejected(self):
        self.summary[0]['measurement_type']='scenario'
        with self.assertRaisesRegex(ValueError,'scenarios'):self.write()

    def test_actual_ood_matching_mismatch_is_reported_without_adjustment(self):
        self.add_run('displacement_matched_gating',7)
        for row in self.artifacts['per_sample_predictions']:
            if row['variant']=='displacement_matched_gating':row.update(text_displacement=.2,vision_displacement=.4)
        self.write();rows=read_csv(self.root/'report'/'displacement_matching_audit.csv')
        self.assertEqual(len(rows),5)
        self.assertTrue(all(abs(float(row['relative_mismatch'])-1.)<1e-10 for row in rows))
        self.assertTrue(all(row['scale_source']=='validation_only; unchanged on test' for row in rows))

    def test_shared_unimodal_reference_loader_uses_requested_seed(self):
        cfg={'data':{'dataset':'mirage_news','test_splits':['test'],'labels':['real','fake']},'evaluation':{'output_subdir':'evaluation'}}
        settings={'robustness':{'reference_suite':str(self.root),'reference_variants':{'text':'text_only','image':'image_only'}}}
        for seed in (7,13):
            for modality in ('text','image'):
                run=f'{modality}_only__seed_{seed}';directory=self.root/'runs'/run/'evaluation';directory.mkdir(parents=True)
                saved={'project':{'seed':seed,'run_name':run,'encoder_regime':'fine_tuned'},
                    'model':{'fusion_mode':f'{modality}_only'},'data':cfg['data']}
                (directory/'evaluation_config.yaml').write_text(yaml.safe_dump(saved),encoding='utf8')
                (directory/'evaluation_manifest.yaml').write_text(yaml.safe_dump({'status':'complete','identity':{'checkpoint_sha256':f'{seed:064x}'},'test_fingerprints':{}}),encoding='utf8')
                write_csv(directory/'predictions_test.csv',[{'run_name':run,'seed':seed,'fusion_mode':f'{modality}_only','checkpoint_sha256':f'{seed:064x}'}])
        with patch('bmrga.engine.research_artifacts.verify_research'):
            first=research_results._shared_references(cfg,settings,7,'fine_tuned')
            second=research_results._shared_references(cfg,settings,13,'fine_tuned')
        self.assertEqual(first['text'][0]['seed'],'7');self.assertEqual(second['text'][0]['seed'],'13')
        self.assertNotEqual(first['text'][0]['checkpoint_sha256'],second['text'][0]['checkpoint_sha256'])

    def test_family_collector_reads_actual_csvs_and_deduplicates_post_full(self):
        cfg={'project':{'seed':7},'model':{'num_classes':2},'data':{'dataset':'mirage_news','labels':['real','fake']},
            'evaluation':{'output_subdir':'evaluation'},'logging':{'tqdm':False,'tqdm_mininterval':0.},
            'experiments':{'research':{'statistics':{'enabled':False}},'scientific':{'reporting':{**self.settings,'output_subdir':'joined'}}}}
        family={'dataset':'mirage_news','families':{}}
        for name in ('main','interventions'):
            run=self.root/'runs'/'full__seed_7';directory=run/('evaluation' if name=='main' else 'evaluation_interventions')
            evidence=directory/'research';evidence.mkdir(parents=True)
            saved={'project':{'seed':7,'run_name':'full__seed_7','encoder_regime':'fine_tuned'},
                'model':{'num_classes':2},'data':cfg['data'],'evaluation':{'research':{'output_subdir':'research'}}}
            (directory/'evaluation_config.yaml').write_text(yaml.safe_dump(saved),encoding='utf8')
            selected=[row for row in self.summary if row['variant']=='full' and row['seed']==7]
            checksum=selected[0]['checkpoint_sha256']
            manifest={'status':'complete','identity':{'checkpoint_kind':'best','threshold_source':'validation',
                'threshold':.5,'checkpoint_sha256':checksum},'test_fingerprints':{split:{'samples':4} for split in self.splits}}
            (directory/'evaluation_manifest.yaml').write_text(yaml.safe_dump(manifest),encoding='utf8')
            write_csv(directory/'summary.csv',[{**row,'samples':4,'class_0_support':2,'class_1_support':2} for row in selected])
            write_csv(evidence/'per_sample_predictions.csv',[row for row in self.artifacts['per_sample_predictions'] if row['variant']=='full' and row['seed']==7])
            family['families'][name]={'status':'complete','regime':'fine_tuned','runs':[{'run_id':'full__seed_7','variant':'full',
                'seed':7,'status':'complete','run_dir':str(run),'evaluation_dir':str(directory)}]}
        with patch('bmrga.engine.research_artifacts.verify_research'):
            result=research_results.write_scientific_family_tables(self.root,cfg,family)
        self.assertEqual(result['summary_rows'],5)
        rows=read_csv(self.root/'joined'/'table_T6.csv')
        self.assertEqual(len([row for row in rows if row['scope']=='ood_mean']),1)
        self.assertIn('sensitivity',result['missing_families'])


if __name__=='__main__':unittest.main(verbosity=2)
