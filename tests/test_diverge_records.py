"""At most four records per split; no trained checkpoints or measured fixtures."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config
from bmrga.reporting.diverge_records import diagnostic_seed_records,curriculum_records
from bmrga.reporting.diverge_metrics import cohort
from bmrga.reporting.diverge_tables import _metric_fields


class RecordTests(unittest.TestCase):
    def fixture(self):
        cfg=read_config(ROOT/'config/diverge_mm_health.yaml')
        cfg['experiments']['diverge']['seeds']=[7,42]
        records=[]
        for condition,predictions in (('base',[0,1,0,1]),('full',[0,0,1,1]),('pgd_0',[0,1,0,1]),('pgd_10',[0,0,1,1])):
            for index,target in enumerate((0,0,1,1)):
                records.append({'split':'test','id':str(index),'target':target,'condition':condition,
                    'prediction':predictions[index],'base_prediction':[0,1,0,1][index],
                    'prob_1':.8 if predictions[index] else .2,'diagnostic_only':False})
        run={'root':ROOT/'outputs/nonexistent_fixture','identity':{'checkpoint_sha256':'fixture','threshold':.5,
            'source_sha256':'fixture','evidence_status':'synthetic_test'},
            'manifest':{'train_validation_fingerprints':{'fixture':'same_membership'}},
            'diagnostics':{'test':{'predictions.csv':records}}}
        return cfg,{('mm_health','full',7):run}

    def test_single_seed_metrics_without_cohort_imputation(self):
        cfg,runs=self.fixture();records,solvers=diagnostic_seed_records(runs,[cfg])
        row=next(r for r in records if r['condition']=='full')
        self.assertEqual((row['N'],row['WC'],row['CW']),(4,2,0))
        self.assertEqual((row['initial_macro_f1'],row['macro_f1'],row['delta_vs_base_pp']),(.5,1.,50.))
        self.assertIsNone(row['text_weight_mae'])
        zero=next(r for r in solvers if r['solver_steps']==0)
        self.assertEqual(zero['macro_f1'],.5);self.assertIsNone(zero['projected_residual_mean'])
        table={};_metric_fields(table,'macro_f1',cohort({7:1.},[7,42]))
        self.assertIsNone(table['macro_f1_mean_pct'])
        self.assertEqual(json.loads(table['macro_f1_seed_values']),{'7':1.})

    def test_membership_and_oracle_guards(self):
        cfg,runs=self.fixture();rows=next(iter(runs.values()))['diagnostics']['test']['predictions.csv']
        original=copy.deepcopy(rows)
        next(r for r in rows if r['condition']=='full')['id']='changed'
        with self.assertRaisesRegex(ValueError,'membership'):diagnostic_seed_records(runs,[cfg])
        rows[:]=original
        next(r for r in rows if r['condition']=='full')['diagnostic_only']=True
        with self.assertRaisesRegex(ValueError,'oracle'):diagnostic_seed_records(runs,[cfg])

    def test_curriculum_selection_chain_and_missing_receipts(self):
        cfg,runs=self.fixture();inputs={}
        self.assertTrue(all(r['status']=='pending_missing_stage_receipt' for r in curriculum_records(runs,inputs)))
        with tempfile.TemporaryDirectory(prefix='.diverge-stage-audit-',dir=ROOT/'outputs') as name:
            root=Path(name);run=next(iter(runs.values()));run['root']=root
            previous=None
            for stage in ('base','evidence','joint'):
                folder=root if stage=='joint' else root/'stages'/stage;folder.mkdir(parents=True,exist_ok=True)
                checksum='fixture' if stage=='joint' else stage+'_fixture'
                value={'status':'complete','stage':stage,'source_sha256':'fixture','checkpoint_sha256':checksum,
                    'initialization_sha256':previous,'data_fingerprints':run['manifest']['train_validation_fingerprints'],
                    'best_epoch':1,'completed_epochs':1,'threshold':.5,
                    'selected_validation':{'epoch':1,'macro_f1':.75,'optimizer_steps':2,'train_geom_min_step_size':.1}}
                (folder/'stage_completion.yaml').write_text(yaml.safe_dump(value),encoding='utf8');previous=checksum
            records=curriculum_records(runs,inputs)
            self.assertEqual(len(inputs),3)
            self.assertTrue(all(r['status']=='available_stage_validation_selection' for r in records))
            self.assertEqual(records[-1]['optimizer_steps'],2)
            bad=root/'stage_completion.yaml';value=yaml.safe_load(bad.read_text(encoding='utf8'))
            value['initialization_sha256']='other';bad.write_text(yaml.safe_dump(value),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'parent handoff'):curriculum_records(runs,{})


if __name__=='__main__':unittest.main()
