"""Independent two-row evidence-budget algebra and provenance checks."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.diverge_diagnostics import budget_matched_evidence
from bmrga.reporting.diverge_validation import verify_evidence_controls
from bmrga.utils.config import read_config


class EvidenceControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        self.identity={'checkpoint_sha256':'c'*64,'source_sha256':'s'*64,'dataset':'mirage_news',
            'seed':42,'validation_sha256':'v'*64}
        self.base=np.array([[-2.,2.],[1.,-1.]],dtype=np.float32)
        self.delta=np.array([[.001,-.001],[-.002,.002]],dtype=np.float32)
        self.records=[]
        for condition,multiplier in (('full',1.),('uniform_evidence',500.),('mean_evidence',1000.),('shuffled_evidence',-100.)):
            for index in range(2):
                self.records.append({'id':str(index),'sample_id':str(index),'split':'validation','condition':condition,
                    'target':index,'threshold':.5,'logits_base':json.dumps(self.base[index].tolist()),
                    'logits_final':json.dumps((self.base[index]+multiplier*self.delta[index]).tolist()),
                    'weights_text':'[1,1]','weights_vision':'[1,1]','class_evidence':'[0.5,0.5]',
                    'evidence_donor_id':str(1-index) if condition=='shuffled_evidence' else ''})

    def test_closed_form_magnitude_and_label_permutation(self):
        records,audit,reference=budget_matched_evidence(self.records,self.cfg,self.identity,'validation')
        self.assertEqual(len(records),6);self.assertEqual(len(audit),3)
        expected={'uniform_evidence':1/500,'mean_evidence':1/1000,'shuffled_evidence':1/100}
        for name,scale in expected.items():
            receipt=reference['conditions'][name]
            self.assertEqual(receipt['status'],'matched')
            self.assertAlmostEqual(receipt['scale'],scale,delta=scale*3e-4)
        for row in records:
            self.assertTrue(row['diagnostic_only'])
            self.assertFalse(row['geometry_weights_explain_final_logits'])
            self.assertEqual(row['weights_text'],'[1,1]')
        permuted=copy.deepcopy(self.records)
        for row in permuted:row['target']=1-row['target']
        _,_,again=budget_matched_evidence(permuted,self.cfg,self.identity,'validation')
        self.assertEqual(reference,again)

    def test_test_scores_reuse_validation_scale_and_source_binding(self):
        _,_,reference=budget_matched_evidence(self.records,self.cfg,self.identity,'validation')
        changed=copy.deepcopy(self.records)
        for row in changed:
            row['split']='test2_bbc_dalle'
            native=np.asarray(json.loads(row['logits_final']),dtype=np.float32)
            base=np.asarray(json.loads(row['logits_base']),dtype=np.float32)
            row['logits_final']=json.dumps((base+2*(native-base)).tolist())
        _,audit,reused=budget_matched_evidence(changed,self.cfg,self.identity,'test2_bbc_dalle',reference)
        self.assertEqual(reference,reused)
        for row in audit:
            self.assertFalse(row['test_refitting'])
            self.assertEqual(row['scale'],reference['conditions'][row['raw_condition']]['scale'])
            self.assertEqual(row['selection_split'],'validation')
        with self.assertRaisesRegex(ValueError,'same checkpoint/source/seed'):
            budget_matched_evidence(changed,self.cfg,{**self.identity,'seed':7},'test2_bbc_dalle',reference)
        with self.assertRaisesRegex(ValueError,'same checkpoint/source/seed'):
            budget_matched_evidence(changed,self.cfg,self.identity,'test2_bbc_dalle')

    def test_numpy_reconstruction_and_modified_output_rejected(self):
        derived,audit,reference=budget_matched_evidence(self.records,self.cfg,self.identity,'validation')
        validation=copy.deepcopy(self.records)
        for row in self.records+derived:row['split']='test2_bbc_dalle'
        for row in audit:row['split']='test2_bbc_dalle'
        with tempfile.TemporaryDirectory(prefix='.evidence-budget-',dir=ROOT/'outputs') as temporary:
            run=Path(temporary)
            path=run/self.cfg['evaluation']['output_subdir']/self.cfg['evaluation']['discriminative']['settings']['output_subdir']/'test2_bbc_dalle'
            path.mkdir(parents=True)
            (path/'conditional_inference.yaml').write_text(yaml.safe_dump({'evidence_reference':reference}),encoding='utf8')
            diagnostic={'predictions.csv':self.records+derived,'evidence_matching.csv':audit}
            imported={'root':run,'identity':self.identity,'validation':{'predictions.csv':validation}}
            checks=verify_evidence_controls(imported,self.cfg,'test2_bbc_dalle',diagnostic)
            self.assertTrue(all(item['status']=='pass' for item in checks))
            derived[0]['logits_final']='[0,0]'
            with self.assertRaisesRegex(ValueError,'raw-score interpolation'):
                verify_evidence_controls(imported,self.cfg,'test2_bbc_dalle',diagnostic)

    def test_zero_direction_and_historical_disabled_protocol(self):
        zero=copy.deepcopy(self.records)
        for row in zero:
            if row['condition']=='uniform_evidence':row['logits_final']=row['logits_base']
        _,audit,reference=budget_matched_evidence(zero,self.cfg,self.identity,'validation')
        self.assertEqual(reference['conditions']['uniform_evidence']['status'],'outside_tolerance')
        self.assertGreater(reference['conditions']['uniform_evidence']['scale'],0)
        historical=read_config(ROOT/'config/archive/diverge_mirage_news_matching.yaml')
        self.assertEqual(budget_matched_evidence(self.records,historical,self.identity,'validation'),([],[],None))


if __name__=='__main__':unittest.main()
