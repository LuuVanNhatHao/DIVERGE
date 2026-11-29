"""Selected-validation CSV decisions obey the same full-precision metric rule."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.checkpoint import _validation_prediction_rows
from bmrga.engine.metrics import report_and_metrics
from bmrga.utils.config import read_config


class ThresholdLockTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='.threshold-evidence-',dir=ROOT/'outputs')
        self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        self.cfg=read_config('config/archive/mirage_news_alignment.yaml');self.source=[]
        for target in (0,1):
            image=self.root/f'{target}.png';Image.new('RGB',(3,3),(target*90,40,100)).save(image)
            self.source.append({'id':f'validation-{target}','text':f'article {target}',
                'image_path':str(image),'split':'validation','label':target})

    def assert_exported_decisions(self,probabilities,threshold):
        targets=np.array([0,1],dtype=np.int64);ids=[row['id'] for row in self.source]
        predicted,_,_,_=report_and_metrics(targets,probabilities,self.cfg['data']['labels'],threshold,4)
        rows=_validation_prediction_rows(targets,probabilities,ids,self.source,self.cfg,1,threshold,.5)
        self.assertEqual([row['prediction'] for row in rows],predicted.tolist())
        self.assertTrue(all(row['threshold_source']=='validation' for row in rows))
        self.assertTrue(all(row['decision_threshold']==threshold for row in rows))
        return rows

    def test_saved_threshold_is_not_rounded_to_float32_probability_precision(self):
        probabilities=np.array([[.3,.7],[.8,.2]],dtype=np.float32)
        self.assertLess(float(probabilities[0,1]),.7)
        rows=self.assert_exported_decisions(probabilities,.7)
        self.assertEqual(rows[0]['prediction'],0)
        self.assertEqual(rows[0]['decision_rule'],'binary_threshold')

    def test_multiclass_validation_evidence_uses_argmax_and_preserves_all_probabilities(self):
        self.cfg=read_config('config/snli_ve.yaml')
        self.assertEqual(self.cfg['model']['num_classes'],3)
        probabilities=np.array([[.2,.3,.5],[.1,.6,.3]],dtype=np.float32)
        rows=self.assert_exported_decisions(probabilities,.5)
        self.assertEqual([row['prediction'] for row in rows],[2,1])
        self.assertTrue(all(row['decision_rule']=='argmax' for row in rows))
        self.assertAlmostEqual(rows[0]['prob_2'],float(probabilities[0,2]))


if __name__=='__main__':unittest.main()
