"""Actual small control heads and research capture, without training/downloads."""
import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from bmrga.engine import evaluation,runner
from bmrga.engine.research_artifacts import verify_research
from bmrga.models.network import BMRGANet
from bmrga.utils.io import save_torch
import test_evaluation as fixtures
import test_fusion_controls as controls
import test_training_engine as training


class ConventionalResearchCaptureTests(unittest.TestCase):
    def test_all_conventional_controls_clean_and_corrupted_capture_missing_heads(self):
        previous=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,previous)
        for variant,mode in [('text_only','text_only'),('image_only','image_only'),
                ('late_fusion','late_fusion'),('concat_mlp','concat_mlp'),
                ('capacity_matched_mlp','concat_mlp'),('cross_attention','cross_attention')]:
            with self.subTest(variant=variant):
                source=fixtures.EvaluationTests('runTest');source.setUp()
                try:
                    cfg,_,checkpoint,run=source.fixture()
                    cfg['experiments']['enabled']=False
                    cfg['model'].update(fusion_mode=mode,cross_attention_heads=2)
                    cfg['project']['variant']=variant
                    research=copy.deepcopy(cfg['experiments']['research'])
                    for stage in ('mechanism','solver'):research[stage]['enabled']=False
                    research['robustness']['enabled']=True
                    research['robustness']['conditions']=[{'kind':'text_mask','severity':severity} for severity in (0.,.5)]
                    research['robustness']['auc_weights']={'text_mask':1.}
                    cfg['evaluation']['research']=research
                    def network(settings):
                        encoder=controls.FusionControlTests('runTest').make_encoder(settings)
                        with patch('bmrga.models.network.DualEncoders',return_value=encoder):return BMRGANet(settings)
                    model=network(cfg)
                    optimizer=runner._optimizer(cfg,model);scheduler=runner._scheduler(optimizer,cfg,1)
                    for parameter in model.parameters():parameter.grad=torch.zeros_like(parameter)
                    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
                    checkpoint.update(config=copy.deepcopy(cfg),model=model.state_dict(),
                        optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict())
                    save_torch(run/'best.pt',checkpoint)
                    tokenizer,processor=training.TrainingEngineTests.processors(None);tokenizer.mask_token='[UNK]'
                    with patch.object(evaluation,'BMRGANet',side_effect=network), \
                            patch.object(evaluation,'load_processors',return_value=(tokenizer,processor)), \
                            patch.object(runner,'tune_binary_threshold',side_effect=AssertionError('Test tuning forbidden')), \
                            contextlib.redirect_stdout(io.StringIO()) as console,contextlib.redirect_stderr(io.StringIO()):
                        result=runner.evaluate(cfg)
                    destination=run/'evaluation'
                    verified=verify_research(destination,cfg,result['manifest']['identity'],result['manifest']['test_fingerprints'])
                    self.assertEqual(verified['status'],'complete')
                    self.assertEqual(console.getvalue().count('=== TEST classification_report'),5)
                    with (destination/'research/per_sample_predictions.csv').open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
                    self.assertEqual(len(rows),20)  # Two samples x five splits x clean/nonzero corruption.
                    self.assertEqual({row['condition'] for row in rows},{'full','text_mask:0.5'})
                    active={'text'} if mode=='text_only' else {'vision'} if mode=='image_only' else {'text','vision'} if mode=='late_fusion' else set()
                    for row in rows:
                        self.assertEqual(row['adaptation_status'],'not_applicable_to_configured_head')
                        for side in ('text','vision'):
                            if side in active:
                                probability=json.loads(row[side+'_probability'])
                                self.assertEqual(len(probability),2);self.assertAlmostEqual(sum(probability),1.,places=6)
                                if mode in ('text_only','image_only'):self.assertEqual(row[side+'_prob_1'],row['prob_1'])
                            else:
                                self.assertEqual(row[side+'_probability'],'')
                                self.assertEqual(row[side+'_prob_0'],'');self.assertEqual(row[side+'_prob_1'],'')
                finally:source.cleanup()


if __name__=='__main__':unittest.main()
