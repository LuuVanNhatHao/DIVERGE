"""Two samples per official split; fixed checkpoint, no epochs or downloads."""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tests'))
from bmrga.engine import evaluation, research, runner
from bmrga.engine.interventions import MODES
from bmrga.engine.research_artifacts import verify_research
from bmrga.models.network import BMRGANet
from bmrga.utils.io import save_torch
import test_evaluation as fixtures
import test_training_engine as training


class ScientificResearchTests(unittest.TestCase):
    def test_threshold_uses_serialized_probability_without_float32_threshold_rounding(self):
        probability=np.array([[.3,.7]],dtype=np.float32)
        self.assertLess(float(probability[0,1]),.7)
        self.assertEqual(research._decision(probability,.7).tolist(),[0])

    def test_all_canonical_interventions_and_solver_evidence_share_one_checkpoint(self):
        previous_threads=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,previous_threads)
        source=fixtures.EvaluationTests('runTest');source.setUp()
        self.addCleanup(source.cleanup)
        cfg,_,checkpoint,run=source.fixture()
        cfg['geometry'].update(qp_steps=2)
        cfg['geometry']['adaptive_inference'].update(enabled=True,max_steps=2)
        cfg['project'].update(variant='full',encoder_regime='fine_tuned')
        protocol=copy.deepcopy(yaml.safe_load((ROOT/'config/archive/mirage_news_alignment.yaml').read_text(encoding='utf8'))['experiments']['research'])
        protocol.update(schema_version=2,matching={'grid':[0.,1.,2.], 'objective':'relative',
            'tie_break':'closest_to_one','tie_tolerance':1e-10,'epsilon':1e-8,
            'max_relative_mismatch':None,'displacement_definition':'mean_absolute_weight'},
            strata={'split_metadata':{},'reliability_edges':[0.,.5,1.],
                'margin_edges':[0.,1.,None],'disagreement_edges':[0.,.5,1.]})
        protocol['mechanism'].update(enabled=True,modes=['bmrga'],interventions=list(MODES),
            reference_sample_limit=2,relation_reference_split='validation',shuffle_seed=7)
        protocol['solver'].update(enabled=True,modes=['bmrga'],steps=[0,1,2])
        protocol['solver']['profile'].update(enabled=True,batch_size=2,warmup_batches=0,measured_batches=1)
        protocol['solver']['reference']['enabled']=True
        protocol['solver']['reference']['options']['max_iterations']=100
        protocol['robustness']['enabled']=False
        cfg['evaluation']['research']=protocol
        checkpoint['config']=copy.deepcopy(cfg)
        save_torch(run/'best.pt',checkpoint)
        checksum=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
        tokenizer,processor=training.TrainingEngineTests.processors(None)
        opened=[];actual_loader=research.make_loader;actual_move=research.move_batch
        def loader(*args,**kwargs):
            opened.append(args[1]);return actual_loader(*args,**kwargs)
        def move(original,*args):
            moved=actual_move(original,*args)
            if all(sample.startswith('validation-') for sample in moved['id']):
                # Out-of-domain labels would break any label-dependent fitting.
                moved['labels']=torch.full_like(moved['labels'],999)
            return moved
        def network(settings):
            with patch('bmrga.models.network.DualEncoders',side_effect=lambda _:training.FixtureEncoders(settings['model']['embed_dim'])):
                return BMRGANet(settings)
        stdout,stderr=io.StringIO(),io.StringIO()
        actual_write=evaluation.write_csv
        def writer(path,rows,fieldnames=None):
            if path.name=='summary.csv':
                self.assertEqual(stdout.getvalue().count('=== TEST classification_report'),5)
            return actual_write(path,rows,fieldnames)
        with patch.object(evaluation,'BMRGANet',side_effect=network), \
             patch.object(evaluation,'load_processors',return_value=(tokenizer,processor)), \
             patch.object(research,'make_loader',side_effect=loader), \
             patch.object(research,'move_batch',side_effect=move), \
             patch.object(evaluation,'write_csv',side_effect=writer), \
             patch.object(runner,'tune_binary_threshold',side_effect=AssertionError('Test threshold fitting forbidden')), \
             contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
            result=runner.evaluate(cfg)
        self.assertEqual(opened,['validation'])
        self.assertEqual(hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),checksum)
        destination=run/'evaluation';root=destination/protocol['output_subdir']
        manifest=verify_research(destination,cfg,result['manifest']['identity'],result['manifest']['test_fingerprints'])
        self.assertEqual(len(manifest['files']),9)
        self.assertEqual(manifest['relation_reference']['split'],'validation')
        match=yaml.safe_load((root/'preservation_match.yaml').read_text(encoding='utf8'))
        self.assertFalse(match['fit_labels_used'])
        self.assertEqual(match['bindings']['candidate_checkpoint_sha256'],checksum)
        self.assertEqual(match['bindings']['reference_checkpoint_sha256'],checksum)
        self.assertEqual(match['bindings']['decision_threshold'],.73)
        def rows(name):
            with (root/name).open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))
        predictions=rows('per_sample_predictions.csv')
        wanted=set(MODES)|{'solver_0','solver_1','solver_2','solver_reference'}
        self.assertEqual({row['condition'] for row in predictions},wanted)
        for split in cfg['data']['test_splits']:
            selected=[row for row in predictions if row['split']==split]
            self.assertEqual(len(selected),2*len(wanted))
            full=[row for row in selected if row['condition']=='full']
            for row in full:
                for key in ('delta_R','delta_b','delta_weights_t','delta_weights_v','delta_logits'):
                    self.assertEqual(float(row[key]),0.)
            for row in selected:
                for key in ('sample_id','adapted_probability','base_probability','text_probability',
                            'vision_probability','text_displacement','vision_displacement',
                            'preservation_violation','projected_residual','initial_objective','final_objective'):
                    self.assertNotEqual(row[key],'')
                self.assertEqual(int(row['prediction']),int(float(row['prob_1'])>=.73))
                self.assertEqual(json.loads(row['adapted_probability']),[float(row['prob_0']),float(row['prob_1'])])
            permutation=yaml.safe_load((root/f'relation_permutation_{split}.yaml').read_text(encoding='utf8'))
            self.assertFalse(permutation['labels_used'])
            self.assertEqual(permutation['self_pairs'],0)
        for row in rows('adaptation_effectiveness.csv'):
            self.assertEqual(sum(int(row[name]) for name in ('cc','cw','wc','ww')),2)
            self.assertAlmostEqual(float(row['net_gain']),float(row['delta_accuracy_pp']))
        self.assertEqual(len(rows('intervention_diagnostics.csv')),5*len(wanted))
        self.assertEqual({row['split'] for row in rows('adaptation_strata.csv')},set(cfg['data']['test_splits']))
        for row in rows('solver_sweep.csv'):
            self.assertAlmostEqual(float(row['objective_reduction']),float(row['initial_objective'])-float(row['final_objective']),places=10)
            self.assertEqual(row['relative_optimality_gap'],row['relative_objective_gap_to_reference'])
            self.assertTrue(np.isfinite(float(row['objective_evaluations_mean'])))
            self.assertTrue(np.isfinite(float(row['objective_reduction_per_evaluation'])))
            self.assertGreaterEqual(float(row['max_projected_residual']),float(row['mean_projected_residual']))
        (root/'preservation_match.yaml').write_text('tampered fit',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'Supporting research artifact checksum changed'):
            verify_research(destination,cfg,result['manifest']['identity'],result['manifest']['test_fingerprints'])


if __name__=='__main__':unittest.main(verbosity=2)
