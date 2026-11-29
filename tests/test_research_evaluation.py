"""Research artifacts are computed from actual predictions and model forwards."""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bmrga.engine.metrics import calibration_metrics, report_and_metrics, wilson_interval
from bmrga.engine.profiling import profile_inference, validate_profile_settings
from bmrga.utils.config import read_config, validate_fusion_settings, validate_evaluation_settings
from bmrga.engine import evaluation, runner
import test_evaluation as evaluation_fixtures
import test_training_engine as training_fixtures


class ResearchEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_wilson_and_calibration_known_examples(self):
        low, high = wilson_interval(500, 500)
        self.assertAlmostEqual(low, 0.99237566, places=7)
        self.assertAlmostEqual(high, 1.0)
        self.assertEqual(calibration_metrics([0, 1], [[1, 0], [0, 1]]),
                         {'argmax_ece_15': 0.0, 'multiclass_brier': 0.0, 'binary_brier': 0.0})
        values = calibration_metrics([0, 1], [[0.5, 0.5], [0.5, 0.5]])
        self.assertEqual(values['argmax_ece_15'], 0.0)
        self.assertEqual(values['binary_brier'], 0.25)
        self.assertEqual(values['multiclass_brier'], 0.5)
        _, _, metrics, _ = report_and_metrics([0, 1, 2], np.eye(3), ['a', 'b', 'c'], .5, 4)
        self.assertIsNone(metrics['binary_brier'])
        self.assertEqual(metrics['multiclass_brier'], 0.0)
        for args in ((-1, 2), (3, 2), (True, 2), (0, 0), (0, 1, float('nan'))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                wilson_interval(*args)

    def test_profile_uses_forwards_and_restores_module_flags_rng(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(3, 2)
                self.dropout = nn.Dropout(.5)
                self.calls = 0

            def forward(self, input_ids, attention_mask, pixel_values):
                self.calls += 1
                return {'logits': self.dropout(self.linear(pixel_values.mean((2, 3))))}

        cfg = read_config('config/archive/mirage_news_alignment.yaml')
        cfg['training'].update(device='cpu', precision='fp32')
        cfg['evaluation']['profile'] = dict(enabled=True, batch_size=2, warmup_batches=1, measured_batches=3)
        model = Model().train()
        model.linear.eval()
        batch = dict(input_ids=torch.ones(2, 8, dtype=torch.long),
                     attention_mask=torch.ones(2, 8, dtype=torch.long), pixel_values=torch.randn(2, 3, 8, 8))
        rng = torch.get_rng_state().clone()
        report = profile_inference(model, batch, cfg, torch.device('cpu'))
        self.assertEqual(model.calls, 4)
        self.assertTrue(model.training)
        self.assertFalse(model.linear.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len(report['batch_latencies_ms']), 3)
        self.assertGreater(report['latency_ms_per_sample'], 0)
        self.assertEqual(report['batch_size'], 2)
        self.assertIsNone(report['peak_vram_gib'])
        self.assertTrue(all(value.grad is None for value in model.parameters()))

    def test_new_settings_reject_invalid_controls_before_loading_models(self):
        cfg = read_config('config/archive/mirage_news_alignment.yaml')
        for changes in ({'fusion_mode': 'unknown'}, {'fusion_mode': 'concat_mlp', 'geometry_mode': 'static'},
                        {'fusion_mode': 'cross_attention', 'cross_attention_heads': 3},
                        {'fusion_dropout': float('nan')}, {'fusion_hidden_dim': True}):
            model = {**cfg['model'], **changes}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_fusion_settings(model)
        for changes in ({'enabled': 'yes'}, {'warmup_batches': -1}, {'measured_batches': 0}, {'batch_size': True}):
            settings = {**cfg['evaluation']['profile'], **changes}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_profile_settings(settings)
            modified = copy.deepcopy(cfg)
            modified['evaluation']['profile'] = settings
            with self.assertRaises(ValueError):
                validate_evaluation_settings(modified)

    def test_real_evaluation_exports_solver_calibration_and_profile_artifacts(self):
        helper = evaluation_fixtures.EvaluationTests()
        helper.setUp()
        self.addCleanup(helper.cleanup)
        cfg, _, _, run = helper.fixture()
        cfg['evaluation']['profile'] = dict(enabled=True, batch_size=2, warmup_batches=1, measured_batches=2)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
             patch.object(evaluation, 'BMRGANet', side_effect=evaluation_fixtures.FixtureNetwork), \
             patch.object(evaluation, 'load_processors', side_effect=lambda _: training_fixtures.TrainingEngineTests().processors()):
            result = runner.evaluate(cfg)
        self.assertTrue((run / 'evaluation' / 'inference_profile.yaml').is_file())
        for row in result['summary']:
            self.assertGreater(row['profile_latency_ms_per_sample'], 0)
            self.assertIn('test_geom_mean_projected_residual', row)
            self.assertIn('test_geom_constraint_violation', row)
            self.assertTrue(0 <= row['accuracy_wilson95_low'] <= row['accuracy_wilson95_high'] <= 1)
            self.assertTrue(0 <= row['binary_brier'] <= 1)
            self.assertEqual(row['fusion_mode'], 'bmrga')
            self.assertEqual(row['parameters_head'], row['parameters_geometry'])
        self.assertEqual(result['manifest']['runtime']['inference_profile']['measured_batches'], 2)

    def test_parameter_budget_keeps_the_checkpoint_training_freeze_policy(self):
        helper = evaluation_fixtures.EvaluationTests()
        helper.setUp()
        self.addCleanup(helper.cleanup)
        cfg, _, checkpoint, _ = helper.fixture()
        cfg['model'].update(freeze_text=True, freeze_vision=True)
        observed = []
        def construct(settings):
            observed.append((settings['model']['freeze_text'], settings['model']['freeze_vision']))
            return evaluation_fixtures.FixtureNetwork(settings)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
             patch.object(evaluation, 'BMRGANet', side_effect=construct), \
             patch.object(evaluation, 'load_processors', side_effect=lambda _: training_fixtures.TrainingEngineTests().processors()):
            runner.evaluate(cfg)
        self.assertEqual(observed, [(checkpoint['config']['model']['freeze_text'],
                                    checkpoint['config']['model']['freeze_vision'])])


if __name__ == '__main__':
    unittest.main(verbosity=2)
