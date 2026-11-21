"""Tiny label-free confidence-proxy regressions; no data or model downloads."""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.models.reliability import estimate_reliability


class ReliabilityTests(unittest.TestCase):
    def settings(self, **changes):
        return {'temperature_text': 1., 'temperature_vision': 1., 'eps': 1e-8}|changes

    def test_uniform_predictions_have_zero_confidence_and_zero_disagreement(self):
        for classes in (2, 3, 4):
            with self.subTest(classes=classes):
                result = estimate_reliability(torch.zeros(2, classes), torch.zeros(2, classes), self.settings())
                for modality in ('t', 'v'):
                    torch.testing.assert_close(result[f'entropy_{modality}'], torch.ones(2), atol=2e-7, rtol=0)
                    torch.testing.assert_close(result[f'reliability_{modality}'], torch.zeros(2), atol=2e-7, rtol=0)
                    self.assertTrue(torch.equal(result[f'probability_margin_{modality}'], torch.zeros(2)))
                    self.assertTrue(torch.equal(result[f'base_margin_{modality}'], torch.zeros(2)))
                torch.testing.assert_close(result['js_divergence'], torch.zeros(2), atol=1e-7, rtol=0)
                self.assertTrue(torch.equal(result['disagreement'], torch.zeros(2)))

    def test_confident_agreement_and_conflict_are_distinct_without_labels(self):
        text = torch.tensor([[40., -40.], [40., -40.]])
        vision = torch.tensor([[40., -40.], [-40., 40.]])
        result = estimate_reliability(text, vision, self.settings())
        self.assertTrue(torch.all(result['reliability_t'] > .9999))
        self.assertTrue(torch.all(result['reliability_v'] > .9999))
        self.assertLess(float(result['disagreement'][0]), 1e-7)
        self.assertGreater(float(result['disagreement'][1]), .9999)
        self.assertAlmostEqual(float(result['js_divergence'][1]), math.log(2.), places=6)
        self.assertGreater(float(result['normalized_js_divergence'][1]), .9999)
        self.assertNotIn('labels', inspect.signature(estimate_reliability).parameters)

    def test_modality_swap_and_logit_shift_preserve_the_declared_metrics(self):
        text = torch.tensor([[.2, -.4, 1.], [.1, .7, -.9]])
        vision = torch.tensor([[-.3, 1.1, .4], [1., -.5, .2]])
        settings = self.settings(temperature_text=.7, temperature_vision=1.4)
        original = estimate_reliability(text, vision, settings)
        swapped = estimate_reliability(vision, text, self.settings(temperature_text=1.4, temperature_vision=.7))
        shifted = estimate_reliability(text+3., vision-2., settings)
        for name in ('disagreement', 'js_divergence', 'normalized_js_divergence'):
            torch.testing.assert_close(original[name], swapped[name])
        for name, value in original.items():
            torch.testing.assert_close(value, shifted[name], atol=5e-7, rtol=5e-6)
        torch.testing.assert_close(original['reliability_t'], swapped['reliability_v'])
        torch.testing.assert_close(original['base_margin_t'], swapped['base_margin_v'])

    def test_temperature_changes_confidence_but_not_raw_classifier_margin(self):
        logits = torch.tensor([[2., 0.]])
        sharp = estimate_reliability(logits, logits, self.settings(temperature_text=.5))
        flat = estimate_reliability(logits, logits, self.settings(temperature_text=3.))
        self.assertGreater(float(sharp['reliability_t']), float(flat['reliability_t']))
        self.assertGreater(float(sharp['probability_margin_t']), float(flat['probability_margin_t']))
        self.assertEqual(float(sharp['base_margin_t']), 2.)
        self.assertTrue(torch.equal(sharp['base_margin_t'], flat['base_margin_t']))

    def test_binary_entropy_and_js_match_independent_closed_forms(self):
        text = torch.tensor([[math.log(.8), math.log(.2)]])
        vision = torch.tensor([[math.log(.2), math.log(.8)]])
        result = estimate_reliability(text, vision, self.settings())
        entropy = -.8*math.log(.8)-.2*math.log(.2)
        self.assertAlmostEqual(float(result['entropy_t']), entropy/math.log(2.), places=6)
        self.assertAlmostEqual(float(result['js_divergence']), math.log(2.)-entropy, places=6)
        self.assertAlmostEqual(float(result['disagreement']), .6, places=6)
        self.assertAlmostEqual(float(result['probability_margin_t']), .6, places=6)

    def test_shapes_finite_values_and_outer_gradients_for_all_class_counts(self):
        for classes in (2, 3, 4):
            with self.subTest(classes=classes):
                torch.manual_seed(300+classes)
                text = torch.randn(3, classes, requires_grad=True)
                vision = torch.randn(3, classes, requires_grad=True)
                result = estimate_reliability(text, vision, self.settings())
                for name, value in result.items():
                    expected = (3, classes) if name.startswith('probabilities_') else (3,)
                    self.assertEqual(tuple(value.shape), expected, name)
                    self.assertEqual(value.dtype, torch.float32, name)
                    self.assertTrue(torch.isfinite(value).all(), name)
                loss = result['reliability_t'].square().sum()+.7*result['reliability_v'].square().sum()
                loss = loss+.3*result['normalized_js_divergence'].sum()+.1*result['disagreement'].sum()
                loss.backward()
                for gradient in (text.grad, vision.grad):
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(float(gradient.abs().sum()), 0.)

    def test_proxy_runs_in_fp32_inside_cpu_encoder_autocast(self):
        text = torch.tensor([[1., -.5], [-.3, 1.2]], dtype=torch.bfloat16, requires_grad=True)
        vision = torch.tensor([[.2, -.1], [.4, .8]], dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            result = estimate_reliability(text, vision, self.settings())
        self.assertTrue(all(value.dtype == torch.float32 for value in result.values()))
        (result['reliability_t'].sum()+result['reliability_v'].sum()).backward()
        self.assertTrue(torch.isfinite(text.grad).all())
        self.assertTrue(torch.isfinite(vision.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable; GPU proxy verification remains pending')
    def test_gpu_autocast_keeps_proxy_outputs_and_gradients_finite(self):
        text = torch.tensor([[1., -.5], [-.3, 1.2]], device='cuda', requires_grad=True)
        vision = torch.tensor([[.2, -.1], [.4, .8]], device='cuda', requires_grad=True)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            result = estimate_reliability(text, vision, self.settings())
        self.assertTrue(all(value.dtype == torch.float32 and value.device.type == 'cuda' for value in result.values()))
        (result['reliability_t'].sum()+result['normalized_js_divergence'].sum()).backward()
        self.assertTrue(torch.isfinite(text.grad).all())
        self.assertTrue(torch.isfinite(vision.grad).all())

    def test_large_finite_logits_remain_finite_with_underflowed_probabilities(self):
        text = torch.tensor([[1000., -1000., 0.]])
        vision = torch.tensor([[-1000., 1000., 0.]])
        result = estimate_reliability(text, vision, self.settings())
        self.assertTrue(all(torch.isfinite(value).all() for value in result.values()))
        self.assertGreater(float(result['normalized_js_divergence']), .9999)

    def test_invalid_settings_and_inputs_fail_explicitly(self):
        valid = torch.zeros(2, 2)
        for settings in ({}, self.settings(temperature_text=0), self.settings(temperature_vision=float('inf')),
                         self.settings(eps=-1.), self.settings(eps=True), self.settings(extra=True)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                estimate_reliability(valid, valid, settings)
        for text, vision in ((torch.zeros(0, 2), torch.zeros(0, 2)),
                             (torch.zeros(2, 1), torch.zeros(2, 1)),
                             (torch.zeros(2, 5), torch.zeros(2, 5)),
                             (torch.zeros(2, 2), torch.zeros(3, 2)),
                             (torch.tensor([[float('nan'), 0.]]), torch.zeros(1, 2))):
            with self.subTest(shape=text.shape), self.assertRaises(ValueError):
                estimate_reliability(text, vision, self.settings())
        with self.assertRaises(TypeError):estimate_reliability([[0., 1.]], valid, self.settings())
        with self.assertRaises(TypeError):estimate_reliability(valid.long(), valid, self.settings())
        with self.assertRaises(FloatingPointError):
            estimate_reliability(torch.tensor([[1e30, 0.]]), torch.zeros(1, 2), self.settings(temperature_text=1e-30))


if __name__ == '__main__':
    unittest.main(verbosity=2)
