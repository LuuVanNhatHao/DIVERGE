"""Download-free real encoder/control checks; scores are not research results."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import AutoModel, DebertaV2Config, SiglipVisionConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.engine.runner import _optimizer
from bmrga.models.encoders import DualEncoders
from bmrga.models.fusion import FusionBaseline
from bmrga.models.network import BMRGANet
from bmrga.utils.config import FUSION_MODES, read_config


class FusionControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def config(self, mode, classes=2):
        cfg = read_config(ROOT / 'config' / 'archive' / 'mirage_news_alignment.yaml')
        cfg['model'].update(fusion_mode=mode, embed_dim=16, num_classes=classes,
                            metric_rank=8, subprototypes_per_class=2,
                            fusion_dropout=0., cross_attention_heads=2,
                            gradient_checkpointing=False)
        cfg['training'].update(device='cpu', precision='fp32', use_fused_adamw=False)
        return cfg

    def make_encoder(self, cfg):
        text = AutoModel.from_config(DebertaV2Config(
            vocab_size=32, hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32,
            max_position_embeddings=16, relative_attention=False,
            hidden_dropout_prob=0., attention_probs_dropout_prob=0.))
        vision = AutoModel.from_config(SiglipVisionConfig(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, image_size=16, patch_size=8, attention_dropout=0.))
        return DualEncoders(cfg, text_model=text, vision_model=vision)

    def inputs(self):
        ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]])
        return dict(input_ids=ids, attention_mask=ids.ne(0).long(), pixel_values=torch.randn(2, 3, 16, 16))

    def test_all_controls_have_real_encoder_gradients_and_common_head_lr(self):
        for classes in (2, 3):
            for mode in FUSION_MODES[1:]:
                with self.subTest(classes=classes, mode=mode):
                    torch.manual_seed(18)
                    cfg = self.config(mode, classes)
                    encoders = self.make_encoder(cfg)
                    with patch('bmrga.models.network.DualEncoders', return_value=encoders):
                        model = BMRGANet(cfg)
                    optimizer = _optimizer(cfg, model)
                    expected = {id(p) for p in model.parameters() if p.requires_grad}
                    actual = {id(p) for group in optimizer.param_groups for p in group['params']}
                    self.assertEqual(actual, expected)
                    self.assertTrue({id(p) for p in model.geometry.parameters()}.issubset(
                        {id(p) for p in optimizer.param_groups[1]['params']}))
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        result = model(**self.inputs(), return_solver_state=True)
                    self.assertEqual(result['logits'].dtype, torch.float32)
                    self.assertEqual(tuple(result['logits'].shape), (2, classes))
                    self.assertEqual(result['relation_regularizer'].item(), 0.)
                    self.assertFalse(result['solver_state']['optimization_ran'])
                    loss = F.cross_entropy(result['logits'], torch.tensor([0, 1])) + result['relation_regularizer']
                    loss.backward()
                    for name, parameter in model.named_parameters():
                        if parameter.requires_grad:
                            self.assertIsNotNone(parameter.grad, name)
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    for module in (encoders.text, encoders.vision, model.geometry):
                        if module is not None:
                            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                                for p in module.parameters()))
                    if mode == 'text_only':
                        self.assertIsNone(encoders.vision)
                        self.assertIsNone(encoders.vision_proj)
                    if mode == 'image_only':
                        self.assertIsNone(encoders.text)
                        self.assertIsNone(encoders.text_proj)

    def test_unimodal_networks_are_invariant_to_unused_modality(self):
        for mode in ('text_only', 'image_only'):
            cfg = self.config(mode)
            encoders = self.make_encoder(cfg)
            with patch('bmrga.models.network.DualEncoders', return_value=encoders):
                model = BMRGANet(cfg).eval()
            batch = self.inputs()
            first = model(**batch)['logits']
            changed = copy.deepcopy(batch)
            if mode == 'text_only':
                changed['pixel_values'].normal_(mean=10.)
            else:
                changed['input_ids'] = (changed['input_ids'] + 10) % 32
            self.assertTrue(torch.equal(first, model(**changed)['logits']))

    def test_unimodal_initialization_never_loads_the_other_checkpoint(self):
        for mode, expected_modality in (('text_only', 'text'), ('image_only', 'vision')):
            cfg = self.config(mode)
            injected = self.make_encoder(cfg)
            active = injected.text if mode == 'text_only' else injected.vision
            with patch('bmrga.models.encoders._load_auto', return_value=active) as loader:
                DualEncoders(cfg)
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(loader.call_args.kwargs['modality'], expected_modality)

    def test_cross_attention_uses_tokens_and_masks_padding(self):
        torch.manual_seed(19)
        head = FusionBaseline(16, 3, 'cross_attention', dropout=0., attention_heads=2).eval()
        t, v = torch.randn(2, 16), torch.randn(2, 16)
        tt, vt = torch.randn(2, 5, 16), torch.randn(2, 4, 16)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
        def run(tokens, image_tokens=vt):
            return head(t, v, text_tokens=tokens, vision_tokens=image_tokens, text_mask=mask)['logits']
        original = run(tt)
        padded = tt.clone()
        padded[~mask.bool()] = torch.randn_like(padded[~mask.bool()]) * 100
        self.assertTrue(torch.allclose(original, run(padded), atol=1e-7, rtol=1e-6))
        changed = tt.clone()
        changed[:, 0] *= -2
        self.assertGreater((original - run(changed)).abs().max().item(), 1e-6)
        self.assertGreater((original - run(tt, vt.flip(0))).abs().max().item(), 1e-6)
        with self.assertRaisesRegex(ValueError, 'text_mask'):
            head(t, v, text_tokens=tt, vision_tokens=vt, text_mask=torch.zeros_like(mask))

    def test_late_fusion_is_mean_of_independent_class_logits(self):
        head = FusionBaseline(8, 2, 'late_fusion')
        result = head(torch.randn(3, 8), torch.randn(3, 8))
        self.assertTrue(torch.equal(result['logits'], (result['text_logits'] + result['vision_logits']) / 2))


if __name__ == '__main__':
    unittest.main(verbosity=2)
