"""Actual matched-head parameter usage and gradients; no pretrained towers."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.experiments.protocol import capacity_match
from bmrga.models.fusion import FusionBaseline
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config


class CapacityGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_real_nearest_capacity_mlp_and_geometric_head_use_their_trainable_parameters(self):
        torch.manual_seed(421)
        cfg=read_config('config/archive/mirage_news_alignment.yaml')
        cfg['model'].update(embed_dim=16,metric_rank=8,subprototypes_per_class=2)
        matched=capacity_match(cfg);hidden=matched['matched_hidden_dim'];dim=16;classes=2
        metric=BMRGAGeometry(dim,classes,2,8,copy.deepcopy(cfg['geometry']))
        predictor=FusionBaseline(dim,classes,'concat_mlp',hidden_dim=hidden,dropout=0.)
        target=sum(value.numel() for value in metric.parameters())
        measured=sum(value.numel() for value in predictor.parameters())
        self.assertEqual(target,matched['target_head_parameters'])
        self.assertEqual(measured,matched['matched_head_parameters'])
        self.assertEqual(measured,(2*dim+classes+1)*hidden+classes)
        for adjacent in (hidden-1,hidden+1):
            if adjacent>0:
                self.assertLessEqual(abs(measured-target),abs((2*dim+classes+1)*adjacent+classes-target))
        # Nonzero final relation weights exercise earlier learned layers as well
        # as the final layer; the default identity initialization may give them
        # legitimate zero gradients on the very first update.
        with torch.no_grad():metric.relation[-1].weight.normal_(std=.02)
        for head in (metric,predictor):
            text=torch.randn(2,dim,requires_grad=True)
            vision=torch.randn(2,dim,requires_grad=True)
            result=head(text,vision)
            (F.cross_entropy(result['logits'],torch.tensor([0,1]))+result['relation_regularizer']).backward()
            for name,parameter in head.named_parameters():
                self.assertIsNotNone(parameter.grad,name)
                self.assertTrue(torch.isfinite(parameter.grad).all(),name)
            self.assertTrue(torch.isfinite(text.grad).all())
            self.assertTrue(torch.isfinite(vision.grad).all())


if __name__=='__main__':unittest.main()
