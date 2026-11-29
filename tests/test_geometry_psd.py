"""Rank-collapse edge cases for the affine PSD representation, without encoders."""
import copy
from pathlib import Path
import sys
import unittest
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config


class GeometryPSDEdgeTests(unittest.TestCase):
    def test_collinear_basis_and_zero_metric_mass_keep_epsilon_positive(self):
        params=copy.deepcopy(read_config('config/archive/mirage_news_alignment.yaml')['geometry'])
        head=BMRGAGeometry(16,2,2,8,params)
        basis=torch.ones(16,8,dtype=torch.float64)
        basis=F.normalize(basis,dim=0)
        for weights in (torch.zeros(8,dtype=torch.float64),torch.arange(8,dtype=torch.float64)/10):
            dense=(16/8)*basis@torch.diag(weights)@basis.T+params['metric_epsilon']*torch.eye(16,dtype=torch.float64)
            self.assertGreaterEqual(float(torch.linalg.eigvalsh(dense).min()),params['metric_epsilon']-1e-12)
            diff=torch.linspace(-1,1,16,dtype=torch.float64)
            affine=(16/8)*(diff@basis).square()@weights+params['metric_epsilon']*diff.square().sum()
            torch.testing.assert_close(diff@dense@diff,affine)


if __name__=='__main__':unittest.main()
