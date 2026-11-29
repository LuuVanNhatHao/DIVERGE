"""Off-modality Jacobians through all unrolled iterations, on two tiny samples."""
import copy
from pathlib import Path
import sys
import unittest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config


class BidirectionalGradientTests(unittest.TestCase):
    def test_opposing_modality_gradients_are_finite_and_match_directional_differences(self):
        torch.manual_seed(177)
        params=copy.deepcopy(read_config('config/archive/mirage_news_alignment.yaml')['geometry']);params['qp_steps']=2
        head=BMRGAGeometry(8,2,2,8,params)
        text=torch.randn(2,8,requires_grad=True);vision=torch.randn(2,8,requires_grad=True)
        output=head(text,vision)
        for target,variable,other in ((output['weights_t'],vision,'vision'),(output['weights_v'],text,'text')):
            sensitivity=torch.autograd.grad(target.double().sum(),variable,retain_graph=True)[0]
            self.assertTrue(torch.isfinite(sensitivity).all());self.assertGreater(float(sensitivity.abs().sum()),1e-9)
            direction=torch.randn_like(variable);direction=direction/direction.norm();epsilon=.01
            def value(delta):
                out=head(text+delta*direction if other=='text' else text,
                         vision+delta*direction if other=='vision' else vision)
                side='v' if other=='text' else 't'
                # Geometry remains FP32. Only the measured scalar reduction is
                # accumulated in FP64 to avoid subtracting two rounded O(16)
                # sums when the displacement itself is O(1e-3).
                return (out['weights_'+side]-out['base_weights_'+side]).double().sum()
            difference=(value(epsilon)-value(-epsilon))/(2*epsilon)
            self.assertLess(abs(float(difference.detach())-float((sensitivity*direction).sum())),1e-4)


if __name__=='__main__':unittest.main()
