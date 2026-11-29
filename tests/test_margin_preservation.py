"""Hard box feasibility differs from soft margin preservation on feasible metrics."""
import copy
from pathlib import Path
import sys
import unittest
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config


class MarginBoundTests(unittest.TestCase):
    def model_and_inputs(self,radius):
        params=copy.deepcopy(read_config('config/archive/mirage_news_alignment.yaml')['geometry'])
        params['reliability']['enabled']=False;params['trust_radius']=radius
        head=BMRGAGeometry(8,2,2,8,params).eval()
        features=torch.zeros(2,8);features[:,0]=1.
        with torch.no_grad():
            for basis in (head.basis_t,head.basis_v):basis.copy_(torch.eye(8))
            for prototype in (head.prototypes_t,head.prototypes_v):
                prototype.zero_();prototype[0,:,0]=1.;prototype[1,:,0]=-1.
        return head,features

    def test_logit_bound_holds_for_feasible_box_extremes(self):
        head,features=self.model_and_inputs(.01)
        with torch.inference_mode():
            output=head(features,features,return_solver_state=True,return_research_state=True)
            problem=output['solver_state']['problem'];bounds=output['research_state']['class_logit_bounds']
            for weights in (problem['lower'],problem['upper']):
                values=[]
                for q,b,w in ((problem['qt'],problem['bt'],weights[:,:8]),(problem['qv'],problem['bv'],weights[:,8:])):
                    values.append(head._class_logits(torch.einsum('bar,br->ba',q,w)+b))
                logits=sum(values)
                self.assertTrue(((logits-output['base_logits']).abs()<=bounds+1e-6).all())
                self.assertTrue(torch.equal(logits.argmax(1),output['base_logits'].argmax(1)))

    def test_feasible_weights_can_have_positive_soft_preservation_violation(self):
        head,features=self.model_and_inputs(.9)
        with torch.inference_mode():
            problem=head(features,features,return_solver_state=True)['solver_state']['problem']
            weights=problem['lower']
            feasibility=torch.maximum(F.relu(problem['lower']-weights),F.relu(weights-problem['upper'])).max()
            violation=F.relu(problem['h']-torch.bmm(problem['G'],weights.unsqueeze(-1)).squeeze(-1))
            self.assertEqual(float(feasibility),0.);self.assertGreater(float(violation.max()),0.)


if __name__=='__main__':unittest.main()
