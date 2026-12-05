"""Phase B literal-soft-target CE verification; tiny CPU problems only."""
from __future__ import annotations

import os
import unittest

import numpy as np
import torch

from test_diverge_v2_mathematics import ROOT,tiny_problem
from diverge_v2.geometry import objective_gradient,task_hessian,lipschitz_bound,solve
from diverge_v2.reference import numpy_problem,value_gradient,value_hessian,solve_reference


class PhaseBNumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_near_unit_target_mass_all_objectives_autograd_and_hessian(self):
        _,_,_,base=tiny_problem(batch=1)
        for objective in ('anchor','affine_class','exact_class'):
            p={**base,'targets':base['targets']*(1.+8e-8),'objective':objective,'exact_target_mass':True}
            delta=(torch.randn_like(p['base'])*.01).requires_grad_()
            value,gradient,_=objective_gradient(p,delta)
            actual=torch.autograd.grad(value.sum(),delta,create_graph=True)[0]
            torch.testing.assert_close(gradient,actual,atol=1e-11,rtol=1e-11)
            problem=numpy_problem(p,0);v,g=value_gradient(problem,delta.detach().numpy().ravel())
            self.assertAlmostEqual(v,value.item(),places=11)
            np.testing.assert_allclose(g,actual.detach().numpy().ravel(),atol=1e-11,rtol=1e-11)
            automatic=torch.autograd.functional.hessian(lambda x:objective_gradient(p,x.reshape_as(delta))[0].sum(),delta.flatten())
            h=value_hessian(problem,delta.detach().numpy().ravel())
            np.testing.assert_allclose(h,automatic.detach().numpy(),atol=1e-10,rtol=1e-10)
            if objective!='exact_class':
                self.assertGreaterEqual(np.linalg.eigvalsh(h).min(),1.-1e-10)
                self.assertLessEqual(np.linalg.eigvalsh(h).max(),lipschitz_bound(p).item()+1e-10)
            block=value_hessian(problem,delta.detach().numpy().ravel(),task_only=True)[:4,:4]
            np.testing.assert_allclose(block,task_hessian(p,delta,0)[0].detach().numpy(),atol=1e-10,rtol=1e-10)

    def test_literal_reference_finite_differences_and_box_reference(self):
        cfg,_,_,p=tiny_problem(batch=1);p={**p,'targets':p['targets']*(1.-6e-8),'exact_target_mass':True}
        problem=numpy_problem(p,0);x=np.full(8,.01);_,gradient=value_gradient(problem,x)
        numerical=[]
        for i in range(len(x)):
            step=np.eye(len(x))[i]*1e-6
            numerical.append((value_gradient(problem,x+step)[0]-value_gradient(problem,x-step)[0])/2e-6)
        np.testing.assert_allclose(numerical,gradient,atol=1e-8,rtol=1e-6)
        reference=solve_reference(problem,cfg['reference']);self.assertTrue(reference['qualified'],reference)
        self.assertLessEqual(reference['hard_violation'],cfg['reference']['box_tolerance'])
        if os.environ.get('DIVERGE_REMOTE_VERIFICATION')=='1':
            delta,state=solve(p,{**cfg['solver'],'policy':'safe_fixed','steps':1000})
            self.assertLess(abs(state['objective'].item()-reference['objective']),1e-7)

    def test_historical_default_inner_arithmetic_is_still_available(self):
        _,_,_,p=tiny_problem(batch=1);p['targets']=p['targets']*(1.+8e-8)
        delta=torch.zeros_like(p['base']);before=objective_gradient(p,delta)
        after=objective_gradient({**p,'exact_target_mass':False},delta)
        for old,new in zip(before[:2],after[:2]):torch.testing.assert_close(old,new,atol=0,rtol=0)
        corrected=objective_gradient({**p,'exact_target_mass':True},delta)
        torch.testing.assert_close(before[0],corrected[0],atol=0,rtol=0)
        self.assertGreater((before[1]-corrected[1]).abs().max().item(),1e-9)

    @unittest.skipUnless(os.environ.get('DIVERGE_REMOTE_VERIFICATION')=='1','Archived numerical replay is researcher-executed on Vast.ai')
    def test_four_archived_small_problems_repaired_without_touching_history(self):
        archive=ROOT/'outputs/DIVERGE_results_v2/development'
        if not archive.is_dir():self.skipTest('Historical export unavailable; synthetic tests remain required')
        cfg,_,_,_=tiny_problem(batch=1)
        for run in ('A6__seed_7','A6__seed_42','A7__seed_7','A7__seed_42'):
            path=archive/run/'diagnostics/frozen_problems.npz'
            with np.load(path,allow_pickle=False) as saved:
                p={k.split('__',1)[1]:saved[k] for k in saved.files if k.startswith('sample_0__')}
            reference=solve_reference(p,cfg['reference'])
            self.assertTrue(reference['qualified'],(run,reference))
            _,g=value_gradient(p,reference['delta'].ravel())
            x=torch.tensor(reference['delta'],dtype=torch.float64,requires_grad=True)
            a=torch.as_tensor(p['a0'])+torch.einsum('mar,mr->ma',torch.as_tensor(p['j']),x)
            difference=torch.as_tensor(p['maps'][0])@x[0]-torch.as_tensor(p['maps'][1])@x[1]
            value=-(torch.as_tensor(p['omega'])*(torch.as_tensor(p['targets'])*a.log_softmax(-1)).sum(-1)).sum()
            value=value+.5*(torch.as_tensor(p['lam'])*x.square().sum(-1)).sum()+.5*float(p['gamma'])*difference.square().sum()
            value.backward()
            np.testing.assert_allclose(g,x.grad.numpy().ravel(),atol=1e-10,rtol=1e-8)


if __name__=='__main__':unittest.main()
