"""M01-M07: tiny FP64 mathematical contracts; no encoders or datasets."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from diverge_v2.config import load
from diverge_v2.geometry import (PrototypeGeometry, make_problem, objective_gradient,
    lipschitz_bound, solve, task_hessian)
from diverge_v2.reference import numpy_problem, value_gradient, solve_reference


def tiny_problem(classes=2, prototypes=3, rank=4, batch=2):
    cfg,_=load('config/diverge_v2_mirage_news.yaml')
    settings=copy.deepcopy(cfg['geometry']);settings['temperature']=.8
    torch.manual_seed(17)
    metric=PrototypeGeometry(max(8,rank),classes,prototypes,rank,settings).double()
    t=F.normalize(torch.randn(batch,max(8,rank),dtype=torch.float64),dim=-1)
    v=F.normalize(torch.randn_like(t),dim=-1)
    coefficients=metric.coefficients(t,v)
    target=torch.randn(batch,2,classes*prototypes,dtype=torch.float64).softmax(-1)
    shape=(batch,2)
    problem=make_problem(coefficients,target,torch.ones(shape,dtype=torch.float64),
        torch.ones(shape,dtype=torch.float64),torch.full(shape,.45,dtype=torch.float64),
        torch.full((batch,),.25,dtype=torch.float64))
    return cfg,metric,coefficients,problem


class PrototypeMathematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_M01_affine_distances_equal_explicit_SPD_metric(self):
        cfg,metric,_,_=tiny_problem()
        z=F.normalize(torch.randn(2,metric.dim,dtype=torch.float64),dim=-1)
        q,o=metric._anchors(z,metric.prototypes_t,metric.basis_t)
        w=torch.rand(2,metric.rank,dtype=torch.float64)
        basis=F.normalize(metric.basis_t,dim=0)
        for i in range(2):
            matrix=(metric.dim/metric.rank)*(basis*w[i])@basis.T+metric.eps*torch.eye(metric.dim,dtype=torch.float64)
            self.assertGreater(torch.linalg.eigvalsh(matrix).min().item(),0)
            diff=z[i]-F.normalize(metric.prototypes_t,dim=-1)
            actual=torch.einsum('ckd,de,cke->ck',diff,matrix,diff)
            torch.testing.assert_close(actual.flatten(),q[i]@w[i]+o[i],atol=1e-12,rtol=1e-12)

    def test_M02_M03_temperature_marginal_and_CE_decomposition(self):
        _,metric,coeff,p=tiny_problem()
        a=p['a0']+.02*torch.randn_like(p['a0'])
        target=p['targets'];q=target.reshape(2,2,2,3).sum(-1)
        h=target.reshape(2,2,2,3)/q[...,None]
        marginal=a.reshape(2,2,2,3).logsumexp(-1)
        lhs=-(target*a.log_softmax(-1)).sum(-1)
        rhs=-(q*marginal.log_softmax(-1)).sum(-1)-(q[...,None]*h*a.reshape(2,2,2,3).log_softmax(-1)).sum((-1,-2))
        torch.testing.assert_close(lhs,rhs,atol=1e-12,rtol=1e-12)
        for m,item in enumerate(coeff):
            torch.testing.assert_close(item['a0'].softmax(-1).reshape(2,2,3).sum(-1),
                (item['logits']/metric.temperature).softmax(-1))
        extreme=torch.tensor([[-1e4,1e4,-9999.,9999.,1.,-1.]],dtype=torch.float64)
        self.assertTrue(torch.isfinite(metric._class_logits(-extreme*metric.temperature)).all())

    def test_M04_analytic_gradient_autograd_finite_difference_and_numpy(self):
        _,_,_,p=tiny_problem(batch=1)
        delta=(torch.randn_like(p['base'])*.02).requires_grad_()
        value,analytic,_=objective_gradient(p,delta)
        automatic=torch.autograd.grad(value.sum(),delta,create_graph=True)[0]
        torch.testing.assert_close(analytic,automatic,atol=1e-11,rtol=1e-10)
        np_problem=numpy_problem(p,0);flat=delta.detach().numpy().ravel()
        nv,ng=value_gradient(np_problem,flat)
        self.assertAlmostEqual(nv,value.item(),places=11)
        np.testing.assert_allclose(ng,analytic.detach().numpy().ravel(),atol=1e-11,rtol=1e-10)
        difference=[]
        for j in range(len(flat)):
            direction=np.zeros_like(flat);direction[j]=1e-6
            difference.append((value_gradient(np_problem,flat+direction)[0]-value_gradient(np_problem,flat-direction)[0])/2e-6)
        np.testing.assert_allclose(difference,ng,atol=1e-8,rtol=1e-5)
        hessian=torch.autograd.functional.hessian(lambda x:objective_gradient(p,x.reshape_as(delta))[0].sum(),delta.flatten())
        self.assertGreaterEqual(torch.linalg.eigvalsh(hessian).min().item(),1-1e-10)
        self.assertLessEqual(torch.linalg.eigvalsh(hessian).max().item(),lipschitz_bound(p).item()+1e-10)

    def test_M05_high_budget_matches_independently_qualified_FP64_reference(self):
        cfg,_,_,p=tiny_problem(batch=1)
        reference=solve_reference(numpy_problem(p,0),cfg['reference'])
        self.assertTrue(reference['qualified'],reference)
        options={**cfg['solver'],'policy':'safe_fixed','steps':2500}
        with torch.no_grad():delta,state=solve(p,options)
        self.assertLess(state['residual'].item(),1e-7)
        self.assertLess(abs(state['objective'].item()-reference['objective']),1e-8)
        np.testing.assert_allclose(delta[0].numpy(),reference['delta'],atol=2e-7,rtol=1e-6)

    def test_M06_prototype_task_rank_and_fixed_class_perturbation(self):
        cfg,_,_,p=tiny_problem(batch=1)
        hessian=task_hessian(p,torch.zeros_like(p['base']),0)[0]
        self.assertGreater(torch.linalg.matrix_rank(hessian,tol=1e-10).item(),1)
        changed={**p,'targets':p['targets'].clone()}
        shift=.1*min(changed['targets'][0,0,0].item(),changed['targets'][0,0,1].item())
        changed['targets'][0,0,0]+=shift;changed['targets'][0,0,1]-=shift
        before=p['targets'].reshape(1,2,2,3).sum(-1)
        torch.testing.assert_close(before,changed['targets'].reshape(1,2,2,3).sum(-1))
        change=objective_gradient(changed,torch.zeros_like(p['base']))[1]-objective_gradient(p,torch.zeros_like(p['base']))[1]
        direction=p['class_j'][0,0,1]-p['class_j'][0,0,0]
        vector=change[0,0];orthogonal=vector-direction*(vector@direction)/(direction@direction)
        self.assertGreater(orthogonal.norm().item(),1e-5)
        a=solve_reference(numpy_problem(p,0),cfg['reference']);b=solve_reference(numpy_problem(changed,0),cfg['reference'])
        self.assertTrue(a['qualified'] and b['qualified'])
        self.assertGreater(np.linalg.norm(a['delta']-b['delta']),1e-5)
        _,_,_,one=tiny_problem(prototypes=1,batch=1)
        self.assertLessEqual(torch.linalg.matrix_rank(task_hessian(one,torch.zeros_like(one['base']),0)[0],tol=1e-10).item(),1)
        duplicate={**p,'j':p['j'].reshape(1,2,2,3,4)[:,:,:,:1].expand(-1,-1,-1,3,-1).reshape(1,2,6,4)}
        self.assertLessEqual(torch.linalg.matrix_rank(task_hessian(duplicate,torch.zeros_like(p['base']),0)[0],tol=1e-10).item(),1)

    def test_M07_box_zero_radius_zero_steps_batch_and_permutation(self):
        cfg,metric,coeff,p=tiny_problem()
        options={**cfg['solver'],'policy':'safe_fixed'}
        delta,state=solve(p,options)
        self.assertLessEqual(state['hard_violation'].max().item(),1e-12)
        self.assertTrue(((p['base']+delta)>=0).all())
        zero,_=solve(p,options,steps=0)
        for result,item in zip(metric.readout(coeff,zero),coeff):torch.testing.assert_close(result,item['logits'],atol=0,rtol=0)
        no_radius={**p,'lower':torch.zeros_like(p['lower']),'upper':torch.zeros_like(p['upper'])}
        fixed,_=solve(no_radius,options);torch.testing.assert_close(fixed,zero,atol=0,rtol=0)
        single={k:(v[:1] if isinstance(v,torch.Tensor) else v) for k,v in p.items()}
        one,_=solve(single,options);torch.testing.assert_close(one,delta[:1],atol=1e-12,rtol=1e-12)
        permutation=torch.tensor([2,0,1,5,3,4])
        permuted={**p,'a0':p['a0'][:,:,permutation],'j':p['j'][:,:,permutation], 'targets':p['targets'][:,:,permutation]}
        other,_=solve(permuted,options);torch.testing.assert_close(other,delta,atol=1e-12,rtol=1e-12)

    def test_M07_active_nonnegative_boundary_and_one_sided_behavior(self):
        cfg,_,_,p=tiny_problem(prototypes=1,rank=1,batch=1)
        j=torch.tensor([[[[-10.],[0.]],[[-10.],[0.]]]],dtype=torch.float64)
        p={**p,'base':torch.full_like(p['base'],.01),'j':j,'a0':torch.tensor([[[-.1,0.],[-.1,0.]]],dtype=torch.float64),
            'targets':torch.tensor([[[1.,0.],[1.,0.]]],dtype=torch.float64),
            'lower':torch.full_like(p['lower'],-.01),'upper':torch.ones_like(p['upper']),'gamma':torch.zeros_like(p['gamma'])}
        delta,state=solve(p,{**cfg['solver'],'policy':'safe_fixed','steps':3})
        torch.testing.assert_close(delta,torch.full_like(delta,-.01),atol=0,rtol=0)
        self.assertEqual(state['residual'].item(),0)
        original=objective_gradient(p,delta)[0]
        feasible=objective_gradient(p,delta+1e-6)[0]
        self.assertGreater((feasible-original).item(),0)

    def test_M06_fixed_q_prototype_targets_can_change_class_ranking(self):
        cfg,_=load('config/diverge_v2_mirage_news.yaml')
        metric=PrototypeGeometry(8,2,2,2,{**cfg['geometry'],'temperature':.5}).double()
        with torch.no_grad():
            for suffix in ('t','v'):
                basis=getattr(metric,'basis_'+suffix);basis.zero_();basis[0,0]=basis[1,1]=1
                prototype=getattr(metric,'prototypes_'+suffix);prototype.zero_()
                prototype[0,0,1]=1;prototype[0,1,0]=1;prototype[1,:,:2]=.5;prototype[1,:,3]=2**-.5
                getattr(metric,'raw_base_'+suffix).fill_(np.log(np.expm1(.95)))
        z=torch.zeros(1,8,dtype=torch.float64);z[0,2]=1;coefficients=metric.coefficients(z,z)
        q=torch.tensor([.7,.3],dtype=torch.float64);predictions=[]
        for conditional in (torch.ones(2,2,dtype=torch.float64)*.5,torch.tensor([[1.,0.],[.5,.5]],dtype=torch.float64)):
            targets=(q[:,None]*conditional).flatten()[None,None].expand(1,2,4)
            p=make_problem(coefficients,targets,torch.ones(1,2,dtype=torch.float64),torch.ones(1,2,dtype=torch.float64),
                torch.full((1,2),.8,dtype=torch.float64),torch.zeros(1,dtype=torch.float64))
            reference=solve_reference(numpy_problem(p,0),cfg['reference']);self.assertTrue(reference['qualified'])
            logits=sum(metric.readout(coefficients,torch.as_tensor(reference['delta'])[None]))
            predictions.append(int(logits.argmax(-1)))
        self.assertEqual(predictions,[1,0])
        # This is a mathematical counterexample under fixed class evidence,
        # not an empirical benchmark result or a general accuracy guarantee.

    def test_M12_unrolled_outer_gradients_and_finite_difference(self):
        cfg,_,_,p=tiny_problem(batch=1)
        target_logits=torch.randn_like(p['targets'],requires_grad=True)
        p={**p,'targets':target_logits.softmax(-1)}
        options={**cfg['solver'],'policy':'safe_fixed','steps':5}
        delta,_=solve(p,options);loss=delta.square().sum()
        gradient=torch.autograd.grad(loss,target_logits)[0]
        self.assertTrue(torch.isfinite(gradient).all());self.assertGreater(gradient.norm().item(),0)
        direction=torch.randn_like(target_logits)
        with torch.no_grad():
            values=[]
            for sign in (-1,1):
                changed={**p,'targets':(target_logits+sign*1e-5*direction).softmax(-1)}
                result,_=solve(changed,options);values.append(result.square().sum().item())
        self.assertAlmostEqual((values[1]-values[0])/2e-5,(gradient*direction).sum().item(),places=7)

    def test_M17_affine_convex_and_exact_class_NONCONVEX_reference_label(self):
        cfg,_,_,p=tiny_problem(batch=1)
        for kind in ('affine_class','exact_class'):
            trial={**p,'objective':kind}
            delta=(torch.randn_like(p['base'])*.03).requires_grad_()
            value,gradient,_=objective_gradient(trial,delta)
            torch.testing.assert_close(torch.autograd.grad(value.sum(),delta)[0],gradient,rtol=1e-10,atol=1e-10)
            actual=solve_reference(numpy_problem(trial,0),cfg['reference'])
            self.assertEqual(actual['global_optimum_claim'],kind!='exact_class' and actual['qualified'])
            if kind=='exact_class':
                self.assertEqual(actual['starts'],3)
                with self.assertRaises(ValueError):solve(trial,{**cfg['solver'],'policy':'safe_fixed'})

    def test_M17_exact_class_task_can_have_negative_curvature(self):
        _,_,_,p=tiny_problem(prototypes=2,batch=1)
        j=torch.zeros_like(p['j']);j[:,:,0,0]=4.;j[:,:,1,0]=-4.
        target=torch.zeros_like(p['targets']);target[:,:,:2]=.5
        p={**p,'a0':torch.zeros_like(p['a0']),'j':j,'targets':target,'gamma':torch.zeros_like(p['gamma']),'objective':'exact_class'}
        delta=torch.zeros_like(p['base'])
        hessian=task_hessian(p,delta,0)[0]
        self.assertLess(torch.linalg.eigvalsh(hessian).min().item(),-1.)
        complete=torch.autograd.functional.hessian(lambda x:objective_gradient(p,x.reshape_as(delta))[0].sum(),delta.flatten())
        self.assertLess(torch.linalg.eigvalsh(complete).min().item(),0)
        torch.testing.assert_close(complete[:4,:4],hessian+torch.eye(4,dtype=torch.float64))

    def test_M07_M12_classes_ranks_and_backtracking_gradient_paths(self):
        for classes in (2,3,4):
            for rank in (8,16):
                cfg,metric,_,p=tiny_problem(classes=classes,rank=rank,batch=2)
                delta,state=solve(p,{**cfg['solver'],'steps':3})
                state['objective'].sum().backward()
                self.assertTrue(torch.isfinite(delta).all());self.assertTrue((p['base']+delta>=0).all())
                for parameter in (metric.prototypes_t,metric.basis_t,metric.raw_base_t):
                    self.assertIsNotNone(parameter.grad);self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertLessEqual(state['hard_violation'].max().item(),1e-12)


if __name__=='__main__':unittest.main()
