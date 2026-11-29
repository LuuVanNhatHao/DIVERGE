"""Independent small mathematical checks; no pretrained weights or benchmark data."""
import copy
import sys
import unittest
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.discriminative import DiscriminativeGeometry
from bmrga.models.evidence import evidence_features,modality_feature_mask
from bmrga.utils.discriminative_config import MODES
from bmrga.utils.optimization import solve_discriminative_reference


def parameters(power=4):
    value=yaml.safe_load((ROOT/'config/mirage_news.yaml').read_text(encoding='utf8'))['geometry']
    value['qp_steps']=3
    value['discriminative']['preservation_power']=power
    return value


class DiscriminativeCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):torch.manual_seed(1907)

    def test_dense_geometry_and_jacobian(self):
        for classes in (2,3,4):
            for rank in (8,16):
                model=DiscriminativeGeometry(16,classes,2,rank,parameters()).double()
                z=F.normalize(torch.randn(2,16,dtype=torch.double),dim=-1)
                q,b=model._anchors(z,model.prototypes_t,model.basis_t)
                w=(F.softplus(model.raw_base_t)+model.base_offset).expand(2,-1).clone().requires_grad_()
                basis=F.normalize(model.basis_t,dim=0)
                metric=16/rank*(basis*w[0])@basis.T+model.eps*torch.eye(16,dtype=torch.double)
                self.assertGreater(float(torch.linalg.eigvalsh(metric).min().detach()),0)
                difference=z[:,None,None]-F.normalize(model.prototypes_t,dim=-1)[None]
                dense=torch.einsum('bckd,de,bcke->bck',difference,metric,difference).flatten(1)
                affine=torch.einsum('bar,br->ba',q,w)+b
                torch.testing.assert_close(dense,affine,atol=2e-14,rtol=2e-14)
                logits,jacobian,_=model._linearization(q,b,w)
                for c in range(classes):
                    actual=torch.autograd.grad(logits[:,c].sum(),w,retain_graph=True)[0]
                    torch.testing.assert_close(actual,jacobian[:,c],atol=1e-13,rtol=1e-13)

    def test_inner_gradient_reference_and_outer_graph(self):
        for power in (2,4):
            head=DiscriminativeGeometry(8,3,2,4,parameters(power)).double()
            z=F.normalize(torch.randn(2,8,dtype=torch.double),dim=-1)
            qt,ot=head._anchors(z,head.prototypes_t,head.basis_t)
            qv,ov=head._anchors(z.roll(1,0),head.prototypes_v,head.basis_v)
            bt=(F.softplus(head.raw_base_t)+head.base_offset).expand(2,-1)
            bv=(F.softplus(head.raw_base_v)+head.base_offset).expand(2,-1)
            target=torch.randn(2,3,dtype=torch.double).softmax(-1).requires_grad_()
            problem=head.build_problem(qt,qv,ot,ov,bt,bv,target,torch.full((2,2),.7,dtype=torch.double))
            w=(problem['base']+.03*torch.randn(2,8,dtype=torch.double)).detach().requires_grad_()
            value,analytic=head.objective_and_grad(problem,w)
            actual=torch.autograd.grad(value.sum(),w,create_graph=True)[0]
            torch.testing.assert_close(actual,analytic,atol=2e-12,rtol=2e-12)
            epsilon=1e-5
            direction=F.normalize(torch.randn_like(w),dim=-1)
            finite=(head.objective_and_grad(problem,w+epsilon*direction)[0]-
                    head.objective_and_grad(problem,w-epsilon*direction)[0])/(2*epsilon)
            torch.testing.assert_close(finite,(analytic*direction).sum(-1),atol=1e-8,rtol=1e-8)
            solution,state=head.solve(problem,100,trace=True)
            self.assertTrue(((solution>=problem['lower'])&(solution<=problem['upper'])).all())
            trace=torch.stack(state['trace'])
            self.assertLessEqual(float((trace[1:]-trace[:-1]).max().detach()),1e-12)
            reference,records=solve_discriminative_reference(problem,head.lam,head.rank,max_iterations=1000,tolerance=1e-8)
            self.assertTrue(all(r['converged'] for r in records))
            gap=head.objective_and_grad(problem,solution)[0]-head.objective_and_grad(problem,reference)[0]
            self.assertGreaterEqual(float(gap.min()),-1e-10)
            # A fixed PGD budget is not a convergence guarantee, especially p=4.
            # Compare honestly against the qualified reference and the initial
            # gap rather than requiring an undocumented accuracy guarantee.
            initial_gap=state['initial_objective']-head.objective_and_grad(problem,reference)[0]
            self.assertTrue(torch.isfinite(gap).all())
            self.assertTrue((gap<=initial_gap+1e-10).all())
            print(f' p={power} max objective gap after 100 PGD={float(gap.max().detach()):.9g}; reference residual={max(r["projected_residual"] for r in records):.3g}')
            unrolled,_=head.solve(problem,3)
            gradients=torch.autograd.grad(unrolled.square().sum(),(target,head.basis_t,head.basis_v))
            self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum()>0 for g in gradients))

    def test_modes_exact_outputs_and_temperature(self):
        for mode in MODES:
            options=parameters()
            if mode=='fixed_evidence':options['discriminative']['fixed_evidence']=[.5,.5]
            head=DiscriminativeGeometry(8,2,2,4,options,mode)
            text=torch.randn(2,8,requires_grad=True);vision=torch.randn(2,8,requires_grad=True)
            out=head(text,vision,return_solver_state=True,return_research_state=True)
            self.assertTrue(torch.isfinite(out['logits']).all(),mode)
            out['logits'].square().sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None),mode)
            if mode not in ('jde_only','direct_logit'):
                torch.testing.assert_close(out['logits'],out['text_logits']+out['vision_logits'],atol=0,rtol=0)
            zero=head(text,vision,solver_steps=0)
            if mode not in ('jde_only','direct_logit','conditional_gating','displacement_matched_gating'):
                torch.testing.assert_close(zero['logits'],zero['base_logits'],atol=0,rtol=0)
            one=head(text,vision,evidence_temperature=1.)
            torch.testing.assert_close(one['logits'],out['logits'],atol=0,rtol=0)
        with self.assertRaises(TypeError):head(text,vision,labels=torch.tensor([0,1]))

    def test_unimodal_evidence_isolation_and_car_detachment(self):
        for mode,other in (('text_evidence','vision'),('image_evidence','text')):
            head=DiscriminativeGeometry(8,2,2,4,parameters(),mode)
            t,v=torch.randn(2,8),torch.randn(2,8)
            first=head(t,v)
            second=head(t+7 if other=='text' else t,v+7 if other=='vision' else v)
            torch.testing.assert_close(first['evidence_logits'],second['evidence_logits'],atol=0,rtol=0)
        head=DiscriminativeGeometry(8,2,2,4,parameters())
        head.configure_stage('car')
        t=torch.randn(2,8,requires_grad=True);v=torch.randn(2,8,requires_grad=True)
        head(t,v)['correctness_logits'].sum().backward()
        self.assertIsNone(t.grad);self.assertIsNone(v.grad)
        self.assertTrue(all(p.grad is None for n,p in head.named_parameters() if not n.startswith('heads.correctness.')))

    def test_batch_independence_zero_radius_and_no_relation(self):
        options=parameters();options['trust_radius']=0.
        head=DiscriminativeGeometry(8,2,2,4,options)
        t,v=torch.randn(2,8),torch.randn(2,8)
        first=head(t,v)
        torch.testing.assert_close(first['logits'],first['base_logits'],atol=0,rtol=0)
        options=parameters();head=DiscriminativeGeometry(8,2,2,4,options)
        batched=head(t,v)['logits'];single=torch.cat([head(t[i:i+1],v[i:i+1])['logits'] for i in range(2)])
        torch.testing.assert_close(batched,single,atol=2e-6,rtol=2e-6)
        self.assertFalse(any('relation' in n for n,_ in head.named_parameters()))

    def test_outer_directional_difference_and_conditional_convexity(self):
        for power in (2,4):
            head=DiscriminativeGeometry(8,3,2,4,parameters(power)).double()
            z=F.normalize(torch.randn(2,8,dtype=torch.double),dim=-1)
            qt,ot=head._anchors(z,head.prototypes_t,head.basis_t)
            qv,ov=head._anchors(z.roll(1,0),head.prototypes_v,head.basis_v)
            bt=(F.softplus(head.raw_base_t)+head.base_offset).expand(2,-1)
            bv=(F.softplus(head.raw_base_v)+head.base_offset).expand(2,-1)
            target=torch.randn(2,3,dtype=torch.double).softmax(-1).requires_grad_()
            direction=torch.randn_like(target);direction-=direction.mean(-1,keepdim=True)
            def objective(q):
                problem=head.build_problem(qt,qv,ot,ov,bt,bv,q,torch.ones(2,2,dtype=torch.double))
                weights,_=head.solve(problem,3)
                return weights.square().sum()
            gradient=torch.autograd.grad(objective(target),target)[0]
            epsilon=1e-5
            numerical=(objective(target+epsilon*direction)-objective(target-epsilon*direction))/(2*epsilon)
            torch.testing.assert_close(numerical,(gradient*direction).sum(),atol=1e-8,rtol=1e-8)
            problem=head.build_problem(qt,qv,ot,ov,bt,bv,target,torch.ones(2,2,dtype=torch.double))
            point=problem['base'].detach().requires_grad_()
            hessian=torch.autograd.functional.hessian(lambda w:head.objective_and_grad(problem,w)[0].sum(),point)
            block=hessian.reshape(point.numel(),point.numel())
            self.assertGreaterEqual(float(torch.linalg.eigvalsh(block).min().detach()),head.lam-1e-9)
            # Explicitly degenerate geometry: zero class Jacobians do not create
            # a spurious displacement or a claim that coupling is nondegenerate.
            degenerate={key:value.detach() if isinstance(value,torch.Tensor) else value for key,value in problem.items()}
            degenerate['jacobian']=torch.zeros_like(problem['jacobian'])
            degenerate['penalty']=torch.zeros_like(problem['penalty'])
            w,state=head.solve(degenerate,3)
            torch.testing.assert_close(w,degenerate['base'],atol=0,rtol=0)
            self.assertTrue((state['projected_residual']==0).all())

    def test_bidirectional_dependencies_and_fp32_boundary(self):
        from bmrga.models.network import BMRGANet
        from torch import nn
        for classes in (2,3,4):
            for rank in (8,16):
                head=DiscriminativeGeometry(16,classes,2,rank,parameters())
                text=torch.randn(2,16,requires_grad=True);vision=torch.randn(2,16,requires_grad=True)
                network=BMRGANet.__new__(BMRGANet);nn.Module.__init__(network)
                network.fusion_mode='bmrga';network.discriminative=True;network.geometry=head
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    result=network.classify_embeddings({'text':text,'vision':vision})
                self.assertEqual(result['logits'].dtype,torch.float32)
                for side,other in (('t',vision),('v',text)):
                    sensitivity=torch.autograd.grad(result['weights_'+side].sum(),other,retain_graph=True)[0]
                    self.assertTrue(torch.isfinite(sensitivity).all())
                    self.assertGreater(float(sensitivity.abs().sum()),1e-10)
                result['logits'].square().sum().backward()
                self.assertTrue(torch.isfinite(text.grad).all() and torch.isfinite(vision.grad).all())

    def test_ties_extremes_and_fixed_representation_ranking_capacity(self):
        options=parameters();options['qp_steps']=10
        head=DiscriminativeGeometry(2,2,2,2,options)
        with torch.no_grad():
            for suffix in ('t','v'):
                getattr(head,'basis_'+suffix).copy_(torch.eye(2))
                getattr(head,'prototypes_'+suffix).copy_(torch.tensor([[[1.,0.],[1.,0.]],[[0.,1.],[0.,1.]]]))
        z=torch.tensor([[.700,.714],[.714,.700]])
        base=head(z,z,intervention='base')['logits'].argmax(-1)
        target=F.one_hot(1-base,2).float()
        changed=head(z,z,evidence_override=target,return_solver_state=True)
        self.assertTrue(torch.equal(changed['logits'].argmax(-1),1-base))
        # This oracle-guided toy establishes feasible ranking change only.
        # It is not an empirical accuracy improvement of a learned evidence head.
        with torch.no_grad():
            head.prototypes_t.fill_(1.);head.prototypes_v.fill_(1.)
            head.raw_base_t.fill_(1000.);head.raw_base_v.fill_(1000.)
        tied=head(1e12*z,1e12*z,return_solver_state=True)
        self.assertTrue(torch.isfinite(tied['logits']).all())
        self.assertTrue((tied['solver_state']['problem']['penalty']==0).all())
        torch.testing.assert_close(tied['logits'][:,0],tied['logits'][:,1],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
