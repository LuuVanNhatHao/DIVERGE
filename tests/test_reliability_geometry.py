"""Tiny numerical witnesses for confidence-conditioned geometric optimization.

All inputs are synthetic mathematical fixtures. No encoders, datasets, benchmark
scores or training epochs are constructed by this module.
"""
from __future__ import annotations

import copy
import inspect
from pathlib import Path
import subprocess
import sys
import types
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config
from bmrga.utils.optimization import solve_reference


class ReliabilityGeometryTests(unittest.TestCase):
    def test_identity_relation_retains_alignment_while_disabling_it_has_the_base_optimum(self):
        identity=self.model(relation_mode='identity')
        disabled=self.model(relation_mode='disabled')
        disabled.load_state_dict(identity.state_dict(),strict=True)
        text,vision=torch.randn(2,16),torch.randn(2,16)
        with torch.inference_mode():
            aligned=identity(text,vision,return_solver_state=True,return_research_state=True)
            removed=disabled(text,vision,return_solver_state=True,return_research_state=True)
        torch.testing.assert_close(aligned['research_state']['relation'],torch.eye(4).expand(2,-1,-1))
        self.assertEqual(aligned['research_state']['bias'].count_nonzero(),0)
        self.assertGreater(float((aligned['weights_t']-aligned['base_weights_t']).abs().max()),1e-8)
        self.assertTrue(torch.equal(removed['weights_t'],removed['base_weights_t']))
        self.assertTrue(torch.equal(removed['weights_v'],removed['base_weights_v']))
        self.assertTrue(torch.equal(removed['logits'],removed['base_logits']))
        self.assertEqual(removed['solver_state']['problem']['omega'].count_nonzero(),0)

    def test_numerical_reference_reports_its_actual_iteration_metadata(self):
        model=self.model().eval()
        options={'max_iterations':300,'gradient_tolerance':1e-8,'function_tolerance':1e-13,
            'stationarity_tolerance':1e-6,'max_line_search_steps':50}
        with torch.inference_mode():
            result=model(torch.randn(2,16),torch.randn(2,16),intervention='reference',
                reference_options=options,adaptive_stopping=False,return_research_state=True,return_solver_state=True)
        state=result['research_state'];counts=[row['iterations'] for row in state['reference_records']]
        self.assertEqual(state['stopping_mode'],'numerical_reference')
        self.assertEqual(result['solver_state']['stopping_mode'],'numerical_reference')
        self.assertEqual(state['per_sample']['executed_iterations'].tolist(),counts)

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads(); torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(811)
        self.params = copy.deepcopy(read_config('config/archive/mirage_news_alignment.yaml')['geometry'])

    def model(self, classes=2, rank=8, dim=16, mode='bmrga', **changes):
        return BMRGAGeometry(dim, classes, 2, rank, self.params|changes, mode)

    def problem(self, model, *, dtype=torch.float64):
        """Positive affine coefficients with separated softmin base classes."""
        generator = torch.Generator().manual_seed(405)
        shape = (2, model.anchors, model.rank)
        classes = torch.arange(model.classes, dtype=dtype).repeat_interleave(model.k)
        qt = .06*torch.rand(shape, generator=generator, dtype=dtype)+classes[None,:,None]*.4/model.rank
        qv = .09*torch.rand(shape, generator=generator, dtype=dtype)+classes[None,:,None]*.5/model.rank
        bt = .01*torch.rand(shape[:2], generator=generator, dtype=dtype)
        bv = .01*torch.rand(shape[:2], generator=generator, dtype=dtype)
        relation = torch.eye(model.anchors, dtype=dtype).expand(2,-1,-1).clone()
        relation += .015*torch.rand(relation.shape, generator=generator, dtype=dtype)
        bias = .02*torch.rand(shape[:2], generator=generator, dtype=dtype)
        wt0 = torch.full((model.rank,), .8, dtype=dtype)
        wv0 = torch.full((model.rank,), .9, dtype=dtype)
        reliability = {'reliability_t':torch.tensor([.2,.85],dtype=dtype),
                       'reliability_v':torch.tensor([.8,.15],dtype=dtype),
                       'normalized_js_divergence':torch.tensor([.12,.62],dtype=dtype)}
        arguments = qt,bt,qv,bv,relation,bias,wt0,wv0
        return model._build_problem(*arguments,reliability=reliability),arguments,reliability

    def independent(self, model, arguments, reliability, weights):
        qt,bt,qv,bv,relation,bias,wt0,wv0 = arguments
        wt,wv = weights.split(model.rank,dim=-1); settings=model.reliability
        pt,pv = reliability['reliability_t'],reliability['reliability_v']
        dt = torch.einsum('bar,br->ba',qt,wt)+bt
        dv = torch.einsum('bar,br->ba',qv,wv)+bv
        residual = dt-torch.einsum('bij,bj->bi',relation,dv)-bias
        omega = ((settings['omega_min']+(1-settings['omega_min'])*torch.maximum(pt,pv))*
                 (1-pt*pv*reliability['normalized_js_divergence']))
        result = .5*omega*residual.square().sum(-1)
        for q,offset,w,w0,confidence in ((qt,bt,wt,wt0,pt),(qv,bv,wv,wv0,pv)):
            lam = settings['lambda_min']+settings['proximal_alpha']*confidence
            beta = settings['beta_min']+settings['preservation_gamma']*confidence
            result = result+.5*lam*(w-w0).square().sum(-1)
            base_distance = torch.einsum('bar,r->ba',q,w0)+offset
            logits = model.temperature*torch.logsumexp(-base_distance.reshape(2,model.classes,model.k)/model.temperature,dim=-1)
            top = logits.topk(2,dim=-1).values; margin=top[:,0]-top[:,1]
            selected = (margin>=model.stability_thresh)&(margin>0)
            drift = torch.einsum('bar,br->ba',q,w-w0)
            violation = F.relu(drift.abs()-model.drift_budget_fraction*margin[:,None])
            result = result+.5*beta*selected*violation.square().sum(-1)
        return result

    def test_weighted_conditional_gradient_matches_independent_autograd_and_differences(self):
        model = self.model(margin_stability_threshold=0.)
        problem,args,reliability = self.problem(model)
        weights = (problem['base']+.22).detach().requires_grad_()
        value,analytic = model._objective_and_grad(problem,weights)
        independent = self.independent(model,args,reliability,weights)
        automatic = torch.autograd.grad(independent.sum(),weights)[0]
        torch.testing.assert_close(value,independent,atol=2e-11,rtol=2e-11)
        torch.testing.assert_close(analytic,automatic,atol=2e-11,rtol=2e-11)
        numerical = torch.zeros_like(weights)
        for sample in range(2):
            for coordinate in range(weights.shape[1]):
                delta=torch.zeros_like(weights);delta[sample,coordinate]=1e-6
                numerical[sample,coordinate] = (self.independent(model,args,reliability,weights.detach()+delta).sum()-
                    self.independent(model,args,reliability,weights.detach()-delta).sum())/2e-6
        error=float((analytic-numerical).abs().max().detach())
        self.assertLess(error,2e-8)
        print(f'Reliability-weighted independent finite-difference gradient error={error:.3e}')

    def test_positive_proximal_hessian_and_declared_lipschitz_bound(self):
        model=self.model(classes=3,rank=16,margin_stability_threshold=0.)
        problem,_,_=self.problem(model)
        weights=problem['base']+.2
        active=(problem['h']-torch.bmm(problem['G'],weights[...,None]).squeeze(-1))>0
        for sample in range(2):
            a,g=problem['A'][sample],problem['G'][sample]
            hessian=problem['omega'][sample]*(a.T@a)+torch.diag(problem['lambda_vector'][sample])
            hessian+=g.T@((problem['gamma'][sample]*active[sample])[:,None]*g)
            eigenvalues=torch.linalg.eigvalsh(hessian)
            self.assertGreaterEqual(float(eigenvalues.min()),float(problem['lambda_vector'][sample].min())-1e-10)
            self.assertLessEqual(float(eigenvalues.max()),float(problem['lipschitz_bound'][sample])+1e-10)
        for field,value in (('lambda_min',0.),('proximal_alpha',-.1),('rho_min',-.1),('omega_min',1.1)):
            params=copy.deepcopy(self.params);params['reliability'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):BMRGAGeometry(16,2,2,8,params)

    def test_coefficients_are_fixed_in_the_inner_variable_and_confidence_budgets_are_symmetric(self):
        model=self.model();problem,args,proxy=self.problem(model)
        self.assertGreater(float(problem['rho_t'][0]),float(problem['rho_v'][0]))
        self.assertLess(float(problem['rho_t'][1]),float(problem['rho_v'][1]))
        self.assertLess(float(problem['lambda_t'][0]),float(problem['lambda_v'][0]))
        self.assertGreater(float(problem['beta_t'][1]),float(problem['beta_v'][1]))
        proxy={key:value.clone().requires_grad_() for key,value in proxy.items()}
        problem=model._build_problem(*args,reliability=proxy)
        variable=problem['base'].detach().requires_grad_()
        for key in ('omega','lambda_vector','gamma'):
            self.assertIsNone(torch.autograd.grad(problem[key].sum(),variable,allow_unused=True,retain_graph=True)[0])
        for switch,fields in (
            ('asymmetric_trust_regions',('rho_t','rho_v')),
            ('reliability_proximal',('lambda_t','lambda_v')),
            ('reliability_preservation',('beta_t','beta_v')),
            ('reliability_alignment',('omega',))):
            params=copy.deepcopy(self.params);params['reliability'][switch]=False
            control=BMRGAGeometry(16,2,2,8,params)
            controlled=control._build_problem(*args,reliability=proxy)
            expected={'rho_t':control.radius,'rho_v':control.radius,'lambda_t':control.lam,'lambda_v':control.lam,
                      'beta_t':control.beta,'beta_v':control.beta,'omega':1.}
            for key in fields:torch.testing.assert_close(controlled[key],torch.full_like(controlled[key],expected[key]))
        for key,bad in (('reliability_t',torch.tensor([-.1,.5])),('reliability_v',torch.tensor([.5,1.1])),
                        ('normalized_js_divergence',torch.tensor([.1,float('nan')])),
                        ('reliability_t',torch.ones(2,1))):
            invalid={name:value.detach().clone() for name,value in proxy.items()};invalid[key]=bad
            with self.subTest(invalid=key),self.assertRaises(ValueError):model._build_problem(*args,reliability=invalid)

    def test_confident_conflict_reduces_alignment_without_selecting_a_preferred_modality(self):
        model=self.model();_,args,_=self.problem(model)
        proxy=model._proxy(torch.tensor([[40.,-40.],[40.,-40.]]),
                           torch.tensor([[40.,-40.],[-40.,40.]]))
        problem=model._build_problem(*args,reliability=proxy)
        self.assertGreater(float(problem['omega'][0]),.999)
        self.assertLess(float(problem['omega'][1]),1e-5)
        state=model._solve(problem)
        torch.testing.assert_close(state['weights'][1],problem['base'][1],atol=1e-8,rtol=0)

    def test_anchor_drift_hinges_equal_absolute_drift_and_use_the_softmin_winner(self):
        model=self.model(rank=2,dim=4,margin_stability_threshold=0.)
        q=torch.tensor([[[0.,0.],[5.,5.],[1.5,1.5],[1.5,1.5]]],dtype=torch.float64).repeat(2,1,1)
        offset=torch.zeros(2,4,dtype=torch.float64);base=torch.ones(2,dtype=torch.float64)
        data=model._drift_data(q,offset,base);legacy=model._margin_data(q,offset,base)
        self.assertTrue(torch.all(data['winner']==0));self.assertTrue(torch.all(legacy['winner']==1))
        weights=torch.tensor([[2.,2.],[1.01,1.02]],dtype=torch.float64)
        stacked=F.relu(data['target']-torch.einsum('bpr,br->bp',data['coeff'],weights))
        drift=torch.einsum('bar,br->ba',q,weights-base)
        independent=F.relu(drift.abs()-data['drift_budget'][:,None])
        torch.testing.assert_close(stacked.square().sum(-1),independent.square().sum(-1),atol=1e-12,rtol=1e-12)
        initial=model._class_logits(torch.einsum('bar,r->ba',q,base)+offset)
        adapted=model._class_logits(torch.einsum('bar,br->ba',q,weights)+offset)
        bound=drift.abs().reshape(2,model.classes,model.k).amax(-1)
        self.assertTrue(torch.all((adapted-initial).abs()<=bound+1e-12))
        self.assertGreater(float(independent[0].max()),0.)
        self.assertEqual(float(independent[1].max()),0.)

    def test_all_unrolled_iterates_are_feasible_descending_and_receive_gradients(self):
        model=self.model(classes=3)
        with torch.no_grad():model.relation[-1].weight.normal_(0,.01)
        text=torch.randn(2,16,requires_grad=True);vision=torch.randn(2,16,requires_grad=True)
        result=model(text,vision,return_solver_state=True);state=result['solver_state'];problem=state['problem']
        self.assertEqual(len(state['trace']),model.steps+1)
        for iterate in state['trace']:
            self.assertTrue(iterate.requires_grad);iterate.retain_grad()
            self.assertTrue(torch.all(iterate>=problem['lower']));self.assertTrue(torch.all(iterate<=problem['upper']))
            self.assertTrue(torch.all(iterate>=0))
        loss=F.cross_entropy(result['logits'],torch.tensor([0,2]))+result['relation_regularizer']
        loss.backward()
        for iterate in state['trace']:
            self.assertIsNotNone(iterate.grad);self.assertTrue(torch.isfinite(iterate.grad).all())
            self.assertGreater(float(iterate.grad.abs().sum()),0.)
        history=torch.stack(state['objective_trace']).detach()
        self.assertTrue(torch.all(history[1:]<=history[:-1]+8e-6*(1+history[:-1].abs())))
        self.assertTrue(torch.all(state['step_size']*state['lipschitz_bound']<=model.step_safety+1e-6))

    def test_unrolled_input_derivative_matches_finite_differences_away_from_selection_boundaries(self):
        for cap in (.012,1.):
            with self.subTest(cap=cap):
                torch.manual_seed(811)
                model=self.model(classes=3,qp_step_size=cap,qp_steps=5,margin_stability_threshold=0.)
                with torch.no_grad():model.relation[-1].weight.normal_(0,.01)
                text=torch.randn(2,16,requires_grad=True);vision=torch.randn(2,16,requires_grad=True)
                result=model(text,vision,return_solver_state=True)
                def scalar(out):return F.cross_entropy(out['logits'],torch.tensor([0,2]))+out['relation_regularizer']
                scalar(result).backward();delta=.003
                with torch.no_grad():
                    high=text.detach().clone();low=text.detach().clone();high[0,2]+=delta;low[0,2]-=delta
                    positive=model(high,vision,return_solver_state=True);negative=model(low,vision,return_solver_state=True)
                    for side in ('margin_t','margin_v'):
                        for key in ('winner','selected'):
                            self.assertTrue(torch.equal(positive['solver_state']['problem'][side][key],negative['solver_state']['problem'][side][key]))
                    numeric=(scalar(positive)-scalar(negative))/(2*delta)
                error=abs(float(numeric)-float(text.grad[0,2]))
                self.assertLess(error,7e-4)
                print(f'Revised FP32 unrolled finite-difference error cap={cap}: {error:.3e}')

    def test_long_tiny_pgd_matches_independent_float64_reference(self):
        model=self.model(rank=2,dim=4,qp_step_size=1.,margin_stability_threshold=0.)
        problem,_,_=self.problem(model)
        options={'max_iterations':2000,'gradient_tolerance':1e-10,'function_tolerance':1e-15,
                 'stationarity_tolerance':5e-7,'max_line_search_steps':50}
        reference=solve_reference(problem,model.lam,options)
        self.assertTrue(all(row['converged'] for row in reference['records']))
        with torch.no_grad():state=model._solve(problem,steps=1200)
        np.testing.assert_allclose(state['weights'].numpy(),reference['weights'],atol=2e-6,rtol=2e-6)
        gap=max(abs(float(state['objective'][i])-row['objective']) for i,row in enumerate(reference['records']))
        self.assertLess(gap,2e-9);self.assertLess(float(state['projected_residual'].max()),2e-7)
        print(f'Revised tiny PGD/reference max objective gap={gap:.3e}')

    def test_zero_step_is_exact_base_and_directional_controls_freeze_the_declared_modality(self):
        text,vision=torch.randn(2,16),torch.randn(2,16)
        model=self.model()
        zero=model(text,vision,solver_steps=0,return_solver_state=True)
        self.assertTrue(torch.equal(zero['logits'],zero['base_logits']))
        self.assertTrue(torch.equal(zero['weights_t'],zero['base_weights_t']))
        self.assertTrue(torch.equal(zero['weights_v'],zero['base_weights_v']))
        self.assertEqual(zero['solver_state']['iterations'],0)
        for mode,frozen,moving in (('text_to_vision','weights_t','weights_v'),('image_to_text','weights_v','weights_t')):
            control=self.model(mode=mode);left=control(text,vision)
            changed=control(text+.3*torch.randn_like(text),vision) if mode=='text_to_vision' else control(text,vision+.3*torch.randn_like(vision))
            base='base_weights_t' if frozen=='weights_t' else 'base_weights_v'
            self.assertTrue(torch.equal(left[frozen],left[base]));self.assertTrue(torch.equal(left[frozen],changed[frozen]))
            self.assertGreater(float((left[moving]-changed[moving]).abs().max()),1e-8)

    def test_adaptive_stopping_is_explicit_inference_only_and_counts_each_sample(self):
        model=self.model(rank=2,dim=4,qp_step_size=1.)
        base=torch.ones(2,4);eye=torch.eye(4).expand(2,-1,-1)
        problem={'A':eye,'c':torch.full((2,4),-.8),'base':base,'lower':base-.5,'upper':base+.5,
            'G':torch.zeros(2,0,4),'h':torch.zeros(2,0),'gamma':torch.zeros(2,0),
            'omega':torch.ones(2),'lambda_vector':torch.ones(2,4)}
        problem['lower'][0]=base[0];problem['upper'][0]=base[0]
        problem['lipschitz_bound']=model._curvature(problem)
        with torch.no_grad(),self.assertRaises(ValueError):model._solve(problem,adaptive=True)
        model.eval()
        with self.assertRaises(ValueError):model._solve(problem,adaptive=True)
        with torch.inference_mode():
            state=model._solve(problem,adaptive=True)
            self.assertEqual(state['stopping_mode'],'adaptive_inference')
            self.assertEqual(int(state['iterations_per_sample'][0]),0)
            self.assertGreater(int(state['iterations_per_sample'][1]),0)
            self.assertLess(int(state['iterations_per_sample'][1]),model.adaptive_inference['max_steps'])
            self.assertTrue(torch.all(state['projected_residual']<=model.adaptive_inference['tolerance']))
            with self.assertRaises(ValueError):model._solve(problem,steps=5,adaptive=True)
            fixed=model._solve(problem,steps=5)
            self.assertEqual(fixed['stopping_mode'],'fixed_budget');self.assertEqual(fixed['iterations'],5)

    def test_all_reliability_switches_disabled_match_symmetric_budgets_with_new_preservation(self):
        params=copy.deepcopy(self.params);params['reliability']['enabled']=False
        disabled=BMRGAGeometry(16,2,2,8,params)
        enabled=copy.deepcopy(params);enabled['reliability']['enabled']=True
        for key in ('asymmetric_trust_regions','reliability_proximal','reliability_preservation','reliability_alignment'):
            enabled['reliability'][key]=False
        switches=BMRGAGeometry(16,2,2,8,enabled);switches.load_state_dict(disabled.state_dict(),strict=True)
        text,vision=torch.randn(2,16),torch.randn(2,16)
        left=disabled(text,vision,return_solver_state=True);right=switches(text,vision,return_solver_state=True)
        self.assertTrue(torch.equal(left['logits'],right['logits']))
        for key in ('lower','upper','lambda_vector','gamma','omega'):
            self.assertTrue(torch.equal(left['solver_state']['problem'][key],right['solver_state']['problem'][key]))

    def test_archived_symmetric_configs_preserve_old_state_dict_and_exact_predictions(self):
        command=['git','-c','safe.directory='+str(ROOT).replace('\\','/'),'show','429c0d6:src/bmrga/models/geometry.py']
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
        if result.returncode:
            self.skipTest('Historical 429c0d6 source is unavailable in this checkout; use a full clone for legacy-comparison verification')
        module=types.ModuleType('bmrga.models._historical_symmetric_test');module.__package__='bmrga.models'
        exec(compile(result.stdout,'<git:429c0d6:geometry.py>','exec'),module.__dict__)
        for dataset in ('mirage_news','mm_health'):
            for mode in ('bmrga','static','no_joint','no_relation','no_preservation','independent',
                         'text_to_vision','image_to_text','conditional_gating'):
                with self.subTest(dataset=dataset,mode=mode):
                    params=read_config('config/archive/'+dataset+'_symmetric.yaml')['geometry']
                    legacy=module.BMRGAGeometry(16,2,2,8,params,mode)
                    current=BMRGAGeometry(16,2,2,8,params,mode)
                    self.assertEqual(set(current.state_dict()),set(legacy.state_dict()))
                    current.load_state_dict(legacy.state_dict(),strict=True)
                    text,vision=torch.randn(2,16),torch.randn(2,16)
                    left=legacy(text,vision,return_solver_state=True);right=current(text,vision,return_solver_state=True)
                    for key in ('logits','text_logits','vision_logits','base_logits','weights_t','weights_v','relation_regularizer'):
                        self.assertTrue(torch.equal(left[key],right[key]),key)

    def test_psd_affinity_output_contract_and_gradients_across_class_counts_and_ranks(self):
        for classes in (2,3,4):
            for rank in (8,16):
                with self.subTest(classes=classes,rank=rank):
                    model=self.model(classes=classes,rank=rank)
                    with torch.no_grad():model.basis_t[:,1].copy_(model.basis_t[:,0])
                    text=torch.randn(2,16,requires_grad=True);vision=torch.randn(2,16,requires_grad=True)
                    out=model(text,vision,return_research_state=True)
                    for key in ('logits','base_logits','text_logits','vision_logits','base_text_logits','base_vision_logits',
                                'weights_t','weights_v','base_weights_t','base_weights_v','reliability_t','reliability_v','diagnostics','relation_regularizer'):
                        self.assertIn(key,out)
                    self.assertEqual(out['logits'].shape,(2,classes));self.assertEqual(out['logits'].dtype,torch.float32)
                    basis=F.normalize(model.basis_t,dim=0)
                    self.assertGreater(float((basis[:,0]*basis[:,1]).sum().detach()),.999)
                    matrix=(16/rank)*torch.einsum('dr,br,er->bde',basis,out['weights_t'],basis)+model.eps*torch.eye(16)
                    self.assertGreaterEqual(float(torch.linalg.eigvalsh(matrix.double()).min()),model.eps-2e-6)
                    normalized=F.normalize(text,dim=-1);q,offset=model._anchors(normalized,model.prototypes_t,model.basis_t)
                    delta=normalized[:,None,None,:]-F.normalize(model.prototypes_t,dim=-1)[None]
                    dense=torch.einsum('bckd,bde,bcke->bck',delta,matrix,delta).flatten(1,2)
                    affine=torch.einsum('bar,br->ba',q,out['weights_t'])+offset
                    torch.testing.assert_close(affine,dense,atol=4e-6,rtol=4e-6)
                    (F.cross_entropy(out['logits'],torch.tensor([0,classes-1]))+out['relation_regularizer']).backward()
                    self.assertTrue(torch.isfinite(text.grad).all());self.assertTrue(torch.isfinite(vision.grad).all())
                    self.assertGreater(float(text.grad.abs().sum()),0.);self.assertGreater(float(vision.grad.abs().sum()),0.)
                    self.assertLessEqual(float(out['research_state']['per_sample']['logit_bound_violation'].max()),2e-5)

    def test_label_free_forward_keeps_geometry_fp32_under_cpu_encoder_autocast(self):
        model=self.model()
        self.assertNotIn('labels',inspect.signature(model.forward).parameters)
        text=torch.randn(2,16,dtype=torch.bfloat16,requires_grad=True)
        vision=torch.randn(2,16,dtype=torch.bfloat16,requires_grad=True)
        with torch.autocast('cpu',dtype=torch.bfloat16):out=model(text,vision)
        for key in ('logits','base_logits','weights_t','weights_v','reliability_t','reliability_v','relation_regularizer'):
            self.assertEqual(out[key].dtype,torch.float32,key);self.assertTrue(torch.isfinite(out[key]).all())
        F.cross_entropy(out['logits'],torch.tensor([0,1])).backward()
        self.assertTrue(torch.isfinite(text.grad).all());self.assertTrue(torch.isfinite(vision.grad).all())
        with self.assertRaises(TypeError):model(text,vision,labels=torch.tensor([0,1]))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA is unavailable; real GPU geometry validation remains pending')
    def test_gpu_encoder_autocast_keeps_geometry_fp32_and_measures_tiny_peak(self):
        model=self.model().cuda();text=torch.randn(2,16,device='cuda',requires_grad=True)
        vision=torch.randn(2,16,device='cuda',requires_grad=True)
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',dtype=dtype):out=model(text,vision)
        self.assertEqual(out['logits'].dtype,torch.float32)
        F.cross_entropy(out['logits'],torch.tensor([0,1],device='cuda')).backward()
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(text.grad).all());self.assertTrue(torch.isfinite(vision.grad).all())
        self.assertGreater(torch.cuda.max_memory_allocated(),0)
        print(f'Tiny revised geometry CUDA peak bytes={torch.cuda.max_memory_allocated()}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
