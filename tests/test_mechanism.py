"""Tiny mathematical witnesses for interventions and retrospective utility."""
from __future__ import annotations
import copy
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.geometry import BMRGAGeometry
from bmrga.engine.mechanism import transition_details,transition_metrics
from bmrga.utils.optimization import solve_reference
from bmrga.engine.research import _derangement
from bmrga.utils.config import read_config


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def model(self):
        torch.manual_seed(71)
        return BMRGAGeometry(16,2,2,8,read_config('config/archive/mirage_news_alignment.yaml')['geometry'])

    def test_interventions_are_nonmutating_and_base_is_the_actual_fixed_metric(self):
        model=self.model();text,vision=torch.randn(2,16),torch.randn(2,16)
        original={key:value.clone() for key,value in model.state_dict().items()}
        steps,beta,mode=model.steps,model.beta,model.mode
        with torch.inference_mode():
            before=model(text,vision)
            baseline=model(text,vision,intervention='base')
            zero=model(text,vision,solver_steps=0)
            self.assertTrue(torch.equal(baseline['logits'],before['base_logits']))
            self.assertTrue(torch.equal(zero['logits'],baseline['logits']))
            for condition in ('no_preservation','identity_relation','text_to_vision','image_to_text'):
                result=model(text,vision,intervention=condition,return_research_state=True)
                self.assertTrue(torch.isfinite(result['logits']).all())
                self.assertEqual(result['logits'].dtype,torch.float32)
                self.assertEqual(result['research_state']['per_sample']['constraint_violation'].max(),0)
            after=model(text,vision)
        self.assertTrue(torch.equal(before['logits'],after['logits']))
        self.assertEqual((model.steps,model.beta,model.mode),(steps,beta,mode))
        for key,value in model.state_dict().items():self.assertTrue(torch.equal(value,original[key]))
        self.assertNotIn('labels',inspect.signature(model.forward).parameters)

    def test_metric_regularization_changes_only_the_outer_penalty(self):
        original=self.model();matched=copy.deepcopy(original);matched.regularization_space='metric_displacement'
        text,vision=torch.randn(2,16,requires_grad=True),torch.randn(2,16,requires_grad=True)
        left=original(text,vision);right=matched(text,vision)
        self.assertTrue(torch.equal(left['logits'],right['logits']))
        base_t=F.softplus(matched.raw_base_t)+matched.base_offset
        base_v=F.softplus(matched.raw_base_v)+matched.base_offset
        displacement=torch.cat((right['weights_t']-base_t,right['weights_v']-base_v),-1)
        expected=displacement.square().mean()*matched.rel_reg
        self.assertTrue(torch.equal(right['relation_regularizer'],expected))
        (F.cross_entropy(right['logits'],torch.tensor([0,1]))+expected).backward()
        self.assertTrue(torch.isfinite(text.grad).all());self.assertTrue(torch.isfinite(vision.grad).all())

    def test_transitions_use_total_support_and_the_saved_threshold_boundary(self):
        base=np.array([[0.,2.],[0.,2.]]);adapted=np.array([[2.,0.],[2.,0.]])
        true=np.array([0,1]);detail=transition_details(base,adapted,true,.8)
        values=transition_metrics(base,adapted,true,.8)
        self.assertEqual(values['wrong_to_correct_count'],1);self.assertEqual(values['correct_to_wrong_count'],1)
        self.assertEqual(values['wrong_to_correct_pct'],50.)
        self.assertEqual(values['correct_to_wrong_pct'],50.)
        self.assertEqual(values['net_gain_pp'],0.)
        self.assertAlmostEqual(detail['decision_margin_base'][1],2-np.log(4))
        self.assertEqual(detail['true_margin_base'][1],2.)

    def test_whole_split_derangement_is_batch_order_invariant_and_label_free(self):
        original=['a','b','c','d'];reordered=['d','b','a','c']
        left=_derangement(original,42,'test');right=_derangement(reordered,42,'test')
        mapping={name:original[donor] for name,donor in zip(original,left)}
        self.assertEqual(mapping,{name:reordered[donor] for name,donor in zip(reordered,right)})
        self.assertTrue(all(source!=donor for source,donor in mapping.items()))
        self.assertEqual(set(mapping.values()),set(original))
        with self.assertRaises(ValueError):_derangement(['only'],42,'test')

    def test_float64_reference_matches_an_independent_separable_box_solution(self):
        a=np.array([[[2.,0.],[0.,1.]],[[3.,0.],[0.,2.]]])
        base=np.ones((2,2));lower=np.full((2,2),.1);upper=np.full((2,2),1.9)
        problem={'A':a,'c':np.zeros((2,2)),'G':np.zeros((2,0,2)),'h':np.zeros((2,0)),
                 'gamma':np.zeros((2,0)),'base':base,'lower':lower,'upper':upper}
        options={'max_iterations':300,'gradient_tolerance':1e-10,'function_tolerance':1e-14,
                 'stationarity_tolerance':1e-7,'max_line_search_steps':50}
        result=solve_reference(problem,1.,options)
        exact=np.clip(base/(np.square(a).sum(1)+1),lower,upper)
        np.testing.assert_allclose(result['weights'],exact,atol=1e-7,rtol=1e-7)
        self.assertTrue(all(row['converged'] for row in result['records']))

    def test_lowrank_spectrum_diagnostics_match_independent_dense_metrics(self):
        params=read_config('config/archive/mirage_news_alignment.yaml')['geometry']
        for rank in (4,8):
            with self.subTest(rank=rank):
                torch.manual_seed(341+rank)
                model=BMRGAGeometry(8,2,2,rank,params)
                # Nonorthogonal and partly collinear columns rule out treating
                # learned weights themselves as the metric's eigenvalues.
                basis=torch.randn(8,rank);basis[:,1]=basis[:,0]
                weights=torch.stack((torch.zeros(rank),torch.linspace(.1,1.,rank)))
                measured=model._metric_spectrum_diagnostics(basis,weights)
                normalized=F.normalize(basis,dim=0).double()
                dense=(8/rank)*torch.einsum('dr,br,er->bde',normalized,weights.double(),normalized)
                dense=dense+model.eps*torch.eye(8,dtype=torch.float64)
                spectrum=torch.linalg.eigvalsh(dense)
                probabilities=spectrum/spectrum.sum(-1,keepdim=True)
                entropy_rank=(-(probabilities*probabilities.log()).sum(-1)).exp()
                participation=spectrum.sum(-1).square()/spectrum.square().sum(-1)
                torch.testing.assert_close(measured['metric_min_eigenvalue'].double(),spectrum[:,0],atol=2e-6,rtol=1e-4)
                torch.testing.assert_close(measured['metric_entropy_rank'].double(),entropy_rank,atol=1e-4,rtol=1e-4)
                torch.testing.assert_close(measured['metric_participation_rank'].double(),participation,atol=1e-4,rtol=1e-4)
                self.assertEqual(float(measured['metric_lowrank_entropy_rank'][0]),0.)
                self.assertAlmostEqual(float(measured['metric_entropy_rank'][0]),8.,places=5)
                self.assertTrue(all(torch.isfinite(value).all() for value in measured.values()))

    def test_checkpoint_diagnostics_bound_observed_shifts_without_changing_predictions(self):
        for classes in (2,3,4):
            with self.subTest(classes=classes):
                torch.manual_seed(612+classes)
                params=read_config('config/archive/mirage_news_alignment.yaml')['geometry']
                model=BMRGAGeometry(16,classes,2,8,params)
                text,vision=torch.randn(2,16),torch.randn(2,16)
                with torch.inference_mode():
                    ordinary=model(text,vision)
                    result=model(text,vision,return_research_state=True)
                self.assertTrue(torch.equal(ordinary['logits'],result['logits']))
                measured=result['research_state']['per_sample']
                self.assertLessEqual(float(measured['logit_bound_violation'].max()),2e-5)
                certified=measured['argmax_stability_certified']
                self.assertTrue(torch.equal(result['logits'][certified].argmax(-1),result['base_logits'][certified].argmax(-1)))
                for modality in ('t','v'):
                    self.assertTrue(torch.all(measured[f'metric_min_eigenvalue_{modality}']>=model.eps))
                    self.assertTrue(torch.all(measured[f'prototype_min_within_distance_{modality}']>=0))
                    self.assertTrue(torch.all(measured[f'prototype_min_between_distance_{modality}']>=0))
                for key,value in measured.items():
                    self.assertEqual(tuple(value.shape),(2,),key)
                    self.assertTrue(torch.isfinite(value).all(),key)

    def test_zero_trust_box_certifies_unique_argmax_and_reports_prototype_collapse(self):
        model=self.model();model.radius=0.
        model.reliability.update(rho_min=0.,rho_max=0.)
        direction=torch.zeros(16);direction[0]=1.
        with torch.no_grad():
            model.basis_t.copy_(torch.eye(16)[:,:8]);model.basis_v.copy_(model.basis_t)
            for prototypes in (model.prototypes_t,model.prototypes_v):
                prototypes[0].copy_(direction.expand(2,-1));prototypes[1].copy_(-direction.expand(2,-1))
        with torch.inference_mode():
            result=model(direction.expand(2,-1),direction.expand(2,-1),return_research_state=True)
        measured=result['research_state']['per_sample']
        self.assertTrue(measured['argmax_stability_certified'].all())
        self.assertTrue(torch.equal(result['logits'],result['base_logits']))
        self.assertEqual(float(measured['class_logit_bound_0'].max()),0.)
        self.assertEqual(float(measured['class_logit_bound_1'].max()),0.)
        self.assertEqual(float(measured['prototype_min_within_distance_t'].max()),0.)
        self.assertEqual(float(measured['prototype_min_between_distance_t'].min()),2.)

    def test_singleton_prototype_spread_has_an_explicit_zero_pair_count(self):
        model=self.model()
        singletons=torch.stack((torch.eye(16)[0],torch.eye(16)[1])).unsqueeze(1)
        measured=model._prototype_separation_diagnostics(singletons,2)
        self.assertEqual(float(measured['prototype_within_pair_count'].max()),0.)
        self.assertEqual(float(measured['prototype_min_within_distance'].max()),0.)
        self.assertEqual(float(measured['prototype_mean_within_distance'].max()),0.)
        torch.testing.assert_close(measured['prototype_min_between_distance'],torch.full((2,),2.**.5))


if __name__=='__main__':unittest.main(verbosity=2)
