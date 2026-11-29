"""Small label-free protocol witnesses; no epochs or pretrained models."""
from __future__ import annotations

import contextlib
import copy
from dataclasses import FrozenInstanceError
import hashlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.interventions import (MODES,InterventionConfig,split_derangement,
    permutation_identity,make_validation_relation_reference,save_validation_relation_reference,
    load_validation_relation_reference,resolve_intervention,intervention_changes)
from bmrga.engine.matching import (fit_displacement_match,save_displacement_match,
    load_displacement_match,validate_matching_settings)


class InterventionProtocolTests(unittest.TestCase):
    def test_immutable_routes_preserve_direction_and_stopping_policy(self):
        cfg=InterventionConfig('identity_relation')
        with self.assertRaises(FrozenInstanceError):cfg.mode='full'
        self.assertEqual(cfg.geometry_kwargs(),{'intervention':'identity_relation'})
        self.assertEqual(InterventionConfig('text_side_only').geometry_kwargs()['intervention'],'image_to_text')
        self.assertEqual(InterventionConfig('vision_side_only').geometry_kwargs()['intervention'],'text_to_vision')
        self.assertEqual(InterventionConfig('disable_adaptation').geometry_kwargs(),
            {'intervention':'base','solver_steps':0,'adaptive_stopping':False})
        self.assertNotIn('adaptive_stopping',InterventionConfig('full').geometry_kwargs())
        self.assertFalse(InterventionConfig('full',solver_steps=20).geometry_kwargs()['adaptive_stopping'])
        for mode in MODES:
            fields={'permutation_seed':42} if mode=='shuffled_relation' else {}
            item=InterventionConfig(mode,**fields)
            kwargs={'relation_override':(np.eye(2),np.zeros(2))} if mode in ('mean_relation','shuffled_relation') else {}
            if mode=='displacement_matched_preservation':kwargs['matched_scale']=.5
            self.assertIn('intervention',item.geometry_kwargs(**kwargs))

    def test_invalid_modes_seeds_and_unfitted_matching_fail_explicitly(self):
        for fields in ({'mode':'unknown'},{'mode':'full','solver_steps':True},
                       {'mode':'shuffled_relation'},{'mode':'shuffled_relation','permutation_seed':-1},
                       {'mode':'full','permutation_seed':42},{'mode':'full','reference_relation_path':'reference.yaml'},
                       {'mode':'disable_adaptation','solver_steps':10}):
            with self.subTest(fields=fields),self.assertRaises(ValueError):InterventionConfig(**fields)
        with self.assertRaises(ValueError):InterventionConfig('mean_relation').geometry_kwargs()
        with self.assertRaises(ValueError):InterventionConfig('displacement_matched_preservation').geometry_kwargs()
        self.assertEqual(InterventionConfig('displacement_matched_preservation',displacement_scale=.25).geometry_kwargs()['displacement_scale'],.25)

    def test_permutation_is_global_nonself_reproducible_and_order_independent(self):
        original=['d','b','a','c'];reordered=['c','a','d','b']
        left=split_derangement(original,42,'test');right=split_derangement(reordered,42,'test')
        self.assertEqual({name:original[donor] for name,donor in zip(original,left)},
            {name:reordered[donor] for name,donor in zip(reordered,right)})
        self.assertTrue(all(index!=donor for index,donor in enumerate(left)))
        a=permutation_identity(original,left,42,'test');b=permutation_identity(reordered,right,42,'test')
        self.assertEqual(a,b);self.assertFalse(a['labels_used'])
        with self.assertRaises(ValueError):split_derangement(['only'],42,'test')
        with self.assertRaises(ValueError):split_derangement(['repeat','repeat'],42,'test')
        with self.assertRaises(ValueError):permutation_identity(original,list(range(4)),42,'test')

    def test_validation_mean_is_sample_weighted_and_bound_to_one_checkpoint(self):
        relations=np.stack([np.eye(2)*value for value in (1.,2.,9.)])
        biases=np.array([[.1,.2],[.3,.4],[.5,.6]])
        fingerprint={'samples':3,'sha256':'a'*64}
        reference=make_validation_relation_reference(relations,biases,['c','a','b'],
            checkpoint_sha256='b'*64,validation_fingerprint=fingerprint)
        np.testing.assert_allclose(reference['mean_relation'],np.eye(2)*4.)
        np.testing.assert_allclose(reference['mean_bias'],biases.mean(0),rtol=1e-6)
        self.assertFalse(reference['fit_labels_used'])
        reordered=make_validation_relation_reference(relations[[1,2,0]],biases[[1,2,0]],['a','b','c'],
            checkpoint_sha256='b'*64,validation_fingerprint=fingerprint)
        self.assertEqual(reference,reordered)
        with tempfile.TemporaryDirectory(prefix='.relation-reference-',dir=ROOT/'outputs') as temporary:
            path=Path(temporary)/'reference.yaml';save_validation_relation_reference(path,reference)
            loaded,payload=load_validation_relation_reference(path,checkpoint_sha256='b'*64,validation_fingerprint=fingerprint)
            np.testing.assert_allclose(loaded[0],np.eye(2)*4.)
            cfg=InterventionConfig('mean_relation',reference_relation_path=str(path))
            kwargs,identity=resolve_intervention(cfg,checkpoint_sha256='b'*64,validation_fingerprint=fingerprint)
            self.assertEqual(kwargs['intervention'],'override_relation')
            self.assertEqual(identity['relation_reference_sha256'],payload['definition_sha256'])
            with self.assertRaises(ValueError):load_validation_relation_reference(path,checkpoint_sha256='c'*64)
            with self.assertRaises(FileExistsError):save_validation_relation_reference(path,reference)
            path.write_bytes(path.read_bytes().replace(b'fit_labels_used: false',b'fit_labels_used: true'))
            with self.assertRaises(ValueError):load_validation_relation_reference(path)
        for split in ('train','test'):
            with self.subTest(split=split),self.assertRaises(ValueError):
                make_validation_relation_reference(relations,biases,['a','b','c'],checkpoint_sha256='b'*64,
                    validation_fingerprint=fingerprint,split=split)

    def test_actual_logit_changes_do_not_artificially_require_prediction_flips(self):
        original={'logits':np.array([[-1.,1.],[1.,-1.]]),'weights_t':np.ones((2,2)),
            'weights_v':np.ones((2,2)),'research_state':{'relation':np.tile(np.array([[1.,.2],[.1,1.]]),(2,1,1)),
                'bias':np.full((2,2),.1)}}
        changed=copy.deepcopy(original);changed['logits']+=.1
        changed['research_state']['relation']=np.tile(np.eye(2),(2,1,1))
        changed['research_state']['bias']*=0;changed['weights_v']+=.2
        details=intervention_changes(original,changed,.7)
        self.assertTrue(np.all(details['delta_R']>0));self.assertTrue(np.all(details['delta_b']>0))
        self.assertTrue(np.all(details['delta_logits']>0));self.assertFalse(details['changed_predictions'].any())
        self.assertTrue(np.all(details['delta_weights_t']==0));self.assertTrue(np.all(details['delta_weights_v']>0))
        identity=intervention_changes(original,original,.7)
        self.assertTrue(all(not value.any() for value in identity.values()))

    def test_entrypoints_keep_the_single_yaml_family_dispatch(self):
        # No suite is executed: only the public argument routing is inspected.
        for script,family in (('evaluate_interventions.py','interventions'),('evaluate_solver.py','solver')):
            with patch('bmrga.experiments.benchmark.run_research_family',create=True) as execute,\
                 patch.object(sys,'argv',[script,'config/archive/mirage_news_alignment.yaml']):
                runpy.run_path(str(ROOT/'scripts'/script),run_name='__main__')
                execute.assert_called_once_with('config/archive/mirage_news_alignment.yaml',family)
            with patch.object(sys,'argv',[script]),self.assertRaises(SystemExit):
                runpy.run_path(str(ROOT/'scripts'/script),run_name='__main__')


class DisplacementMatchingTests(unittest.TestCase):
    def settings(self):
        return {'grid':[0.,1.,2.],'objective':'absolute','tie_break':'smallest_scale',
            'tie_tolerance':0.,'epsilon':1e-12,'max_relative_mismatch':.1,
            'displacement_definition':'mean_absolute_weight'}

    def bindings(self,purpose='gating'):
        return {'dataset':'fixture','data_protocol':'fixture_protocol','seed':42,
            'reference_checkpoint_sha256':'a'*64,'candidate_state_sha256':'b'*64,
            'validation_fingerprint':{'samples':2,'sha256':'c'*64},'purpose':purpose,'epoch':1}

    def observations(self,value):
        return [{'id':name,'split':'validation','group_pair_sha256':hashlib.sha256(name.encode()).hexdigest(),
                 'text_displacement':value,'vision_displacement':value,'target':index%2}
                for index,name in enumerate(('a','b'))]

    def fit(self,reference,callback,settings=None,bindings=None):
        with contextlib.redirect_stderr(io.StringIO()):
            return fit_displacement_match(reference,callback,settings or self.settings(),bindings or self.bindings())

    def test_matching_uses_every_actual_nonlinear_candidate_without_labels(self):
        calls=[]
        def evaluate(scale):
            calls.append(scale);return self.observations(.15*scale**2)
        result=self.fit(self.observations(.6),evaluate)
        self.assertEqual(calls,[0.,1.,2.]);self.assertEqual(result['selected_scale'],2.)
        self.assertEqual(result['relative_mismatch'],0.);self.assertEqual(result['status'],'matched')
        self.assertTrue(result['requires_validation_reselection']);self.assertFalse(result['fit_labels_used'])
        labels=self.observations(.6)
        for row in labels:row['target']=99
        self.assertEqual(result,self.fit(labels,lambda scale:self.observations(.15*scale**2)))

    def test_tie_rule_and_zero_target_are_explicit(self):
        settings=self.settings();settings.update(grid=[.25,1.5],max_relative_mismatch=None)
        small=self.fit(self.observations(1.),lambda _:self.observations(.8),settings)
        settings['tie_break']='closest_to_one'
        close=self.fit(self.observations(1.),lambda _:self.observations(.8),settings)
        self.assertEqual(small['selected_scale'],.25);self.assertEqual(close['selected_scale'],1.5)
        zero=self.fit(self.observations(0.),lambda scale:self.observations(scale))
        self.assertEqual(zero['selected_scale'],0.);self.assertEqual(zero['relative_mismatch'],0.)

    def test_validation_membership_and_fixed_checkpoint_identity_are_enforced(self):
        rows=self.observations(.3)
        with self.assertRaises(ValueError):fit_displacement_match(rows,lambda _:rows,self.settings(),self.bindings(),split='test')
        wrong=self.observations(.3);wrong[0]['split']='test'
        with self.assertRaises(ValueError):self.fit(wrong,lambda _:rows)
        wrong=self.observations(.3);wrong[0]['group_pair_sha256']='d'*64
        with self.assertRaises(ValueError):self.fit(rows,lambda _:wrong)
        with self.assertRaises(ValueError):self.fit(rows,lambda _:rows,bindings=self.bindings('preservation'))
        preservation=self.bindings('preservation');preservation['candidate_checkpoint_sha256']='a'*64
        matched=self.fit(rows,lambda _:rows,bindings=preservation)
        self.assertFalse(matched['requires_validation_reselection'])

    def test_failed_tolerance_and_saved_fit_tampering_are_not_silently_accepted(self):
        failed=self.fit(self.observations(10.),lambda _:self.observations(1.))
        self.assertEqual(failed['status'],'outside_tolerance')
        with tempfile.TemporaryDirectory(prefix='.displacement-fit-',dir=ROOT/'outputs') as temporary:
            path=Path(temporary)/'fit.yaml';save_displacement_match(path,failed)
            with self.assertRaisesRegex(ValueError,'mismatch'):load_displacement_match(path)
            loaded=load_displacement_match(path,require_matched=False)
            self.assertEqual(loaded,failed)
            with self.assertRaises(FileExistsError):save_displacement_match(path,failed)
            with self.assertRaises(ValueError):load_displacement_match(path,bindings=self.bindings()|{'seed':7},require_matched=False)
            path.write_bytes(path.read_bytes().replace(b'selected_scale: 0.0',b'selected_scale: 99.0'))
            with self.assertRaises(ValueError):load_displacement_match(path,require_matched=False)

    def test_invalid_matching_settings_and_input_displacements_fail(self):
        for key,value in [('grid',[0.,0.]),('epsilon',0.),('tie_tolerance',-.1),
                          ('objective','test_accuracy'),('max_relative_mismatch',-.1),('displacement_definition','features')]:
            settings=self.settings();settings[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_matching_settings(settings)
        rows=self.observations(.2);rows[0]['vision_displacement']=-1.
        with self.assertRaises(ValueError):self.fit(rows,lambda _:rows)


if __name__=='__main__':unittest.main(verbosity=2)
