"""Tiny registration, capacity and seed-effect checks; no epochs or downloads."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
from pathlib import Path
import random
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.protocol import (capacity_match, scientific_contract,
    validate_protocol_settings, lock_protocol)
from bmrga.experiments.seed_statistics import seed_contrasts
from bmrga.utils.config import read_config


class ScientificProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.scientific-protocol-', dir=ROOT/'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cfg = read_config('config/archive/mirage_news_alignment.yaml')

    def settings(self):
        return {'initial_seeds':[7,13,42,44,46],
            'confirmatory_seeds':[101,211,307,401,503],
            'primary_controls':['static','conditional_gating'],
            'test_exposure':{'prior_test_exposure':True,
                'description':'Historical OOD scores informed development; no independent set supplied.'},
            'independent_confirmatory_set':{'available':False,'manifest':None,'sha256':None}}

    def rows(self, gaps):
        return [{'dataset':'mm_health','data_protocol':'clean_exact_pairs_v1',
            'variant':variant,'seed':seed,'split':'test','macro_f1':score}
            for seed,full,gap in gaps for variant,score in (('full',full),('static',full-gap))]

    def statistics(self):
        return {'enabled':True,'reference':'full','scopes':['test'],'metrics':['macro_f1'],
                'confidence':.95,'primary_controls':['static']}

    def test_default_binary_capacity_measures_the_actual_nearest_head(self):
        with contextlib.redirect_stdout(io.StringIO()):value=capacity_match(self.cfg)
        self.assertEqual(value['target_head_parameters'],82378)
        self.assertEqual(value['matched_hidden_dim'],160)
        self.assertEqual(value['matched_head_parameters'],82402)
        self.assertEqual(value['absolute_parameter_mismatch'],24)
        self.assertAlmostEqual(value['relative_parameter_mismatch'],24/82378)
        self.assertEqual(value['projected_dim'],256)
        self.assertEqual(value['head_definition'],'excludes_shared_projections_and_pretrained_encoders')

    def test_capacity_recomputes_after_geometric_dimension_and_class_changes(self):
        for classes,rank,prototypes in ((2,8,2),(3,8,3),(4,16,2)):
            cfg=copy.deepcopy(self.cfg)
            cfg['model'].update(embed_dim=16,num_classes=classes,metric_rank=rank,subprototypes_per_class=prototypes)
            with self.subTest(classes=classes,rank=rank),contextlib.redirect_stdout(io.StringIO()):
                result=capacity_match(cfg)
                h=result['matched_hidden_dim'];slope=2*16+classes+1;target=result['target_head_parameters']
                self.assertEqual(result['matched_head_parameters'],slope*h+classes)
                for candidate in (max(1,h-1),h+1):
                    self.assertLessEqual(result['absolute_parameter_mismatch'],abs(slope*candidate+classes-target))
                self.assertEqual(result['classes'],classes)
                self.assertEqual(result['projected_dim'],16)

    def test_capacity_sizing_preserves_rng_and_never_initializes_encoders(self):
        import torch
        from unittest.mock import patch
        before=torch.get_rng_state().clone();python_before=random.getstate()
        with patch('bmrga.models.encoders.DualEncoders',side_effect=AssertionError('No encoders during planning')), \
                contextlib.redirect_stdout(io.StringIO()):
            capacity_match(self.cfg)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(python_before,random.getstate())

    def test_contract_allows_seed_head_geometry_factors_but_locks_shared_budget(self):
        base=scientific_contract(self.cfg)
        controlled=copy.deepcopy(self.cfg)
        controlled['project'].update(seed=7,run_name='another',output_dir='outputs/another')
        controlled['model'].update(geometry_mode='static',fusion_mode='concat_mlp',fusion_hidden_dim=160)
        controlled['geometry']['trust_radius']=.8
        controlled['training']['auxiliary_losses']={'eta_base':.1,'eta_modality':0.}
        self.assertEqual(base,scientific_contract(controlled))
        controlled['training']['epochs']+=1
        self.assertNotEqual(base,scientific_contract(controlled))

    def test_contract_distinguishes_real_encoder_regimes_and_revisions(self):
        base=scientific_contract(self.cfg)
        frozen=copy.deepcopy(self.cfg);frozen['model'].update(freeze_text=True,freeze_vision=True)
        self.assertEqual(scientific_contract(frozen)['encoder_regime'],'frozen')
        self.assertNotEqual(base,scientific_contract(frozen))
        alternative=copy.deepcopy(self.cfg);alternative['project']['encoder_regime']='alternative'
        alternative['model'].update(text_id='microsoft/deberta-v3-small',text_revision='a'*40)
        self.assertNotEqual(base,scientific_contract(alternative))
        invalid=copy.deepcopy(self.cfg);invalid['model']['freeze_text']=True
        with self.assertRaises(ValueError):scientific_contract(invalid)

    def test_seed_registration_is_explicit_disjoint_and_not_independent_data(self):
        settings=self.settings();before=copy.deepcopy(settings)
        self.assertEqual(validate_protocol_settings(settings),before)
        with contextlib.redirect_stdout(io.StringIO()):
            record=lock_protocol(self.root/'protocol.yaml',self.cfg,settings)
        self.assertEqual(record['status'],'registered_unbound_data')
        self.assertFalse(record['claim_scope']['additional_seeds_prove_test_independence'])
        self.assertFalse(record['claim_scope']['independent_set_membership_audit_verified'])
        self.assertEqual(settings,before)

    def test_duplicate_overlapping_or_unregistered_initial_seeds_fail(self):
        cases=[('initial_seeds',[7,13,42,44,44]),('initial_seeds',[13,7,42,44,46]),
            ('confirmatory_seeds',[7,211,307,401,503]),('confirmatory_seeds',[101,211,307,401,401]),
            ('confirmatory_seeds',[101,211]),('confirmatory_seeds',[101,211,307,401,True])]
        for field,value in cases:
            settings=self.settings();settings[field]=value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):validate_protocol_settings(settings)

    def test_primary_family_and_exposure_are_mandatory_and_cannot_be_implicit(self):
        for field,value in [('primary_controls',['full']),('primary_controls',['static','static']),
                            ('test_exposure',{'prior_test_exposure':True,'description':''}),
                            ('test_exposure',{'prior_test_exposure':'yes','description':'Observed.'})]:
            settings=self.settings();settings[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):validate_protocol_settings(settings)
        settings=self.settings();settings['primary_controls']=['not_registered']
        with self.assertRaises(ValueError):lock_protocol(self.root/'bad.yaml',self.cfg,settings)
        self.assertFalse((self.root/'bad.yaml').exists())

    def test_unavailable_independent_set_never_accepts_a_fake_manifest_claim(self):
        settings=self.settings();settings['independent_confirmatory_set']['sha256']='a'*64
        with self.assertRaises(ValueError):validate_protocol_settings(settings)
        settings=self.settings();settings['independent_confirmatory_set']={'available':True,'manifest':None,'sha256':'a'*64}
        with self.assertRaises(ValueError):validate_protocol_settings(settings)

    def test_available_independent_manifest_is_byte_locked_without_claiming_a_leakage_audit(self):
        manifest=self.root/'independent.jsonl';manifest.write_text('{"id":"independent-1"}\n',encoding='utf8')
        settings=self.settings();settings['independent_confirmatory_set']={
            'available':True,'manifest':str(manifest),'sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}
        with contextlib.redirect_stdout(io.StringIO()):record=lock_protocol(self.root/'protocol.yaml',self.cfg,settings)
        self.assertTrue(record['claim_scope']['independent_set_available'])
        self.assertFalse(record['claim_scope']['fingerprints_are_semantic_leakage_audit'])
        original=(self.root/'protocol.yaml').read_bytes();manifest.write_bytes(manifest.read_bytes()+b'\n')
        with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(ValueError):
            lock_protocol(self.root/'protocol.yaml',self.cfg,settings)
        self.assertEqual((self.root/'protocol.yaml').read_bytes(),original)

    def test_registration_reuse_is_deterministic_and_rejects_changed_or_tampered_evidence(self):
        path=self.root/'protocol.yaml';settings=self.settings()
        with contextlib.redirect_stdout(io.StringIO()):
            record=lock_protocol(path,self.cfg,settings);before=path.read_bytes()
            self.assertEqual(lock_protocol(path,self.cfg,settings),record)
        self.assertEqual(path.read_bytes(),before)
        changed=copy.deepcopy(self.cfg);changed['training']['threshold']['num_steps']+=1
        with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(FileExistsError):lock_protocol(path,changed,settings)
        tampered=yaml.safe_load(before);tampered['settings']['confirmatory_seeds'][0]=599
        path.write_text(yaml.safe_dump(tampered),encoding='utf8')
        with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(ValueError):lock_protocol(path,self.cfg,settings)

    def test_fingerprint_scope_is_explicit_and_cannot_upgrade_an_existing_registration(self):
        settings=self.settings();partial={'train':{'records':4,'sha256':'a'*64}}
        with contextlib.redirect_stdout(io.StringIO()):
            registration=lock_protocol(self.root/'registration.yaml',self.cfg,settings)
            record=lock_protocol(self.root/'partial.yaml',self.cfg,settings,partial)
        self.assertEqual(record['status'],'registered_partial_data_binding')
        complete={name:{'samples':2,'sha256':'b'*64} for name in self.cfg['data']['required_splits']}
        with contextlib.redirect_stdout(io.StringIO()):
            bound=lock_protocol(self.root/'data_lock.yaml',self.cfg,settings,complete)
        self.assertEqual(bound['status'],'registered_data_locked')
        with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(FileExistsError):
            lock_protocol(self.root/'registration.yaml',self.cfg,settings,complete)
        self.assertIsNone(registration['manifest_fingerprints'])
        with self.assertRaises(ValueError):lock_protocol(self.root/'bad_split.yaml',self.cfg,settings,{'invented':partial['train']})

    def test_active_protocol_lock_cannot_be_silently_overwritten(self):
        path=self.root/'protocol.yaml';lock=path.with_name(path.name+'.lock')
        lock.write_text('{"pid":999999,"purpose":"synthetic lock test"}',encoding='utf8')
        with self.assertRaises(FileExistsError):lock_protocol(path,self.cfg,self.settings())
        self.assertFalse(path.exists())
        self.assertTrue(lock.is_file())

    def test_effect_size_uses_paired_training_seed_differences(self):
        rows=self.rows([(7,.75,.125),(13,.875,.25),(42,1.,.375)])
        values=seed_contrasts(rows,self.statistics())
        self.assertEqual(len(values),1);result=values[0]
        self.assertEqual(result['paired_seeds'],3)
        self.assertEqual(result['delta_reference_minus_control'],.25)
        self.assertEqual(result['delta_sample_sd'],.125)
        self.assertEqual(result['effect_size_dz'],2.)
        self.assertIsNotNone(result['p_paired_t'])

    def test_zero_variance_and_single_seed_effect_sizes_stay_unavailable(self):
        zero=seed_contrasts(self.rows([(7,.75,.125),(13,.875,.125)]),self.statistics())[0]
        self.assertIsNone(zero['effect_size_dz']);self.assertIsNone(zero['p_paired_t'])
        self.assertIn('zero_variance',zero['status'])
        one=seed_contrasts(self.rows([(7,.75,.125)]),self.statistics())[0]
        self.assertIsNone(one['effect_size_dz']);self.assertIsNone(one['p_paired_t'])
        self.assertIsNone(one['ci_lower'])


if __name__=='__main__':unittest.main(verbosity=2)
