"""Configuration and scientific-override checks, without models or data access."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config,validate_geometry_settings,validate_training_settings,reliability_settings
from bmrga.experiments.suite import create_plan,load_plan,variants


class ReliabilityConfigTests(unittest.TestCase):
    def test_archived_alignment_settings_share_the_revised_protocol_and_symmetric_archive_is_explicit(self):
        configs=[read_config('config/archive/'+name+'_alignment.yaml') for name in ('mirage_news','mm_health')]
        self.assertEqual(configs[0]['geometry'],configs[1]['geometry'])
        for cfg in configs:
            self.assertTrue(cfg['geometry']['reliability']['enabled'])
            self.assertEqual(cfg['geometry']['preservation_mode'],'anchor_drift')
            self.assertFalse(cfg['geometry']['adaptive_inference']['enabled'])
            self.assertEqual(cfg['training']['auxiliary_losses'],{'eta_base':0.,'eta_modality':0.})
            self.assertIsNone(cfg['data']['max_samples_per_split'])
            exp=cfg['experiments']
            self.assertEqual(sum(len(exp['seeds']) if name in exp['multiseed_variants'] else 1 for name in exp['variants']),41)
            scientific=exp['scientific'];mapping=scientific['sensitivity_mapping']
            self.assertEqual(mapping['trust_radius'],'geometry.reliability.rho_max')
            self.assertEqual(mapping['margin_tolerance'],'geometry.drift_budget_fraction')
            self.assertEqual(mapping['preservation_strength']['geometry.reliability.preservation_gamma'],2)
            from bmrga.experiments.scientific import sensitivity_choices
            self.assertTrue(sensitivity_choices(cfg,scientific))
        for name in ('mirage_news','mm_health'):
            original=read_config('config/archive/'+name+'_symmetric.yaml')
            self.assertNotIn('reliability',original['geometry'])
            self.assertFalse(reliability_settings(original['geometry'])['enabled'])
            self.assertEqual(original['geometry']['qp_step_size'],.012)

    def test_reliability_ranges_and_boolean_switches_are_strict(self):
        params=read_config('config/archive/mirage_news_alignment.yaml')['geometry']
        for key,value in [('enabled',1),('asymmetric_trust_regions','yes'),('lambda_min',0.),
                          ('rho_min',-.1),('rho_max',.01),('omega_min',1.1),
                          ('temperature_text',0.),('eps',float('nan')),('eps',1.),('proximal_alpha',-.1)]:
            invalid=copy.deepcopy(params);invalid['reliability'][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate_geometry_settings(invalid)
        invalid=copy.deepcopy(params);invalid['reliability']['typo']=1
        with self.assertRaises(ValueError):validate_geometry_settings(invalid)

    def test_revised_strong_convexity_and_safe_step_policy_are_required(self):
        params=read_config('config/archive/mirage_news_alignment.yaml')['geometry']
        for key,value in [('proximal_strength',0.),('qp_step_policy','fixed'),
                          ('drift_budget_fraction',.5),('preservation_mode','unknown'),
                          ('relation_mode','classifier'),('gate_output_init_std',-.1)]:
            invalid=copy.deepcopy(params);invalid[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_geometry_settings(invalid)
        legacy=read_config('config/archive/mirage_news_symmetric.yaml')['geometry']
        legacy.update(proximal_strength=0.,qp_step_policy='fixed')
        validate_geometry_settings(legacy)

    def test_adaptive_settings_require_explicit_positive_limits(self):
        params=read_config('config/archive/mirage_news_alignment.yaml')['geometry']
        for key,value in [('enabled',1),('max_steps',0),('max_steps',True),('tolerance',0.),('tolerance',float('inf'))]:
            invalid=copy.deepcopy(params);invalid['adaptive_inference'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_geometry_settings(invalid)

    def test_auxiliary_schema_rejects_missing_branches_and_invalid_coefficients(self):
        cfg=read_config('config/archive/mirage_news_alignment.yaml')
        for settings in ({'eta_base':-.1,'eta_modality':0.},{'eta_base':0.,'eta_modality':True},
                         {'eta_base':0.,'eta_modality':float('nan')},{'eta_base':.1}):
            invalid=copy.deepcopy(cfg);invalid['training']['auxiliary_losses']=settings
            with self.subTest(settings=settings),self.assertRaises(ValueError):validate_training_settings(invalid)
        cfg['training']['auxiliary_losses']['eta_modality']=.1
        for mode in ('text_only','image_only','concat_mlp','cross_attention'):
            invalid=copy.deepcopy(cfg);invalid['model']['fusion_mode']=mode
            with self.subTest(mode=mode),self.assertRaises(ValueError):validate_training_settings(invalid)

    def test_nested_scientific_controls_are_sealed_without_permitting_training_budget_changes(self):
        cfg=read_config('config/archive/mirage_news_alignment.yaml')
        definitions={'full':{},'control':{'geometry.reliability.asymmetric_trust_regions':False,
            'training.auxiliary_losses.eta_base':.1}}
        with tempfile.TemporaryDirectory(prefix='.reliability-plan-',dir=ROOT/'outputs') as temporary:
            destination=Path(temporary)/'suite'
            create_plan('config/archive/mirage_news_alignment.yaml',destination,preset='custom',seeds=[42],custom_variants=definitions)
            _,plan=load_plan(destination)
            control=read_config(str(destination/plan['runs'][1]['config']))
            self.assertFalse(control['geometry']['reliability']['asymmetric_trust_regions'])
            self.assertEqual(control['training']['auxiliary_losses']['eta_base'],.1)
            self.assertEqual(control['data'],cfg['data'])
            self.assertEqual(control['training']['epochs'],cfg['training']['epochs'])
        with self.assertRaises(ValueError):
            variants(cfg,'custom',custom_variants={'full':{},'invalid':{'training.epochs':1}})


if __name__=='__main__':unittest.main(verbosity=2)
