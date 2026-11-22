"""Data-free planning checks; no pretrained model, dataset scan or training."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.experiments import scientific
from bmrga.experiments.suite import stamp_scientific_run


class ScientificOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=yaml.safe_load((ROOT/'config/mirage_news.yaml').read_text(encoding='utf8'))
        self.settings=self.cfg['experiments']['scientific']
        self.variants=self.cfg['experiments']['variants']
        self.capacity={'matched_hidden_dim':160,'target_head_parameters':82378}
        self.temporary=TemporaryDirectory(prefix='.scientific-orchestration-',dir=ROOT/'outputs')
        self.root=Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.settings['root_dir']=str(self.root)
        self.settings['design_file']=str(self.root/'scientific_design.yaml')
        for key in ('registration_file','training_data_lock_file','test_data_lock_file','data_lock_file'):
            self.settings[key]=str(self.root/'locks'/'{regime}'/(key+'.yaml'))

    def test_context_uses_actual_capacity_not_stale_yaml_width(self):
        with patch.object(scientific,'read_config',return_value=copy.deepcopy(self.cfg)), \
                patch.object(scientific,'capacity_match',return_value={**self.capacity,'matched_hidden_dim':177}):
            _,_,variants,_=scientific._context('ignored.yaml')
        self.assertEqual(variants['capacity_matched_mlp']['model.fusion_hidden_dim'],177)
        self.assertEqual(self.variants['capacity_matched_mlp']['model.fusion_hidden_dim'],160)

    def test_all_ten_families_and_twenty_five_independent_architectures_registered(self):
        self.assertEqual(set(self.settings['families']),set(scientific.FAMILIES))
        self.assertEqual(len(self.variants),25)
        self.assertEqual(len(self.settings['protocol']['primary_controls']),8)
        self.assertNotEqual(self.variants['concat_mlp'],self.variants['capacity_matched_mlp'])

    def test_three_regimes_have_separate_protocols_and_frozen_verification(self):
        signatures=[]
        for regime in ('fine_tuned','frozen','alternative'):
            base=scientific._base(self.cfg,self.settings,regime)
            signatures.append(scientific.scientific_contract(base))
            self.assertTrue(base['training']['verify_frozen_encoders'])
            self.assertEqual(base['model']['embed_dim'],256)
            self.assertEqual(base['project']['encoder_regime'],regime)
            self.assertNotIn('experiments',base)
            self.assertFalse(base['evaluation']['research']['solver']['enabled'])
        self.assertNotEqual(signatures[0],signatures[1])
        self.assertNotEqual(signatures[0],signatures[2])

    def test_same_seed_gating_reference_and_cohort_are_stamped(self):
        base=scientific._base(self.cfg,self.settings,'alternative')
        base['geometry']['calibrate_displacement']=True
        stamp_scientific_run(base,self.root/'alternative'/'main','displacement_matched_gating',211)
        self.assertEqual(base['project']['seed_cohort'],'confirmatory')
        self.assertEqual(base['project']['variant'],'displacement_matched_gating')
        self.assertTrue(base['training']['displacement_matching']['enabled'])
        self.assertEqual(Path(base['training']['displacement_matching']['reference_run']),
            self.root/'alternative'/'main'/'runs'/'full__seed_211')

    def test_legacy_run_bytes_are_not_stamped(self):
        cfg=copy.deepcopy(self.cfg);before=copy.deepcopy(cfg)
        stamp_scientific_run(cfg,self.root,'full',101)
        self.assertEqual(cfg,before)

    def test_confirmatory_appends_registered_seeds_and_retains_checkpoints(self):
        value=scientific._suite_settings('base.yaml',self.cfg,self.settings,self.variants,'confirmatory','fine_tuned')
        self.assertEqual(value['seeds'],[7,13,42,44,46,101,211,307,401,503])
        self.assertFalse(value['cleanup_checkpoints'])
        self.assertEqual(value['variants'],self.variants)
        self.assertEqual(set(value['multiseed_variants']),{'full',*self.settings['protocol']['primary_controls']})
        self.assertEqual(sum(map(len,value['variant_seeds'].values())),170)

    def test_real_catalog_appends_only_registered_contrasts_and_preserves_base_bytes(self):
        from bmrga.experiments.suite import load_plan
        self.settings['action']='plan'
        main=scientific._training_family('unused.yaml',self.cfg,self.settings,self.variants,'main')
        root,plan=load_plan(main['suite_dir'])
        self.assertEqual(len(plan['runs']),125)
        original=(root/'plan.json').read_bytes()
        original_configs={row['config']:(root/row['config']).read_bytes() for row in plan['runs']}
        extra=scientific._training_family('unused.yaml',self.cfg,self.settings,self.variants,'confirmatory')
        _,expanded=load_plan(root)
        self.assertEqual(len(expanded['runs']),170)
        self.assertEqual(len(extra['runs']),45)
        self.assertEqual((root/'plan.json').read_bytes(),original)
        self.assertTrue(all((root/key).read_bytes()==value for key,value in original_configs.items()))
        again=scientific._training_family('unused.yaml',self.cfg,self.settings,self.variants,'main')
        self.assertEqual(len(again['runs']),125)
        self.assertEqual(len(load_plan(root)[1]['runs']),170)
        for family in ('frozen','alternative','sensitivity'):
            result=scientific._training_family('unused.yaml',self.cfg,self.settings,self.variants,family) if family!='sensitivity' else scientific._sensitivity_family(self.cfg,self.settings,self.variants)
            _,catalog=load_plan(result['suite_dir'])
            self.assertTrue(catalog['runs'])
            if family=='sensitivity':self.assertTrue(all(row['variant']!='full' for row in catalog['runs']))

    def test_all_required_sensitivity_factors_map_to_active_settings(self):
        self.assertEqual(len(self.settings['sensitivity_grid']),11)
        self.assertEqual(self.settings['sensitivity_mapping']['margin_tolerance'],'geometry.drift_budget_fraction')
        self.assertEqual(self.settings['sensitivity_grid']['reliability_strength'],[0.,.25,.5,1.])
        base=scientific._base(self.cfg,self.settings,'fine_tuned')
        choices=scientific.sensitivity_choices(base,self.settings)
        self.assertEqual(sum(name=='full' for name,_ in choices),1)
        self.assertEqual(len({scientific._digest(overrides) for _,overrides in choices}),len(choices))
        zero=dict(choices)['preservation_strength_0p0']
        self.assertEqual(zero['geometry.preservation_strength'],0.)
        self.assertEqual(zero['geometry.reliability.beta_min'],0.)
        self.assertEqual(zero['geometry.reliability.preservation_gamma'],0.)

    def test_post_family_cannot_train_when_plan_or_checkpoint_missing(self):
        with patch('bmrga.engine.runner.evaluate') as evaluate:
            result=scientific._post_family(self.cfg,self.settings,'interventions')
        self.assertEqual(result['status'],'blocked_missing_plan')
        evaluate.assert_not_called()

    def test_post_plan_routes_only_its_own_stage_without_mutating_training_config(self):
        suite=self.root/'fine_tuned'/'main';suite.mkdir(parents=True)
        (suite/'plan.json').write_text('{}',encoding='utf8')
        entry={'id':'full__seed_42','variant':'full','seed':42,'config':'configs/full.yaml',
            'run_dir':str(suite/'runs'/'full__seed_42')}
        original=scientific._base(self.cfg,self.settings,'fine_tuned')
        self.settings['action']='dry_run'
        with patch.object(scientific,'load_plan',return_value=(suite,{'runs':[entry]})), \
                patch.object(scientific,'read_config',return_value=copy.deepcopy(original)):
            result=scientific._post_family(self.cfg,self.settings,'solver')
        self.assertEqual(result['runs'][0]['status'],'blocked_missing_checkpoint')
        generated=yaml.safe_load(Path(result['runs'][0]['config']).read_text(encoding='utf8'))
        research=generated['evaluation']['research']
        self.assertTrue(research['solver']['enabled'])
        self.assertFalse(research['mechanism']['enabled'])
        self.assertFalse(research['robustness']['enabled'])
        self.assertEqual(research['solver']['steps'],[0,5,10,20,30,50,100])
        self.assertFalse(original['evaluation']['research']['solver']['enabled'])

    def test_immutable_base_refuses_changed_definition(self):
        path=self.root/'base.yaml'
        scientific._immutable_yaml(path,{'seed':42})
        scientific._immutable_yaml(path,{'seed':42})
        with self.assertRaises(FileExistsError):scientific._immutable_yaml(path,{'seed':101})
        self.assertEqual(yaml.safe_load(path.read_text(encoding='utf8')),{'seed':42})

    def test_family_progress_records_explicit_missingness_and_detects_tampering(self):
        manifest=scientific._manifest(self.cfg,self.settings,{'interventions':{'status':'blocked_missing_checkpoint','runs':[]}})
        self.assertEqual(manifest['families']['main']['status'],'unexecuted')
        self.assertFalse(manifest['additional_seeds_are_independent_data'])
        path=self.root/'scientific_family_manifest.yaml'
        changed=yaml.safe_load(path.read_text(encoding='utf8'));changed['dataset']='invented'
        path.write_text(yaml.safe_dump(changed),encoding='utf8')
        with self.assertRaises(ValueError):scientific._manifest(self.cfg,self.settings,{})

    def test_validation_is_data_free_and_does_not_write_progress(self):
        self.settings['action']='validate'
        with patch.object(scientific,'_context',return_value=(self.cfg,self.settings,self.variants,self.capacity)):
            result=scientific.run_family('ignored.yaml','main')
        self.assertEqual(result['status'],'validated')
        self.assertFalse((self.root/'scientific_family_manifest.yaml').exists())

    def test_family_failures_are_recorded_without_hiding_the_exception(self):
        self.settings['action']='execute'
        with patch.object(scientific,'_context',return_value=(self.cfg,self.settings,self.variants,self.capacity)), \
                patch.object(scientific,'_training_family',side_effect=RuntimeError('measured failure')):
            with self.assertRaisesRegex(RuntimeError,'measured failure'):scientific.run_family('unused.yaml','main')
        manifest=yaml.safe_load((self.root/'scientific_family_manifest.yaml').read_text(encoding='utf8'))
        self.assertEqual(manifest['families']['main']['status'],'failed')
        self.assertIn('measured failure',manifest['families']['main']['error'])

    def test_reusing_post_results_checks_live_inputs_before_reporting_complete(self):
        self.settings['action']='execute'
        suite=self.root/'fine_tuned'/'main';suite.mkdir(parents=True)
        (suite/'plan.json').write_text('{}',encoding='utf8')
        run=suite/'runs'/'full__seed_42';run.mkdir(parents=True)
        (run/'best.pt').write_bytes(b'sealed test checkpoint')
        spec=self.settings['families']['solver'];destination=run/spec['evaluation_subdir'];destination.mkdir()
        original=scientific._base(self.cfg,self.settings,'fine_tuned')
        candidate=copy.deepcopy(original);candidate['evaluation']['output_subdir']=spec['evaluation_subdir']
        research=copy.deepcopy(self.cfg['experiments']['research'])
        for stage in ('mechanism','solver','robustness'):research[stage]['enabled']=stage=='solver'
        research['reporting']=copy.deepcopy(self.settings['reporting']);research['robustness']['reference_suite']=str(suite)
        candidate['evaluation']['research']=research
        (destination/'evaluation_config.yaml').write_text(yaml.safe_dump(candidate),encoding='utf8')
        manifest={'status':'complete','identity':{'checkpoint_sha256':hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()},'test_fingerprints':{}}
        (destination/'evaluation_manifest.yaml').write_text(yaml.safe_dump(manifest),encoding='utf8')
        entry={'id':'full__seed_42','variant':'full','seed':42,'config':'configs/full.yaml','run_dir':str(run)}
        with patch.object(scientific,'load_plan',return_value=(suite,{'runs':[entry]})), \
                patch.object(scientific,'read_config',return_value=original), \
                patch.object(scientific,'_check_completed_source'), \
                patch('bmrga.engine.research_artifacts.verify_research'), \
                patch('bmrga.experiments.suite._verify_live_evaluation',side_effect=ValueError('test bytes changed')) as verify:
            with self.assertRaisesRegex(ValueError,'test bytes changed'):scientific._post_family(self.cfg,self.settings,'solver')
        verify.assert_called_once()


if __name__=='__main__':unittest.main()
