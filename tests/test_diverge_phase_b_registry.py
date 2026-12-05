"""Metadata-only registry, authorization, provenance and statistical regressions."""
from __future__ import annotations
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from diverge_v2_helpers import ROOT
from diverge_v2.config import load,validate
from diverge_v2 import phase_b,registry,provenance
from diverge_v2.statistics import paired,holm
from diverge_v2.phase_b_retention import storage_plan


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.cfg,self.base=load('config/diverge_v2_phase_b_mirage_news.yaml')
        self.temporary=tempfile.TemporaryDirectory(prefix='phase_b_registry_')
        self.addCleanup(self.temporary.cleanup)
        self.cfg['output_root']=self.temporary.name

    def test_roster_55_or_explicit_60_and_same_seed_matching(self):
        for candidate in ('A6','A7'):
            variant=registry.development_arms(self.cfg)[candidate]
            for b11,count in ((False,55),(True,60)):
                plan=registry.build_plan(self.cfg,self.base,'core',candidate=variant,approved_b11=b11,approved_extras=[])
                self.assertEqual(plan['run_count'],count);self.assertEqual(plan['seed_roster'],[7,13,42,44,46])
                self.assertEqual(len(plan['arms']),count//5)
                self.assertNotIn('B_constant_coupling',plan['arms'])
                if b11:self.assertNotEqual(plan['arms']['B8'],plan['arms']['B11'])
                for item in plan['runs']:
                    if item['arm'] in ('B9','B10'):
                        dependency=next(x for x in item['dependencies'] if x['kind']=='post_training_development_matching')
                        self.assertEqual(dependency['reference_run_id'],f'B8__seed_{item["seed"]}')

    def test_deduplicate_exact_numerical_identity_only(self):
        candidate=registry.development_arms(self.cfg)['A6'];candidate={**candidate,'transfer':'none'}
        plan=registry.build_plan(self.cfg,self.base,'core',candidate=candidate,approved_b11=False,approved_extras=[])
        self.assertEqual(plan['aliases'].get('B6'),'B8');self.assertIn('not_supported',plan['H2_scope'])
        candidate={**candidate,'objective':'affine_class'}
        plan=registry.build_plan(self.cfg,self.base,'core',candidate=candidate,approved_b11=False,approved_extras=[])
        self.assertFalse(plan['PR_DGO_label_eligible'])

    def test_no_freeze_without_explicit_approval_no_model_initialization(self):
        with patch('diverge_v2.model.DIVERGEv2.__init__',side_effect=AssertionError('Planning must not initialize models')):
            preview=phase_b.preview(self.cfg,self.base,'A7')
            self.assertEqual(preview['plan']['run_count'],60)
            self.assertFalse(preview['plan']['candidate_is_frozen'])
            with self.assertRaises(ValueError):phase_b.freeze(self.cfg,self.base,'A7')
        self.assertFalse((provenance.root_of(self.cfg)/'selection_lock.json').exists())

    def test_development_request_is_explicit_source_bound_not_automatic_all(self):
        request=phase_b.prepare_development(self.cfg,self.base)
        self.assertEqual(len(request['request']['scope']['run_ids']),16)
        self.assertFalse(request['request']['scope']['official_test_authorized'])
        with self.assertRaises(ValueError):phase_b.approved(self.cfg,self.base,'development',request['response_template'])
        response=phase_b.record_approval(self.cfg,self.base,request['request_file'],'Fixture Researcher',
            'UNIT FIXTURE: no training is dispatched',True)
        consent=phase_b.approved(self.cfg,self.base,'development',response['approval_file'])
        self.assertTrue(consent['response']['approved'])
        altered=copy.deepcopy(self.cfg);altered['solver']['steps']+=1
        with self.assertRaises(ValueError):phase_b.approved(altered,self.base,'development',response['approval_file'])
        with self.assertRaises(ValueError):phase_b.execute(self.cfg,self.base,'development',run_ids=['A0__seed_7'],approval=response['approval_file'])

    def test_missing_canonical_evidence_blocks_selection_and_test_access(self):
        evidence=phase_b.prepare_selection(self.cfg,self.base,'A7')
        self.assertFalse(evidence['evidence']['G2_passed'])
        consent=phase_b.record_approval(self.cfg,self.base,evidence['approval']['request_file'],'Fixture Researcher',
            'UNIT FIXTURE: approval cannot substitute for missing G2',True)
        with self.assertRaisesRegex(ValueError,'G2'):phase_b.freeze(self.cfg,self.base,'A7',consent['approval_file'])
        with self.assertRaises(FileNotFoundError):phase_b.require_evaluation(self.cfg,{'sha256':'fixture','selection_lock_sha256':'x'},{'run_id':'B8__seed_7'})

    def test_report_only_changes_do_not_rebind_training_or_evaluation(self):
        original=provenance.source_manifest();actual=provenance.file_hash
        with patch.object(provenance,'file_hash',side_effect=lambda p:'1'*64 if Path(p).name=='phase_b_reporting.py' else actual(p)):
            updated=provenance.source_manifest()
        self.assertEqual(original['training_sha256'],updated['training_sha256'])
        self.assertEqual(original['evaluation_sha256'],updated['evaluation_sha256'])
        self.assertNotEqual(original['reporter_sha256'],updated['reporter_sha256'])

    def test_storage_accounts_for_entire_remaining_cohort_and_defaults_preserve(self):
        plan=registry.build_plan(self.cfg,self.base,'core',candidate=registry.development_arms(self.cfg)['A7'],approved_b11=True,approved_extras=[])
        fake=type('Space',(),{'free':150*2**30})()
        with patch('diverge_v2.phase_b_retention.shutil.disk_usage',return_value=fake):
            storage=storage_plan(self.cfg,plan)
        self.assertEqual(storage['remaining_runs'],60);self.assertEqual(storage['status'],'blocked_storage')
        self.assertTrue(storage['default_is_nondestructive'])
        self.assertGreater(storage['required_free_bytes'],150*2**30)

    def test_fixed_family_missing_members_and_five_seed_resolution(self):
        result=paired([.01,.02,.015,.013,.017]);self.assertEqual(result['exact_sign_flip_p'],.0625)
        self.assertAlmostEqual(result['paired_standardized_effect_dz'],np.mean([.01,.02,.015,.013,.017])/np.std([.01,.02,.015,.013,.017],ddof=1))
        adjusted=holm([{'control':'B1','eligible_for_holm':True,'paired_t_p':.01}],['B1','B11'],.05)
        self.assertEqual(adjusted[0]['holm_family_size'],2)
        missing=next(r for r in adjusted if r['control']=='B11');self.assertIsNone(missing['holm_adjusted_p'])

    def test_local_cli_rejects_expensive_verification_without_researcher_flag(self):
        from diverge_v2.cli import main
        for action in ('audit-phase-a','audit-membership','verify-numerics','replay-development'):
            with self.assertRaisesRegex(ValueError,'remote-only'):
                main([action,'--config','config/diverge_v2_phase_b_mirage_news.yaml'])


if __name__=='__main__':unittest.main()
