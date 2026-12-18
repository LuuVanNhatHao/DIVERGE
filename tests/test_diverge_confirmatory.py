"""Metadata-only preparation gates; zero real samples, encoders and optimizer steps."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools.diverge_core.common import ROOT, file_hash, sealed, write_json, read_sealed
from diverge_confirmatory import protocol as p


class ConfirmatoryProtocolTests(unittest.TestCase):
    def setUp(self):
        intended = ROOT/'outputs/experiments/mm_health/diverge_v2'
        intended.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='local_protocol_fixture_', dir=intended)
        self.folder = Path(self.tmp.name).resolve()
        if not self.folder.is_relative_to(intended.resolve()): raise ValueError('Confined D: fixture required')
        self.spec = p.load('config/diverge_confirmatory.yaml')
        self.spec['closure_root'] = str(self.folder/'parent')
        self.spec['output_root'] = str(self.folder)
        self.spec['protocol_id'] = 'fixture_protocol'

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, *, write_lock=True):
        # These are synthetic approval/provenance records, never remote evidence.
        from diverge_v2.config import load
        cfg, base = load('config/diverge_closure_model.yaml')
        source = {'files': {'src/diverge_confirmatory/__init__.py': file_hash(ROOT/'src/diverge_confirmatory/__init__.py')}}
        candidate = {'arm': 'PR', 'mean_macro_f1': .5, 'variant': copy.deepcopy(p.EXPECTED_PR)}
        reg = sealed({'source': source, 'training': cfg['training'], 'expanded_model_config': cfg,
            'roles_sha256': 'fixture-roles', 'reference_model_config': base['model'],
            'reference_training_config': base['training']})
        counts = {'matched_controls_qualified': 10, 'matched_controls_required': 20, 'derivative_failures': 0}
        verification = sealed({'registration_sha256': reg['sha256'], 'raw_outputs_verified': True,
            'matching_failures_preserved': True, 'acceptance_criteria_weakened': False,
            'unqualified_references': 0, **counts})
        report = sealed({'verification_sha256': verification['sha256'], **counts})
        req = sealed({'recommendation': 'PR', 'candidates': [candidate],
            'registration_sha256': reg['sha256'], 'report_sha256': report['sha256'],
            'verification_sha256': verification['sha256'], 'audit_used_for_recommendation': False,
            'selection_role': 'development', 'numerical_unqualified': 0, **counts})
        lock = sealed({'kind': 'geometric_value_native_recipe_lock', 'approved': True,
            'phase_c_authorized': False, 'official_test_authorized': False,
            'unqualified_matching_or_numerical_cases_not_overridden': True,
            'strict_geometry_specific_superiority_established': False,
            'request': req, 'candidate': candidate, 'solver_steps': 10, 'source': source,
            'training': cfg['training'], 'selection': cfg['selection'], 'role_allocation_sha256': reg['roles_sha256']})
        records = dict(zip(p.PARENT_NAMES, [lock, req, reg, report, verification]))
        self.spec.update(recipe_request_sha256=req['sha256'], report_sha256=report['sha256'],
            registration_sha256=reg['sha256'], verification_sha256=verification['sha256'])
        for name, value in records.items():
            if name != 'recipe_lock.json' or write_lock:
                write_json(Path(self.spec['closure_root'])/name, value)
        return records

    def test_01_full_roster_preserves_stronger_head(self):
        arms = p.variants()
        self.assertEqual(len(arms), 10)
        self.assertNotEqual(arms['DIRECT_LOGIT']['kind'], arms['SCALAR']['kind'])
        self.assertEqual(set(arms), set(p.REQUIRED+p.RETAINED))
        plan = p.plan(self.spec)
        self.assertEqual(plan['required_models'], 35)
        self.assertEqual(plan['proposed_fresh_models'], 50)
        self.assertFalse(plan['training_dispatched'])

    def test_02_benchmark_label_and_pair_contract(self):
        cfg = p.benchmark(self.spec)
        self.assertEqual(cfg['data']['raw_label_mapping'], {'0': 'unreliable', '1': 'reliable'})
        changed = copy.deepcopy(cfg); changed['data']['raw_label_mapping']['0'] = 'reliable'
        with patch('bmrga.utils.config.read_config', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'original full clean'): p.benchmark(self.spec)

    def test_03_plan_does_not_require_or_create_recipe_lock(self):
        self.assertFalse((Path(self.spec['closure_root'])/'recipe_lock.json').exists())
        self.assertFalse(p.plan(self.spec)['phase_c_execution_authorized'])
        self.assertFalse((p.output(self.spec)/'protocol_draft.json').exists())

    def test_04_preparation_requires_authentic_recipe_lock(self):
        self.fixture(write_lock=False)
        with self.assertRaises(FileNotFoundError): p.prepare(self.spec)

    def test_05_changed_request_is_rejected(self):
        self.fixture(); self.spec['recipe_request_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'exact reviewed'): p.prepare(self.spec)

    def test_06_no_authorization_or_matching_override(self):
        self.fixture(); path = Path(self.spec['closure_root'])/'recipe_lock.json'
        value = read_sealed(path); value.pop('sha256'); value['phase_c_authorized'] = True
        write_json(path, sealed(value))
        with self.assertRaisesRegex(ValueError, 'non-overriding'): p.prepare(self.spec)

    def test_07_prepare_verify_export_metadata_only(self):
        self.fixture(); first = p.prepare(self.spec); second = p.prepare(self.spec)
        self.assertEqual(first['sha256'], second['sha256'])
        self.assertFalse(first['REMOTE_EXPERIMENT_VERIFIED'])
        verified = p.verify(self.spec); self.assertEqual(verified['status'], 'protocol_preparation_verified')
        doc = read_sealed(p.output(self.spec)/'protocol_draft.json')
        self.assertEqual(len(doc['runs']), 50)
        self.assertEqual(doc['parent_qualification_limits']['unqualified_controls_retained'], 10)
        self.assertEqual(doc['statistics']['minimum_two_sided_exact_p_five_seeds'], .0625)
        self.assertFalse(doc['execution_controller_validated'])
        self.assertFalse(doc['data_membership_bound'])
        self.assertFalse(doc['training_authorized']); self.assertFalse(doc['official_test_authorized'])
        result = p.export(self.spec)
        with zipfile.ZipFile(result['zip']) as archive:
            self.assertTrue(any(name.endswith('protocol_draft.json') for name in archive.namelist()))
            self.assertFalse(any(Path(name).suffix in ['.pt', '.npz', '.safetensors'] for name in archive.namelist()))

    def test_08_tampered_protocol_cannot_be_exported(self):
        self.fixture(); p.prepare(self.spec)
        (p.output(self.spec)/'protocol.md').write_bytes(b'changed protocol')
        with self.assertRaisesRegex(ValueError, 'unchanged narrative'): p.export(self.spec)

    def test_09_missing_inventory_entry_is_rejected(self):
        self.fixture(); p.prepare(self.spec); path = p.output(self.spec)/'preparation_receipt.json'
        value = read_sealed(path); value.pop('sha256'); value['files'].pop('parent/recipe_lock.json')
        write_json(path, sealed(value))
        with self.assertRaisesRegex(ValueError, 'Complete protocol artifact inventory'): p.verify(self.spec)

    def test_10_parent_source_change_blocks_preparation(self):
        with self.assertRaisesRegex(ValueError, 'Locked A/B source changed'):
            p._source_files({'files': {'src/diverge_confirmatory/__init__.py': '0'*64}})

    def test_11_unknown_training_action_and_roster_change_rejected(self):
        from tools.diverge_confirmatory import main
        from tools.diverge_core.common import read_yaml
        job = self.folder/'job.yaml'; job.write_bytes(b'action: train\nspecification: config/diverge_confirmatory.yaml\n')
        with self.assertRaisesRegex(ValueError, 'not supported'): main([str(job)])
        modified = copy.deepcopy(p.load('config/diverge_confirmatory.yaml'))
        modified['retained_ab_controls'] = []
        with patch.object(p, 'read_yaml', return_value=modified):
            with self.assertRaisesRegex(ValueError, 'complete required/control roster'): p.load('fixture')

    def test_12_output_namespace_escape_rejected(self):
        modified = copy.deepcopy(p.load('config/diverge_confirmatory.yaml'))
        modified['output_root'] = 'outputs/experiments/mirage_news/diverge_v2'
        with patch.object(p, 'read_yaml', return_value=modified):
            with self.assertRaisesRegex(ValueError, 'separate MM-Health'): p.load('fixture')


if __name__ == '__main__': unittest.main()
