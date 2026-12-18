"""Six digest-only records, no image decode, encoder or optimizer execution."""
from contextlib import ExitStack
import copy
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.diverge_core.common import ROOT, digest, file_hash, read_sealed, read_yaml, sealed, write_json
from diverge_external import protocol as p, resolution as r, data


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/experiments/mm_health/diverge_v2/_bounded_resolution_tests'
        parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent); self.root = Path(self.tmp.name).resolve()
        if not self.root.is_relative_to(parent.resolve()): raise ValueError('Fixture must remain on D:')
        self.source = self.root/'original'; self.target = self.root/'qualified'
        folder = self.source/'membership'; folder.mkdir(parents=True)
        self.path = 'config/diverge_external_resolution.yaml'
        self.policy, self.old, self.new = r.specification(self.path)
        self.records = [{'id': str(i), 'split': s, 'image_sha256': 'same' if i in (0, 2, 4) else 'image'+str(i),
            'text_sha256': 'text'+str(i), 'source:source_id': 'article'+str(i), 'image_path': '/not/opened/'+str(i)}
            for i, s in enumerate(['train', 'train', 'validation', 'validation', 'test', 'test'])]
        inventory = sealed({'records': self.records, 'roles_sha256': 'roles'})
        write_json(folder/'inputs.json', inventory)
        original = self.source/'original_metadata.json'; original.write_bytes(b'[]')
        audit = sealed({'kind': 'mm_health_external_membership_audit', 'status': 'failed_material_overlap',
            'input_records_file_sha256': file_hash(folder/'inputs.json'), 'roles_sha256': 'roles',
            'labels_used': False, 'test_inference_executed': False, 'cross_role_group_count': 0, 'source_ids_missing': 0,
            'material_overlap_count': 4, 'split_counts': {'train': 2, 'validation': 2, 'test': 2},
            'near_duplicate_candidate_rows_truncated': 0, 'validation_test_additional_near_candidate_rows_truncated': 0,
            'input_files': {str(original): file_hash(original)}})
        write_json(folder/'audit.json', audit); self.policy['source_audit_sha256'] = audit['sha256']
        with (folder/'overlap.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['kind', 'left_split', 'left_id', 'right_split', 'right_id', 'labels_used'])
            writer.writeheader()
            for kind, l, h in [('image_sha256', 0, 2), ('image_sha256', 0, 4), ('bounded_near_duplicate', 0, 4), ('image_sha256', 2, 4)]:
                writer.writerow({'kind': kind, 'left_split': self.records[l]['split'], 'left_id': str(l),
                    'right_split': self.records[h]['split'], 'right_id': str(h), 'labels_used': False})
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(r, 'specification', return_value=(self.policy, self.old, self.new)))
        self.stack.enter_context(patch.object(p, 'output', side_effect=lambda spec: self.source if spec['protocol_id'] == self.old['protocol_id'] else self.target))
        self.stack.enter_context(patch.object(p, 'context', return_value=(self.old, {}, {'data': {'clean_split_priority': r.POLICY['priority']}},
            {'parent_recipe_lock_sha256': self.new['recipe_lock_sha256'], 'sha256': self.new['protocol_sha256']})))
        self.stack.enter_context(patch('bmrga.data.cleaning.validate_clean_preparation'))

    def tearDown(self): self.stack.close(); self.tmp.cleanup()

    def approve(self):
        result = r.plan(self.path)
        job = read_yaml(Path(result['approval_yaml'])); job['accept'] = True
        return r.approve(self.path, job)

    def test_01_request_contains_exact_exclusions_no_test_removal_and_no_source_mutation(self):
        before = {f: f.read_bytes() for f in self.source.rglob('*') if f.is_file()}
        request = r.proposal(self.path)
        self.assertEqual(request['excluded_counts'], {'train': 1, 'validation': 1, 'test': 0})
        self.assertEqual(request['retained_ids'], {'train': ['1'], 'validation': ['3'], 'test': ['4', '5']})
        self.assertEqual(len(request['exclusions']), 2); self.assertEqual(request['original_overlap_summary']['finding_rows'], 4)
        self.assertEqual(before, {f: f.read_bytes() for f in self.source.rglob('*') if f.is_file()})
        self.assertFalse(request['test_labels_used_for_selection']); self.assertFalse(request['automatic_training_or_test_authorization'])

    def test_02_acceptance_is_required_and_binds_exact_current_source_inputs(self):
        result = r.plan(self.path); job = read_yaml(Path(result['approval_yaml']))
        with self.assertRaisesRegex(ValueError, 'Explicit acceptance'): r.approve(self.path, job)
        with self.assertRaises(FileNotFoundError): r.apply(self.path)
        self.approve(); first = r.apply(self.path); self.assertEqual(first, r.apply(self.path))
        (self.source/'original_metadata.json').write_bytes(b'["changed"]')
        with self.assertRaisesRegex(ValueError, 'input changed'): r.apply(self.path)

    def test_03_plan_depends_on_membership_witnesses_only_and_rejects_empty_splits(self):
        _, pairs = __import__('tools.diverge_external_overlap', fromlist=['analyze']).analyze(self.source)
        expected = r.exclusions(self.records, pairs)
        labelled = [{**row, 'label': i % 2, 'prediction': 1-i % 2} for i, row in enumerate(self.records)]
        self.assertEqual(r.exclusions(labelled, pairs), expected)
        more = [*pairs, {'left_split': 'train', 'left_id': '1', 'right_split': 'validation', 'right_id': '2', 'finding_kinds': ['text_sha256']}]
        with self.assertRaisesRegex(ValueError, 'empty split'): r.exclusions(self.records, more)

    def test_04_bound_view_is_used_by_every_split_and_test_order_is_guarded(self):
        self.approve(); r.apply(self.path)
        base = {'project': {'output_dir': str(self.target)}}
        doc = r.bind(self.new, {}, base, {})
        self.assertEqual(doc['membership_resolution']['retained_counts'], {'train': 1, 'validation': 1, 'test': 2})
        for split, ids in [('train', ['1']), ('validation', ['3']), ('test', ['4', '5'])]:
            dataset = SimpleNamespace(split=split, rows=[row for row in self.records if row['split'] == split])
            with patch.object(data, 'parent_dataset', return_value=dataset), patch('bmrga.data.schema.validate_records') as validate:
                actual = data.official_dataset(base, split, None, None)
                self.assertEqual([row['id'] for row in actual.rows], ids); validate.assert_called_once()
        view_path = Path(base['project'][r.VIEW_KEY]); view = read_sealed(view_path); view.pop('sha256')
        view['retained_ids']['test'].reverse(); write_json(view_path, sealed(view))
        with self.assertRaisesRegex(ValueError, 'unchanged test'): r.bind(self.new, {}, base, {})
        dataset = SimpleNamespace(split='test', rows=[row for row in self.records if row['split'] == 'test'])
        with self.assertRaisesRegex(ValueError, 'test ID'): r.filter_dataset(dataset, base)

    def test_05_original_cohort_wrapper_is_identity_and_new_spec_cannot_change_recipe(self):
        dataset = SimpleNamespace(rows=self.records)
        with patch.object(data, 'parent_dataset', return_value=dataset):
            self.assertIs(data.official_dataset({'project': {}}, 'train', None, None), dataset)
        self.assertEqual(p.load('config/diverge_external.yaml'), self.old)
        self.assertEqual(p.load('config/diverge_external_modality_clean.yaml'), self.new)
        bad = copy.deepcopy(self.new); bad['panel_seed'] = 2000
        with patch.object(p, 'read_yaml', return_value=bad):
            with self.assertRaisesRegex(ValueError, 'Preserve the reviewed'): p.load('fixture.yaml')

    def test_06_legacy_source_extension_preserves_receipts_and_rejects_model_changes(self):
        descriptor = read_sealed(ROOT/'docs/verification/diverge_external_membership_extension.json')
        origin = next(iter(descriptor['origins'].values()))
        registration = sealed({'source': origin, 'specification': {}, 'roles_sha256': 'r', 'config_sha256': 'c', 'data_audit_sha256': 'a'})
        result = r.continue_source(self.root, registration, descriptor['execution_source'], create=True)
        self.assertTrue(result['old_membership_and_recipe_unchanged'])
        self.assertEqual(r.continue_source(self.root, registration, descriptor['execution_source']), result)
        changed = copy.deepcopy(descriptor['execution_source']); changed['files']['src/diverge_external/model.py'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'outside the exact'): r.continue_source(self.root, registration, changed)

    def test_07_results_export_includes_exact_exclusions_consent_and_original_failed_audit(self):
        import zipfile
        from diverge_external import reporting
        self.approve(); r.apply(self.path)
        cfg = {'output_root': str(self.root), 'protocol_id': 'qualified'}
        reg = sealed({'source': {'files': {}}, 'runs': [], 'membership_resolution': {'claim_scope': 'qualified subset'}})
        for name in ('registration.json', 'training_approval.json', 'training_verification.json', 'preflight.json',
                     'data_roles.json', 'evaluation_request.json', 'evaluation_approval.json'):
            write_json(self.target/name, reg)
        protocol = self.root/'protocol_export'; (protocol/'parent').mkdir(parents=True)
        for name in ('protocol_draft.json', 'protocol.md', 'parent/recipe_lock.json'):
            (protocol/name).write_bytes(b'synthetic protocol metadata')
        values = ({'protocol_specification': 'fixture'}, cfg, {}, {'source': {}}, reg)
        with patch.object(p, 'registered', return_value=values), \
             patch.object(reporting, 'report', return_value={'sha256': 'fixture', 'REMOTE_EXPERIMENT_VERIFIED': False}), \
             patch.object(p.parent, 'load', return_value={}), patch.object(p.parent, 'parent_evidence', return_value=({}, {})), \
             patch.object(p.parent, 'output', return_value=protocol):
            result = reporting.export('fixture')
        with zipfile.ZipFile(result['zip']) as archive:
            names = archive.namelist()
            for name in ('request.json', 'approval.json', 'view.json', 'parent_failed_audit/audit.json', 'parent_failed_audit/overlap.csv'):
                self.assertIn('mm_health_results_only/data_resolution/'+name, names)
            self.assertFalse(any(name.endswith('.pt') or '/runs/' in name for name in names))


if __name__ == '__main__': unittest.main()
