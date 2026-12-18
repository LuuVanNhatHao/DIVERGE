"""Six label-free metadata records; no model, image decode or optimizer updates."""
import copy
import csv
from pathlib import Path
import tempfile
import unittest

from tools.diverge_core.common import ROOT, file_hash, read_sealed, sealed, write_json
from tools.diverge_external_overlap import analyze, export, FINDING_COLUMNS


class OverlapDiagnosisTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/tmp_external_overlap'; parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent); self.root = Path(self.tmp.name).resolve()
        if not self.root.is_relative_to(parent.resolve()): raise ValueError('Fixture must remain on D:')
        self.folder = self.root/'membership'; self.folder.mkdir()
        self.records = [{'id': str(i), 'split': split, 'text_sha256': 'text-'+str(i),
            'image_sha256': 'image-'+str(i), 'source:source_id': 'source-'+str(i),
            'image_path': '/not/opened/image-'+str(i)}
            for i, split in enumerate(['train', 'train', 'validation', 'validation', 'test', 'test'])]
        self.records[2]['text_sha256'] = self.records[0]['text_sha256']
        self.records[2]['image_sha256'] = self.records[0]['image_sha256']
        self.records[3]['image_sha256'] = self.records[1]['image_sha256']
        self.records[4]['text_sha256'] = self.records[1]['text_sha256']
        self.records[5]['source:source_id'] = self.records[3]['source:source_id']
        self.findings = [('text_sha256', 0, 2), ('image_sha256', 0, 2), ('bounded_near_duplicate', 0, 2),
            ('image_sha256', 1, 3), ('text_sha256', 1, 4), ('source:source_id', 3, 5), ('bounded_near_duplicate', 2, 5)]
        self.write_fixture()

    def tearDown(self): self.tmp.cleanup()

    def write_fixture(self, findings=None):
        findings = self.findings if findings is None else findings
        write_json(self.folder/'inputs.json', sealed({'records': self.records, 'roles_sha256': 'roles'}))
        self.audit = sealed({'kind': 'mm_health_external_membership_audit', 'roles_sha256': 'roles',
            'input_records_file_sha256': file_hash(self.folder/'inputs.json'), 'material_overlap_count': len(findings),
            'split_counts': {'train': 2, 'validation': 2, 'test': 2}, 'labels_used': False,
            'test_inference_executed': False, 'status': 'failed_material_overlap' if findings else 'passed_with_coverage_limitations',
            'cross_role_group_count': 0, 'source_ids_missing': 0, 'near_duplicate_candidate_rows_truncated': 0,
            'validation_test_additional_near_candidate_rows_truncated': 0})
        write_json(self.folder/'audit.json', self.audit)
        with (self.folder/'overlap.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(FINDING_COLUMNS)); writer.writeheader()
            for kind, l, r in findings:
                left, right = self.records[l], self.records[r]
                writer.writerow({'kind': kind, 'left_split': left['split'], 'left_id': left['id'],
                    'right_split': right['split'], 'right_id': right['id'], 'labels_used': False})

    def test_multiple_findings_are_five_pairs_and_preserve_the_failed_gate(self):
        before = {p: p.read_bytes() for p in self.folder.iterdir()}
        result = export(self.root); again = export(self.root)
        self.assertEqual(result, again); self.assertEqual(result['finding_rows'], 7)
        self.assertEqual(result['unique_sample_pairs'], 5)
        self.assertEqual(result['affected_unique_samples_by_split'], {'test': 2, 'train': 2, 'validation': 2})
        self.assertEqual(result['unique_pairs_by_classification'], {
            'same_normalized_text_and_decoded_image': 1, 'same_decoded_image_only': 1,
            'same_normalized_text_only': 1, 'source_id_only': 1, 'bounded_near_duplicate_only': 1})
        self.assertEqual(result['audit_status'], 'failed_material_overlap')
        self.assertFalse(result['training_authorized_by_this_report']); self.assertFalse(result['dataset_modified'])
        self.assertEqual(before, {p: p.read_bytes() for p in self.folder.iterdir()})
        self.assertEqual(read_sealed(Path(result['summary_file']))['audit_sha256'], self.audit['sha256'])

    def test_tampered_inventory_count_and_exact_witness_are_rejected(self):
        self.records[2]['text_sha256'] = 'changed'
        write_json(self.folder/'inputs.json', sealed({'records': self.records, 'roles_sha256': 'roles'}))
        with self.assertRaisesRegex(ValueError, 'binding'): analyze(self.root)
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'witness'): analyze(self.root)
        self.records[2]['text_sha256'] = self.records[0]['text_sha256']; self.write_fixture()
        audit = copy.deepcopy(self.audit); audit.pop('sha256'); audit['material_overlap_count'] = 9
        write_json(self.folder/'audit.json', sealed(audit))
        with self.assertRaisesRegex(ValueError, 'Finding count'): analyze(self.root)

    def test_no_overlap_sentinel_does_not_create_fake_pair(self):
        self.write_fixture([])
        (self.folder/'overlap.csv').write_text('status\nno_overlap_in_declared_checks\n', encoding='utf-8')
        report, pairs = analyze(self.root)
        self.assertEqual(report['finding_rows'], 0); self.assertEqual(pairs, [])
        self.assertEqual(report['audit_status'], 'passed_with_coverage_limitations')
        self.assertFalse(report['training_authorized_by_this_report'])

    def test_label_bearing_input_is_not_used(self):
        self.records[0]['label'] = 1; self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'label-free'): analyze(self.root)
        with self.assertRaisesRegex(ValueError, '1-8'): analyze(self.root, 9)


if __name__ == '__main__': unittest.main()
