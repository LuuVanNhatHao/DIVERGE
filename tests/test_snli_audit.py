"""Metadata audit uses synthetic Parquet; these are not benchmark scores."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bmrga.data.snli_audit import audit_parquet, shard_inventory, write_audit, LABELS


class SnliAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='snli-audit-', dir=ROOT / 'outputs')
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def fixture(self):
        schema = pa.schema([('image', pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
                            ('filename', pa.string()), ('premise', pa.string()),
                            ('hypothesis', pa.string()), ('label', pa.int64())],
            metadata={b'huggingface': json.dumps({'info': {'features': {
                'label': {'_type': 'ClassLabel', 'names': list(LABELS)}}}}).encode('utf8')})
        files = []
        for split_index, split in enumerate(('train', 'validation', 'test')):
            rows = []
            for index in range(3):
                name = f'{1000 + split_index * 10 + index}.jpg'
                stream = io.BytesIO()
                Image.new('RGB', (8 + index, 10), (30 * split_index, 40 * index, 80)).save(stream, format='JPEG')
                rows.append({'image': {'bytes': stream.getvalue(), 'path': name}, 'filename': name,
                             'premise': 'A source textual premise.',
                             'hypothesis': f'Shared hypothesis {index}.', 'label': index})
            if split == 'train':
                rows.append({**rows[0], 'label': 2})
            path = self.root / f'{split}-00000-of-00001.parquet'
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
            files.append(path)
        return files

    def test_complete_metadata_duplicate_conflicts_and_image_sampling(self):
        self.fixture()
        report = audit_parquet(self.root, image_samples_per_split=1, hash_files=True, batch_size=2)
        self.assertEqual(report['total_rows'], 10)
        self.assertEqual(report['total_shards'], 3)
        self.assertTrue(report['image_filename_disjoint'])
        self.assertTrue(report['image_hypothesis_pairs_disjoint'])
        train = report['splits']['train']
        self.assertEqual(train['class_counts'], {'entailment': 1, 'neutral': 1, 'contradiction': 2})
        self.assertEqual(train['duplicate_pair_groups'], 1)
        self.assertEqual(train['extra_duplicate_pair_rows'], 1)
        self.assertEqual(train['conflicting_pair_groups'], 1)
        self.assertEqual(train['conflicting_pair_rows'], 2)
        self.assertEqual(train['annotations_per_image']['max'], 2)
        self.assertEqual(len(report['image_samples']['samples']), 3)
        self.assertEqual(report['cross_split_overlaps'][0]['shared_exact_hypotheses'], 3)
        self.assertEqual(report['file_identity_scope'], 'whole_file_sha256')
        for source in report['sources']:
            self.assertEqual(source['file_sha256'], hashlib.sha256(Path(source['path']).read_bytes()).hexdigest())
        destination = self.root / 'report'
        output = write_audit(report, destination)
        self.assertEqual(json.loads(output.read_text(encoding='utf8'))['total_rows'], 10)
        with self.assertRaises(FileExistsError):
            write_audit(report, destination)

    def test_full_scan_never_reads_image_column_when_sampling_disabled(self):
        self.fixture()
        actual = pq.ParquetFile
        columns = []
        class Proxy:
            def __init__(self, path):
                self.parquet = actual(path)
                self.metadata, self.schema_arrow = self.parquet.metadata, self.parquet.schema_arrow
            def iter_batches(self, *args, **kwargs):
                columns.append(kwargs.get('columns'))
                return self.parquet.iter_batches(*args, **kwargs)
        with patch('bmrga.data.snli_audit.pq.ParquetFile', side_effect=Proxy):
            report = audit_parquet(self.root, image_samples_per_split=0)
        self.assertTrue(columns)
        self.assertTrue(all(value == ['filename', 'premise', 'hypothesis', 'label'] for value in columns))
        self.assertEqual(report['image_samples']['scope'], 'not_performed')

    def test_inventory_refuses_missing_shards_and_mixed_totals(self):
        files = self.fixture()
        files[0].rename(self.root / 'train-00000-of-00002.parquet')
        with self.assertRaisesRegex(ValueError, 'missing or duplicate'):
            shard_inventory(self.root)
        (self.root / 'train-00000-of-00002.parquet').rename(self.root / 'train-00000-of-00001.parquet')
        (self.root / 'train-00001-of-00002.parquet').write_bytes(b'not opened because inventory is invalid')
        with self.assertRaisesRegex(ValueError, 'mixed declared'):
            shard_inventory(self.root)

    def test_changed_class_order_and_invalid_rows_are_rejected(self):
        files = self.fixture()
        table = pq.read_table(files[0])
        metadata = {b'huggingface': json.dumps({'info': {'features': {'label': {
            '_type': 'ClassLabel', 'names': ['neutral', 'entailment', 'contradiction']}}}}).encode()}
        pq.write_table(table.replace_schema_metadata(metadata), files[0])
        with self.assertRaisesRegex(ValueError, 'ClassLabel metadata'):
            audit_parquet(self.root, image_samples_per_split=0)

    def test_actual_cross_split_image_overlap_is_exposed_without_silent_cleaning(self):
        files = self.fixture()
        table = pq.read_table(files[1])
        rows = table.to_pylist()
        rows[0]['filename'] = '1000.jpg'
        rows[0]['image']['path'] = '1000.jpg'
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), files[1])
        report = audit_parquet(self.root, image_samples_per_split=0)
        self.assertFalse(report['image_filename_disjoint'])
        self.assertEqual(report['cross_split_overlaps'][0]['shared_image_filenames'], 1)
        self.assertEqual(report['total_rows'], 10)

    def test_full_image_verification_hashes_occurrences_and_decodes_unique_images(self):
        self.fixture()
        report = audit_parquet(self.root, image_samples_per_split=0, verify_all_images=True, batch_size=2)
        images = report['full_image_verification']
        self.assertTrue(images['passed'])
        self.assertEqual(images['image_rows_traversed'], 10)
        self.assertEqual(images['image_occurrences_hashed'], 10)
        self.assertEqual(images['unique_filename_byte_identities_decoded'], 9)
        self.assertEqual(images['unique_processed_jpeg_hashes'], 9)
        self.assertEqual(images['processed_jpeg_policy']['quality'], 92)
        self.assertEqual(images['issues'], {})

    def test_full_verification_reports_inconsistent_filename_and_cross_split_pixels(self):
        files = self.fixture()
        train = pq.read_table(files[0])
        rows = train.to_pylist()
        rows[-1]['image'] = {'bytes': rows[1]['image']['bytes'], 'path': rows[-1]['filename']}
        pq.write_table(pa.Table.from_pylist(rows, schema=train.schema), files[0])
        validation = pq.read_table(files[1])
        other = validation.to_pylist()
        other[0]['image'] = {'bytes': rows[0]['image']['bytes'], 'path': other[0]['filename']}
        pq.write_table(pa.Table.from_pylist(other, schema=validation.schema), files[1])
        report = audit_parquet(self.root, image_samples_per_split=0, verify_all_images=True)
        images = report['full_image_verification']
        self.assertFalse(images['passed'])
        for issue in ('filename_content_inconsistency', 'cross_split_identical_encoded_image',
                      'cross_split_identical_decoded_rgb', 'cross_split_identical_processed_jpeg'):
            self.assertGreater(images['issues'][issue], 0)

    def test_full_verification_reports_corrupt_image_without_rewriting_source(self):
        files = self.fixture()
        train = pq.read_table(files[0])
        rows = train.to_pylist()
        rows[0]['image']['bytes'] = b'not an encoded image'
        rows[-1]['image']['bytes'] = b'not an encoded image'
        pq.write_table(pa.Table.from_pylist(rows, schema=train.schema), files[0])
        before = files[0].read_bytes()
        report = audit_parquet(self.root, image_samples_per_split=0, verify_all_images=True)
        self.assertFalse(report['full_image_verification']['passed'])
        self.assertEqual(report['full_image_verification']['issues']['image_decode_error'], 1)
        self.assertEqual(files[0].read_bytes(), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
