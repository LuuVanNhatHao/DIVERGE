"""SNLI-VE Parquet conversion tests, using real Arrow and image bytes."""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bmrga.data.prepare import prepare_dataset
from bmrga.data.schema import validate_records, cross_split_check
from bmrga.utils.config import read_config

LABELS = ['entailment', 'neutral', 'contradiction']


class SNLIParquetTests(unittest.TestCase):
    def fixture(self, *, maximum=None, names=None):
        parent = ROOT / 'data' / 'snli_ve'
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='.snli-parquet-', dir=parent)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        raw = root / 'raw'
        raw.mkdir()
        cfg = read_config('config/snli_ve_jsonl.yaml')
        cfg['data'].update(snli_format='parquet', storage_root='data', root=str(root), raw_dir=str(raw),
                           parquet_dir=str(raw), parquet_batch_size=2, max_samples_per_split=maximum,
                           prepared_dir=str(root / 'prepared'), image_dir=str(root / 'prepared' / 'images'),
                           prepare_log=str(root / 'prepared' / 'preparation.log'),
                           expected_split_counts=dict.fromkeys(('train', 'validation', 'test'), 3))
        cfg['data'].pop('annotation_files', None)
        cfg['data'].pop('flickr_image_dir', None)
        cfg['logging']['tqdm'] = False
        cfg['training'].update(device='cpu', precision='fp32', num_workers=0, batch_size=2, eval_batch_size=2)
        nodes = {}
        for number, split in enumerate(('train', 'validation', 'test')):
            buffer = io.BytesIO()
            Image.new('RGB', (13, 11), (15 + number * 70, 45, 80)).save(buffer, format='JPEG')
            filename = f'{1000000 + number}.jpg'
            nodes[split] = [{'image': {'bytes': buffer.getvalue(), 'path': filename}, 'filename': filename,
                             'premise': 'FORBIDDEN TEXTUAL PREMISE MUST NOT ENTER MANIFEST',
                             'hypothesis': f'{split} hypothesis {index}', 'label': index}
                            for index in range(3)]
        self.write_nodes(cfg, nodes, names=names)
        return cfg, nodes

    def write_nodes(self, cfg, nodes, *, names=None, metadata=True):
        schema = pa.schema([pa.field('image', pa.struct([pa.field('bytes', pa.binary()), pa.field('path', pa.string())])),
                            pa.field('filename', pa.string()), pa.field('premise', pa.string()),
                            pa.field('hypothesis', pa.string()), pa.field('label', pa.int64())])
        if metadata:
            features = {'label': {'_type': 'ClassLabel', 'names': names or LABELS}}
            schema = schema.with_metadata({b'huggingface': json.dumps({'info': {'features': features}}).encode('utf8')})
        for split, rows in nodes.items():
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), Path(cfg['data']['parquet_dir']) / f'{split}-00000-of-00001.parquet')

    def audit(self, cfg):
        return yaml.safe_load((Path(cfg['data']['prepared_dir']) / 'snli_ve_audit.yaml').read_text(encoding='utf8'))

    def test_preparation_has_real_image_hypothesis_and_source_row_provenance(self):
        cfg, _ = self.fixture()
        result = prepare_dataset(cfg)
        for split, rows in result.items():
            self.assertEqual([row['label'] for row in rows], [0, 1, 2])
            self.assertEqual(len({row['source_id'] for row in rows}), 3)
            self.assertEqual(len({row['image_path'] for row in rows}), 1)
            self.assertEqual([row['source_row'] for row in rows], [0, 1, 2])
            self.assertTrue(all(row['text_field'] == 'hypothesis' for row in rows))
            self.assertTrue(all(row['official_split'] == split for row in rows))
            self.assertTrue(all('original_pair_id' not in row and 'premise' not in row for row in rows))
            self.assertTrue(all('FORBIDDEN' not in row['text'] for row in rows))
            self.assertTrue(rows[0]['id'].startswith(f'parquet:{split}:{split}-00000-of-00001.parquet:'))
        self.assertEqual(len(list(Path(cfg['data']['image_dir']).rglob('*.jpg'))), 3)
        audit = self.audit(cfg)
        self.assertEqual(audit['status'], 'complete')
        self.assertFalse(audit['textual_premise_used'])
        self.assertEqual(audit['source_format'], 'parquet')
        for split, details in audit['split_inventory'].items():
            self.assertEqual(details['unique_images'], 1)
            source = details['source_shards'][0]
            self.assertEqual(source['sha256'], hashlib.sha256(Path(source['path']).read_bytes()).hexdigest())
            self.assertEqual(source['consumed_rows'], 3)
            self.assertEqual(details['class_counts'], dict.fromkeys(LABELS, 1))

    def test_permuted_classlabel_metadata_is_mapped_by_name(self):
        cfg, _ = self.fixture(names=['contradiction', 'entailment', 'neutral'])
        result = prepare_dataset(cfg)
        self.assertEqual([row['label'] for row in result['train']], [2, 0, 1])
        self.assertEqual([row['source_label_index'] for row in result['train']], [0, 1, 2])
        self.assertEqual(result['train'][0]['source_label'], 'contradiction')
        changed = copy.deepcopy(result['train'])
        changed[0]['source_label_names'] = LABELS
        with self.assertRaisesRegex(ValueError, 'label mapping mismatch'):
            validate_records(changed, cfg, 'train')

    def test_missing_shard_and_unexpected_footer_counts_fail_before_writing_images(self):
        cfg, _ = self.fixture()
        path = Path(cfg['data']['parquet_dir']) / 'train-00000-of-00001.parquet'
        path.rename(path.with_name('train-00000-of-00002.parquet'))
        with self.assertRaisesRegex(ValueError, 'incomplete or inconsistent'):
            prepare_dataset(cfg)
        self.assertFalse(Path(cfg['data']['image_dir']).exists())
        cfg, _ = self.fixture()
        cfg['data']['expected_split_counts']['validation'] = 4
        with self.assertRaisesRegex(ValueError, 'footer row count'):
            prepare_dataset(cfg)
        self.assertFalse(Path(cfg['data']['image_dir']).exists())

    def test_classlabel_metadata_is_mandatory_and_exact_named_class_set(self):
        for names in (['entailment', 'neutral', 'unknown'], ['entailment', 'neutral', 'neutral'], [[], 'neutral', 'contradiction']):
            with self.subTest(names=names):
                cfg, nodes = self.fixture()
                self.write_nodes(cfg, nodes, names=names)
                with self.assertRaisesRegex(ValueError, 'label metadata'):
                    prepare_dataset(cfg)
                self.assertFalse(Path(cfg['data']['image_dir']).exists())
        cfg, nodes = self.fixture()
        self.write_nodes(cfg, nodes, metadata=False)
        with self.assertRaisesRegex(ValueError, 'ClassLabel metadata'):
            prepare_dataset(cfg)

    def test_invalid_hypothesis_label_filename_or_embedded_reference_is_rejected(self):
        for change in ({'hypothesis': ''}, {'label': 3}, {'filename': '../image.jpg'},
                       {'image': {'bytes': b'', 'path': '1000000.jpg'}},
                       {'image': {'bytes': b'validity_checked_after_reference', 'path': 'different.jpg'}}):
            with self.subTest(change=change):
                cfg, nodes = self.fixture()
                nodes['train'][0].update(change)
                self.write_nodes(cfg, nodes)
                with self.assertRaises(ValueError):
                    prepare_dataset(cfg)
                self.assertEqual(list(Path(cfg['data']['prepared_dir']).glob('*.jsonl')), [])

    def test_repeated_filename_with_changed_image_bytes_is_rejected(self):
        cfg, nodes = self.fixture()
        nodes['train'][1]['image']['bytes'] = nodes['test'][0]['image']['bytes']
        self.write_nodes(cfg, nodes)
        with self.assertRaisesRegex(ValueError, 'inconsistent image bytes'):
            prepare_dataset(cfg)

    def test_cross_split_image_ids_and_identical_image_content_remain_forbidden(self):
        cfg, nodes = self.fixture()
        for row in nodes['test']:
            row['filename'] = '1000000.jpg'
            row['image']['path'] = '1000000.jpg'
        self.write_nodes(cfg, nodes)
        with self.assertRaisesRegex(ValueError, 'image.*occurs across'):
            prepare_dataset(cfg)
        cfg, nodes = self.fixture()
        for row in nodes['test']:
            row['image']['bytes'] = nodes['train'][0]['image']['bytes']
        self.write_nodes(cfg, nodes)
        with self.assertRaisesRegex(ValueError, 'identical image content'):
            prepare_dataset(cfg)

    def test_duplicate_annotations_are_preserved_and_conflicts_audited(self):
        cfg, nodes = self.fixture()
        nodes['train'][1]['hypothesis'] = nodes['train'][0]['hypothesis']
        self.write_nodes(cfg, nodes)
        result = prepare_dataset(cfg)
        self.assertEqual(len(result['train']), 3)
        report = yaml.safe_load((Path(cfg['data']['prepared_dir']) / 'integrity_report.yaml').read_text(encoding='utf8'))
        self.assertEqual(report['retained_duplicate_records'], 1)
        self.assertEqual(report['conflicting_annotation_groups'], 1)
        self.assertEqual(set(report['within_split_duplicates'][0]['annotation_labels'].values()), {0, 1})

    def declare_image_alias(self, cfg, nodes):
        source_bytes = nodes['train'][0]['image']['bytes']
        for row in nodes['test']:
            row['image']['bytes'] = source_bytes
        processed = io.BytesIO()
        with Image.open(io.BytesIO(source_bytes)) as image:
            image.convert('RGB').save(processed, format=cfg['data']['image_format'], quality=cfg['data']['image_quality'])
        declaration = {'splits': ['train', 'test'],
                       'image_ids': {'train': '1000000', 'test': '1000002'},
                       'source_image_sha256': hashlib.sha256(source_bytes).hexdigest(),
                       'processed_image_sha256': hashlib.sha256(processed.getvalue()).hexdigest()}
        cfg['data']['allowed_image_content_overlaps'] = [declaration]
        return declaration

    def test_one_declared_image_alias_preserves_all_rows_and_counts_annotations_once(self):
        cfg, nodes = self.fixture()
        for split, total in (('train', 14), ('test', 15)):
            original = nodes[split][0]
            nodes[split] = [{**copy.deepcopy(original), 'hypothesis': f'{split} distinct annotation {index}', 'label': index % 3}
                            for index in range(total)]
            cfg['data']['expected_split_counts'][split] = total
        declaration = self.declare_image_alias(cfg, nodes)
        self.write_nodes(cfg, nodes)
        with self.assertLogs(level='WARNING') as log:
            result = prepare_dataset(cfg)
        self.assertEqual([len(result[split]) for split in ('train', 'test')], [14, 15])
        audit = self.audit(cfg)['image_integrity']
        self.assertTrue(audit['image_ids_disjoint'])
        self.assertFalse(audit['exact_image_content_disjoint'])
        self.assertEqual(audit['near_duplicate_analysis'], 'not_performed')
        self.assertEqual(len(audit['documented_image_content_overlaps']), 1)
        overlap = audit['documented_image_content_overlaps'][0]
        self.assertEqual(overlap['affected_annotation_counts'], {'train': 14, 'test': 15})
        self.assertEqual(overlap['image_ids'], declaration['image_ids'])
        self.assertEqual(overlap['source_image_sha256'], declaration['source_image_sha256'])
        self.assertEqual(overlap['processed_image_sha256'], declaration['processed_image_sha256'])
        self.assertEqual(sum('Preserving declared SNLI-VE image-content overlap' in line for line in log.output), 1)

    def test_documented_image_alias_requires_exact_ids_splits_and_both_digests(self):
        mutations = ({'image_ids': {'train': '9999999', 'test': '1000002'}},
                     {'splits': ['validation', 'test'], 'image_ids': {'validation': '1000000', 'test': '1000002'}},
                     {'source_image_sha256': '1' * 64}, {'processed_image_sha256': '2' * 64})
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                cfg, nodes = self.fixture()
                declaration = self.declare_image_alias(cfg, nodes)
                declaration.update(mutation)
                self.write_nodes(cfg, nodes)
                with self.assertRaisesRegex(ValueError, 'identical image content'):
                    prepare_dataset(cfg)
                self.assertEqual(list(Path(cfg['data']['prepared_dir']).glob('*.jsonl')), [])

    def test_image_alias_never_exempts_paired_leakage_or_other_image_aliases(self):
        cfg, nodes = self.fixture()
        self.declare_image_alias(cfg, nodes)
        nodes['test'][0]['hypothesis'] = nodes['train'][0]['hypothesis']
        self.write_nodes(cfg, nodes)
        with self.assertRaisesRegex(ValueError, 'Exact text\+image duplicate'):
            prepare_dataset(cfg)
        cfg, nodes = self.fixture()
        self.declare_image_alias(cfg, nodes)
        for row in nodes['validation']:
            row['image']['bytes'] = nodes['train'][0]['image']['bytes']
        self.write_nodes(cfg, nodes)
        with self.assertRaisesRegex(ValueError, 'identical image content'):
            prepare_dataset(cfg)

    def test_image_alias_rejects_changed_parquet_source_digest_on_later_annotation(self):
        cfg, nodes = self.fixture()
        self.declare_image_alias(cfg, nodes)
        self.write_nodes(cfg, nodes)
        result = prepare_dataset(cfg)
        for split in ('train', 'test'):
            changed = copy.deepcopy(result)
            changed[split][-1]['source_image_sha256'] = '3' * 64
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, 'inconsistent source image fingerprint'):
                cross_split_check(changed, cfg)

    def test_changed_provenance_or_source_format_is_rejected_on_loading(self):
        cfg, _ = self.fixture()
        rows = prepare_dataset(cfg)['train']
        for change in ({'source_row': 99}, {'source_filename': '123.jpg'}, {'text_field': 'premise'},
                       {'source_label_index': True}, {'source_image_sha256': 'invalid'},
                       {'original_pair_id': 'fake published ID'}, {'premise': 'forbidden'}):
            with self.subTest(change=change):
                changed = copy.deepcopy(rows)
                changed[0].update(change)
                with self.assertRaises(ValueError):
                    validate_records(changed, cfg, 'train')
        wrong = copy.deepcopy(cfg)
        wrong['data']['snli_format'] = 'jsonl'
        with self.assertRaisesRegex(ValueError, 'source format differs'):
            validate_records(rows, wrong, 'train')

    def test_smoke_limits_batch_parsing_but_declares_all_footer_rows(self):
        cfg, nodes = self.fixture(maximum=1)
        nodes['train'][1]['hypothesis'] = ''
        self.write_nodes(cfg, nodes)
        result = prepare_dataset(cfg)
        self.assertTrue(all(len(rows) == 1 for rows in result.values()))
        audit = self.audit(cfg)
        self.assertEqual(audit['split_inventory']['train']['footer_rows'], 3)
        self.assertEqual(audit['split_inventory']['train']['source_shards'][0]['consumed_rows'], 1)
        self.assertEqual(len(list(Path(cfg['data']['image_dir']).rglob('*.jpg'))), 3)

    def test_parquet_three_class_training_evaluation_and_completed_resume(self):
        from bmrga.engine import evaluation, runner, workflow
        from bmrga.models import encoders
        from test_pipeline_integration import LocalTextBackbone, LocalImageBackbone, local_processors

        cfg, _ = self.fixture()
        cfg['project'].update(output_dir=str(Path(cfg['data']['root']) / 'outputs'), run_name='parquet-smoke')
        cfg['environment'].update(check_on_start=False, probe_on_start=False, require_cuda=False)
        cfg['model'].update(embed_dim=16, metric_rank=8, subprototypes_per_class=2,
                            text_max_length=8, image_size=16, gradient_checkpointing=False, local_files_only=True)
        cfg['training'].update(epochs=1, accumulation_steps=1, cpu_threads=1,
                               persistent_workers=False, use_fused_adamw=False)
        logger = logging.getLogger()
        handlers, level, threads = list(logger.handlers), logger.level, torch.get_num_threads()
        output = io.StringIO()
        try:
            torch.set_num_threads(1)
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output), \
                 patch.object(encoders, '_load_auto', side_effect=lambda name, trust, modality, **kwargs: LocalTextBackbone() if modality == 'text' else LocalImageBackbone()), \
                 patch.object(runner, 'load_processors', side_effect=local_processors), \
                 patch.object(evaluation, 'load_processors', side_effect=local_processors):
                workflow.run(cfg)
                run_dir = Path(cfg['project']['output_dir']) / cfg['project']['run_name']
                summary_path = run_dir / 'evaluation' / 'summary.csv'
                original = summary_path.read_bytes()
                with summary_path.open(encoding='utf8', newline='') as handle:
                    summary = list(csv.DictReader(handle))
                self.assertEqual(len(summary), 1)
                self.assertEqual(summary[0]['decision_rule'], 'argmax')
                self.assertEqual(summary[0]['threshold_applied'], 'False')
                self.assertEqual(summary[0]['accuracy_wilson95_low'], '')
                with (run_dir / 'evaluation' / 'predictions_test.csv').open(encoding='utf8', newline='') as handle:
                    predictions = list(csv.DictReader(handle))
                self.assertEqual(len(predictions), 3)
                self.assertTrue(all(row['group_image_id'] == '1000002' for row in predictions))
                workflow.run(cfg)
                self.assertEqual(summary_path.read_bytes(), original)
        finally:
            for handler in list(logger.handlers):
                if handler not in handlers:
                    handler.close()
                    logger.removeHandler(handler)
            for handler in handlers:
                if handler not in logger.handlers:
                    logger.addHandler(handler)
            logger.setLevel(level)
            torch.set_num_threads(threads)


if __name__ == '__main__':
    unittest.main(verbosity=2)
