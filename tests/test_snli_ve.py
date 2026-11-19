"""SNLI-VE protocol and leakage regressions using small local image fixtures."""
from __future__ import annotations

import copy
import contextlib
import csv
import io
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.data.loader import make_loader
from bmrga.data.prepare import prepare_dataset
from bmrga.data.schema import cross_split_check, validate_records
from bmrga.data.snli_ve import annotation_identity
from bmrga.utils.config import read_config


class SNLIVEDataTests(unittest.TestCase):
    def fixture(self, *, maximum=None):
        parent = ROOT / 'data' / 'snli_ve'
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='.snli-audit-', dir=parent)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        raw = root / 'raw'
        images = raw / 'images'
        images.mkdir(parents=True)
        cfg = read_config('config/snli_ve_jsonl.yaml')
        cfg['data'].update(root=str(root), raw_dir=str(raw),
                           snli_format='jsonl',
                           prepared_dir=str(root / 'prepared'),
                           image_dir=str(root / 'prepared' / 'images'),
                           prepare_log=str(root / 'prepared' / 'preparation.log'),
                           flickr_image_dir=str(images), max_samples_per_split=maximum)
        cfg['data']['annotation_files'] = {split: str(raw / f'{split}.jsonl') for split in ('train', 'validation', 'test')}
        cfg['logging']['tqdm'] = False
        cfg['training'].update(device='cpu', num_workers=0, batch_size=2, eval_batch_size=2)
        nodes = {}
        for index, split in enumerate(cfg['data']['required_splits']):
            image_id = str(1000000 + index)
            Image.new('RGB', (13, 11), (index * 70 + 15, 45, 80)).save(images / f'{image_id}.jpg')
            nodes[split] = [
                {'pairID': f'{image_id}.jpg#0r{number}n', 'Flickr30K_ID': image_id,
                 'sentence2': f'{split} image hypothesis {number}',
                 'gold_label': label, 'sentence1': 'TEXTUAL PREMISE MUST NEVER ENTER INPUT'}
                for number, label in enumerate(cfg['data']['labels'])]
        self.write_nodes(cfg, nodes)
        return cfg, nodes

    def write_nodes(self, cfg, nodes):
        for split, rows in nodes.items():
            Path(cfg['data']['annotation_files'][split]).write_text(
                ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')

    def test_preparation_preserves_image_hypothesis_pairs_and_three_class_loader(self):
        cfg, _ = self.fixture()
        result = prepare_dataset(cfg)
        self.assertEqual({split: len(rows) for split, rows in result.items()}, {'train': 3, 'validation': 3, 'test': 3})
        for split, rows in result.items():
            self.assertEqual([row['label'] for row in rows], [0, 1, 2])
            self.assertEqual(len({row['image_path'] for row in rows}), 1)
            self.assertEqual(len({row['source_id'] for row in rows}), 3)
            self.assertEqual(rows[0]['official_split'], 'dev' if split == 'validation' else split)
            self.assertTrue(all('sentence1' not in row and 'TEXTUAL PREMISE' not in row['text'] for row in rows))
        prepared = Path(cfg['data']['prepared_dir'])
        self.assertEqual(len(list((prepared / 'images').rglob('*.jpg'))), 3)
        audit = yaml.safe_load((prepared / 'snli_ve_audit.yaml').read_text(encoding='utf8'))
        self.assertEqual(audit['status'], 'complete')
        self.assertTrue(audit['image_integrity']['image_ids_disjoint'])
        self.assertTrue(audit['image_integrity']['exact_image_content_disjoint'])
        self.assertFalse(audit['textual_premise_used'])
        self.assertEqual(audit['split_inventory']['validation']['class_counts'], dict.fromkeys(cfg['data']['labels'], 1))
        self.assertTrue(all(item['sha256_scope'] == 'full_file' for item in audit['split_inventory'].values()))

        class Tokenizer:
            def __call__(self, text, max_length, **kwargs):
                return {'input_ids': torch.ones((1, max_length), dtype=torch.long),
                        'attention_mask': torch.ones((1, max_length), dtype=torch.long)}

        class Processor:
            def __call__(self, images, **kwargs):
                return {'pixel_values': torch.zeros((1, 3, 224, 224))}

        batch = next(iter(make_loader(cfg, 'validation', Tokenizer(), Processor(), False)))
        self.assertEqual(batch['labels'].tolist(), [0, 1])
        self.assertEqual(tuple(batch['pixel_values'].shape), (2, 3, 224, 224))
        with self.assertRaises(FileExistsError):
            prepare_dataset(cfg)

    def test_author_image_id_spellings_are_supported_and_must_agree(self):
        for field in ('Flickr30K_ID', 'Flikr30kID', 'Flickr30kID'):
            self.assertEqual(annotation_identity({'pairID': '123.jpg#0r1e', field: 123}), ('123.jpg#0r1e', '123'))
        with self.assertRaisesRegex(ValueError, 'conflict'):
            annotation_identity({'pairID': '123.jpg#0r1e', 'Flickr30K_ID': '123', 'Flikr30kID': '456'})
        for image_id in ('../123', '123/45', 'C:\\images\\123', True):
            with self.subTest(image_id=image_id), self.assertRaises(ValueError):
                annotation_identity({'pairID': '123.jpg#0r1e', 'Flickr30K_ID': image_id})

    def test_smoke_streaming_never_parses_tail_and_reports_prefix_hash(self):
        cfg, _ = self.fixture(maximum=1)
        for filename in cfg['data']['annotation_files'].values():
            with Path(filename).open('a', encoding='utf8') as handle:
                handle.write('{INVALID JSON TAIL\n')
        result = prepare_dataset(cfg)
        self.assertTrue(all(len(rows) == 1 for rows in result.values()))
        audit = yaml.safe_load((Path(cfg['data']['prepared_dir']) / 'snli_ve_audit.yaml').read_text(encoding='utf8'))
        self.assertTrue(all(item['sha256_scope'] == 'consumed_prefix' for item in audit['split_inventory'].values()))

    def test_invalid_annotations_fail_without_published_manifests(self):
        for change in ({'gold_label': '-'}, {'sentence2': ''}, {'Flickr30K_ID': '../1000000'}, {'pairID': 'bad'}):
            with self.subTest(change=change):
                cfg, nodes = self.fixture()
                nodes['train'][0].update(change)
                self.write_nodes(cfg, nodes)
                with self.assertRaises(ValueError):
                    prepare_dataset(cfg)
                self.assertEqual(list(Path(cfg['data']['prepared_dir']).glob('*.jsonl')), [])
        cfg, _ = self.fixture()
        cfg['data']['snli_max_line_bytes'] = 20
        with self.assertRaisesRegex(ValueError, 'snli_max_line_bytes'):
            prepare_dataset(cfg)

    def test_duplicate_json_field_and_missing_image_fail(self):
        cfg, _ = self.fixture()
        Path(cfg['data']['annotation_files']['train']).write_text('{"pairID":"123.jpg#0r1e","pairID":"456.jpg#0r1e"}\n', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Duplicate SNLI-VE JSON field'):
            prepare_dataset(cfg)
        cfg, _ = self.fixture()
        (Path(cfg['data']['flickr_image_dir']) / '1000000.jpg').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'no image premise'):
            prepare_dataset(cfg)

    def test_repeated_image_id_and_same_content_across_splits_are_rejected(self):
        cfg, nodes = self.fixture()
        for row in nodes['test']:
            row['Flickr30K_ID'] = '1000000'
            row['pairID'] = row['pairID'].replace('1000002.jpg#0', '1000000.jpg#1')
        self.write_nodes(cfg, nodes)
        with self.assertRaisesRegex(ValueError, 'image.*occurs across'):
            prepare_dataset(cfg)
        cfg, _ = self.fixture()
        image_root = Path(cfg['data']['flickr_image_dir'])
        (image_root / '1000002.jpg').write_bytes((image_root / '1000000.jpg').read_bytes())
        with self.assertRaisesRegex(ValueError, 'identical image content'):
            prepare_dataset(cfg)

    def test_loaded_manifest_rejects_changed_provenance_and_cross_split_image_id(self):
        cfg, _ = self.fixture()
        result = prepare_dataset(cfg)
        for change in ({'text_field': 'sentence1'}, {'source_label': 'neutral'}, {'sentence1': 'leaked premise'}, {'image_id': '../id'}):
            rows = copy.deepcopy(result['train'])
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_records(rows, cfg, 'train')
        result['test'][0].update(image_id='1000000', id='1000000.jpg#NEW', source_id='1000000.jpg#NEW', original_pair_id='1000000.jpg#NEW')
        with self.assertRaisesRegex(ValueError, 'image.*occurs across'):
            cross_split_check(result, cfg)

    def test_official_annotation_duplicates_and_conflicting_labels_are_audited_without_cleaning(self):
        cfg, nodes = self.fixture()
        nodes['train'][1]['sentence2']=nodes['train'][0]['sentence2']
        self.write_nodes(cfg,nodes)
        result=prepare_dataset(cfg)
        self.assertEqual(len(result['train']),3)
        self.assertEqual([row['label'] for row in result['train']],[0,1,2])
        report=yaml.safe_load((Path(cfg['data']['prepared_dir'])/'integrity_report.yaml').read_text(encoding='utf8'))
        self.assertEqual(report['retained_duplicate_records'],1)
        self.assertEqual(report['conflicting_annotation_groups'],1)
        group=report['within_split_duplicates'][0]
        self.assertEqual(set(group['annotation_labels'].values()),{0,1})
        self.assertTrue(group['conflicting_labels'])
        strict=copy.deepcopy(cfg)
        strict['data']['within_split_duplicates']='error'
        with self.assertRaisesRegex(ValueError,'duplicate text\+image sample'):
            validate_records(result['train'],strict,'train')
        with self.assertRaisesRegex(ValueError,'duplicate record ID'):
            validate_records([result['train'][0],result['train'][0].copy()],cfg,'train')
        changed=copy.deepcopy(result['train'])
        changed[1].update(id='1000000.jpg#forged',source_id='1000000.jpg#forged')
        with self.assertRaisesRegex(ValueError,'identity mismatch'):
            validate_records(changed,cfg,'train')
        repeated=copy.deepcopy(result)
        repeated['train'].append(copy.deepcopy(result['train'][0]))
        repeated['train'][-1]['text']='changed hypothesis cannot hide the repeated pair ID'
        with self.assertRaisesRegex(ValueError,'duplicate source pair ID'):
            cross_split_check(repeated,cfg)

    def test_three_class_prepare_train_evaluate_and_completed_resume(self):
        # Only pretrained loaders are substituted: the data adapter, production
        # network/geometry, optimizer, checkpoints and evaluation are exercised.
        from bmrga.engine import evaluation, runner, workflow
        from bmrga.models import encoders
        from test_pipeline_integration import LocalTextBackbone, LocalImageBackbone, local_processors

        cfg,_=self.fixture()
        cfg['project'].update(output_dir=str(Path(cfg['data']['root'])/'outputs'),run_name='snli-smoke')
        cfg['environment'].update(check_on_start=False,probe_on_start=False,require_cuda=False)
        cfg['model'].update(embed_dim=16,metric_rank=8,subprototypes_per_class=2,
                            text_max_length=8,image_size=16,gradient_checkpointing=False,local_files_only=True)
        cfg['training'].update(epochs=1,precision='fp32',accumulation_steps=1,cpu_threads=1,
                               persistent_workers=False,use_fused_adamw=False)
        logger=logging.getLogger()
        handlers=list(logger.handlers)
        level=logger.level
        threads=torch.get_num_threads()
        output=io.StringIO()
        def load_backbone(name,trust,*,modality,**kwargs):
            return LocalTextBackbone() if modality=='text' else LocalImageBackbone()
        try:
            torch.set_num_threads(1)
            with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output), \
                 patch.object(encoders,'_load_auto',side_effect=load_backbone), \
                 patch.object(runner,'load_processors',side_effect=local_processors), \
                 patch.object(evaluation,'load_processors',side_effect=local_processors):
                workflow.run(cfg)
                run_dir=Path(cfg['project']['output_dir'])/cfg['project']['run_name']
                self.assertTrue((run_dir/'best.pt').is_file())
                self.assertTrue((run_dir/'last.pt').is_file())
                summary_path=run_dir/'evaluation'/'summary.csv'
                before=summary_path.read_bytes()
                with summary_path.open(encoding='utf8',newline='') as handle:
                    summary=list(csv.DictReader(handle))
                self.assertEqual(len(summary),1)
                self.assertEqual(summary[0]['split'],'test')
                for index in range(3):
                    self.assertIn(f'class_{index}_f1_score',summary[0])
                with (run_dir/'evaluation'/'predictions_test.csv').open(encoding='utf8',newline='') as handle:
                    predictions=list(csv.DictReader(handle))
                self.assertEqual(len(predictions),3)
                self.assertTrue(all(row['group_image_id']=='1000002' for row in predictions))
                self.assertTrue(all(all(f'prob_{index}' in row for index in range(3)) for row in predictions))
                workflow.run(cfg)
                self.assertEqual(summary_path.read_bytes(),before)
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
