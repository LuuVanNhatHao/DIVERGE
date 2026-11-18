"""Small deterministic data-contract regressions; no downloads or benchmark metrics."""
from __future__ import annotations

import io
import copy
import json
import os
import subprocess
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.data.loader import make_loader
from bmrga.data.prepare import (
    _extract_zips, _mm_label, _pick_variant, _records_with_splits,
    _resolve_mm_image, prepare_dataset,
)
from bmrga.data.schema import cross_split_check, fingerprint, validate_records, mm_article_identity
from bmrga.utils.config import dataset_path, read_config, validate_data_paths


class DataContractTests(unittest.TestCase):
    def setUp(self):
        self.roots = {}
        self.root = None

    def fixture_root(self, dataset):
        if dataset not in self.roots:
            temp = tempfile.TemporaryDirectory(prefix='.data-audit-', dir=ROOT / 'data' / dataset)
            self.addCleanup(temp.cleanup)
            self.roots[dataset] = Path(temp.name)
        self.root = self.roots[dataset]
        (self.root / 'raw').mkdir(exist_ok=True)
        return self.root

    def config(self, dataset='mm_health'):
        cfg = read_config(str(ROOT / 'config' / f'{dataset}.yaml'))
        # Historical strict-adapter cases remain official-mode regressions.
        # Clean-protocol cases enable the separate mode explicitly.
        if dataset=='mm_health':cfg['data']['split_protocol']='official'
        self.fixture_root(dataset)
        cfg['data'].update(
            storage_root='data',
            root=str(self.root),
            raw_dir=str(self.root / 'raw'), prepared_dir=str(self.root / 'prepared'),
            image_dir=str(self.root / 'prepared' / 'images'), max_samples_per_split=2,
            prepare_log=str(self.root / 'prepared' / 'preparation.log'),
        )
        cfg['logging']['tqdm'] = False
        cfg['training'].update(num_workers=0, batch_size=2, eval_batch_size=2)
        cfg['project']['output_dir'] = str(self.root / 'outputs')
        if dataset == 'mm_health':
            extracted = self.root / 'raw' / 'extracted'
            cfg['data'].update(
                raw_json=str(self.root / 'raw' / 'raw.json'), extracted_image_root=str(extracted),
                archives=[str(self.root / 'raw' / 'human_data.zip'), str(self.root / 'raw' / 'machine_data.zip')],
                image_search_roots=[str(extracted / 'human_data'), str(extracted / 'machine_data'), str(extracted)],
            )
        else:
            cfg['data']['parquet_dir'] = str(self.root / 'raw' / 'data')
        return cfg

    def image(self, name, color):
        path = self.root / 'raw' / 'images' / f'{name}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (12, 12), color).save(path)
        return path

    def manifest(self, split, label=0, source_id=None):
        row = {'id': f'{split}-0', 'text': f'Article {split}',
               'image_path': str(self.image(split, (30, 70, 90))),
               'label': label, 'split': split}
        if source_id is not None:
            row['source_id'] = source_id
        return row

    def mm_source(self, cfg, duplicate_pair=False, duplicate_source=False, numeric=False):
        content = {'publisher': {}}
        first_image = None
        for i, split in enumerate(cfg['data']['required_splits']):
            rows = []
            for j in range(2):
                image = self.image(f'{split}-{j}', (20 + i * 40, 50 + j * 40, 90))
                first_image = first_image or image
                row = {'id': f'{split}-{j}', 'text': {'original': f'{split} article {j}'},
                       'image': {'original': [str(image)]},
                       'label': j if numeric else cfg['data']['labels'][j], 'source': 'publisher'}
                if split == 'test' and j == 0:
                    if duplicate_pair:
                        row['text']['original'] = 'train article 0'
                        row['image']['original'] = [str(first_image)]
                    if duplicate_source:
                        row['id'] = 'train-0'
                rows.append(row)
            content['publisher'][split] = rows
        Path(cfg['data']['raw_json']).write_text(json.dumps(content), encoding='utf8')

    def test_normalized_contract_rejects_wrong_split_label_and_bad_image(self):
        cfg = self.config('mirage_news')
        row = self.manifest('train')
        validate_records([row], cfg, 'train')
        for change in ({'split': 'test'}, {'label': '0'}, {'label': True}, {'id': ''}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_records([{**row, **change}], cfg, 'train')
        Path(row['image_path']).write_bytes(b'not an image')
        with self.assertRaisesRegex(ValueError, 'fully decode'):
            validate_records([row], cfg, 'train')

    def test_duplicate_record_and_article_ids_raise(self):
        cfg = self.config()
        row = self.manifest('train', source_id='article')
        with self.assertRaisesRegex(ValueError, 'duplicate record ID'):
            validate_records([row, row.copy()], cfg, 'train')
        self.mm_source(cfg)
        source = Path(cfg['data']['raw_json'])
        content = json.loads(source.read_text(encoding='utf8'))
        content['publisher']['train'][1]['id'] = content['publisher']['train'][0]['id']
        source.write_text(json.dumps(content), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Duplicate MM-Health source article'):
            prepare_dataset(cfg)

    def test_invalid_data_yaml_is_rejected(self):
        cfg = self.config()
        cases = [
            {'max_samples_per_split': 0}, {'max_samples_per_split': True},
            {'test_splits': ['train']}, {'test_splits': ['../test']},
            {'raw_label_mapping': {0: 'reliable'}},
            {'raw_label_mapping': {'0': 'unknown'}}, {'image_index': -1},
            {'text_variant': 'generated'}, {'image_variant': 'generated'},
        ]
        for change in cases:
            with self.subTest(change=change):
                invalid = {**cfg, 'data': {**cfg['data'], **change}}
                path = self.root / 'invalid.yaml'
                path.write_text(yaml.safe_dump(invalid), encoding='utf8')
                with self.assertRaises(ValueError):
                    read_config(str(path))

    def test_missing_fields_and_conflicting_splits_are_not_silently_dropped(self):
        node = {'id': 'article', 'text': 'text', 'image': 'image', 'label': 'reliable'}
        self.assertEqual(list(_records_with_splits({'publisher': {'val': [node]}}))[0][0], 'validation')
        bad_nodes = [
            {'train': [{k: v for k, v in node.items() if k != 'label'}]},
            {'train': [{**node, 'split': 'test'}]},
            {'train': [{**node, 'set': 'mystery'}]},
            {'train': {'test': [node]}},
            {'train': [node, {'id': 'broken', 'split': 'train'}]},
            {'train': [node, {}]},
            {'train': [node, 'broken']},
            [node],
        ]
        for bad in bad_nodes:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(_records_with_splits(bad))

    def test_mm_numeric_labels_require_explicit_mapping(self):
        cfg = self.config()
        cfg['data']['raw_label_mapping'] = None
        for value in (0, 1, '0', '1', True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _mm_label(value, cfg)
        # This polarity is now supported by raw records matched to official
        # Task 1 few-shot examples; the regression remains a tiny fixture.
        cfg['data']['raw_label_mapping'] = {'0': 'unreliable', '1': 'reliable'}
        self.assertEqual(_mm_label(0, cfg), 1)
        self.assertEqual(_mm_label('1', cfg), 0)
        self.assertEqual(_mm_label('reliable', cfg), 0)
        self.assertEqual(_mm_label('unreliable', cfg), 1)
        with self.assertRaisesRegex(ValueError, 'no entry'):
            _mm_label(2, cfg)

    def test_variant_selection_is_explicit(self):
        self.assertEqual(_pick_variant({'original': ['a', 'b']}, 'original', 'image', 1), 'b')
        for value, kind, index in (([], 'image', 0), (['a'], 'text', 0), ('a', 'image', 1), ('a', 'text', 0)):
            with self.subTest(value=value, kind=kind), self.assertRaises(ValueError):
                _pick_variant(value, 'original', kind, index)
        with self.assertRaisesRegex(ValueError, 'variant'):
            _pick_variant({'other': 'a'}, 'original', 'text')

    def test_yaml_and_manifest_paths_cannot_escape_the_dataset(self):
        cfg = self.config()
        validate_data_paths(cfg)
        escaped = str(ROOT / 'outputs' / 'outside-data')
        for key, value in (
            ('root', str(ROOT)), ('raw_dir', escaped), ('prepared_dir', escaped),
            ('image_dir', escaped), ('raw_json', escaped), ('archives', [escaped]),
            ('extracted_image_root', escaped), ('image_search_roots', [escaped]),
            ('prepare_log', escaped),
        ):
            invalid = {**cfg, 'data': {**cfg['data'], key: value}}
            path = self.root / 'escaped.yaml'
            path.write_text(yaml.safe_dump(invalid), encoding='utf8')
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_config(str(path))
        with self.assertRaises(ValueError):
            dataset_path(cfg, str(self.root / 'raw' / '..' / '..' / 'escape.png'))
        row = self.manifest('train', source_id='article')
        row['image_path'] = str(ROOT / 'README.md')
        with self.assertRaises(ValueError):
            validate_records([row], cfg, 'train')

    def test_flat_dataset_root_accepts_preextracted_layout_and_protects_sources(self):
        cfg = self.config()
        cfg['data'].update(raw_dir=str(self.root), raw_json=str(self.root/'metadata.json'),
                           extracted_image_root=str(self.root), image_search_roots=[str(self.root)],
                           archives=[], auto_extract_archives=False)
        validate_data_paths(cfg)
        invalid = copy.deepcopy(cfg)
        invalid['data']['raw_json'] = str(self.root/'prepared'/'metadata.json')
        with self.assertRaises(ValueError):
            validate_data_paths(invalid)
        invalid = copy.deepcopy(cfg)
        invalid['data']['auto_extract_archives'] = True
        with self.assertRaises(ValueError):
            validate_data_paths(invalid)

    def test_storage_root_keeps_dataset_identity_with_published_directory_names(self):
        cfg = self.config()
        with tempfile.TemporaryDirectory(prefix='.storage-audit-', dir=ROOT) as folder:
            storage = Path(folder)
            cfg['data']['storage_root'] = str(storage)
            cfg['data']['root'] = str(storage/'MM-Health')
            self.assertEqual(dataset_path(cfg,str(storage/'MM-Health'/'image.jpg')),
                             (storage/'MM-Health'/'image.jpg').resolve())
            cfg['data']['root'] = str(storage/'Mirage-news')
            with self.assertRaises(ValueError):
                dataset_path(cfg,str(storage/'Mirage-news'/'image.jpg'))

    def test_configured_official_split_membership_cannot_be_reduced(self):
        for dataset in ('mirage_news', 'mm_health'):
            cfg = self.config(dataset)
            required = cfg['data']['required_splits']
            cases = [
                {'required_splits': required[:-1], 'test_splits': cfg['data']['test_splits'][:-1]},
                {'required_splits': required + ['extra_test'], 'test_splits': cfg['data']['test_splits'] + ['extra_test']},
            ]
            for change in cases:
                invalid = {**cfg, 'data': {**cfg['data'], **change}}
                path = self.root / 'membership.yaml'
                path.write_text(yaml.safe_dump(invalid), encoding='utf8')
                with self.subTest(dataset=dataset, change=change), self.assertRaises(ValueError):
                    read_config(str(path))

    def test_symlink_escape_is_rejected_when_os_supports_symlinks(self):
        cfg = self.config()
        outside = tempfile.TemporaryDirectory(prefix='.outside-audit-', dir=ROOT / 'data' / 'mm_health')
        self.addCleanup(outside.cleanup)
        link = self.root / 'linked-outside'
        try:
            link.symlink_to(Path(outside.name), target_is_directory=True)
        except OSError as exc:
            self.skipTest(f'Local OS cannot create test symlinks: {exc}')
        self.addCleanup(link.unlink)
        with self.assertRaises(ValueError):
            dataset_path(cfg, str(link / 'image.png'))
        # A safe configured parent does not make a symlinked manifest file safe.
        external_manifest = Path(outside.name) / 'train.jsonl'
        row = self.manifest('train', source_id='article')
        external_manifest.write_text(json.dumps(row) + '\n', encoding='utf8')
        prepared = Path(cfg['data']['prepared_dir'])
        prepared.mkdir(parents=True)
        manifest_link = prepared / 'train.jsonl'
        manifest_link.symlink_to(external_manifest)
        self.addCleanup(manifest_link.unlink)
        with self.assertRaisesRegex(ValueError, 'remain under'):
            make_loader(cfg, 'train', None, None, train=False)

    def test_pair_and_article_leakage_are_detected(self):
        cfg = self.config()
        train = self.manifest('train', source_id='article-a')
        test = {**train, 'id': 'test-0', 'split': 'test', 'source_id': 'article-b'}
        with self.assertRaisesRegex(ValueError, 'Exact text\+image duplicate'):
            cross_split_check({'train': [train], 'test': [test]}, cfg)
        test.update(text='different text', source_id='article-a')
        with self.assertRaisesRegex(ValueError, 'Source article'):
            cross_split_check({'train': [train], 'test': [test]}, cfg)
        self.assertNotEqual(fingerprint(train), fingerprint({**train, 'text': train['text'].upper()}))

    def test_within_split_content_duplicates_raise_for_different_ids(self):
        cfg = self.config()
        first = self.manifest('train', source_id='article-a')
        second = {**first, 'id': 'different-id', 'source_id': 'article-b'}
        with self.assertRaisesRegex(ValueError, 'duplicate|Duplicate'):
            cross_split_check({'train': [first, second]}, cfg)

    def test_mm_preparation_preserves_two_records_per_official_split(self):
        cfg = self.config()
        self.mm_source(cfg)
        result = prepare_dataset(cfg)
        self.assertEqual(set(result), set(cfg['data']['required_splits']))
        for split, rows in result.items():
            self.assertEqual(len(rows), 2)
            self.assertEqual([r['label'] for r in rows], [0, 1])
            expected=[mm_article_identity('publisher',f'{split}-{index}') for index in range(2)]
            self.assertEqual([r['source_id'] for r in rows], expected)
            self.assertEqual([r['id'] for r in rows], expected)
            self.assertEqual([r['original_id'] for r in rows], [f'{split}-0',f'{split}-1'])
            self.assertTrue(all(r['source_group']=='publisher' for r in rows))
            self.assertTrue(all(r['text_variant'] == 'original' and r['image_index'] == 0 for r in rows))
            self.assertTrue((Path(cfg['data']['prepared_dir']) / f'{split}.jsonl').is_file())
        snapshot=yaml.safe_load((Path(cfg['data']['prepared_dir'])/'preparation_config.yaml').read_text(encoding='utf8'))
        self.assertEqual(snapshot,{'data':cfg['data']})

    def test_mm_numeric_source_id_retains_exact_raw_value_and_composite_identity(self):
        cfg = self.config()
        self.mm_source(cfg)
        source = Path(cfg['data']['raw_json'])
        content = json.loads(source.read_text(encoding='utf8'))
        content['publisher']['train'][0]['id'] = 123
        source.write_text(json.dumps(content), encoding='utf8')
        first = prepare_dataset(cfg)['train'][0]
        self.assertEqual(first['id'], mm_article_identity('publisher',123))
        self.assertEqual(first['source_id'], mm_article_identity('publisher',123))
        self.assertEqual(first['original_id'], 123)
        self.assertIs(type(first['original_id']),int)
        self.assertTrue(Path(first['image_path']).is_relative_to(Path(cfg['data']['prepared_dir'])))

    def test_mm_verified_numeric_mapping_is_applied_without_reassigning_splits(self):
        cfg=self.config()
        cfg['data']['raw_label_mapping']={'0':'unreliable','1':'reliable'}
        self.mm_source(cfg,numeric=True)
        result=prepare_dataset(cfg)
        for split,rows in result.items():
            self.assertEqual([row['source_label'] for row in rows],[0,1])
            self.assertEqual([row['label'] for row in rows],[1,0])
            self.assertEqual([row['split'] for row in rows],[split,split])
            self.assertEqual([row['original_id'] for row in rows],[f'{split}-0',f'{split}-1'])

    def test_mm_source_local_ids_do_not_collide_across_sources(self):
        cfg=self.config()
        content={}
        for source_index,source_group in enumerate(('source-A','source-B')):
            content[source_group]={}
            for split_index,split in enumerate(cfg['data']['required_splits']):
                image=self.image(f'{source_group}-{split}',(30+source_index*60,40+split_index*50,90))
                content[source_group][split]=[{
                    'id':split_index,'source':source_group,'label':cfg['data']['labels'][source_index],
                    'text':{'original':f'{source_group} {split} article'},
                    'image':{'original':[str(image)]}}]
        Path(cfg['data']['raw_json']).write_text(json.dumps(content),encoding='utf8')
        result=prepare_dataset(cfg)
        for split_index,split in enumerate(cfg['data']['required_splits']):
            self.assertEqual(len(result[split]),2)
            self.assertEqual([row['original_id'] for row in result[split]],[split_index,split_index])
            self.assertEqual({row['source_group'] for row in result[split]},{'source-A','source-B'})
            self.assertEqual(len({row['source_id'] for row in result[split]}),2)
        # Reusing a raw ID in the SAME source across splits remains leakage.
        invalid=copy.deepcopy(cfg)
        invalid['data'].update(prepared_dir=str(self.root/'id-leak'),
            image_dir=str(self.root/'id-leak'/'images'),prepare_log=str(self.root/'id-leak'/'preparation.log'))
        content['source-A']['test'][0]['id']=0
        Path(cfg['data']['raw_json']).write_text(json.dumps(content),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'Source article'):
            prepare_dataset(invalid)
        self.assertEqual(list((self.root/'id-leak').glob('*.jsonl')),[])

    def test_mm_identity_encoding_and_source_provenance_are_explicit(self):
        first=mm_article_identity('source::part','article')
        second=mm_article_identity('source','part::article')
        self.assertNotEqual(first,second)
        self.assertEqual(json.loads(first),['source::part','article'])
        cfg=self.config()
        row=self.manifest('train',source_id=mm_article_identity('source',7))
        row.update(id=mm_article_identity('source',7),original_id=7,source_group='source')
        validate_records([row],cfg,'train')
        with self.assertRaisesRegex(ValueError,'identity.*provenance'):
            validate_records([{**row,'original_id':8}],cfg,'train')
        self.mm_source(cfg)
        source=Path(cfg['data']['raw_json'])
        content=json.loads(source.read_text(encoding='utf8'))
        content['publisher']['train'][0]['source']='other-source'
        source.write_text(json.dumps(content),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'conflicts with metadata ancestry'):
            prepare_dataset(cfg)

    def test_documented_mirage_real_test_pair_overlap_is_retained_and_logged(self):
        cfg=self.config('mirage_news')
        cfg['data']['allowed_test_pair_overlaps']=[['test2_bbc_dalle','test4_bbc_sdxl']]
        first=self.manifest('test2_bbc_dalle',label=0)
        second={**first,'id':'test4-real','split':'test4_bbc_sdxl'}
        with self.assertLogs(level='WARNING') as logged:
            cross_split_check({'test2_bbc_dalle':[first],'test4_bbc_sdxl':[second]},cfg)
        self.assertTrue(any('1 shared real paired samples retained' in value for value in logged.output))
        self.assertEqual(first['split'],'test2_bbc_dalle')
        self.assertEqual(second['split'],'test4_bbc_sdxl')

    def test_test_overlap_exception_does_not_allow_fake_training_or_other_test_leakage(self):
        cfg=self.config('mirage_news')
        cfg['data']['allowed_test_pair_overlaps']=[['test2_bbc_dalle','test4_bbc_sdxl']]
        first=self.manifest('test2_bbc_dalle',label=0)
        for left,right,label in (('test2_bbc_dalle','test4_bbc_sdxl',1),
                                 ('test2_bbc_dalle','test5_cnn_sdxl',0),
                                 ('train','test4_bbc_sdxl',0),('validation','test4_bbc_sdxl',0)):
            one={**first,'split':left,'label':label}
            two={**first,'split':right,'id':'other-row','label':label}
            with self.subTest(left=left,right=right,label=label),self.assertRaisesRegex(ValueError,'Exact text\\+image duplicate'):
                cross_split_check({left:[one],right:[two]},cfg)
        second={**first,'id':'test4-real','split':'test4_bbc_sdxl'}
        repeated={**second,'id':'test4-repeated'}
        with self.assertRaisesRegex(ValueError,'duplicate text\\+image sample'):
            cross_split_check({'test2_bbc_dalle':[first],'test4_bbc_sdxl':[second,repeated]},cfg)
        third={**first,'id':'test5-real','split':'test5_cnn_sdxl'}
        with self.assertRaisesRegex(ValueError,'Exact text\\+image duplicate'):
            cross_split_check({'test2_bbc_dalle':[first],'test4_bbc_sdxl':[second],
                               'test5_cnn_sdxl':[third]},cfg)

    def test_no_manifests_published_when_any_split_leaks(self):
        for key in ('duplicate_pair', 'duplicate_source'):
            with self.subTest(key=key):
                cfg = self.config()
                cfg['data']['prepared_dir'] = str(self.root / key)
                cfg['data']['image_dir'] = str(self.root / key / 'images')
                cfg['data']['prepare_log'] = str(self.root / key / 'preparation.log')
                self.mm_source(cfg, **{key: True})
                with self.assertRaises(ValueError):
                    prepare_dataset(cfg)
                self.assertEqual(list(Path(cfg['data']['prepared_dir']).glob('*.jsonl')), [])

    def test_existing_preparation_cannot_be_overwritten_by_a_rerun(self):
        cfg = self.config()
        self.mm_source(cfg)
        rows = prepare_dataset(cfg)
        image = Path(rows['train'][0]['image_path'])
        original = image.read_bytes()
        manifest = Path(cfg['data']['prepared_dir']) / 'train.jsonl'
        original_manifest = manifest.read_bytes()
        self.mm_source(cfg, duplicate_pair=True)
        with self.assertRaisesRegex(FileExistsError, 'never overwritten'):
            prepare_dataset(cfg)
        self.assertEqual(image.read_bytes(), original)
        self.assertEqual(manifest.read_bytes(), original_manifest)

    def test_prepare_entrypoint_accepts_one_yaml_and_logs_completion(self):
        cfg = self.config()
        self.mm_source(cfg)
        config_path = self.root / 'fixture.yaml'
        config_path.write_text(yaml.safe_dump(cfg), encoding='utf8')
        result = subprocess.run(
            [sys.executable, 'scripts/prepare_data.py', str(config_path)], cwd=ROOT,
            capture_output=True, text=True, timeout=60,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Preprocessing COMPLETE', result.stderr)
        self.assertTrue((Path(cfg['data']['prepared_dir']) / 'test.jsonl').is_file())

    def test_mm_numeric_label_fails_before_manifest_publication(self):
        cfg = self.config()
        cfg['data']['raw_label_mapping'] = None
        self.mm_source(cfg, numeric=True)
        with self.assertRaisesRegex(ValueError, 'audited'):
            prepare_dataset(cfg)
        self.assertEqual(list(Path(cfg['data']['prepared_dir']).glob('*.jsonl')), [])

    def test_mm_source_image_cannot_resolve_outside_configured_dataset(self):
        cfg = self.config()
        outside = tempfile.TemporaryDirectory(prefix='.outside-audit-', dir=ROOT / 'data' / 'mm_health')
        self.addCleanup(outside.cleanup)
        image = Path(outside.name) / 'outside.png'
        Image.new('RGB', (12, 12), 'red').save(image)
        with self.assertRaises(ValueError):
            _resolve_mm_image(str(image), Path(cfg['data']['raw_dir']),
                              Path(cfg['data']['extracted_image_root']), {}, cfg=cfg)

    def test_mm_strict_relative_image_resolution_preserves_reference(self):
        cfg = self.config()
        extracted = Path(cfg['data']['extracted_image_root'])
        image = extracted / 'human_data' / 'publisher' / 'article.png'
        image.parent.mkdir(parents=True)
        Image.new('RGB', (12, 12), 'green').save(image)
        self.assertEqual(
            _resolve_mm_image('human_data/publisher/article.png', Path(cfg['data']['raw_dir']),
                              extracted, {}, cfg=cfg), image.resolve(),
        )
        with self.assertRaises(FileNotFoundError):
            _resolve_mm_image('incorrect-directory/article.png', Path(cfg['data']['raw_dir']),
                              extracted, {'article.png': [image]}, cfg=cfg)

    def test_smoke_limit_refuses_unbounded_archive_extraction(self):
        cfg = self.config()
        cfg['data']['auto_extract_archives'] = True
        with self.assertRaisesRegex(ValueError, 'smoke|sample|limit'):
            _extract_zips(cfg)

    def test_smoke_metadata_budget_is_checked_before_processing_images(self):
        cfg = self.config()
        self.mm_source(cfg)
        cfg['data']['max_smoke_metadata_bytes'] = 64
        with self.assertRaisesRegex(ValueError, 'metadata|smoke|budget'):
            prepare_dataset(cfg)
        self.assertEqual(list(Path(cfg['data']['prepared_dir']).glob('*.jsonl')), [])
        self.assertFalse(Path(cfg['data']['image_dir']).exists())

    def test_duplicate_metadata_json_keys_raise_before_any_sample_is_written(self):
        cfg = self.config()
        self.mm_source(cfg)
        source = Path(cfg['data']['raw_json'])
        content = source.read_text(encoding='utf8')
        content = content.replace('"label": "reliable"', '"label": "unreliable", "label": "reliable"', 1)
        source.write_text(content, encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Duplicate MM-Health JSON key'):
            prepare_dataset(cfg)
        self.assertFalse(Path(cfg['data']['image_dir']).exists())

    def test_archive_extraction_checks_data_crc_and_duplicate_destinations(self):
        cfg = self.config()
        cfg['data'].update(auto_extract_archives=True, max_samples_per_split=None)
        archive = self.root / 'raw' / 'human_data.zip'
        image = self.image('archive', 'green')
        payload = image.read_bytes()
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as handle:
            handle.writestr('publisher/article.png', payload)
        cfg['data']['archives'] = [str(archive)]
        _extract_zips(cfg)
        destination = Path(cfg['data']['extracted_image_root']) / 'human_data' / 'publisher' / 'article.png'
        self.assertEqual(destination.read_bytes(), payload)
        damaged = bytearray(payload)
        damaged[0] ^= 1
        destination.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, 'CRC mismatch'):
            _extract_zips(cfg)
        self.assertEqual(destination.read_bytes(), bytes(damaged))
        # Change stored member bytes while preserving central-directory CRC metadata.
        corrupt = self.root / 'raw' / 'corrupt.zip'
        with zipfile.ZipFile(corrupt, 'w', compression=zipfile.ZIP_STORED) as handle:
            handle.writestr('article.png', payload)
        with zipfile.ZipFile(corrupt) as handle:
            member = handle.getinfo('article.png')
        raw_bytes = bytearray(corrupt.read_bytes())
        filename_length, extra_length = struct.unpack_from('<HH', raw_bytes, member.header_offset + 26)
        data_offset = member.header_offset + 30 + filename_length + extra_length
        raw_bytes[data_offset] ^= 1
        corrupt.write_bytes(raw_bytes)
        cfg['data']['archives'] = [str(corrupt)]
        with self.assertRaises((zipfile.BadZipFile, ValueError, RuntimeError)):
            _extract_zips(cfg)
        duplicate = self.root / 'raw' / 'duplicate.zip'
        with zipfile.ZipFile(duplicate, 'w') as handle:
            handle.writestr('article.png', payload)
            handle.writestr('./article.png', payload)
        cfg['data']['archives'] = [str(duplicate)]
        with self.assertRaisesRegex(ValueError, 'duplicate|Duplicate'):
            _extract_zips(cfg)

    def local_processors(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, SiglipImageProcessor
        backend = Tokenizer(WordLevel(
            {'[PAD]': 0, '[UNK]': 1, 'article': 2, 'train': 3, '0': 4, '1': 5}, unk_token='[UNK]',
        ))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]')
        size = read_config(str(ROOT / 'config' / 'mm_health.yaml'))['model']['image_size']
        processor = SiglipImageProcessor(size={'height': size, 'width': size})
        return tokenizer, processor

    def test_mm_one_batch_keeps_source_ids_text_labels_and_image_correspondence(self):
        import torch
        cfg = self.config()
        self.mm_source(cfg)
        rows = prepare_dataset(cfg)['train']
        tokenizer, processor = self.local_processors()
        batch = next(iter(make_loader(cfg, 'train', tokenizer, processor, train=False)))
        self.assertEqual(batch['id'], [mm_article_identity('publisher','train-0'),mm_article_identity('publisher','train-1')])
        self.assertEqual(batch['labels'].tolist(), [0, 1])
        size = cfg['model']['image_size']
        self.assertEqual(tuple(batch['pixel_values'].shape), (2, 3, size, size))
        self.assertEqual(tuple(batch['input_ids'].shape), (2, cfg['model']['text_max_length']))
        self.assertEqual(batch['pixel_values'].dtype, torch.float32)
        self.assertTrue(torch.isfinite(batch['pixel_values']).all())
        for i, row in enumerate(rows):
            expected_tokens = tokenizer(
                f'train article {i}', max_length=cfg['model']['text_max_length'],
                padding='max_length', truncation=True, return_tensors='pt',
            )
            self.assertTrue(torch.equal(batch['input_ids'][i], expected_tokens['input_ids'][0]))
            self.assertTrue(torch.equal(batch['attention_mask'][i], expected_tokens['attention_mask'][0]))
            with Image.open(row['source_image_path']) as original:
                expected_pixels = processor(images=original.convert('RGB').resize((size, size)), return_tensors='pt')['pixel_values'][0]
            torch.testing.assert_close(batch['pixel_values'][i], expected_pixels, atol=0.02, rtol=0)
        self.assertGreater(float((batch['pixel_values'][0] - batch['pixel_values'][1]).abs().max()), 0.1)

    def test_ambiguous_image_and_zip_traversal_fail(self):
        cfg = self.config()
        one = self.image('one', 'red')
        two = self.image('two', 'blue')
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            cfg['data']['allow_basename_fallback'] = True
            _resolve_mm_image('x.png', self.root / 'raw', self.root / 'raw' / 'extracted',
                              {'x.png': [one, two]}, cfg=cfg)
        archive = self.root / 'raw' / 'unsafe.zip'
        with zipfile.ZipFile(archive, 'w') as handle:
            handle.writestr('../escaped.png', b'x')
        cfg['data'].update(auto_extract_archives=True, archives=[str(archive)], max_samples_per_split=None)
        with self.assertRaisesRegex(ValueError, 'Unsafe zip member'):
            _extract_zips(cfg)
        self.assertFalse((self.root / 'raw' / 'extracted' / 'escaped.png').exists())

    def test_mirage_shards_and_loader_with_real_local_processors(self):
        cfg = self.config('mirage_news')
        raw = Path(cfg['data']['raw_dir']) / 'data'
        raw.mkdir(parents=True)
        for i, split in enumerate(cfg['data']['required_splits']):
            rows = []
            for label in range(2):
                buffer = io.BytesIO()
                Image.new('RGB', (12, 12), (20 + i * 20, 40 + label * 50, 100)).save(buffer, format='PNG')
                rows.append({'image': {'bytes': buffer.getvalue(), 'path': None},
                             'text': f'{split} article {label}', 'label': label})
            pq.write_table(pa.Table.from_pylist(rows), raw / f'{split}-00000-of-00001.parquet')
        # Generic test shards must not be selected in place of the five named tests.
        pq.write_table(pa.Table.from_pylist([{'irrelevant': 'unused'}]), raw / 'test-00000-of-00001.parquet')
        result = prepare_dataset(cfg)
        self.assertTrue(all(len(rows) == 2 for rows in result.values()))
        for split, rows in result.items():
            self.assertEqual([r['source_row'] for r in rows], [0, 1])
            self.assertTrue(all(Path(r['source_shard']).name == f'{split}-00000-of-00001.parquet' for r in rows))
        tokenizer, processor = self.local_processors()
        size = cfg['model']['image_size']
        loader = make_loader(cfg, 'train', tokenizer, processor, train=False)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch['pixel_values'].shape), (2, 3, size, size))
        self.assertEqual(tuple(batch['input_ids'].shape), (2, cfg['model']['text_max_length']))
        self.assertEqual(batch['labels'].tolist(), [0, 1])
        self.assertEqual(batch['pixel_values'].dtype.__str__(), 'torch.float32')


if __name__ == '__main__':
    unittest.main(verbosity=2)
