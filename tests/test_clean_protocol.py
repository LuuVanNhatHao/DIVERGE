"""Authorized exact-pair clean protocol, using at most four rows per split."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import test_data_contract as fixtures
from bmrga.data.loader import ImageTextDataset,make_loader
from bmrga.data.prepare import prepare_dataset
from bmrga.data.schema import cross_split_check,mm_article_identity
from bmrga.utils.config import read_config


class CleanProtocolTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.DataContractTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.cfg=self.fixture.config()
        self.cfg['data'].update(split_protocol='clean_exact_pairs_v1',
            clean_split_priority=['test','validation','train'],max_samples_per_split=4)
        self.cfg['project']['run_name']='clean_fixture'
        self.images={}

    def row(self,split,identity,content,label=0,source='source-A'):
        if content not in self.images:
            color=tuple(hashlib.sha256(content.encode('utf8')).digest()[:3])
            self.images[content]=self.fixture.image(f'content-{len(self.images)}',color)
        canonical=mm_article_identity(source,identity)
        return {'id':canonical,'source_id':canonical,'source_group':source,
                'original_id':identity,'split':split,'label':label,
                'text':f'Article content {content}','image_path':str(self.images[content])}

    def manifests(self):
        return {split:[self.row(split,f'{split}-0',f'{split}-real',0),
                       self.row(split,f'{split}-1',f'{split}-fake',1)]
                for split in ('train','validation','test')}

    def clean(self,manifests,cfg=None):
        from bmrga.data.cleaning import clean_mm_splits
        self.assertTrue(all(len(rows)<=4 for rows in manifests.values()))
        return clean_mm_splits(manifests,self.cfg if cfg is None else cfg)

    def test_each_cross_split_pair_retains_higher_priority_membership(self):
        for lower,higher in (('train','validation'),('train','test'),('validation','test')):
            with self.subTest(lower=lower,higher=higher):
                rows=self.manifests()
                shared=rows[higher][0]
                extra=self.row(lower,f'{lower}-excluded-{higher}',f'{higher}-real',0)
                rows[lower].append(extra)
                cleaned,audit=self.clean(rows)
                self.assertEqual([r['id'] for r in cleaned[higher]],[r['id'] for r in rows[higher]])
                self.assertNotIn(extra['id'],{r['id'] for r in cleaned[lower]})
                self.assertEqual(audit['excluded_total'],1)
                self.assertEqual(audit['excluded_counts'][lower],1)
                self.assertEqual(audit['retained_counts'][lower],2)
                group=audit['cross_split_groups'][0]
                self.assertEqual(group['kept_split'],higher)
                self.assertEqual(group['kept_ids'],[shared['id']])
                self.assertEqual(group['excluded_ids'],[extra['id']])
                self.assertEqual(audit['exclusions'][0]['official_split'],lower)

    def test_three_split_group_keeps_all_test_article_ids_across_sources(self):
        rows=self.manifests()
        low_train=self.row('train','shared-train','test-real',0)
        low_val=self.row('validation','shared-validation','test-real',0)
        extra_test=self.row('test','shared-test-other-source','test-real',0,source='source-B')
        rows['train'].append(low_train);rows['validation'].append(low_val)
        rows['test'].append(extra_test)
        cleaned,audit=self.clean(rows)
        self.assertEqual([r['id'] for r in cleaned['test']],[r['id'] for r in rows['test']])
        group=audit['cross_split_groups'][0]
        self.assertEqual(group['kept_split'],'test')
        self.assertEqual(group['kept_ids'],[rows['test'][0]['id'],extra_test['id']])
        self.assertEqual(set(group['excluded_ids']),{low_train['id'],low_val['id']})
        self.assertEqual(audit['excluded_total'],2)
        cross_split_check(cleaned,self.cfg)

    def test_inventory_conservation_deterministic_order_and_original_records_unchanged(self):
        rows=self.manifests()
        rows['train'].append(self.row('train','copy-for-audit','validation-real',0))
        before=copy.deepcopy(rows)
        first,audit=self.clean(rows)
        second,repeated=self.clean(rows)
        self.assertEqual(rows,before)
        self.assertEqual(first,second)
        self.assertEqual(audit,repeated)
        self.assertEqual(audit['data_protocol'],'clean_exact_pairs_v1')
        self.assertEqual(audit['priority'],['test','validation','train'])
        self.assertEqual(audit['status'],'complete')
        self.assertEqual(audit['input_counts'],{'train':3,'validation':2,'test':2})
        self.assertEqual(audit['retained_counts'],{'train':2,'validation':2,'test':2})
        inventory=audit['input_inventory']
        self.assertEqual(len(inventory),7)
        self.assertEqual({r['id'] for r in inventory},{r['id'] for values in rows.values() for r in values})
        for split in rows:
            self.assertEqual(audit['input_counts'][split],
                audit['retained_counts'][split]+audit['excluded_counts'][split])
            self.assertEqual(sum(audit['input_class_counts'][split].values()),len(rows[split]))
            self.assertEqual(sum(audit['retained_class_counts'][split].values()),len(first[split]))
            for row in first[split]:
                self.assertEqual(row['split'],split)
                self.assertEqual(row['official_split'],split)
                self.assertEqual(row['data_protocol'],'clean_exact_pairs_v1')
                original_inventory=next(item for item in inventory if item['id']==row['id'])
                self.assertEqual(row['pair_sha256'],original_inventory['fingerprint'])
                self.assertEqual(row['label'],next(r['label'] for r in rows[split] if r['id']==row['id']))

    def test_distinct_exact_text_stays_distinct_even_with_identical_image(self):
        rows=self.manifests()
        different=self.row('train','different-case','test-real',0)
        different['text']=different['text'].upper()
        rows['train'].append(different)
        cleaned,audit=self.clean(rows)
        self.assertEqual(audit['excluded_total'],0)
        self.assertEqual(len(cleaned['train']),3)
        self.assertEqual(audit['cross_split_groups'],[])

    def test_contradictory_labels_are_not_hidden_by_excluding_lower_priority_row(self):
        rows=self.manifests()
        rows['train'].append(self.row('train','contradictory','test-real',1))
        with self.assertRaises(ValueError):self.clean(rows)

    def test_duplicate_article_identity_is_not_hidden_by_exclusion(self):
        rows=self.manifests()
        rows['train'].append({**rows['test'][0],'split':'train'})
        with self.assertRaises(ValueError):self.clean(rows)

    def test_missing_or_conflicting_identity_provenance_and_invalid_labels_fail(self):
        for change in ({'source_id':'invented'}, {'original_id':True}, {'label':True}, {'label':7}):
            rows=self.manifests();rows['train'][0].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):self.clean(rows)
        rows=self.manifests();rows['train'][0].pop('source_group')
        with self.assertRaises(ValueError):self.clean(rows)

    def test_empty_retained_split_is_an_error(self):
        rows=self.manifests()
        rows['train']=[self.row('train','only-overlap','test-real',0)]
        with self.assertRaises(ValueError):self.clean(rows)

    def test_official_mode_keeps_cross_split_rejection_and_does_not_filter(self):
        rows=self.manifests()
        rows['train'].append(self.row('train','official-overlap','test-real',0))
        official=copy.deepcopy(self.cfg);official['data']['split_protocol']='official'
        before=copy.deepcopy(rows)
        with self.assertRaises(ValueError):cross_split_check(rows,official)
        self.assertEqual(rows,before)
        with self.assertRaises(ValueError):self.clean(rows,official)

    def test_invalid_clean_settings_and_clean_mirage_are_rejected(self):
        changes=[{'clean_split_priority':None},{'clean_split_priority':['test','train']},
                 {'clean_split_priority':['test','validation','validation']},
                 {'clean_split_priority':['train','validation','test']},
                 {'reject_cross_split_duplicates':False},{'reject_cross_split_source_ids':False},
                 {'within_split_duplicates':'error'},{'auto_extract_archives':True}]
        for change in changes:
            cfg=copy.deepcopy(self.cfg);cfg['data'].update(change)
            filename=self.fixture.root/'invalid-clean.yaml'
            filename.write_text(yaml.safe_dump(cfg),encoding='utf8')
            with self.subTest(change=change),self.assertRaises(ValueError):read_config(str(filename))
        cfg=read_config('config/archive/mirage_news_alignment.yaml')
        cfg['data'].update(split_protocol='clean_exact_pairs_v1',clean_split_priority=['test','validation','train'])
        filename=self.fixture.root/'invalid-mirage.yaml'
        filename.write_text(yaml.safe_dump(cfg),encoding='utf8')
        with self.assertRaises(ValueError):read_config(str(filename))

    def test_actual_preparation_audit_and_local_processor_batch_preserve_raw_inputs(self):
        import torch
        self.fixture.mm_source(self.cfg)
        metadata=Path(self.cfg['data']['raw_json'])
        content=json.loads(metadata.read_text(encoding='utf8'))
        overlap=copy.deepcopy(content['publisher']['validation'][0]);overlap['id']='train-overlap'
        content['publisher']['train'].append(overlap)
        metadata.write_text(json.dumps(content),encoding='utf8')
        raw=Path(self.cfg['data']['raw_dir'])
        originals={p:p.read_bytes() for p in raw.rglob('*') if p.is_file()}
        previous=self.fixture.root/'previous-preparation'/'images'/'old.jpg'
        previous.parent.mkdir(parents=True);previous.write_bytes(b'owned previous output must remain unchanged')
        old_bytes=previous.read_bytes()
        result=prepare_dataset(self.cfg)
        self.assertEqual([len(result[s]) for s in ('train','validation','test')],[2,2,2])
        prepared=Path(self.cfg['data']['prepared_dir'])
        report=yaml.safe_load((prepared/'cleaning_report.yaml').read_text(encoding='utf8'))
        self.assertEqual(report['status'],'complete')
        self.assertEqual(report['excluded_total'],1)
        self.assertEqual(report['exclusions'][0]['id'],mm_article_identity('publisher','train-overlap'))
        digest=hashlib.sha256(originals[metadata]).hexdigest()
        self.assertIn(digest,json.dumps(report))
        self.assertEqual(len(report['input_inventory']),7)
        for p,expected in originals.items():self.assertEqual(p.read_bytes(),expected)
        self.assertEqual(previous.read_bytes(),old_bytes)
        self.assertTrue((prepared/'integrity_report.yaml').is_file())
        self.assertTrue((prepared/'preparation_config.yaml').is_file())
        tokenizer,processor=self.fixture.local_processors()
        batch=next(iter(make_loader(self.cfg,'train',tokenizer,processor,False)))
        self.assertEqual(batch['id'],[mm_article_identity('publisher','train-0'),mm_article_identity('publisher','train-1')])
        self.assertEqual(batch['labels'].tolist(),[0,1])
        self.assertEqual(tuple(batch['pixel_values'].shape),(2,3,224,224))
        self.assertEqual(tuple(batch['input_ids'].shape),(2,self.cfg['model']['text_max_length']))
        self.assertTrue(torch.isfinite(batch['pixel_values']).all())
        with self.assertRaises(FileExistsError):prepare_dataset(self.cfg)

    def test_actual_preparation_publishes_no_manifests_for_label_conflict(self):
        self.fixture.mm_source(self.cfg)
        metadata=Path(self.cfg['data']['raw_json'])
        content=json.loads(metadata.read_text(encoding='utf8'))
        overlap=copy.deepcopy(content['publisher']['test'][0])
        overlap.update(id='contradictory-training',label='unreliable')
        content['publisher']['train'].append(overlap)
        metadata.write_text(json.dumps(content),encoding='utf8')
        with self.assertRaises(ValueError):prepare_dataset(self.cfg)
        prepared=Path(self.cfg['data']['prepared_dir'])
        self.assertFalse(list(prepared.glob('*.jsonl')))
        self.assertFalse((prepared/'preparation_config.yaml').exists())

    def test_final_integrity_failure_keeps_selection_report_incomplete(self):
        self.fixture.mm_source(self.cfg)
        with patch('bmrga.data.prepare.cross_split_check',side_effect=ValueError('forced final integrity failure')):
            with self.assertRaisesRegex(ValueError,'forced final integrity failure'):
                prepare_dataset(self.cfg)
        prepared=Path(self.cfg['data']['prepared_dir'])
        report=yaml.safe_load((prepared/'cleaning_report.yaml').read_text(encoding='utf8'))
        self.assertEqual(report['status'],'selection_complete')
        self.assertFalse(list(prepared.glob('*.jsonl')))
        self.assertFalse((prepared/'preparation_config.yaml').exists())
        self.assertFalse((prepared/'integrity_report.yaml').exists())

    def test_clean_loader_rejects_missing_or_incomplete_preparation_audit(self):
        self.fixture.mm_source(self.cfg)
        prepare_dataset(self.cfg)
        prepared=Path(self.cfg['data']['prepared_dir'])
        report_path=prepared/'cleaning_report.yaml'
        original=report_path.read_bytes()
        report_path.unlink()
        with self.assertRaises((ValueError,FileNotFoundError)):
            ImageTextDataset(self.cfg,'train',None,None)
        report_path.write_bytes(original)
        report=yaml.safe_load(original)
        for status in ('selection_complete','running'):
            incomplete={**report,'status':status}
            report_path.write_text(yaml.safe_dump(incomplete),encoding='utf8')
            with self.subTest(status=status),self.assertRaises(ValueError):
                ImageTextDataset(self.cfg,'train',None,None)
        report_path.write_bytes(original)
        snapshot=prepared/'preparation_config.yaml'
        original_snapshot=snapshot.read_bytes();snapshot.unlink()
        with self.assertRaises((ValueError,FileNotFoundError)):
            ImageTextDataset(self.cfg,'train',None,None)
        snapshot.write_bytes(original_snapshot)
        self.assertEqual(len(ImageTextDataset(self.cfg,'train',None,None)),2)

    def test_clean_loader_rejects_missing_protocol_provenance(self):
        self.fixture.mm_source(self.cfg)
        prepare_dataset(self.cfg)
        manifest=Path(self.cfg['data']['prepared_dir'])/'train.jsonl'
        original=manifest.read_bytes()
        rows=[json.loads(line) for line in original.decode('utf8').splitlines()]
        for field in ('data_protocol','official_split','pair_sha256'):
            altered=copy.deepcopy(rows);altered[0].pop(field)
            manifest.write_text(''.join(json.dumps(row)+'\n' for row in altered),encoding='utf8')
            with self.subTest(field=field),self.assertRaises(ValueError):
                ImageTextDataset(self.cfg,'train',None,None)
        manifest.write_bytes(original)
        self.assertEqual(len(ImageTextDataset(self.cfg,'train',None,None)),2)

    def test_clean_loader_rejects_changed_valid_image_bytes(self):
        from PIL import Image
        self.fixture.mm_source(self.cfg)
        result=prepare_dataset(self.cfg)
        path=Path(result['train'][0]['image_path'])
        original=path.read_bytes()
        Image.new('RGB',(12,12),(1,2,3)).save(path,format='JPEG',quality=92)
        self.assertNotEqual(path.read_bytes(),original)
        with self.assertRaises(ValueError):ImageTextDataset(self.cfg,'train',None,None)
        path.write_bytes(original)
        self.assertEqual(len(ImageTextDataset(self.cfg,'train',None,None)),2)


if __name__=='__main__':
    unittest.main(verbosity=2)
