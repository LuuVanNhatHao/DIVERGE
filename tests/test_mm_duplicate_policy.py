"""Article-preserving MM policy and interrupted-preparation recovery, tiny fixtures."""
from __future__ import annotations
import copy
import json
import sys
import unittest
from pathlib import Path

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import test_data_contract as fixtures
from bmrga.data.loader import make_loader
from bmrga.data.prepare import prepare_dataset
from bmrga.data.schema import allow_article_duplicate,cross_split_check,mm_article_identity,validate_records
from bmrga.utils.config import read_config


class MMArticleDuplicateTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.DataContractTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.cfg=self.fixture.config()
        self.cfg['data']['max_samples_per_split']=4
        self.fixture.mm_source(self.cfg)
        self.metadata=Path(self.cfg['data']['raw_json'])
        content=json.loads(self.metadata.read_text(encoding='utf8'))
        original=content['publisher']['train'][0]
        content['publisher']['train'].extend([
            {**copy.deepcopy(original),'id':'train-copy-a'},
            {**copy.deepcopy(original),'id':'train-copy-b'}])
        self.metadata.write_text(json.dumps(content),encoding='utf8')

    def normalized_pair(self,split='train'):
        image=self.fixture.image('shared','red')
        def row(original):
            identity=mm_article_identity('publisher',original)
            return {'id':identity,'source_id':identity,'source_group':'publisher',
                    'original_id':original,'split':split,'label':0,'text':'Shared article',
                    'image_path':str(image)}
        return row('article-a'),row('article-b')

    def test_retains_all_article_ids_serializes_groups_and_constructs_real_batch(self):
        import torch
        with self.assertLogs(level='WARNING'):
            result=prepare_dataset(self.cfg)
        self.assertEqual([len(result[s]) for s in ('train','validation','test')],[4,2,2])
        expected=[mm_article_identity('publisher',x) for x in
                  ('train-0','train-1','train-copy-a','train-copy-b')]
        self.assertEqual([r['id'] for r in result['train']],expected)
        self.assertEqual([r['label'] for r in result['train']],[0,1,0,0])
        prepared=Path(self.cfg['data']['prepared_dir'])
        audit=yaml.safe_load((prepared/'integrity_report.yaml').read_text(encoding='utf8'))
        self.assertEqual(audit['retained_duplicate_records'],2)
        self.assertEqual(audit['split_samples'],{'train':4,'validation':2,'test':2})
        self.assertEqual(len(audit['within_split_duplicates']),1)
        group=audit['within_split_duplicates'][0]
        self.assertEqual(group['canonical_id'],expected[0])
        self.assertEqual(group['duplicate_ids'],expected[2:])
        self.assertEqual(group['source_group'],'publisher')
        self.assertEqual(group['label'],0)
        self.cfg['training'].update(batch_size=4,eval_batch_size=4)
        tokenizer,processor=self.fixture.local_processors()
        with self.assertLogs(level='WARNING'):
            batch=next(iter(make_loader(self.cfg,'train',tokenizer,processor,False)))
        self.assertEqual(batch['id'],expected)
        self.assertEqual(batch['labels'].tolist(),[0,1,0,0])
        self.assertEqual(tuple(batch['pixel_values'].shape),(4,3,224,224))
        self.assertEqual(tuple(batch['input_ids'].shape),(4,self.cfg['model']['text_max_length']))
        torch.testing.assert_close(batch['pixel_values'][0],batch['pixel_values'][2])
        self.assertTrue(torch.equal(batch['input_ids'][0],batch['input_ids'][3]))

    def test_missing_or_error_policy_keeps_strict_rejection(self):
        first,second=self.normalized_pair()
        for value in (None,'error'):
            cfg=copy.deepcopy(self.cfg)
            if value is None:cfg['data'].pop('within_split_duplicates',None)
            else:cfg['data']['within_split_duplicates']=value
            with self.subTest(policy=value):
                self.assertFalse(allow_article_duplicate(first,second,cfg,'train'))
                with self.assertRaisesRegex(ValueError,'duplicate text'):
                    validate_records([first,second],cfg,'train')

    def test_same_id_conflicting_label_other_source_and_missing_provenance_fail(self):
        first,second=self.normalized_pair()
        other_id=mm_article_identity('other-source','article-b')
        cases=[dict(first),{**second,'label':1},
               {**second,'source_group':'other-source','id':other_id,'source_id':other_id},
               {key:value for key,value in second.items() if key not in ('source_group','original_id')},
               {**second,'source_id':first['source_id']},
               {**second,'original_id':True}]
        for invalid in cases:
            with self.subTest(invalid=invalid):
                self.assertFalse(allow_article_duplicate(first,invalid,self.cfg,'train'))
                with self.assertRaises(ValueError):validate_records([first,invalid],self.cfg,'train')

    def test_cross_split_content_stays_strict_even_if_generic_flags_are_disabled(self):
        first,second=self.normalized_pair()
        cfg=copy.deepcopy(self.cfg)
        cfg['data'].update(reject_cross_split_duplicates=False,reject_cross_split_source_ids=False)
        with self.assertRaisesRegex(ValueError,'Exact text\\+image duplicate across'):
            cross_split_check({'train':[first],'test':[{**second,'split':'test'}]},cfg)

    def test_cross_split_article_id_stays_strict_even_when_content_differs(self):
        first,_=self.normalized_pair()
        cfg=copy.deepcopy(self.cfg)
        cfg['data'].update(reject_cross_split_duplicates=False,reject_cross_split_source_ids=False)
        test={**first,'split':'test','text':'Different content'}
        with self.assertRaisesRegex(ValueError,'Source article'):
            cross_split_check({'train':[first],'test':[test]},cfg)

    def test_mirage_cannot_enable_article_retention_and_invalid_policy_is_rejected(self):
        first,second=self.normalized_pair()
        for dataset,policy in (('mirage_news','retain_same_label_articles'),('mm_health','ignore')):
            cfg=read_config(f'config/{dataset}.yaml')
            cfg['data']['within_split_duplicates']=policy
            path=self.fixture.root/f'{dataset}-invalid.yaml'
            path.write_text(yaml.safe_dump(cfg),encoding='utf8')
            with self.subTest(dataset=dataset),self.assertRaises(ValueError):read_config(str(path))
        cfg=copy.deepcopy(self.cfg);cfg['data']['dataset']='mirage_news'
        self.assertFalse(allow_article_duplicate(first,second,cfg,'train'))

    def test_failed_generation_is_protected_and_fresh_yaml_paths_recover(self):
        strict=copy.deepcopy(self.cfg)
        strict['data']['within_split_duplicates']='error'
        with self.assertRaisesRegex(ValueError,'duplicate text'):prepare_dataset(strict)
        old=Path(strict['data']['prepared_dir'])
        images={p:p.read_bytes() for p in Path(strict['data']['image_dir']).rglob('*.jpg')}
        self.assertTrue(images)
        self.assertFalse(list(old.glob('*.jsonl')))
        self.assertFalse((old/'preparation_config.yaml').exists())
        self.assertFalse((old/'integrity_report.yaml').exists())
        with self.assertRaises(FileExistsError):prepare_dataset(self.cfg)
        fresh=old.parent/'prepared-recovered'
        recovered=copy.deepcopy(self.cfg)
        recovered['data'].update(prepared_dir=str(fresh),image_dir=str(fresh/'images'),
                                 prepare_log=str(fresh/'preparation.log'))
        with self.assertLogs(level='WARNING'):
            result=prepare_dataset(recovered)
        self.assertEqual(len(result['train']),4)
        self.assertTrue((fresh/'preparation_config.yaml').exists())
        self.assertTrue((fresh/'integrity_report.yaml').exists())
        for path,content in images.items():self.assertEqual(path.read_bytes(),content)


if __name__=='__main__':
    unittest.main(verbosity=2)
