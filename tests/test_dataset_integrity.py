"""Clean-report conservation from real tiny inventories, never a full dataset."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from bmrga.data.cleaning import validate_clean_preparation
import test_clean_protocol as clean_fixtures


class DatasetIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.fixture=clean_fixtures.CleanProtocolTests('runTest');self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.cfg=self.fixture.cfg
        rows=self.fixture.manifests()
        rows['train'].append(self.fixture.row('train','extra-copy','validation-real',0))
        self.retained,self.audit=self.fixture.clean(rows)
        self.prepared=Path(self.cfg['data']['prepared_dir']);self.prepared.mkdir(parents=True,exist_ok=True)
        (self.prepared/'preparation_config.yaml').write_text(yaml.safe_dump({'data':self.cfg['data']}),encoding='utf8')

    def publish(self,audit):
        (self.prepared/'cleaning_report.yaml').write_text(yaml.safe_dump(audit),encoding='utf8')

    def test_complete_report_checks_conservation_without_changing_membership(self):
        self.publish(self.audit);before=copy.deepcopy(self.retained)
        for split,rows in self.retained.items():
            verified=validate_clean_preparation(self.cfg,rows=rows,split=split)
            self.assertEqual(verified['input_counts'][split],verified['retained_counts'][split]+verified['excluded_counts'][split])
        self.assertEqual(self.retained,before)

    def test_original_counts_cannot_be_relabelled_as_clean_counts(self):
        bad=copy.deepcopy(self.audit);bad['input_counts']['train']=bad['retained_counts']['train']
        self.publish(bad)
        with self.assertRaisesRegex(ValueError,'input counts'):validate_clean_preparation(self.cfg)

    def test_dataset_table_checks_retained_ids_and_labels_not_only_counts(self):
        from bmrga.reporting import EvidenceBundle
        from bmrga.reporting.loading import _dataset_rows
        self.publish(self.audit)
        def publish_rows(split,rows):
            (self.prepared/f'{split}.jsonl').write_text(
                ''.join(json.dumps(row)+'\n' for row in rows),encoding='utf8')
        for split,rows in self.retained.items():publish_rows(split,rows)
        bundle=EvidenceBundle();_dataset_rows(self.cfg,bundle,{})
        self.assertEqual([row['retained_count'] for row in bundle.dataset_statistics],[2,2,2])
        for field,value in (('id','changed-source-id'),('label',1)):
            rows=copy.deepcopy(self.retained['train']);rows[0][field]=value
            publish_rows('train',rows)
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'clean manifest'):
                _dataset_rows(self.cfg,EvidenceBundle(),{})

    def test_class_distribution_tampering_is_rejected_even_when_total_is_conserved(self):
        bad=copy.deepcopy(self.audit);bad['retained_class_counts']['train']={0:2,1:0}
        self.publish(bad)
        with self.assertRaisesRegex(ValueError,'class counts'):validate_clean_preparation(self.cfg)

    def test_exclusion_total_and_sample_limit_cannot_be_changed(self):
        for key,value in (('excluded_total',2),('sample_limit',0)):
            bad=copy.deepcopy(self.audit);bad[key]=value;self.publish(bad)
            with self.subTest(field=key),self.assertRaises(ValueError):validate_clean_preparation(self.cfg)

    def test_highest_priority_membership_is_verified_from_original_inventory(self):
        bad=copy.deepcopy(self.audit);bad['exclusions'][0]['kept_split']='train';self.publish(bad)
        with self.assertRaisesRegex(ValueError,'provenance|priority'):validate_clean_preparation(self.cfg)

    def test_omitted_required_exclusion_and_overlap_group_are_rejected(self):
        for field in ('exclusions','cross_split_groups'):
            bad=copy.deepcopy(self.audit);bad[field]=[];self.publish(bad)
            with self.subTest(field=field),self.assertRaises(ValueError):validate_clean_preparation(self.cfg)


if __name__=='__main__':unittest.main()
