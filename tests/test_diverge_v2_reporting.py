"""M22: immutable pending reports, combined provenance and portable raw export."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from unittest.mock import patch
from zipfile import ZipFile
from xml.etree import ElementTree

from diverge_v2_helpers import ROOT
from diverge_v2.config import load
from diverge_v2.model import principal_variant
from diverge_v2.registry import build_plan
from diverge_v2.reporting import report,combined
from diverge_v2.controller import export
from diverge_v2.provenance import root_of,sealed,write_json,read_sealed,read_csv,digest,verify_files


class ReportingTests(unittest.TestCase):
    def test_counted_linear_operator_flops_has_explicit_scope(self):
        from diverge_v2.profiling import counted_forward
        layer=torch.nn.Linear(3,4,bias=False);values=torch.ones(2,3)
        result=counted_forward(lambda:layer(values),2)
        self.assertEqual(result['counted_operator_flops'],48)
        self.assertTrue(result['not_total_model_flops']);self.assertEqual(result['training_optimizer_updates'],0)
    def pending(self,path,dataset,phase):
        cfg,base=load('config/diverge_v2_'+dataset+'.yaml');cfg['output_root']=str(path);cfg['protocol_id']='report_fixture'
        base['logging']['tqdm']=False
        plan=build_plan(cfg,base,phase,candidate=principal_variant(cfg))
        plan.update(evidence_status='smoke',selection_lock_sha256='fixture_not_a_researcher_selection',
            role_policy=cfg['roles'],training_budget=cfg['training']);plan=sealed(plan)
        write_json(root_of(cfg)/phase/'plan.json',plan)
        return cfg,base,plan

    def test_M22_pending_report_reproducibility_content_address_and_rendering(self):
        with tempfile.TemporaryDirectory(prefix='diverge-v2-report-') as directory:
            cfg,base,plan=self.pending(Path(directory),'mirage_news','core')
            first=report(cfg,base,'core',fixture_plan=plan);second=report(cfg,base,'core',fixture_plan=plan)
            self.assertEqual(first['index'],second['index']);self.assertEqual(first['consistency']['measured_test_runs'],0)
            root=Path(first['directory']);verify_files(root,first['index']['files'])
            provenance=read_sealed(root/'provenance.json')
            payload={k:v for k,v in provenance.items() if k not in ('mechanism','report_revision','sha256')}
            self.assertEqual(digest(payload),first['index']['revision'])
            self.assertEqual(len(list(root.glob('Table_*.csv'))),12)
            self.assertEqual(read_csv(root/'Table_T2.csv')[0]['status'],'pending')
            with ZipFile(root/'tables.docx') as archive:ElementTree.fromstring(archive.read('word/document.xml'))

    def test_M22_combined_export_has_both_roots_without_checkpoints(self):
        with tempfile.TemporaryDirectory(prefix='diverge-v2-combined-') as directory:
            main,base,plan=self.pending(Path(directory)/'primary','mirage_news','core')
            health,hbase,hplan=self.pending(Path(directory)/'external','mm_health','external')
            a=report(main,base,'core',fixture_plan=plan);b=report(health,hbase,'external',fixture_plan=hplan)
            for cfg,phase in ((main,'core'),(health,'external')):
                write_json(root_of(cfg)/phase/'export_fixture.json',{'evidence_status':'smoke','observations':0})
            with patch('diverge_v2.reporting.report',side_effect=[a,b]):result=combined(main,base,health,hbase)
            index=result['index'];verify_files(Path(result['directory']),index['files'])
            receipt=export(main,base,'combined')
            path=root_of(main)/'exports'/receipt['zip']
            with ZipFile(path) as archive:
                names=archive.namelist()
                self.assertIn('raw/mirage_news/core/export_fixture.json',names)
                self.assertIn('raw/mm_health/external/export_fixture.json',names)
                self.assertFalse(any(name.endswith('.pt') for name in names))

    def test_M22_changed_artifact_fails_integrity(self):
        with tempfile.TemporaryDirectory(prefix='diverge-v2-corrupt-') as directory:
            cfg,base,plan=self.pending(Path(directory),'mirage_news','core')
            result=report(cfg,base,'core',fixture_plan=plan);root=Path(result['directory'])
            with (root/'Table_T2.csv').open('a',encoding='utf8') as stream:stream.write('corrupted\n')
            with self.assertRaises(ValueError):verify_files(root,result['index']['files'])
