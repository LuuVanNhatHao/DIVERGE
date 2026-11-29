"""Academic exports from bounded, explicitly synthetic prediction evidence.

No encoder, dataset, training epoch or benchmark measurement is constructed.
Each split record has two examples, and temporary reports are always removed.
"""
from __future__ import annotations

from dataclasses import replace
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.adaptation_metrics import standardize_sample_record
from bmrga.reporting import EvidenceBundle,EvidenceRecord,ExperimentKey
from bmrga.reporting import export
from bmrga.reporting.statistics import probability_metrics
from bmrga.reporting.tables import TABLE_IDS,build_tables


SPLITS=['test1_nyt_mj','test2_bbc_dalle','test3_cnn_dalle','test4_bbc_sdxl','test5_cnn_sdxl']


def settings(destination):
    return {'output_dir':str(destination),'table_precision':2,'score_scale':100,
        'consistency_rtol':1e-9,'consistency_atol':1e-10,
        'refresh_derived':True,'require_complete':False,
        'allowed_mechanism_versions':['reliability_anchor_drift'],'expected_seeds':[7,42],
        'ood_splits':SPLITS[1:],'generator_splits':{'DALL_E':SPLITS[1:3],'SDXL':SPLITS[3:]},
        'matched_seed':42,'confidence':.95,'primary_controls':['static'],'full_method':'full',
        'high_confidence_threshold':.9,'include_published':True,
        'source_configs':['config/archive/mirage_news_alignment.yaml','config/archive/mm_health_alignment.yaml']}


def measured_bundle():
    records=[]
    for dataset,splits in (('mirage_news',SPLITS),('mm_health',['test'])):
        for seed in (7,42):
            checkpoint=hashlib.sha256(f'{dataset}:full:{seed}'.encode()).hexdigest()
            for split in splits:
                adapted=[[.73,.27],[.21,.79]]
                if seed==42 and split=='test2_bbc_dalle':adapted[1]=[.61,.39]
                baseline=[[.73,.27],[.61,.39]]
                for intervention,probabilities in (('full',adapted),('disable_adaptation',baseline)):
                    rows=[]
                    for index,vector in enumerate(probabilities):
                        raw={'run_id':f'full__seed_{seed}','dataset':dataset,'seed':seed,'split':split,
                            'id':f'{split}-{index}','target':index,'condition':intervention,
                            'checkpoint_sha256':checkpoint,'threshold':.5,'threshold_source':'validation',
                            'group_pair_sha256':hashlib.sha256(f'{dataset}:{split}:{index}'.encode()).hexdigest(),
                            'prob_0':vector[0],'prob_1':vector[1],
                            'base_prob_0':baseline[index][0],'base_prob_1':baseline[index][1]}
                        rows.append(standardize_sample_record(raw,2,variant='full',regime='fine_tuned'))
                    metrics=probability_metrics([0,1],probabilities,threshold=.5)
                    metrics.update(parameters_total=100000,parameters_trainable=100000,
                        parameters_projections=100,parameters_head=82378)
                    key=ExperimentKey(dataset,'full','fine_tuned','reliability_anchor_drift',seed,split,
                        checkpoint,intervention,protocol_sha256='c'*64)
                    provenance={'threshold':.5,'decision_threshold':.5,'threshold_source':'validation',
                        'labels':['negative','positive'],'data_protocol':'fixture_protocol','family':'main',
                        'source_id':f'fixture/{dataset}/{seed}','source_sha256':'d'*64,'config_sha256':'e'*64,
                        'evaluation_id':'f'*64,'checkpoint_epoch':1,'evidence_type':'measured',
                        'components':{'geometry_mode':'bmrga'},
                        'config':{'model':{'fusion_mode':'bmrga','geometry_mode':'bmrga','metric_rank':16,
                            'subprototypes_per_class':3},'geometry':{'preservation_mode':'anchor_drift',
                            'relation_mode':'learned','reliability':{'enabled':True,'asymmetric_trust_regions':True,
                                'reliability_proximal':True,'reliability_preservation':True,'reliability_alignment':True}},
                            'training':{'checkpoint':{'resume':False},'displacement_matching':{
                                'reference_run':f'fixture/full__seed_{seed}','settings':{'grid':[0.,1.]}}}}}
                    records.append(EvidenceRecord(key,metrics,provenance,tuple(rows),{}))
    return EvidenceBundle(records=records,dataset_statistics=[{'dataset':'mirage_news',
        'data_protocol':'fixture_protocol','split':'train','original_count':3,'retained_count':2,
        'samples':2,'class_0_support':1,'class_1_support':1,'status':'measured'}],
        sources=[{'kind':'synthetic_unit_fixture','sha256':'d'*64}])


class ReportingExportTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='.paper-export-',dir=ROOT/'outputs')
        self.addCleanup(temporary.cleanup);self.root=Path(temporary.name);self.output=self.root/'paper'

    def rows(self,name):
        with (self.output/name).open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))

    def test_all_artifacts_preserve_full_precision_and_render_three_line_tables(self):
        bundle=measured_bundle();options=settings(self.output)
        manifest=export.export_paper_tables(bundle,options)
        expected=set(export.FILENAMES.values())|{'tables.tex','tables.docx','consistency_report.json','provenance.json'}
        self.assertEqual({path.name for path in self.output.iterdir()},expected)
        self.assertEqual(len(manifest['files']),15)
        self.assertEqual(len(manifest['experiments']),len(bundle.records))
        for name,checksum in manifest['files'].items():
            self.assertEqual(hashlib.sha256((self.output/name).read_bytes()).hexdigest(),checksum)
        source=next(row for row in build_tables(bundle,options)['T2'] if row['scope']=='ood_mean')
        written=next(row for row in self.rows('Table_02.csv') if row['scope']=='ood_mean')
        self.assertEqual(float(written['macro_f1_mean']),source['macro_f1_mean'])
        self.assertEqual(float(written['macro_f1_sd']),source['macro_f1_sd'])
        tex=(self.output/'tables.tex').read_text(encoding='utf8')
        self.assertEqual(tex.count(r'\begin{longtable}'),12)
        self.assertIn(r'\toprule',tex);self.assertIn(r'\midrule',tex);self.assertIn(r'\bottomrule',tex)
        self.assertIn(r'\(\pm\)',tex)
        with ZipFile(self.output/'tables.docx') as archive:
            document=ET.fromstring(archive.read('word/document.xml'))
            self.assertIn('[Content_Types].xml',archive.namelist())
        ns={'w':export._W};tables=document.findall('.//w:tbl',ns)
        self.assertEqual(len(tables),12)
        for table in tables:
            self.assertTrue(table.findall('w:tblGrid/w:gridCol',ns))
            for side in ('top','bottom'):
                self.assertEqual(table.find('w:tblPr/w:tblBorders/w:'+side,ns).get('{'+export._W+'}val'),'single')
            for side in ('left','right','insideH','insideV'):
                self.assertEqual(table.find('w:tblPr/w:tblBorders/w:'+side,ns).get('{'+export._W+'}val'),'nil')
            self.assertTrue(table.findall('w:tr/w:tc/w:tcPr/w:tcBorders/w:bottom',ns))
        report=json.loads((self.output/'consistency_report.json').read_text(encoding='utf8'))
        self.assertNotEqual(report['status'],'failed');self.assertFalse(report['errors'])

    def test_same_evidence_reuses_but_stricter_completion_cannot_bypass_validation(self):
        bundle=EvidenceBundle(statuses=[{'dataset':'mirage_news','status':'blocked_missing_checkpoint'}])
        options=settings(self.output)
        original=export.export_paper_tables(bundle,options)
        self.assertEqual(original['consistency_status'],'incomplete')
        reused=export.export_paper_tables(bundle,options);self.assertTrue(reused['reused'])
        with self.assertRaisesRegex(ValueError,'complete measured evidence'):
            export.export_paper_tables(bundle,{**options,'require_complete':True})
        self.assertFalse((self.output/'.reporting.lock').exists())

    def test_refresh_preserves_prior_owned_files_and_rejects_foreign_design_or_tampering(self):
        bundle=measured_bundle();options=settings(self.output)
        first=export.export_paper_tables(bundle,options);old=(self.output/'Table_02.csv').read_bytes()
        newer=copy.deepcopy(bundle);newer.statuses.append({'dataset':'mm_health','status':'unexecuted_optional_run'})
        second=export.export_paper_tables(newer,options)
        self.assertNotEqual(first['evidence_sha256'],second['evidence_sha256'])
        revision=self.output/'revisions'/first['evidence_sha256']
        self.assertEqual((revision/'Table_02.csv').read_bytes(),old)
        self.assertTrue((revision/'provenance.json').is_file())
        with self.assertRaises(FileExistsError):export.export_paper_tables(newer,{**options,'table_precision':3})
        path=self.output/'Table_02.csv';path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'artifacts changed'):export.export_paper_tables(newer,options)

    def test_partial_publication_recovers_without_deleting_unrelated_results(self):
        bundle=measured_bundle();options=settings(self.output)
        first=export.export_paper_tables(bundle,options);before=(self.output/'Table_02.csv').read_bytes()
        unrelated=self.output/'notes.txt';unrelated.write_text('user notes',encoding='utf8')
        newer=copy.deepcopy(bundle);newer.statuses.append({'dataset':'mirage_news','status':'unexecuted_optional_run'})
        original=Path.replace
        def interrupted(path,target):
            if path.name=='Table_03.csv' and path.parent.name.startswith('.paper-stage-'):
                raise OSError('simulated publication interruption')
            return original(path,target)
        with patch.object(Path,'replace',interrupted):
            with self.assertRaisesRegex(OSError,'simulated'):export.export_paper_tables(newer,options)
        self.assertTrue((self.output/export._PUBLICATION).is_file())
        completed=export.export_paper_tables(newer,options)
        self.assertFalse((self.output/export._PUBLICATION).exists())
        self.assertEqual(unrelated.read_text(encoding='utf8'),'user notes')
        self.assertEqual((self.output/'revisions'/first['evidence_sha256']/'Table_02.csv').read_bytes(),before)
        self.assertEqual(completed['artifact_status'],'complete')

    def test_docx_is_deterministic_and_units_follow_declared_score_scale(self):
        options=settings(self.output);options['score_scale']=1
        tables=build_tables(EvidenceBundle(),options)
        left=self.root/'left.docx';right=self.root/'right.docx'
        export._write_docx(left,tables,options);export._write_docx(right,tables,options)
        self.assertEqual(left.read_bytes(),right.read_bytes())
        with ZipFile(left) as archive:
            document=archive.read('word/document.xml').decode('utf8')
            self.assertIn('Scores are proportions',document)
            self.assertEqual(archive.getinfo('word/document.xml').date_time,(1980,1,1,0,0,0))
        self.assertEqual(export._score(1e-8,options,scale=False),'1.00e-08')
        self.assertEqual(export._parameter({'parameters_head_mean':82378,'parameters_head_sd':0.},'parameters_head',options),'82,378')
        measured=build_tables(measured_bundle(),options)
        headings,_=export._presentation('T6',measured['T6'],options)
        self.assertIn('Base accuracy',headings);self.assertIn('Adapted accuracy',headings)
        headings,_=export._presentation('S4',measured['S4'],options)
        self.assertIn('Base text margin',headings);self.assertIn('Adapted vision margin',headings)

    def test_first_publication_failure_is_recoverable_without_an_old_report(self):
        options=settings(self.output);original=Path.replace
        def interrupted(path,target):
            if path.name=='Table_03.csv' and path.parent.name.startswith('.paper-stage-'):
                raise OSError('simulated first publication interruption')
            return original(path,target)
        with patch.object(Path,'replace',interrupted):
            with self.assertRaises(OSError):export.export_paper_tables(EvidenceBundle(),options)
        self.assertTrue((self.output/export._PUBLICATION).is_file())
        result=export.export_paper_tables(EvidenceBundle(),options)
        self.assertEqual(result['artifact_status'],'complete')
        self.assertFalse((self.output/export._PUBLICATION).exists())

    def test_components_reflect_effective_reliability_and_one_way_controls(self):
        record=measured_bundle().records[0]
        config=copy.deepcopy(record.provenance['config'])
        config['model']['geometry_mode']='reliability_one_way'
        config['geometry']['reliability']['enabled']=False
        changed=replace(record,key=replace(record.key,method='one_way'),
            provenance={**record.provenance,'config':config})
        result=build_tables(EvidenceBundle(records=[changed]),settings(self.output))
        row=next(item for item in result['T5'] if item.get('scope')==record.key.split)
        self.assertFalse(row['joint_adaptation'])
        self.assertEqual(row['adaptation_direction'],'reliability_one_way')
        self.assertFalse(row['reliability_enabled']);self.assertFalse(row['reliability_proximal'])
        self.assertEqual(row['components_status'],'retained_configuration')

    def test_published_numbers_keep_original_scope_without_seed_uncertainty(self):
        references=yaml.safe_load((ROOT/'config/published_references.yaml').read_text(encoding='utf8'))
        bundle=measured_bundle()
        bundle.published=[{**references['sources'][row['source_id']],**row} for row in references['rows']]
        tables=build_tables(bundle,settings(self.output))
        external=[row for row in tables['T2'] if row['evidence_type']=='published']
        self.assertEqual(len(external),len(references['rows']))
        self.assertTrue(all(row['accuracy_sd'] is None and row['completed_seeds'] is None for row in external))
        actual=next(row for row in references['rows'] if row['method']=='HAMMER (FT, published)' and row['split']=='ood_mean')
        preserved=next(row for row in external if row['method']=='HAMMER (FT, published)' and row['scope']=='ood_mean')
        self.assertEqual(preserved['positive_f1_mean'],actual['positive_f1'])
        self.assertEqual(preserved['aggregation'],'published_as_reported')
        self.assertTrue(all(row['evidence_type']!='published' for row in tables['S1']))


if __name__=='__main__':unittest.main()
