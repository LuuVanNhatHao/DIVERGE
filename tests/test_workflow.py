"""Orchestration/provenance units; no training epoch, model or inference runs."""
from __future__ import annotations

import copy
import contextlib
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from bmrga.engine import workflow
from bmrga.engine.evaluation import records_identity
from bmrga.utils.config import read_config
from bmrga.utils.io import read_jsonl


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.workflow-audit-',dir=ROOT/'data'/'mirage_news')
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.cfg=read_config('config/archive/mirage_news_alignment.yaml')
        self.cfg['environment'].update(check_on_start=False,probe_on_start=False,require_cuda=False)
        self.cfg['project'].update(output_dir=str(self.root/'outputs'),run_name='orchestration')
        self.cfg['data'].update(storage_root='data',root=str(self.root),raw_dir=str(self.root/'raw'),
            parquet_dir=str(self.root/'raw'/'data'),prepared_dir=str(self.root/'prepared'),
            image_dir=str(self.root/'prepared'/'images'),prepare_log=str(self.root/'prepared'/'preparation.log'),
            max_samples_per_split=2)
        self.cfg['training'].update(device='cpu',precision='fp32',num_workers=0,cpu_threads=1,
                                    batch_size=2,eval_batch_size=2,accumulation_steps=1)
        self.cfg['workflow'].update(prepare_if_missing=True,resume_existing=True,evaluate_after_training=True)
        self.cfg['logging'].update(tqdm=False,tqdm_mininterval=0.)

    @property
    def prepared(self):
        return Path(self.cfg['data']['prepared_dir'])

    @property
    def run_dir(self):
        return Path(self.cfg['project']['output_dir'])/self.cfg['project']['run_name']

    def materialize_preparation(self,settings=None):
        cfg=settings or self.cfg
        prepared=Path(cfg['data']['prepared_dir']);prepared.mkdir(parents=True,exist_ok=True)
        result={}
        for split_index,split in enumerate(cfg['data']['required_splits']):
            rows=[]
            for index in range(2):
                path=Path(cfg['data']['image_dir'])/split/f'{index}.jpg'
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(6,6),(25+split_index*20,50+index*80,100)).save(path)
                rows.append({'id':f'{split}-{index}','text':f'{split} article {index}',
                             'label':index,'split':split,'image_path':str(path)})
            (prepared/f'{split}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf8')
            result[split]=rows
        (prepared/'preparation_config.yaml').write_text(yaml.safe_dump({'data':cfg['data']}),encoding='utf8')
        return result

    def complete_evaluation(self):
        self.materialize_preparation()
        self.run_dir.mkdir(parents=True,exist_ok=True)
        checkpoint_path=self.run_dir/'best.pt'
        checkpoint_path.write_bytes(b'orchestration fixture checkpoint; never loaded as model weights')
        checksum=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        checkpoint={'config':copy.deepcopy(self.cfg),'threshold':.73}
        destination=self.run_dir/self.cfg['evaluation']['output_subdir']
        destination.mkdir()
        identity={'checkpoint_sha256':checksum,'seed':self.cfg['project']['seed'],
                  'geometry_mode':self.cfg['model']['geometry_mode']}
        fingerprints={split:records_identity(read_jsonl(self.prepared/f'{split}.jsonl'),self.cfg,split)
                      for split in self.cfg['data']['test_splits']}
        manifest={'status':'complete','identity':identity,'test_fingerprints':fingerprints}
        (destination/'evaluation_manifest.yaml').write_text(yaml.safe_dump(manifest),encoding='utf8')
        self.write_summary(destination,checksum,.73)
        for split in self.cfg['data']['test_splits']:
            for prefix in ('predictions_','confusion_matrix_'):
                # These units verify presence/attribution, not model predictions.
                # Actual CSV schema and numeric outputs are covered end to end.
                (destination/f'{prefix}{split}.csv').write_text('orchestration artifact-presence fixture\n',encoding='utf8')
        return checkpoint,destination,manifest

    def write_summary(self,destination,checksum,threshold):
        with (destination/'summary.csv').open('w',encoding='utf8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=['split','checkpoint_sha256','threshold'])
            writer.writeheader()
            writer.writerows({'split':split,'checkpoint_sha256':checksum,'threshold':threshold}
                             for split in self.cfg['data']['test_splits'])

    def boundaries(self):
        stack=contextlib.ExitStack()
        self.addCleanup(stack.close)
        init=stack.enter_context(patch.object(workflow,'init_runtime'))
        preflight=stack.enter_context(patch.object(workflow,'preflight',return_value={'checked':True}))
        prepare=stack.enter_context(patch.object(workflow,'prepare_dataset'))
        train=stack.enter_context(patch.object(workflow,'train',return_value={'stage':'train'}))
        evaluate=stack.enter_context(patch.object(workflow,'evaluate',return_value={'stage':'evaluate'}))
        return init,preflight,prepare,train,evaluate

    def test_fresh_workflow_orders_preflight_preparation_training_evaluation(self):
        events=[]
        original=copy.deepcopy(self.cfg)
        init,preflight,prepare,train,evaluate=self.boundaries()
        init.side_effect=lambda *_:events.append('runtime')
        preflight.side_effect=lambda *_:events.append('preflight')
        def preparing(cfg):
            events.append('prepare');return self.materialize_preparation(cfg)
        prepare.side_effect=preparing
        train.side_effect=lambda *_:events.append('train') or {'stage':'train'}
        evaluate.side_effect=lambda *_:events.append('evaluate') or {'stage':'evaluate'}
        result=workflow.run(self.cfg)
        self.assertEqual(events,['runtime','preflight','prepare','train','evaluate'])
        self.assertEqual(result,{'stage':'train','evaluation':{'stage':'evaluate'}})
        self.assertEqual(self.cfg,original)

    def test_preflight_failure_stops_before_preparation_or_models(self):
        _,preflight,prepare,train,evaluate=self.boundaries()
        preflight.side_effect=RuntimeError('fixture incompatible dependency')
        with self.assertRaisesRegex(RuntimeError,'incompatible dependency'): workflow.run(self.cfg)
        prepare.assert_not_called();train.assert_not_called();evaluate.assert_not_called()
        self.assertFalse(self.prepared.exists())

    def test_complete_matching_preparation_is_reused(self):
        self.materialize_preparation()
        _,_,prepare,train,evaluate=self.boundaries()
        workflow.run(self.cfg)
        prepare.assert_not_called();train.assert_called_once();evaluate.assert_called_once()

    def test_missing_partial_or_unattributed_preparation_is_rejected(self):
        _,_,prepare,train,evaluate=self.boundaries()
        self.cfg['workflow']['prepare_if_missing']=False
        with self.assertRaises(FileNotFoundError): workflow.run(self.cfg)
        self.materialize_preparation()
        missing=self.prepared/'validation.jsonl';saved=missing.read_bytes();missing.unlink()
        with self.assertRaisesRegex(ValueError,'incomplete'): workflow.run(self.cfg)
        missing.write_bytes(saved)
        (self.prepared/'preparation_config.yaml').unlink()
        with self.assertRaisesRegex(ValueError,'no configuration provenance'): workflow.run(self.cfg)
        prepare.assert_not_called();train.assert_not_called();evaluate.assert_not_called()

    def test_preparation_configuration_mismatch_cannot_be_silently_reused(self):
        self.materialize_preparation()
        self.cfg['data']['image_quality']=90
        _,_,prepare,train,evaluate=self.boundaries()
        with self.assertRaisesRegex(ValueError,'configuration differs'): workflow.run(self.cfg)
        prepare.assert_not_called();train.assert_not_called();evaluate.assert_not_called()

    def test_existing_last_requests_verified_resume_without_mutating_input(self):
        self.materialize_preparation()
        self.run_dir.mkdir(parents=True)
        (self.run_dir/'last.pt').write_bytes(b'orchestration resume marker; train boundary is mocked')
        self.cfg['workflow']['evaluate_after_training']=False
        _,_,prepare,train,evaluate=self.boundaries()
        workflow.run(self.cfg)
        self.assertTrue(train.call_args.args[0]['training']['checkpoint']['resume'])
        self.assertFalse(self.cfg['training']['checkpoint']['resume'])
        prepare.assert_not_called();evaluate.assert_not_called()

    def test_complete_evaluation_is_reused_only_with_current_test_fingerprints(self):
        checkpoint,destination,_=self.complete_evaluation()
        before=(destination/'summary.csv').read_bytes()
        _,_,prepare,train,evaluate=self.boundaries()
        with patch('bmrga.engine.runner._safe_load',return_value=checkpoint):
            workflow.run(self.cfg)
        prepare.assert_not_called();train.assert_called_once();evaluate.assert_not_called()
        self.assertEqual((destination/'summary.csv').read_bytes(),before)

    def test_modified_test_image_cannot_reuse_a_completed_summary(self):
        checkpoint,destination,_=self.complete_evaluation()
        split=self.cfg['data']['test_splits'][0]
        path=Path(read_jsonl(self.prepared/f'{split}.jsonl')[0]['image_path'])
        Image.new('RGB',(6,6),'yellow').save(path)
        before=(destination/'summary.csv').read_bytes()
        _,_,_,_,evaluate=self.boundaries()
        with patch('bmrga.engine.runner._safe_load',return_value=checkpoint), \
             self.assertRaisesRegex(FileExistsError,'Test records/images changed'):
            workflow.run(self.cfg)
        evaluate.assert_not_called()
        self.assertEqual((destination/'summary.csv').read_bytes(),before)

    def test_completed_evaluation_cannot_silently_skip_new_profile_settings(self):
        checkpoint,destination,manifest=self.complete_evaluation()
        self.cfg['evaluation']['profile'].update(enabled=True,batch_size=2,warmup_batches=1,measured_batches=3)
        _,_,_,_,evaluate=self.boundaries()
        path=destination/'evaluation_manifest.yaml'
        with patch('bmrga.engine.runner._safe_load',return_value=checkpoint):
            with self.assertRaisesRegex(FileExistsError,'lacks the requested profiling'):
                workflow.run(self.cfg)
            profile={'requested_batch_size':2,'batch_size':2,'warmup_batches':1,'measured_batches':3,
                     'evaluation_id':'fixture-evaluation'}
            manifest['identity']['evaluation_id']='fixture-evaluation'
            manifest['runtime']={'inference_profile':profile}
            (destination/'inference_profile.yaml').write_text(yaml.safe_dump(profile),encoding='utf8')
            path.write_text(yaml.safe_dump(manifest),encoding='utf8')
            workflow.run(self.cfg)
            self.cfg['evaluation']['profile']['measured_batches']=4
            with self.assertRaisesRegex(FileExistsError,'profiling settings/provenance differ'):
                workflow.run(self.cfg)
        evaluate.assert_not_called()

    def test_missing_or_corrupt_evaluation_attribution_is_rejected(self):
        checkpoint,destination,_=self.complete_evaluation()
        split=self.cfg['data']['test_splits'][0]
        artifact=destination/f'predictions_{split}.csv';payload=artifact.read_bytes();artifact.unlink()
        _,_,_,_,evaluate=self.boundaries()
        with patch('bmrga.engine.runner._safe_load',return_value=checkpoint):
            with self.assertRaisesRegex(FileExistsError,'artifacts are missing'): workflow.run(self.cfg)
            artifact.write_bytes(payload)
            checksum=hashlib.sha256((self.run_dir/'best.pt').read_bytes()).hexdigest()
            self.write_summary(destination,checksum,.5)
            with self.assertRaisesRegex(FileExistsError,'summary provenance differs'): workflow.run(self.cfg)
        evaluate.assert_not_called()

    def test_incomplete_or_foreign_evaluation_destination_is_not_reused(self):
        checkpoint,destination,manifest=self.complete_evaluation()
        path=destination/'evaluation_manifest.yaml'
        _,_,_,_,evaluate=self.boundaries()
        incomplete=copy.deepcopy(manifest);incomplete['status']='running'
        path.write_text(yaml.safe_dump(incomplete),encoding='utf8')
        with self.assertRaisesRegex(FileExistsError,'destination is incomplete'): workflow.run(self.cfg)
        for key,value in (('seed',99),('geometry_mode','static'),('checkpoint_sha256','different')):
            foreign=copy.deepcopy(manifest);foreign['identity'][key]=value
            path.write_text(yaml.safe_dump(foreign),encoding='utf8')
            with self.subTest(field=key),patch('bmrga.engine.runner._safe_load',return_value=checkpoint), \
                 self.assertRaisesRegex(FileExistsError,'another checkpoint/seed/mode'):
                workflow.run(self.cfg)
        evaluate.assert_not_called()

    def test_evaluation_from_another_data_protocol_cannot_be_reused(self):
        checkpoint,destination,manifest=self.complete_evaluation()
        manifest['identity']['data_protocol']='clean_exact_pairs_v1'
        (destination/'evaluation_manifest.yaml').write_text(yaml.safe_dump(manifest),encoding='utf8')
        _,_,_,_,evaluate=self.boundaries()
        with patch('bmrga.engine.runner._safe_load',return_value=checkpoint),self.assertRaises(FileExistsError):
            workflow.run(self.cfg)
        evaluate.assert_not_called()

    def test_summary_from_another_data_protocol_cannot_be_reused(self):
        checkpoint,destination,manifest=self.complete_evaluation()
        with (destination/'summary.csv').open('w',encoding='utf8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=['split','checkpoint_sha256','threshold','data_protocol'])
            writer.writeheader()
            writer.writerows({'split':split,'checkpoint_sha256':manifest['identity']['checkpoint_sha256'],
                'threshold':.73,'data_protocol':'clean_exact_pairs_v1'} for split in self.cfg['data']['test_splits'])
        _,_,_,_,evaluate=self.boundaries()
        with patch('bmrga.engine.runner._safe_load',return_value=checkpoint),self.assertRaisesRegex(FileExistsError,'summary provenance differs'):
            workflow.run(self.cfg)
        evaluate.assert_not_called()


if __name__=='__main__':
    unittest.main(verbosity=2)
