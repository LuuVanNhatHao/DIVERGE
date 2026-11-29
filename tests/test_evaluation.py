"""Two-example official-split fixtures, no training or pretrained downloads."""
from __future__ import annotations
import contextlib
import copy
import csv
import hashlib
import io
import json
import logging
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine import runner,evaluation
from bmrga.engine.checkpoint import checkpoint_payload,environment_identity
from bmrga.engine.metrics import report_and_metrics
from bmrga.utils.config import read_config,validate_evaluation_settings
from bmrga.utils.io import save_torch,write_csv
from bmrga.data.prepare import prepare_dataset
import test_training_engine as training_fixtures

FixtureNetwork=training_fixtures.FixtureNetwork


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.original_handlers=list(logging.getLogger().handlers)
        self.original_level=logging.getLogger().level
        for handler in self.original_handlers:
            logging.getLogger().removeHandler(handler)
        self.temporary=[]
        self.addCleanup(self.cleanup)

    def cleanup(self):
        logger=logging.getLogger()
        for handler in list(logger.handlers):
            if handler not in self.original_handlers:
                handler.close();logger.removeHandler(handler)
        for handler in self.original_handlers:
            if handler not in logger.handlers: logger.addHandler(handler)
        logger.setLevel(self.original_level)
        for directory in self.temporary: directory.cleanup()

    def fixture(self,dataset='mirage_news'):
        temp=tempfile.TemporaryDirectory(prefix='.evaluation-audit-',dir=ROOT/'data'/dataset)
        self.temporary.append(temp);root=Path(temp.name)
        cfg=read_config(f'config/archive/{dataset}_alignment.yaml')
        cfg['environment'].update(check_on_start=False,probe_on_start=False,require_cuda=False)
        cfg['project'].update(output_dir=str(root/'outputs'),run_name='fixture',seed=42,deterministic=True)
        raw=root/'raw';prepared=root/'prepared'
        cfg['data'].update(storage_root='data',root=str(root),raw_dir=str(raw),
                           prepared_dir=str(prepared),image_dir=str(prepared/'images'),
                           prepare_log=str(prepared/'prepare.log'),max_samples_per_split=2)
        if dataset=='mirage_news': cfg['data']['parquet_dir']=str(raw/'data')
        else:
            cfg['data'].update(raw_json=str(raw/'fixture.json'),extracted_image_root=str(raw),
                               image_search_roots=[str(raw)],archives=[])
        cfg['model'].update(embed_dim=16,metric_rank=8,subprototypes_per_class=2,
            image_size=16,text_max_length=8,local_files_only=True,gradient_checkpointing=False,
            text_id='test-only/text',vision_id='test-only/image',text_revision='fixture',vision_revision='fixture')
        cfg['training'].update(device='cpu',precision='fp32',epochs=1,batch_size=2,eval_batch_size=2,accumulation_steps=2,
                               num_workers=0,cpu_threads=1,persistent_workers=False,use_fused_adamw=False)
        cfg['logging'].update(tqdm=True,tqdm_mininterval=0.,log_every_steps=1)
        mm_content={'fixture':{}}
        for split_index,split in enumerate(cfg['data']['required_splits']):
            rows=[]
            for index in range(2):
                image_root=raw if dataset=='mm_health' else prepared
                path=image_root/'images'/split/f'{index}.jpg';path.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(12,12),(50+index*70,80+(split_index*10 if dataset=='mm_health' else 0),120)).save(path)
                if dataset=='mm_health':
                    rows.append({'id':f'{split}-{index}','source':'fixture',
                        'text':{'original':f'{split} article {index} real'},
                        'image':{'original':[str(path)]},'label':cfg['data']['labels'][index]})
                else:
                    rows.append({'id':f'{split}-{index}','text':f'article {index} real',
                                 'image_path':str(path),'label':index,'split':split})
            if dataset=='mm_health':mm_content['fixture'][split]=rows
            else:(prepared/f'{split}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf8')
        if dataset=='mm_health':
            Path(cfg['data']['raw_json']).write_text(json.dumps(mm_content),encoding='utf8')
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                prepare_dataset(cfg)
        torch.manual_seed(13)
        model=FixtureNetwork(cfg)
        with torch.no_grad():
            model.geometry.prototypes_t[1].copy_(model.geometry.prototypes_t[0])
            model.geometry.prototypes_v[1].copy_(model.geometry.prototypes_v[0])
        optimizer=runner._optimizer(cfg,model);scheduler=runner._scheduler(optimizer,cfg,1)
        # Initialize genuine optimizer/scheduler state for this checkpoint
        # fixture using one zero-gradient step, not a training epoch.
        for parameter in model.parameters(): parameter.grad=torch.zeros_like(parameter)
        optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
        scaler=runner._grad_scaler('fp32',torch.device('cpu'))
        _,_,metrics,_=report_and_metrics(np.array([0,1]),np.full((2,2),.5),cfg['data']['labels'],.73,4)
        state={'threshold':.73,'best_threshold':.73,'best_epoch':1,'best_score':metrics['macro_f1'],
               'bad_epochs':0,'early_stopped':False,'optimizer_steps':1}
        history=[{'epoch':1,'optimizer_steps':1,**metrics}]
        fingerprints={split:{'records':2,'sha256':hashlib.sha256((prepared/f'{split}.jsonl').read_bytes()).hexdigest()}
                      for split in ('train','validation')}
        checkpoint=checkpoint_payload(model,optimizer,scheduler,scaler,1,state,cfg,history,1,
                                     fingerprints,environment_identity(torch.device('cpu')))
        run=root/'outputs'/'fixture';run.mkdir(parents=True)
        save_torch(run/'best.pt',checkpoint)
        (run/'last.pt').write_bytes(b'invalid last proves best is the default')
        config=root/'fixture.yaml';config.write_text(yaml.safe_dump(cfg),encoding='utf8')
        return cfg,config,checkpoint,run

    def run_entrypoint(self,config):
        with patch.object(sys,'argv',['scripts/evaluate.py',str(config)]):
            runpy.run_path(str(ROOT/'scripts'/'evaluate.py'),run_name='__main__')

    def read_csv(self,path):
        with path.open(encoding='utf8',newline='') as handle:
            reader=csv.DictReader(handle)
            return reader.fieldnames,list(reader)

    def test_official_five_splits_reports_threshold_and_exclusive_results(self):
        cfg,config,checkpoint,run=self.fixture()
        stdout=io.StringIO();stderr=io.StringIO();opened=[];saved=[]
        actual_loader=evaluation.make_loader
        def loader(*args,**kwargs):
            opened.append(args[1]);return actual_loader(*args,**kwargs)
        def writer(path,rows,fieldnames=None):
            if path.name=='summary.csv':
                for split in cfg['data']['test_splits']:
                    self.assertIn(f'split {split} |',stdout.getvalue())
                self.assertEqual(report.call_count,5)
            saved.append(path.name);return write_csv(path,rows,fieldnames)
        with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr), \
             patch.object(evaluation,'BMRGANet',side_effect=FixtureNetwork), \
             patch.object(evaluation,'load_processors',side_effect=lambda _:training_fixtures.TrainingEngineTests().processors()), \
             patch.object(evaluation,'make_loader',side_effect=loader), \
             patch.object(evaluation,'write_csv',side_effect=writer), \
             patch.object(evaluation.sklearn_metrics,'classification_report',wraps=classification_report) as report, \
             patch.object(runner,'tune_binary_threshold',side_effect=AssertionError('Test tuning forbidden')):
            self.run_entrypoint(config)
            dest=run/'evaluation'
            headers,rows=self.read_csv(dest/'summary.csv')
            self.assertEqual([row['split'] for row in rows],cfg['data']['test_splits'])
            self.assertEqual(opened,cfg['data']['test_splits'])
            for key in ('accuracy','macro_f1','weighted_f1','macro_precision','macro_recall',
                        'weighted_precision','weighted_recall','threshold','seed','geometry_mode',
                        'checkpoint_sha256','checkpoint_epoch','comparison_id','evaluation_id'):
                self.assertIn(key,headers)
            self.assertEqual(len(headers),len(set(headers)))
            for row in rows:
                self.assertEqual(float(row['threshold']),.73)
                self.assertEqual(row['checkpoint_kind'],'best')
                self.assertEqual(int(row['samples']),2)
                self.assertTrue(np.isfinite(float(row['test_loss'])))
                _,pred=self.read_csv(dest/f'predictions_{row["split"]}.csv')
                self.assertEqual([value['id'] for value in pred],[f'{row["split"]}-0',f'{row["split"]}-1'])
                self.assertEqual([int(value['target']) for value in pred],[0,1])
                self.assertEqual([int(value['prediction']) for value in pred],[0,0])
                for value in pred:
                    self.assertAlmostEqual(float(value['prob_1']),.5,places=6)
                    self.assertEqual(value['target_label'],cfg['data']['labels'][int(value['target'])])
                    self.assertEqual(value['checkpoint_sha256'],row['checkpoint_sha256'])
                _,cm=self.read_csv(dest/f'confusion_matrix_{row["split"]}.csv')
                self.assertEqual(sum(int(value[f'pred_{index}']) for value in cm for index in (0,1)),2)
            manifest=yaml.safe_load((dest/'evaluation_manifest.yaml').read_text(encoding='utf8'))
            self.assertEqual(manifest['status'],'complete')
            self.assertEqual(list(manifest['test_fingerprints']),cfg['data']['test_splits'])
            before={path.name:path.read_bytes() for path in dest.iterdir() if path.suffix!='.log'}
            with self.assertRaises(FileExistsError): self.run_entrypoint(config)
            self.assertEqual(before,{path.name:path.read_bytes() for path in dest.iterdir() if path.suffix!='.log'})
            self.assertEqual(report.call_count,5)
        self.assertEqual(saved[-1],'summary.csv')
        self.assertEqual(stdout.getvalue().count('TEST classification_report'),5)
        self.assertIn('precision',stdout.getvalue())
        self.assertIn('Compute test metrics/reports',stderr.getvalue())
        self.assertIn('Serialize summary.csv',stderr.getvalue())
        print('Evaluation smoke: five official MiRAGeNews splits x2; actual sklearn reports before summary; saved validation threshold .73; no test tuning/overwrites')

    def test_mm_health_single_test_split_and_same_metric_columns(self):
        cfg,_,_,run=self.fixture('mm_health')
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()), \
             patch.object(evaluation,'BMRGANet',side_effect=FixtureNetwork), \
             patch.object(evaluation,'load_processors',side_effect=lambda _:training_fixtures.TrainingEngineTests().processors()):
            result=runner.evaluate(cfg)
        self.assertEqual([row['split'] for row in result['summary']],['test'])
        self.assertEqual(result['summary'][0]['threshold'],.73)
        self.assertEqual(result['summary'][0]['dataset'],'mm_health')
        self.assertEqual(result['summary'][0]['data_protocol'],'clean_exact_pairs_v1')
        self.assertEqual(result['manifest']['identity']['data_protocol'],'clean_exact_pairs_v1')
        self.assertTrue((run/'evaluation'/'summary.csv').is_file())

    def test_inference_mismatches_fail_before_loading_encoders_or_writing_results(self):
        cfg,_,_,run=self.fixture()
        for section,key,value in (('geometry','trust_radius',.2),('model','text_max_length',9),
                                  ('model','geometry_mode','static'),('project','seed',99),
                                  ('data','image_quality',80)):
            changed=copy.deepcopy(cfg);changed[section][key]=value
            with self.subTest(key=key),patch.object(evaluation,'load_processors') as processors, \
                 contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'Evaluation configuration differs'):
                    runner.evaluate(changed)
                processors.assert_not_called()
                self.assertFalse((run/'evaluation').exists())

    def test_threshold_and_best_selection_metadata_cannot_be_reassigned(self):
        cfg,_,checkpoint,run=self.fixture()
        for changes in ({'threshold':.5},{'threshold_source':'test'},{'best_epoch':2}):
            broken={**checkpoint,**changes};save_torch(run/'best.pt',broken)
            with self.subTest(changes=changes),patch.object(evaluation,'load_processors') as processors, \
                 contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(ValueError): runner.evaluate(cfg)
                processors.assert_not_called()
                self.assertFalse((run/'evaluation').exists())

    def test_comparison_id_pairs_modes_but_detects_changed_budget_and_seed(self):
        cfg=read_config('config/archive/mirage_news_alignment.yaml')
        baseline=evaluation.comparison_identity(cfg)
        other=copy.deepcopy(cfg);other['model']['geometry_mode']='conditional_gating'
        other['project']['run_name']='gate-seed42'
        self.assertEqual(evaluation.comparison_identity(other),baseline)
        other['training']['epochs']+=1
        self.assertNotEqual(evaluation.comparison_identity(other),baseline)
        _,_,first,_=report_and_metrics(np.array([0,1]),np.full((2,2),.5),['real','fake'],.73,4)
        _,_,second,_=report_and_metrics(np.array([0,1]),np.full((2,2),.5),['reliable','unreliable'],.73,4)
        self.assertEqual(list(evaluation._summary_metrics(first,['real','fake'])),
                         list(evaluation._summary_metrics(second,['reliable','unreliable'])))
        other=copy.deepcopy(cfg);other['project']['seed']+=1
        self.assertNotEqual(evaluation.comparison_identity(other),baseline)
        for bad in ('../escape','/absolute','nested/../escape','nested\\escape','C:/outside','nested//empty'):
            other=copy.deepcopy(cfg);other['evaluation']['output_subdir']=bad
            with self.subTest(bad=bad),self.assertRaises(ValueError): validate_evaluation_settings(other)
        for bad in ('summary.csv','evaluation_manifest.yaml','evaluation_config.yaml','../outside.log'):
            other=copy.deepcopy(cfg);other['evaluation']['log_file']=bad
            with self.subTest(log_file=bad),self.assertRaises(ValueError): validate_evaluation_settings(other)


if __name__=='__main__':
    unittest.main(verbosity=2)
