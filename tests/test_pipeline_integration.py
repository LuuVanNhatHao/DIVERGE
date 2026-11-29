"""One connected fixture pipeline, without pretrained weights or benchmark claims.

Two schema-valid raw records per official split pass through the real prepare,
train and evaluate entrypoints. Only pretrained backbone/processor loading is
replaced with local test objects. Exactly one training epoch and one evaluation
pass run; the completed-epoch resume performs no extra forward or update.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import logging
import random
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from sklearn.metrics import classification_report
import torch
from torch import nn
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from bmrga.data.loader import make_loader
from bmrga.engine import evaluation,runner
from bmrga.models import encoders
from bmrga.utils.config import read_config
from bmrga.utils.io import read_jsonl,write_csv


class LocalTextBackbone(nn.Module):
    """Test-only discriminative tower; never a pretrained compatibility claim."""
    def __init__(self):
        super().__init__()
        self.config=SimpleNamespace(hidden_size=8,model_type='deberta-v2')
        self.embedding=nn.Embedding(32,8)

    def forward(self,input_ids,attention_mask,return_dict=True):
        return {'last_hidden_state':self.embedding(input_ids)}


class LocalImageBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config=SimpleNamespace(hidden_size=8,model_type='siglip_vision_model')
        self.projection=nn.Linear(3,8)

    def forward(self,pixel_values,return_dict=True):
        return {'pooler_output':self.projection(pixel_values.mean(dim=(-2,-1)))}


def local_processors(_):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast,SiglipImageProcessor
    vocabulary={'[PAD]':0,'[UNK]':1,'article':2,'0':3,'1':4,'train':5,'validation':6}
    backend=Tokenizer(WordLevel(vocabulary,unk_token='[UNK]'))
    backend.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='[PAD]',unk_token='[UNK]')
    return tokenizer,SiglipImageProcessor(size={'height':16,'width':16})


class PipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='.pipeline-audit-',dir=ROOT/'data'/'mirage_news')
        self.root=Path(temporary.name)
        self.handlers=list(logging.getLogger().handlers)
        self.log_level=logging.getLogger().level
        for handler in self.handlers: logging.getLogger().removeHandler(handler)
        self.addCleanup(temporary.cleanup)
        self.addCleanup(self.restore_handlers)

    def restore_handlers(self):
        logger=logging.getLogger()
        for handler in list(logger.handlers):
            if handler not in self.handlers:
                handler.close();logger.removeHandler(handler)
        for handler in self.handlers:
            if handler not in logger.handlers: logger.addHandler(handler)
        logger.setLevel(self.log_level)

    def fixture(self):
        cfg=read_config(str(ROOT/'config'/'archive'/'mirage_news_alignment.yaml'))
        cfg['environment'].update(check_on_start=False,probe_on_start=False,require_cuda=False)
        cfg['project'].update(output_dir=str(self.root/'outputs'),run_name='connected-one-epoch',
                              seed=421,deterministic=True,data_lock_file=str(self.root/'all_splits_lock.yaml'))
        cfg['data'].update(storage_root='data',root=str(self.root),raw_dir=str(self.root/'raw'),
            parquet_dir=str(self.root/'raw'/'data'),prepared_dir=str(self.root/'prepared'),
            image_dir=str(self.root/'prepared'/'images'),prepare_log=str(self.root/'prepared'/'preparation.log'),
            max_samples_per_split=2)
        cfg['model'].update(text_id='test-only/text',vision_id='test-only/image',text_revision='fixture',
            vision_revision='fixture',local_files_only=True,cache_dir=str(self.root/'unused-cache'),
            embed_dim=16,metric_rank=8,subprototypes_per_class=2,image_size=16,text_max_length=8,
            gradient_checkpointing=False)
        cfg['training'].update(device='cpu',precision='fp32',epochs=1,batch_size=2,eval_batch_size=2,
            accumulation_steps="auto",num_workers=0,cpu_threads=1,persistent_workers=False,
            use_fused_adamw=False,learning_rate=.001,head_learning_rate=.003,warmup_ratio=0.)
        # Every candidate differs from the default .5, making saved-threshold
        # restoration inspectable without changing predictions or test labels.
        cfg['training'].update(batch_size='auto',eval_batch_size='auto',effective_batch_size=2,batch_size_candidates=[1,2])
        cfg['training']['threshold'].update(min=.55,max=.75,num_steps=3)
        cfg['training']['early_stopping']['selection_rule']='strict_best'
        cfg['training'].update(history_file='training_history.json',
            validation_predictions_file='validation_predictions.csv',verify_frozen_encoders=True,
            data_lock_file=str(self.root/'train_validation_lock.yaml'))
        cfg['evaluation']['data_lock_file']=str(self.root/'test_lock.yaml')
        cfg['logging'].update(tqdm=True,tqdm_mininterval=0.,log_every_steps=1,save_history_csv=True)
        cfg['experiments']['enabled']=False  # Isolate the existing single-run integration fixture.
        raw=Path(cfg['data']['parquet_dir']);raw.mkdir(parents=True)
        colors={}
        for split_index,split in enumerate(cfg['data']['required_splits']):
            rows=[]
            for label in (0,1):
                color=(25+split_index*20,55+label*70,105)
                buffer=io.BytesIO()
                Image.new('RGB',(12,12),color).save(buffer,format='PNG')
                rows.append({'image':{'bytes':buffer.getvalue(),'path':None},
                             'text':f'{split} article {label}','label':label})
                colors[(split,label)]=color
            pq.write_table(pa.Table.from_pylist(rows),raw/f'{split}-00000-of-00001.parquet')
        config_path=self.root/'fixture.yaml'
        config_path.write_text(yaml.safe_dump(cfg),encoding='utf8')
        return cfg,config_path,colors

    def run_entrypoint(self,name,config):
        with patch.object(sys,'argv',[f'scripts/{name}.py',str(config)]):
            return runpy.run_path(str(ROOT/'scripts'/f'{name}.py'),run_name='__main__')

    def assert_state_equal(self,left,right):
        if isinstance(left,torch.Tensor): self.assertTrue(torch.equal(left.cpu(),right.cpu()))
        elif isinstance(left,np.ndarray): np.testing.assert_array_equal(left,right)
        elif isinstance(left,dict):
            self.assertEqual(set(left),set(right))
            for key in left: self.assert_state_equal(left[key],right[key])
        elif isinstance(left,(list,tuple)):
            self.assertEqual(len(left),len(right))
            for a,b in zip(left,right): self.assert_state_equal(a,b)
        else: self.assertEqual(left,right)

    def test_raw_preparation_training_resume_and_single_evaluation_are_connected(self):
        cfg,config_path,colors=self.fixture()
        stdout=io.StringIO();stderr=io.StringIO()
        models=[];optimizers=[];schedulers=[];scalers=[];updates=[];forwards=[]
        train_splits=[];test_splits=[]
        initial=[]
        actual_optimizer=runner._optimizer;actual_scheduler=runner._scheduler
        actual_scaler=runner._grad_scaler;actual_update=runner._optimizer_update
        def backbone(name,trust,*,modality,**options):
            self.assertTrue(options['local_files_only'])
            return LocalTextBackbone() if modality=='text' else LocalImageBackbone()
        def observe_forward(module,args,kwargs):
            ids=kwargs['input_ids'];mask=kwargs['attention_mask'];pixels=kwargs['pixel_values']
            self.assertEqual(tuple(ids.shape),(2,8))
            self.assertEqual(tuple(mask.shape),(2,8))
            self.assertEqual(tuple(pixels.shape),(2,3,16,16))
            self.assertTrue(torch.isfinite(pixels).all())
            forwards.append(module.training)
        def optimizer_factory(settings,model):
            model.register_forward_pre_hook(observe_forward,with_kwargs=True)
            models.append(model)
            initial.append({key:value.detach().clone() for key,value in model.state_dict().items()})
            optimizer=actual_optimizer(settings,model);optimizers.append(optimizer)
            return optimizer
        def scheduler_factory(*args,**kwargs):
            scheduler=actual_scheduler(*args,**kwargs);schedulers.append(scheduler);return scheduler
        def scaler_factory(*args,**kwargs):
            scaler=actual_scaler(*args,**kwargs);scalers.append(scaler);return scaler
        def update(model,optimizer,scheduler,scaler,settings):
            gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
            self.assertGreater(sum(value.abs().sum().item() for value in gradients),0.)
            result=actual_update(model,optimizer,scheduler,scaler,settings)
            updates.append(result[0]);return result
        def train_loader(*args,**kwargs):
            train_splits.append(args[1]);return make_loader(*args,**kwargs)
        def test_loader(*args,**kwargs):
            test_splits.append(args[1]);return make_loader(*args,**kwargs)
        def serialize(path,records,fieldnames=None):
            if path.name=='summary.csv':
                for split in cfg['data']['test_splits']:
                    self.assertIn(f'split {split} |',stdout.getvalue())
                self.assertEqual(reports.call_count,6)
            return write_csv(path,records,fieldnames)
        with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr), \
             patch.object(encoders,'_load_auto',side_effect=backbone), \
             patch.object(runner,'load_processors',side_effect=local_processors), \
             patch.object(evaluation,'load_processors',side_effect=local_processors), \
             patch.object(runner,'_optimizer',side_effect=optimizer_factory), \
             patch.object(runner,'_scheduler',side_effect=scheduler_factory), \
             patch.object(runner,'_grad_scaler',side_effect=scaler_factory), \
             patch.object(runner,'_optimizer_update',side_effect=update), \
             patch.object(runner,'make_loader',side_effect=train_loader), \
             patch.object(evaluation,'make_loader',side_effect=test_loader), \
             patch.object(evaluation,'write_csv',side_effect=serialize), \
             patch.object(evaluation.sklearn_metrics,'classification_report',wraps=classification_report) as reports:
            self.run_entrypoint('prepare_data',config_path)
            prepared=Path(cfg['data']['prepared_dir'])
            for split in cfg['data']['required_splits']:
                rows=read_jsonl(prepared/f'{split}.jsonl')
                self.assertEqual([row['id'] for row in rows],[f'{split}-000000',f'{split}-000001'])
                self.assertEqual([row['label'] for row in rows],[0,1])
                self.assertEqual([row['source_row'] for row in rows],[0,1])
                for label,row in enumerate(rows):
                    self.assertEqual(row['text'],f'{split} article {label}')
                    self.assertEqual(row['split'],split)
                    with Image.open(row['image_path']) as image:
                        self.assertEqual(image.size,(12,12))
                        np.testing.assert_allclose(np.asarray(image)[0,0],colors[(split,label)],atol=5)
            self.run_entrypoint('train',config_path)
            self.assertEqual(updates,[True])
            self.assertEqual(forwards,[True,False])
            self.assertEqual(train_splits,['train','validation'])
            self.assertEqual(len(models),1)
            self.assertTrue(any(not torch.equal(value,initial[0][key])
                                for key,value in models[0].state_dict().items()))
            run=Path(cfg['project']['output_dir'])/cfg['project']['run_name']
            best=runner._safe_load(run/'best.pt');last=runner._safe_load(run/'last.pt')
            self.assertEqual(best['epoch'],1)
            self.assertEqual(best['optimizer_steps'],1)
            self.assertEqual(best['threshold_source'],'validation')
            self.assertEqual(best['selection_rule'],'strict_best')
            self.assertEqual(best['patience_epoch'],1)
            self.assertTrue((run/'parameter_audit.yaml').is_file())
            self.assertTrue((run/'validation_predictions.manifest.yaml').is_file())
            with (run/'validation_predictions.csv').open(encoding='utf8',newline='') as handle:
                selected_validation=list(csv.DictReader(handle))
            self.assertEqual(len(selected_validation),2)
            self.assertTrue(all(float(row['threshold'])==best['threshold'] for row in selected_validation))
            self.assertEqual(json.loads((run/'training_history.json').read_text(encoding='utf8'))['history'],best['history'])
            self.assertGreaterEqual(best['threshold'],.55)
            self.assertLessEqual(best['threshold'],.75)
            self.assert_state_equal(best,last)
            self.assert_state_equal(last['model'],models[0].state_dict())
            original_checkpoint=(run/'last.pt').read_bytes()
            original_history=(run/'train_history.csv').read_bytes()
            resumed=copy.deepcopy(cfg);resumed['training']['checkpoint']['resume']=True
            config_path.write_text(yaml.safe_dump(resumed),encoding='utf8')
            self.run_entrypoint('train',config_path)
            self.assertEqual(len(models),2)
            self.assertEqual(forwards,[True,False])
            self.assertEqual(updates,[True])
            self.assert_state_equal(models[1].state_dict(),last['model'])
            self.assert_state_equal(optimizers[1].state_dict(),last['optimizer'])
            self.assert_state_equal(schedulers[1].state_dict(),last['scheduler'])
            self.assert_state_equal(scalers[1].state_dict(),last['scaler'])
            self.assert_state_equal(random.getstate(),last['rng_python'])
            self.assert_state_equal(np.random.get_state(),last['rng_numpy'])
            self.assertTrue(torch.equal(torch.get_rng_state(),last['rng_torch']))
            self.assertEqual((run/'last.pt').read_bytes(),original_checkpoint)
            self.assertEqual((run/'train_history.csv').read_bytes(),original_history)
            config_path.write_text(yaml.safe_dump(cfg),encoding='utf8')
            with patch.object(runner,'tune_binary_threshold',side_effect=AssertionError('Test tuning forbidden')):
                self.run_entrypoint('evaluate',config_path)
            self.assertEqual(test_splits,cfg['data']['test_splits'])
            self.assertEqual(updates,[True])
            self.assertEqual(reports.call_count,6)
            dest=run/cfg['evaluation']['output_subdir']
            with (dest/'summary.csv').open(encoding='utf8',newline='') as handle:
                reader=csv.DictReader(handle);headers=reader.fieldnames;summary=list(reader)
            self.assertEqual([row['split'] for row in summary],cfg['data']['test_splits'])
            self.assertEqual(len(headers),len(set(headers)))
            for row in summary:
                self.assertEqual(int(row['samples']),2)
                self.assertEqual(row['checkpoint_kind'],'best')
                self.assertEqual(float(row['threshold']),best['threshold'])
                self.assertTrue(np.isfinite(float(row['test_loss'])))
                for key in ('accuracy','macro_f1','weighted_f1','macro_precision','macro_recall'):
                    self.assertTrue(np.isfinite(float(row[key])))
                with (dest/f'predictions_{row["split"]}.csv').open(encoding='utf8',newline='') as handle:
                    predictions=list(csv.DictReader(handle))
                self.assertEqual([entry['id'] for entry in predictions],
                                 [f'{row["split"]}-000000',f'{row["split"]}-000001'])
                self.assertEqual([int(entry['target']) for entry in predictions],[0,1])
                for entry in predictions:
                    self.assertEqual(int(entry['prediction']),int(float(entry['prob_1'])>=best['threshold']))
                    self.assertEqual(float(entry['threshold']),best['threshold'])
                    self.assertAlmostEqual(float(entry['prob_0'])+float(entry['prob_1']),1.,places=6)
            manifest=yaml.safe_load((dest/'evaluation_manifest.yaml').read_text(encoding='utf8'))
            self.assertEqual(manifest['status'],'complete')
            self.assertEqual(list(manifest['test_fingerprints']),cfg['data']['test_splits'])
            self.assertEqual(manifest['identity']['checkpoint_epoch'],1)
            self.assertEqual(manifest['identity']['threshold'],best['threshold'])
        self.assertIn('Preprocessing COMPLETE',stderr.getvalue())
        self.assertIn('Save audited manifests',stderr.getvalue())
        self.assertIn('Epoch 1/1 train',stderr.getvalue())
        self.assertIn('Tune validation threshold',stderr.getvalue())
        self.assertIn('Serialize summary.csv',stderr.getvalue())
        self.assertEqual(stdout.getvalue().count('VALIDATION classification_report'),1)
        self.assertEqual(stdout.getvalue().count('TEST classification_report'),5)
        self.assertIn('precision',stdout.getvalue())
        print('Connected pipeline PASS: raw Parquet -> preparation -> real loader/DualEncoders/BMRGANet/geometry '
              '-> one epoch/one update -> validation threshold/checkpoint -> no-op resume '
              '-> one five-split evaluation -> summary.csv; two examples per split; '
              'test-only backbones, no pretrained/benchmark validation')


if __name__=='__main__':
    unittest.main(verbosity=2)
