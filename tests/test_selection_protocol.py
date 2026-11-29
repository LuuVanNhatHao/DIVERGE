"""Checkpoint-selection/evidence units; no encoder, dataset or training epoch.

Hand-specified score sequences test a selection state machine, not benchmark
measurements. Tiny zero-gradient optimizer steps initialize serialization state.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.runner import _selection_update,_batches
from bmrga.engine.checkpoint import (checkpoint_payload,validate_resume,
    _validation_prediction_rows,_write_validation_evidence,_write_training_history,_retained_path)
from bmrga.utils.config import read_config
from bmrga.utils.io import save_torch
from bmrga.data.schema import fingerprint
from bmrga.models.geometry import BMRGAGeometry


class SelectionProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='.selection-evidence-',dir=ROOT/'outputs')
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)

    def early(self,*,mode='max',strict=True,patience=3):
        value={'enabled':True,'metric':'macro_f1' if mode=='max' else 'val_loss',
               'mode':mode,'patience':patience,'min_delta':.01}
        if strict:value['selection_rule']='strict_best'
        return value

    def initial(self,mode='max'):
        return {'best_score':-float('inf') if mode=='max' else float('inf'),
            'best_epoch':0,'best_threshold':.5,'bad_epochs':0,'early_stopped':False,
            'optimizer_steps':0,'threshold':.5}

    def config(self,*,mode='max',strict=True):
        cfg=read_config('config/archive/mirage_news_alignment.yaml')
        cfg['project'].update(output_dir=str(self.root),run_name='selection-unit',seed=42)
        cfg['training'].update(epochs=5,batch_size=2,eval_batch_size=2,accumulation_steps=1,
            history_file='training_history.json',validation_predictions_file='validation_predictions.csv')
        cfg['training']['early_stopping']=self.early(mode=mode,strict=strict)
        cfg['logging'].update(tqdm=False,tqdm_mininterval=0.)
        return cfg

    def selected_checkpoint(self,scores,*,mode='max',strict=True):
        """Serialization fixture with real optimizer/scheduler counters only."""
        cfg=self.config(mode=mode,strict=strict);early=cfg['training']['early_stopping']
        model=nn.Linear(2,2);optimizer=torch.optim.SGD(model.parameters(),lr=.01)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
        scaler=torch.amp.GradScaler('cuda',enabled=False)
        state=self.initial(mode);history=[]
        for epoch,score in enumerate(scores,1):
            for parameter in model.parameters():parameter.grad=torch.zeros_like(parameter)
            optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            state['optimizer_steps']=epoch
            state=_selection_update(early,score,.2+.1*epoch,epoch,state)
            history.append({'epoch':epoch,early['metric']:float(score),'threshold':state['threshold'],
                'optimizer_steps':epoch,'is_best':state['improved']})
        data={'train':{'records':2,'sha256':'a'*64},'validation':{'records':2,'sha256':'b'*64}}
        versions={'scope':'unit serialization fixture','source_sha256':hashlib.sha256(b'unit selection state').hexdigest()}
        payload=checkpoint_payload(model,optimizer,scheduler,scaler,len(scores),state,cfg,history,5,data,versions)
        return cfg,payload

    def source_rows(self):
        result=[]
        for index in range(2):
            image=self.root/f'{index}.jpg'
            Image.new('RGB',(4,4),(50+index*40,80,120)).save(image)
            result.append({'id':f'validation-{index}','split':'validation','label':index,
                'text':f'validation article {index}','image_path':str(image)})
        return result

    def test_sub_delta_new_best_does_not_reset_patience(self):
        early=self.early(patience=2);state=self.initial()
        state=_selection_update(early,.8,.3,1,state)
        state=_selection_update(early,.805,.7,2,state)
        self.assertTrue(state['is_best']);self.assertFalse(state['patience_improved'])
        self.assertEqual((state['best_epoch'],state['best_threshold'],state['best_score']),(2,.7,.805))
        self.assertEqual((state['patience_anchor'],state['patience_epoch'],state['bad_epochs']),(.8,1,1))
        state=_selection_update(early,.806,.4,3,state)
        self.assertTrue(state['is_best']);self.assertTrue(state['early_stopped'])
        self.assertEqual((state['best_epoch'],state['patience_epoch'],state['bad_epochs']),(3,1,2))

    def test_minimization_and_cumulative_anchor_improvement(self):
        early=self.early(mode='min');state=self.initial('min')
        for epoch,value in enumerate((.5,.495,.489),1):state=_selection_update(early,value,.2*epoch,epoch,state)
        self.assertEqual(state['best_epoch'],3);self.assertEqual(state['patience_epoch'],3)
        self.assertEqual(state['patience_anchor'],.489);self.assertEqual(state['bad_epochs'],0)
        self.assertAlmostEqual(state['best_threshold'],.6)

    def test_ties_keep_first_best_threshold_and_legacy_rule_is_unchanged(self):
        strict=self.early();state=_selection_update(strict,.8,.3,1,self.initial())
        tied=_selection_update(strict,.8,.9,2,state)
        self.assertFalse(tied['is_best']);self.assertEqual(tied['best_threshold'],.3)
        self.assertEqual(tied['threshold'],.9);self.assertEqual(tied['bad_epochs'],1)
        legacy=self.early(strict=False);state=_selection_update(legacy,.8,.3,1,self.initial())
        state=_selection_update(legacy,.805,.9,2,state)
        self.assertFalse(state['is_best']);self.assertEqual(state['best_epoch'],1)
        self.assertEqual(state['best_threshold'],.3);self.assertEqual(state['bad_epochs'],1)
        self.assertNotIn('patience_anchor',state)

    def test_invalid_semantics_and_nonfinite_selection_fail(self):
        early=self.early()
        for score,threshold in ((float('nan'),.5),(.8,float('inf')),(.8,-.1)):
            with self.assertRaises(FloatingPointError):_selection_update(early,score,threshold,1,self.initial())
        with self.assertRaises(ValueError):_selection_update({**early,'selection_rule':'typo'},.8,.5,1,self.initial())
        strict=_selection_update(early,.8,.3,1,self.initial())
        with self.assertRaises(ValueError):_selection_update(self.early(strict=False),.9,.4,2,strict)

    def test_strict_resume_uses_patience_epoch_instead_of_best_epoch(self):
        cfg,payload=self.selected_checkpoint([.8,.805])
        self.assertEqual(payload['best_epoch'],2);self.assertEqual(payload['patience_epoch'],1)
        self.assertEqual(payload['bad_epochs'],1)
        validate_resume(payload,cfg,payload['data_fingerprints'],5,payload['versions'])
        for key,value in (('bad_epochs',0),('patience_anchor',.805),('patience_epoch',2),('best_epoch',1)):
            broken=copy.deepcopy(payload);broken[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_resume(broken,cfg,broken['data_fingerprints'],5,broken['versions'])

    def test_legacy_checkpoint_resume_keeps_its_original_selection_semantics(self):
        cfg,payload=self.selected_checkpoint([.8,.805],strict=False)
        self.assertNotIn('selection_rule',payload);self.assertNotIn('patience_anchor',payload)
        self.assertEqual(payload['best_epoch'],1)
        validate_resume(payload,cfg,payload['data_fingerprints'],5,payload['versions'])
        cfg['training']['early_stopping']['selection_rule']='strict_best'
        with self.assertRaises(ValueError):validate_resume(payload,cfg,payload['data_fingerprints'],5,payload['versions'])

    def test_selected_validation_evidence_is_checkpoint_bound_and_reusable(self):
        cfg,best=self.selected_checkpoint([1.]);source=self.source_rows()
        probabilities=np.array([[.8,.2],[.1,.9]],dtype=np.float32)
        captured=[{'id':row['id'],'target':row['label'],'group_pair_sha256':fingerprint(row),
            'text_displacement':.02+index*.01,'vision_displacement':.05,
            'prob_0':float(probabilities[index,0]),'prob_1':float(probabilities[index,1])}
            for index,row in enumerate(source)]
        rows=_validation_prediction_rows(np.array([0,1]),probabilities,[row['id'] for row in source],source,
            cfg,1,best['threshold'],best['best_score'],captured=captured)
        best['validation_predictions']=rows
        dest=self.root/'selection-unit';dest.mkdir();save_torch(dest/'best.pt',best)
        _write_validation_evidence(dest,cfg,best);_write_validation_evidence(dest,cfg,best)
        path=dest/cfg['training']['validation_predictions_file']
        manifest=yaml.safe_load(path.with_suffix('.manifest.yaml').read_text(encoding='utf8'))
        self.assertEqual(manifest['checkpoint_sha256'],hashlib.sha256((dest/'best.pt').read_bytes()).hexdigest())
        self.assertEqual(manifest['predictions_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(manifest['selected_threshold'],best['threshold'])
        with path.open(encoding='utf8',newline='') as handle:saved=list(csv.DictReader(handle))
        self.assertEqual(len(saved),2);self.assertEqual(saved[1]['sample_id'],'validation-1')
        self.assertEqual(float(saved[0]['text_displacement']),.02)
        self.assertTrue(all(row['split']=='validation' for row in saved))
        path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'changed after publication'):_write_validation_evidence(dest,cfg,best)

    def test_history_json_recovers_only_an_authoritative_prefix(self):
        cfg,payload=self.selected_checkpoint([.8,.805]);dest=self.root/'history';dest.mkdir()
        _write_training_history(dest,cfg,payload['history'][:1])
        _write_training_history(dest,cfg,payload['history'])
        path=dest/cfg['training']['history_file'];document=json.loads(path.read_text())
        self.assertEqual(document['history'],payload['history'])
        self.assertEqual(document['selection_rule'],'strict_best')
        with self.assertRaises(ValueError):_write_training_history(dest,cfg,payload['history'][:1])
        altered=copy.deepcopy(payload['history']);altered[0]['threshold']=.99
        with self.assertRaises(ValueError):_write_training_history(dest,cfg,altered)

    def test_validation_predictions_reject_mismatched_ids_labels_and_diagnostics(self):
        cfg,_=self.selected_checkpoint([1.]);source=self.source_rows()
        probabilities=np.array([[.8,.2],[.1,.9]])
        ids=[row['id'] for row in source]
        for true,names in ((np.array([1,0]),ids),(np.array([0,1]),[ids[0],ids[0]])):
            with self.assertRaises(ValueError):_validation_prediction_rows(true,probabilities,names,source,cfg,1,.5,1.)
        captured=[{'id':row['id'],'target':row['label'],'group_pair_sha256':fingerprint(row),
            'prob_0':float(probabilities[i,0]),'prob_1':float(probabilities[i,1]),
            'text_displacement':None,'vision_displacement':None} for i,row in enumerate(source)]
        captured[0]['prob_0']=.7
        with self.assertRaises(ValueError):_validation_prediction_rows(np.array([0,1]),probabilities,ids,source,cfg,1,.5,1.,captured=captured)
        cfg['training']['validation_predictions_file']='../escaped.csv'
        with self.assertRaises(ValueError):_retained_path(self.root,cfg,'validation_predictions_file','.csv')

    def test_optional_batch_capture_uses_actual_geometric_weight_displacements(self):
        cfg=self.config();cfg['training'].update(device='cpu',precision='fp32')
        cfg['training']['auxiliary_losses']={'eta_base':0.,'eta_modality':0.}
        source=self.source_rows()
        class Records(torch.utils.data.Dataset):
            rows=source
            def __len__(self):return 2
            def __getitem__(self,index):
                return {'input_ids':torch.tensor([index,1]),'attention_mask':torch.ones(2,dtype=torch.long),
                    'pixel_values':torch.zeros(3,2,2),'labels':torch.tensor(index,dtype=torch.long),
                    'id':source[index]['id']}
        class TinyGeometricModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding=nn.Linear(2,4)
                self.geometry=BMRGAGeometry(4,2,2,2,cfg['geometry'])
            def forward(self,input_ids,attention_mask,pixel_values):
                text=self.embedding(input_ids.float())
                return self.geometry(text,text.flip(-1))
        model=TinyGeometricModel();loader=torch.utils.data.DataLoader(Records(),batch_size=2)
        captured=[]
        true,probabilities,ids,_=_batches(model,loader,cfg,torch.device('cpu'),'UNIT validation',prediction_records=captured)
        with torch.inference_mode():
            result=model(torch.tensor([[0,1],[1,1]]),torch.ones(2,2),torch.zeros(2,3,2,2))
        expected_t=(result['weights_t']-result['base_weights_t']).abs().mean(-1)
        expected_v=(result['weights_v']-result['base_weights_v']).abs().mean(-1)
        self.assertEqual(ids,[row['id'] for row in source]);np.testing.assert_array_equal(true,[0,1])
        for index,row in enumerate(captured):
            self.assertAlmostEqual(row['text_displacement'],float(expected_t[index]),places=7)
            self.assertAlmostEqual(row['vision_displacement'],float(expected_v[index]),places=7)
            self.assertEqual(row['group_pair_sha256'],fingerprint(source[index]))
            self.assertEqual(row['prob_1'],float(probabilities[index,1]))


if __name__=='__main__':unittest.main(verbosity=2)
