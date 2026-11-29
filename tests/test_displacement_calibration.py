"""Two-sample validation fits on genuine tiny metric predictions, no epochs."""
from __future__ import annotations
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine import calibration
from bmrga.utils.io import write_csv


class ValidationPairs(Dataset):
    split='validation'
    def __init__(self,root):
        self.rows=[]
        for index in range(2):
            image=root/f'{index}.png';Image.new('RGB',(2,2),(20+index*60,60,100)).save(image)
            self.rows.append({'id':f'validation-{index}','split':'validation','text':f'original pair {index}',
                'label':index,'image_path':str(image)})
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        return {'id':self.rows[index]['id'],'input_ids':torch.tensor([index+1,0.]),
            'attention_mask':torch.ones(2),'pixel_values':torch.tensor([0.,index+1]),'labels':torch.tensor(index)}


class TinyGate(nn.Module):
    mode='conditional_gating'
    def __init__(self):
        super().__init__();self.linear=nn.Linear(2,2,bias=False)
        with torch.no_grad():self.linear.weight.copy_(torch.eye(2)*.1)
        self.register_buffer('_displacement_scale',torch.tensor(1.))
    def forward(self,text,vision,scale):
        base=torch.ones_like(text)
        return {'weights_t':base+(self.linear(text)*scale).clamp(-.5,.5),
            'weights_v':base+(self.linear(vision)*scale).clamp(-.5,.5),
            'base_weights_t':base,'base_weights_v':base}


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__();self.geometry=TinyGate();self.encoder_calls=0;self.raise_scale=None
    def encode_modalities(self,input_ids,attention_mask,pixel_values):
        self.encoder_calls+=1;torch.rand(());random.random();np.random.rand()
        return {'text':input_ids,'vision':pixel_values}
    def classify_embeddings(self,encoded,*,displacement_scale):
        if displacement_scale==self.raise_scale:raise RuntimeError('deliberate candidate failure')
        return self.geometry(encoded['text'],encoded['vision'],displacement_scale)


class DisplacementCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.validation-match-',dir=ROOT)
        self.addCleanup(self.temporary.cleanup);self.root=Path(self.temporary.name)
        self.source=ValidationPairs(self.root);self.loader=DataLoader(self.source,batch_size=2,shuffle=False)
        self.reference=self.root/'full__seed_42';self.reference.mkdir()
        model={'fusion_mode':'bmrga','geometry_mode':'conditional_gating','text_id':'unit/text','vision_id':'unit/vision',
            'text_revision':'test-text','vision_revision':'test-image','embed_dim':2,'num_classes':2,'metric_rank':2,
            'subprototypes_per_class':2,'text_max_length':2,'image_size':2,'freeze_text':False,'freeze_vision':False}
        matching={'grid':[0.,1.,2.],'objective':'absolute','tie_break':'smallest_scale','tie_tolerance':1e-10,
            'epsilon':1e-8,'max_relative_mismatch':.05,'displacement_definition':'mean_absolute_weight'}
        self.cfg={'project':{'seed':42,'run_name':'matched__seed_42','regime':'fine_tuned'},
            'model':model,'data':{'dataset':'mirage_news','labels':['real','fake']},
            'training':{'non_blocking_transfer':False,'validation_predictions_file':'validation_predictions.csv',
                'displacement_matching':{'enabled':True,'reference_run':str(self.reference),'settings':matching}},
            'evaluation':{'hash_chunk_bytes':1024},'logging':{'tqdm':False,'tqdm_mininterval':0.}}
        declared=yaml.safe_load((ROOT/'config'/'archive'/'mirage_news_alignment.yaml').read_text(encoding='utf8'))
        for section in ('project','model','training'):
            self.cfg[section]={**declared[section],**self.cfg[section]}
        self.model=TinyModel();self.write_reference()

    def write_reference(self,target=None):
        cfg=copy.deepcopy(self.cfg);cfg['project']['run_name']='full__seed_42';cfg['model']['geometry_mode']='bmrga'
        cfg['training']['displacement_matching']['enabled']=False
        resolved=self.reference/'resolved_config.yaml';resolved.write_text(yaml.safe_dump(cfg),encoding='utf8')
        weights=self.reference/'best.pt';torch.save({'model':self.model.state_dict(),'config':cfg,'epoch':1},weights)
        weight_sha=hashlib.sha256(weights.read_bytes()).hexdigest()
        fingerprint,pairs=calibration._validation_identity(self.source.rows,self.cfg)
        with torch.inference_mode():out=self.model.classify_embeddings({'text':torch.tensor([[1.,0.],[2.,0.]]),
            'vision':torch.tensor([[0.,1.],[0.,2.]])},displacement_scale=2.)
        text=(out['weights_t']-out['base_weights_t']).abs().mean(-1).tolist()
        vision=(out['weights_v']-out['base_weights_v']).abs().mean(-1).tolist()
        rows=[{'id':row['id'],'sample_id':row['id'],'split':'validation','dataset':'mirage_news','seed':42,
            'target':index,'prediction':index,'prob_0':.7 if index==0 else .3,'prob_1':.3 if index==0 else .7,
            'group_pair_sha256':pairs[row['id']],'checkpoint_sha256':weight_sha,'checkpoint_epoch':1,
            'decision_threshold':.5,'threshold_source':'validation',
            'text_displacement':text[index] if target is None else target,
            'vision_displacement':vision[index] if target is None else target} for index,row in enumerate(self.source.rows)]
        predictions=self.reference/'validation_predictions.csv';write_csv(predictions,rows)
        manifest={'format_version':1,'status':'complete','split':'validation','dataset':'mirage_news','seed':42,
            'run_id':'full__seed_42','source_sha256':'a'*64,'threshold_source':'validation',
            'predictions_file':predictions.name,'config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True,
                ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest(),'samples':2,
            'data_fingerprints':{'validation':fingerprint},'selected_threshold':.5,'checkpoint_epoch':1,
            'checkpoint_sha256':weight_sha,'predictions_sha256':hashlib.sha256(predictions.read_bytes()).hexdigest()}
        predictions.with_suffix('.manifest.yaml').write_text(yaml.safe_dump(manifest),encoding='utf8')

    def fit(self):
        with patch.object(calibration,'environment_identity',return_value={'source_sha256':'a'*64}):
            return calibration.calibrate_validation_displacement(self.model,self.loader,self.cfg,torch.device('cpu'),1)

    def test_fit_runs_encoder_once_and_preserves_predictor_rng_flags(self):
        self.loader.generator=torch.Generator().manual_seed(701)
        loader_rng=self.loader.generator.get_state().clone()
        before={key:value.clone() for key,value in self.model.state_dict().items()}
        flags=[module.training for module in self.model.modules()];rng=torch.get_rng_state().clone()
        python_rng=random.getstate();numpy_rng=np.random.get_state()
        result=self.fit()
        self.assertEqual(result['status'],'matched');self.assertEqual(result['selected_scale'],2.)
        self.assertTrue(torch.equal(self.loader.generator.get_state(),loader_rng))
        self.assertEqual(self.model.encoder_calls,1);self.assertEqual(float(self.model.geometry._displacement_scale),2.)
        self.assertTrue(result['requires_validation_reselection']);self.assertFalse(result['fit_labels_used'])
        self.assertEqual(result['bindings']['candidate_state_excluded_buffers'],['geometry._displacement_scale'])
        for key,value in self.model.state_dict().items():
            if not key.endswith('_displacement_scale'):self.assertTrue(torch.equal(value,before[key]))
        self.assertEqual([module.training for module in self.model.modules()],flags)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng));self.assertEqual(random.getstate(),python_rng)
        np.testing.assert_equal(np.random.get_state()[1],numpy_rng[1])

    def test_test_loader_is_rejected_before_encoding(self):
        self.source.split='test'
        with self.assertRaisesRegex(ValueError,'test loader'):self.fit()
        self.assertEqual(self.model.encoder_calls,0)

    def test_changed_reference_bytes_block_fitting(self):
        path=self.reference/'validation_predictions.csv';path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'changed after selection'):self.fit()
        self.assertEqual(self.model.encoder_calls,0)

    def test_resumed_reference_uses_its_bound_selected_configuration(self):
        path=self.reference/'validation_predictions.csv'
        manifest_path=path.with_suffix('.manifest.yaml')
        manifest=yaml.safe_load(manifest_path.read_text(encoding='utf8'))
        original=yaml.safe_load((self.reference/'resolved_config.yaml').read_text(encoding='utf8'))
        selected=copy.deepcopy(original)
        selected['training']['checkpoint']['resume']=True
        selected['logging']['tqdm']=not original['logging']['tqdm']
        weights=self.reference/'best.pt';payload=torch.load(weights,map_location='cpu',weights_only=False)
        payload['config']=selected;torch.save(payload,weights)
        checksum=hashlib.sha256(weights.read_bytes()).hexdigest()
        with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
        for row in rows:row['checkpoint_sha256']=checksum
        write_csv(path,rows)
        manifest.update(selected_config=selected,checkpoint_sha256=checksum,
            config_sha256=hashlib.sha256(json.dumps(selected,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest(),
            predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest_path.write_text(yaml.safe_dump(manifest),encoding='utf8')
        fitted=self.fit()
        self.assertEqual(fitted['status'],'matched')
        self.assertEqual(fitted['bindings']['reference_checkpoint_sha256'],checksum)
        self.assertEqual(yaml.safe_load((self.reference/'resolved_config.yaml').read_text(encoding='utf8')),original)

    def test_different_training_or_selection_budget_cannot_supply_the_matching_reference(self):
        for key,value in (('head_learning_rate',.123),('epochs',99)):
            original=self.cfg['training'][key]
            self.cfg['training'][key]=value
            with self.assertRaisesRegex(ValueError,'budget protocol'):self.fit()
            self.cfg['training'][key]=original
        self.assertEqual(self.model.encoder_calls,0)

    def test_source_seed_encoder_and_regime_mismatch_are_explicit(self):
        for section,key,value in [('project','seed',13),('project','regime','frozen'),('model','text_revision','different')]:
            original=copy.deepcopy(self.cfg);self.cfg[section][key]=value
            with self.subTest(field=key),self.assertRaises(ValueError):self.fit()
            self.cfg=original
        with patch.object(calibration,'environment_identity',return_value={'source_sha256':'b'*64}):
            with self.assertRaisesRegex(ValueError,'source'):
                calibration.calibrate_validation_displacement(self.model,self.loader,self.cfg,torch.device('cpu'),1)

    def test_approved_source_reference_is_reused_without_rewriting_full(self):
        proof={'kind':'approved_evaluation_patch','baseline_revision':'667211a',
            'training_source_sha256':'a'*64,'evaluation_source_sha256':'b'*64,
            'approved_files':{'test-only-reviewed-source.py':'c'*64}}
        before={path:path.read_bytes() for path in self.reference.iterdir() if path.is_file()}
        with patch.object(calibration,'environment_identity',return_value={'source_sha256':'b'*64}), \
                patch('bmrga.engine.evaluation_recovery.compatible_evaluation_source',return_value=proof) as verifier:
            fitted=calibration.calibrate_validation_displacement(self.model,self.loader,self.cfg,torch.device('cpu'),1)
        verifier.assert_called_once_with('a'*64)
        self.assertEqual(fitted['status'],'matched');self.assertEqual(fitted['selected_scale'],2.)
        self.assertEqual(self.model.encoder_calls,1)
        self.assertEqual(fitted['bindings']['reference_source_sha256'],'a'*64)
        self.assertEqual(fitted['bindings']['candidate_source_sha256'],'b'*64)
        self.assertEqual(fitted['bindings']['reference_source_compatibility'],proof)
        self.assertEqual(before,{path:path.read_bytes() for path in before})

    def test_unapproved_or_wrong_current_source_proof_cannot_bypass_identity(self):
        approved={'kind':'approved_evaluation_patch','baseline_revision':'667211a',
            'training_source_sha256':'a'*64,'evaluation_source_sha256':'b'*64,'approved_files':{}}
        cases=[None,{**approved,'evaluation_source_sha256':'c'*64},
               {**approved,'training_source_sha256':'d'*64},{**approved,'kind':'unreviewed'}]
        for proof in cases:
            with self.subTest(proof=proof), \
                    patch.object(calibration,'environment_identity',return_value={'source_sha256':'b'*64}), \
                    patch('bmrga.engine.evaluation_recovery.compatible_evaluation_source',return_value=proof):
                with self.assertRaisesRegex(ValueError,'source identity differs'):
                    calibration.calibrate_validation_displacement(self.model,self.loader,self.cfg,torch.device('cpu'),1)
        self.cfg['project']['seed']=13
        with self.assertRaisesRegex(ValueError,'seed: reference=42, expected=13'):self.fit()
        self.assertEqual(self.model.encoder_calls,0)

    def test_failure_restores_flags_rng_and_does_not_publish_scale(self):
        self.model.raise_scale=1.;before=torch.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError,'deliberate'):self.fit()
        self.assertTrue(self.model.training);self.assertTrue(torch.equal(torch.get_rng_state(),before))
        self.assertEqual(float(self.model.geometry._displacement_scale),1.)
        self.assertFalse(hasattr(self.model.geometry,'validation_calibration'))

    def test_out_of_tolerance_fit_stays_a_reported_scientific_failure(self):
        self.write_reference(target=.9);result=self.fit()
        self.assertEqual(result['status'],'outside_tolerance')
        self.assertGreater(result['relative_mismatch'],.05)
        self.assertEqual(result['selected_scale'],2.)

    def test_reference_displacements_cannot_be_invented_from_probabilities(self):
        path=self.reference/'validation_predictions.csv'
        with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
        for row in rows:row['text_displacement']=''
        write_csv(path,rows)
        marker=path.with_suffix('.manifest.yaml');manifest=yaml.safe_load(marker.read_text())
        manifest['predictions_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        marker.write_text(yaml.safe_dump(manifest),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'actual unimodal'):self.fit()


if __name__=='__main__':unittest.main(verbosity=2)
