"""Independent two-row evidence-budget algebra and provenance checks."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.diverge_diagnostics import budget_matched_evidence
from bmrga.reporting.diverge_validation import verify_evidence_controls
from bmrga.utils.config import read_config


class EvidenceControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        self.identity={'checkpoint_sha256':'c'*64,'source_sha256':'s'*64,'dataset':'mirage_news',
            'seed':42,'validation_sha256':'v'*64}
        self.base=np.array([[-2.,2.],[1.,-1.]],dtype=np.float32)
        self.delta=np.array([[.001,-.001],[-.002,.002]],dtype=np.float32)
        self.records=[]
        for condition,multiplier in (('full',1.),('uniform_evidence',500.),('mean_evidence',1000.),('shuffled_evidence',-100.)):
            for index in range(2):
                self.records.append({'id':str(index),'sample_id':str(index),'split':'validation','condition':condition,
                    'target':index,'threshold':.5,'logits_base':json.dumps(self.base[index].tolist()),
                    'logits_final':json.dumps((self.base[index]+multiplier*self.delta[index]).tolist()),
                    'weights_text':'[1,1]','weights_vision':'[1,1]','class_evidence':'[0.5,0.5]',
                    'evidence_donor_id':str(1-index) if condition=='shuffled_evidence' else ''})

    def test_closed_form_magnitude_and_label_permutation(self):
        records,audit,reference=budget_matched_evidence(self.records,self.cfg,self.identity,'validation')
        self.assertEqual(len(records),6);self.assertEqual(len(audit),3)
        expected={'uniform_evidence':1/500,'mean_evidence':1/1000,'shuffled_evidence':1/100}
        for name,scale in expected.items():
            receipt=reference['conditions'][name]
            self.assertEqual(receipt['status'],'matched')
            self.assertAlmostEqual(receipt['scale'],scale,delta=scale*3e-4)
        for row in records:
            self.assertTrue(row['diagnostic_only'])
            self.assertFalse(row['geometry_weights_explain_final_logits'])
            self.assertEqual(row['weights_text'],'[1,1]')
        permuted=copy.deepcopy(self.records)
        for row in permuted:row['target']=1-row['target']
        _,_,again=budget_matched_evidence(permuted,self.cfg,self.identity,'validation')
        self.assertEqual(reference,again)

    def test_test_scores_reuse_validation_scale_and_source_binding(self):
        _,_,reference=budget_matched_evidence(self.records,self.cfg,self.identity,'validation')
        changed=copy.deepcopy(self.records)
        for row in changed:
            row['split']='test2_bbc_dalle'
            native=np.asarray(json.loads(row['logits_final']),dtype=np.float32)
            base=np.asarray(json.loads(row['logits_base']),dtype=np.float32)
            row['logits_final']=json.dumps((base+2*(native-base)).tolist())
        _,audit,reused=budget_matched_evidence(changed,self.cfg,self.identity,'test2_bbc_dalle',reference)
        self.assertEqual(reference,reused)
        for row in audit:
            self.assertFalse(row['test_refitting'])
            self.assertEqual(row['scale'],reference['conditions'][row['raw_condition']]['scale'])
            self.assertEqual(row['selection_split'],'validation')
        with self.assertRaisesRegex(ValueError,'same checkpoint/source/seed'):
            budget_matched_evidence(changed,self.cfg,{**self.identity,'seed':7},'test2_bbc_dalle',reference)
        with self.assertRaisesRegex(ValueError,'same checkpoint/source/seed'):
            budget_matched_evidence(changed,self.cfg,self.identity,'test2_bbc_dalle')

    def test_numpy_reconstruction_and_modified_output_rejected(self):
        from bmrga.reporting.diverge_validation import validate_test_prediction_roles
        derived,audit,reference=budget_matched_evidence(self.records,self.cfg,self.identity,'validation')
        validation=copy.deepcopy(self.records)
        for row in self.records+derived:row['split']='test2_bbc_dalle'
        for row in audit:row['split']='test2_bbc_dalle'
        with tempfile.TemporaryDirectory(prefix='.evidence-budget-',dir=ROOT/'outputs') as temporary:
            run=Path(temporary)
            path=run/self.cfg['evaluation']['output_subdir']/self.cfg['evaluation']['discriminative']['settings']['output_subdir']/'test2_bbc_dalle'
            path.mkdir(parents=True)
            (path/'conditional_inference.yaml').write_text(yaml.safe_dump({'evidence_reference':reference}),encoding='utf8')
            diagnostic={'predictions.csv':self.records+derived,'evidence_matching.csv':audit}
            self.assertEqual(validate_test_prediction_roles(diagnostic,self.cfg,'test2_bbc_dalle'),
                {'uniform_evidence_budget_matched','mean_evidence_budget_matched','shuffled_evidence_budget_matched'})
            imported={'root':run,'identity':self.identity,'validation':{'predictions.csv':validation}}
            checks=verify_evidence_controls(imported,self.cfg,'test2_bbc_dalle',diagnostic)
            self.assertTrue(all(item['status']=='pass' for item in checks))
            derived[0]['logits_final']='[0,0]'
            with self.assertRaisesRegex(ValueError,'raw-score interpolation'):
                verify_evidence_controls(imported,self.cfg,'test2_bbc_dalle',diagnostic)

    def test_zero_direction_and_historical_disabled_protocol(self):
        zero=copy.deepcopy(self.records)
        for row in zero:
            if row['condition']=='uniform_evidence':row['logits_final']=row['logits_base']
        _,audit,reference=budget_matched_evidence(zero,self.cfg,self.identity,'validation')
        self.assertEqual(reference['conditions']['uniform_evidence']['status'],'outside_tolerance')
        self.assertGreater(reference['conditions']['uniform_evidence']['scale'],0)
        historical=read_config(ROOT/'config/archive/diverge_mirage_news_matching.yaml')
        self.assertEqual(budget_matched_evidence(self.records,historical,self.identity,'validation'),([],[],None))

    def test_missing_provenance_fails_before_model_or_filesystem_work(self):
        from types import SimpleNamespace
        from bmrga.engine.discriminative_diagnostics import capture_diagnostics
        for key in self.identity:
            incomplete={name:value for name,value in self.identity.items() if name!=key}
            with self.subTest(missing=key):
                with self.assertRaisesRegex(ValueError,'provenance.*'+key):
                    budget_matched_evidence(self.records,self.cfg,incomplete,'validation')
        with tempfile.TemporaryDirectory(prefix='.evidence-budget-',dir=ROOT/'outputs') as temporary:
            target=Path(temporary)/'must_not_be_created'
            loader=SimpleNamespace(dataset=SimpleNamespace(split='validation'))
            with self.assertRaisesRegex(ValueError,'provenance.*source_sha256'):
                capture_diagnostics(None,loader,self.cfg,torch.device('cpu'),.5,target,
                    {key:value for key,value in self.identity.items() if key!='source_sha256'})
            self.assertFalse(target.exists())

    def test_actual_pilot_diagnostics_preserve_stage_source_and_cache(self):
        import hashlib
        from PIL import Image
        from bmrga.engine.checkpoint import source_identity
        from bmrga.engine.evaluation import records_identity
        from bmrga.experiments.roadmap import _validation_diagnostic
        from bmrga.models.network import BMRGANet
        from test_diverge_integration import TinyEncoders,Tokenizer,Processor

        (ROOT/'data/mirage_news').mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.pilot-provenance-',dir=ROOT/'data/mirage_news') as data_name, \
             tempfile.TemporaryDirectory(prefix='.pilot-provenance-',dir=ROOT/'outputs') as output_name:
            data,output=Path(data_name),Path(output_name);cfg=copy.deepcopy(self.cfg)
            cfg['experiments']={'enabled':False}
            cfg['project'].update(output_dir=str(output/'runs'),run_name='full__seed_42',
                variant='full',evidence_status='synthetic_test',protocol_sha256='synthetic_pilot_protocol')
            cfg['data'].update(root=str(data),raw_dir=str(data/'raw'),parquet_dir=str(data/'raw'),
                prepared_dir=str(data/'prepared'),image_dir=str(data/'prepared/images'),
                prepare_log=str(data/'prepared/preparation.log'),max_samples_per_split=2)
            cfg['model'].update(embed_dim=8,metric_rank=2,subprototypes_per_class=2,text_max_length=4,
                image_size=8,local_files_only=True,gradient_checkpointing=False)
            cfg['geometry']['qp_steps']=2
            cfg['geometry']['discriminative'].update(evidence_hidden_dim=4,correctness_hidden_dim=3)
            cfg['training'].update(device='cpu',precision='fp32',batch_size=2,eval_batch_size=2,
                num_workers=0,cpu_threads=1,persistent_workers=False)
            cfg['environment'].update(require_cuda=False,check_on_start=False,probe_on_start=False)
            cfg['diverge']['diagnostics'].update(profile_solver=False,trace_sample_limit=2,reference_sample_limit=2)
            cfg['evaluation']['discriminative']['settings'].update(reference_max_iterations=30,reference_sample_limit=2)
            cfg['logging']['tqdm']=False
            prepared=data/'prepared';prepared.mkdir();rows=[]
            for index in range(2):
                image=prepared/f'validation_{index}.png'
                Image.new('RGB',(8,8),(30+index*20,70,120)).save(image)
                rows.append({'id':f'validation_{index}','split':'validation','label':index,
                    'text':f'validation text {index}','image_path':str(image)})
            (prepared/'validation.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf8')
            fingerprint=records_identity(rows,cfg,'validation')
            source=source_identity()
            with patch('bmrga.models.network.DualEncoders',TinyEncoders), \
                 patch('bmrga.models.encoders.load_processors',return_value=(Tokenizer(),Processor())):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(23);model=BMRGANet(cfg)
                records={}
                for stage in ('base','evidence'):
                    path=output/'runs/full__seed_42/stages'/stage/'best.pt';path.parent.mkdir(parents=True)
                    torch.save({'model':model.state_dict(),'versions':{'source_sha256':source}},path)
                    records[stage]={'checkpoint':str(path),'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'source_sha256':source,'stage':stage,'threshold':.61,
                        'data_fingerprints':{'validation':{'sha256':fingerprint['sha256'],'records':2}}}
                for phase,stage in (('oracle','base'),('reliability','evidence'),('utility','evidence')):
                    with self.subTest(phase=phase):
                        result=_validation_diagnostic(cfg,records[stage],phase,oracle=phase=='oracle',locked_threshold=.37)
                        identity=result['binding']['identity']
                        self.assertEqual(identity['source_sha256'],source)
                        self.assertEqual(identity['mechanism_version'],cfg['project']['mechanism_version'])
                        self.assertEqual(identity['evidence_status'],'synthetic_test')
                        self.assertEqual(identity['threshold'],.37)
                        root=output/'runs/full__seed_42/roadmap_diagnostics'/phase
                        manifest=yaml.safe_load((root/'manifest.yaml').read_text(encoding='utf8'))
                        self.assertEqual(manifest['status'],'complete')
                        reference=yaml.safe_load((root/'conditional_inference.yaml').read_text(encoding='utf8'))['evidence_reference']
                        self.assertEqual(reference['binding']['source_sha256'],source)
                        self.assertEqual(reference['binding']['checkpoint_sha256'],records[stage]['checkpoint_sha256'])
                        self.assertEqual(set(reference['conditions']),{'uniform_evidence','mean_evidence','shuffled_evidence'})
                        with patch('bmrga.experiments.roadmap._load_selected',side_effect=AssertionError('Cache must avoid model loading')):
                            cached=_validation_diagnostic(cfg,records[stage],phase,oracle=phase=='oracle',locked_threshold=.37)
                        self.assertEqual(result,cached)
                changed={**records['evidence'],'source_sha256':'0'*64}
                with self.assertRaisesRegex(ValueError,'selected stage provenance'):
                    _validation_diagnostic(cfg,changed,'wrong_source')
                self.assertFalse((output/'runs/full__seed_42/roadmap_diagnostics/wrong_source').exists())
                missing={key:value for key,value in records['base'].items() if key!='source_sha256'}
                with patch('bmrga.experiments.roadmap._load_selected') as load:
                    with self.assertRaisesRegex(ValueError,'provenance requires source_sha256'):
                        _validation_diagnostic(cfg,missing,'missing_source')
                    load.assert_not_called()


if __name__=='__main__':unittest.main()
