"""One epoch, four train/two validation/two per test split, no downloads.

Only encoders/processors are test-injected. Production loader, DGO, losses,
optimizer/CAR passes, selection, checkpoint, resume, diagnostics and reports run.
Every resulting artifact is synthetic_test and deleted with its temporary root.
"""
from __future__ import annotations
import contextlib
import copy
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config
from bmrga.engine import runner
from bmrga.engine.evaluation import records_identity
from bmrga.engine.discriminative_diagnostics import capture_diagnostics
from bmrga.reporting.diverge import export_tables
from bmrga.engine.correctness_selection import update_selection,write_handoff,load_handoff


class TinyEncoders(nn.Module):
    def __init__(self,cfg):
        super().__init__();dim=cfg['model']['embed_dim']
        self.text=nn.Embedding(32,4);self.vision=nn.Linear(3,4)
        self.text_proj=nn.Linear(4,dim);self.vision_proj=nn.Linear(4,dim)
    def forward(self,input_ids,attention_mask,pixel_values):
        return self.text_proj(self.text(input_ids).mean(1)),self.vision_proj(self.vision(pixel_values.mean((-2,-1))))


class Tokenizer:
    def __call__(self,text,**kwargs):
        length=kwargs['max_length'];values=[(sum(map(ord,word))%30)+1 for word in text.split()][:length]
        return {'input_ids':torch.tensor([values+[0]*(length-len(values))]),
                'attention_mask':torch.tensor([[1]*len(values)+[0]*(length-len(values))])}


class Processor:
    def __call__(self,images,return_tensors):
        value=np.asarray(images.resize((8,8)),dtype=np.float32).copy()/255.
        return {'pixel_values':torch.from_numpy(value).permute(2,0,1)[None]}


class DivergeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_one_epoch_resume_all_test_splits_and_diagnostics(self):
        (ROOT/'data/mirage_news').mkdir(parents=True,exist_ok=True)
        (ROOT/'outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.diverge-integration-',dir=ROOT/'data/mirage_news') as data_name, tempfile.TemporaryDirectory(prefix='.diverge-integration-',dir=ROOT/'outputs') as output_name:
            data=Path(data_name);output=Path(output_name)
            cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
            budgets=yaml.safe_load((ROOT/'tests/fixtures/diverge_cpu.yaml').read_text(encoding='utf8'))
            cfg['experiments']={'enabled':False}
            cfg['project'].update(output_dir=str(output/'runs'),run_name='full__seed_42',seed=42,
                evidence_status='synthetic_test',variant='full',protocol_sha256='synthetic_test_protocol',data_lock_file=str(output/'all_splits_lock.yaml'))
            cfg['data'].update(root=str(data),raw_dir=str(data/'raw'),parquet_dir=str(data/'raw'),prepared_dir=str(data/'prepared'),
                image_dir=str(data/'prepared/images'),prepare_log=str(data/'prepared/preparation.log'),max_samples_per_split=4)
            cfg['model'].update(embed_dim=budgets['embed_dim'],metric_rank=budgets['metric_rank'],subprototypes_per_class=2,
                text_max_length=4,image_size=8,local_files_only=True,gradient_checkpointing=False)
            cfg['geometry']['qp_steps']=10
            cfg['geometry']['discriminative'].update(evidence_hidden_dim=4,correctness_hidden_dim=3)
            cfg['training'].update(device='cpu',precision='fp32',epochs=1,batch_size=2,eval_batch_size=2,accumulation_steps=1,
                effective_batch_size=2,batch_size_candidates=[2],num_workers=0,cpu_threads=1,persistent_workers=False,
                use_fused_adamw=False,verify_frozen_encoders=True,data_lock_file=str(output/'train_validation_lock.yaml'))
            cfg['training']['curriculum'].update(stage='joint',partition_file=str(output/'train_partition.yaml'))
            cfg['training']['threshold'].update(min=.25,max=.75,num_steps=3)
            cfg['environment'].update(check_on_start=False,probe_on_start=False,require_cuda=False)
            cfg['logging']['save_history_csv']=False
            cfg['evaluation']['data_lock_file']=str(output/'test_lock.yaml')
            cfg['evaluation']['profile'].update(enabled=True,batch_size=2,warmup_batches=1,measured_batches=2)
            cfg['evaluation']['discriminative']['settings'].update(reference_max_iterations=300,reference_sample_limit=2)
            cfg['diverge']['diagnostics'].update(trace_sample_limit=2,reference_sample_limit=2)
            prepared=data/'prepared';prepared.mkdir()
            for split_index,split in enumerate(cfg['data']['required_splits']):
                records=[]
                for i in range(4 if split=='train' else 2):
                    path=data/'prepared/images'/f'{split}_{i}.png';path.parent.mkdir(exist_ok=True)
                    Image.new('RGB',(8,8),(10+split_index*20+i,40+i*15,100+i*7)).save(path)
                    records.append({'id':f'{split}_{i}','split':split,'label':i%2,'text':f'{split} text number {i}','image_path':str(path)})
                (prepared/f'{split}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records),encoding='utf8')
            stream=io.StringIO();logger=logging.getLogger();previous=list(logger.handlers)
            try:
                with patch('bmrga.models.network.DualEncoders',TinyEncoders),patch('bmrga.engine.runner.load_processors',return_value=(Tokenizer(),Processor())),patch('bmrga.engine.evaluation.load_processors',return_value=(Tokenizer(),Processor())),contextlib.redirect_stdout(stream):
                    trained=runner.train(cfg)
                    run=output/'runs/full__seed_42';best=runner._safe_load(run/'best.pt')
                    self.assertEqual(trained['completed_epochs'],1)
                    self.assertEqual(best['scheduler_updates'],1);self.assertEqual(best['car_optimizer_steps'],1)
                    self.assertEqual(best['optimizer_steps'],2)
                    resumed=copy.deepcopy(cfg);resumed['training']['checkpoint']['resume']=True
                    continuation=runner.train(resumed)
                    self.assertEqual(continuation['optimizer_steps'],2);self.assertEqual(len(continuation['history']),1)
                    result=runner.evaluate(cfg)
                    self.assertEqual(len(result['summary']),5)
                    self.assertEqual(result['manifest']['identity']['evidence_status'],'synthetic_test')
                    self.assertEqual(result['manifest']['identity']['threshold'],best['threshold'])
                    self.assertEqual(result['manifest']['resolved_training_batching'],best['resolved_batching'])
                    self.assertEqual(result['manifest']['training_reproducibility']['optimizer_steps'],2)
                    self.assertIn('VALIDATION classification_report',stream.getvalue())
                    self.assertEqual(stream.getvalue().count('=== TEST classification_report | split '),5)
                    diagnostic=run/'evaluation/discriminative_diagnostics/test1_nyt_mj'
                    self.assertTrue((diagnostic/'solver_traces.csv').is_file())
                    self.assertTrue((diagnostic/'correctness_probabilities.csv').is_file())
                    self.assertTrue((diagnostic/'evidence_matching.csv').is_file())
                    self.assertTrue((run/'validation_diagnostics/solver_reconstruction.npz').is_file())
                    import csv
                    with (run/'validation_diagnostics/predictions.csv').open(encoding='utf8',newline='') as handle:
                        validation=[row for row in csv.DictReader(handle) if row['condition']=='full']
                    delta=np.asarray([json.loads(row['logits_final']) for row in validation])-np.asarray([json.loads(row['logits_base']) for row in validation])
                    expected_budget=float(np.linalg.norm(delta-delta.mean(-1,keepdims=True),axis=-1).mean())
                    saved_budget=yaml.safe_load((run/'validation_diagnostics/conditional_inference.yaml').read_text(encoding='utf8'))['logit_reference']['target_mean']
                    self.assertAlmostEqual(saved_budget,expected_budget,places=6)
                    references=yaml.safe_load((run/'validation_diagnostics/conditional_inference.yaml').read_text(encoding='utf8'))['evidence_reference']
                    self.assertEqual(references['binding']['checkpoint_sha256'],result['manifest']['identity']['checkpoint_sha256'])
                    from bmrga.reporting.diverge_loading import _diagnostics
                    from bmrga.reporting.diverge_validation import verify_diagnostics
                    evidence={'definition':{'run_id':'full__seed_42'},'root':run,'identity':result['manifest']['identity'],
                        'diagnostics':{split:_diagnostics(run/'evaluation/discriminative_diagnostics'/split,{}) for split in cfg['data']['test_splits']}}
                    independent=verify_diagnostics({('mirage_news','full',42):evidence},[cfg])
                    coverage=[check for check in independent if check['check']=='independent_FP64_reference_coverage']
                    budgets=[check for check in independent if check['check']=='validation_fit_evidence_magnitude']
                    self.assertEqual(len(budgets),15)
                    self.assertTrue(all(check['status'] in ('pass','pending_outside_evidence_matching_tolerance',
                        'pending_uninformative_zero_reference') for check in budgets),budgets)
                    self.assertTrue(all(check['status']=='pass' for check in independent if check not in coverage and check not in budgets),independent)
                    self.assertTrue(all(check['reference_samples']==check['requested_samples'] for check in coverage))
                    self.assertTrue(all(check['status']=='pass' if check['qualified_samples']==check['requested_samples'] else
                                        check['status']=='pending_unqualified_or_missing_reference' for check in coverage))
                    print('Synthetic reference coverage (unconverged cases remain pending): '+json.dumps(coverage),file=sys.stderr)
                    self.assertTrue(any(check['check']=='independent_PGD_trajectory_objective_residual_feasibility' and check['trace_iterates']>100 for check in independent))
                    contaminated=copy.deepcopy(evidence)
                    for row in contaminated['diagnostics']['test1_nyt_mj']['predictions.csv']:
                        if row['condition']=='mean_evidence':row['condition']='oracle_evidence';row['diagnostic_only']='False'
                    with self.assertRaisesRegex(ValueError,'Oracle condition present'):
                        verify_diagnostics({('mirage_news','full',42):contaminated},[cfg])
                    from bmrga.reporting.diverge_validation import verify_numerical_store
                    altered=copy.deepcopy(evidence['diagnostics']['test1_nyt_mj'])
                    altered['solver_traces.csv'][0]['objective']=str(float(altered['solver_traces.csv'][0]['objective'])+1.)
                    roster=yaml.safe_load((diagnostic/'solver_roster.yaml').read_text(encoding='utf8'))
                    self.assertEqual(roster['numerical_store_version'],2)
                    self.assertEqual(roster['solver_policy']['policy'],'backtracking')
                    with np.load(diagnostic/'solver_reconstruction.npz',allow_pickle=False) as arrays:
                        with self.assertRaisesRegex(ValueError,'Independent numerical trace mismatch'):
                            verify_numerical_store(arrays,roster,altered,cfg)
                    from bmrga.utils.io import read_jsonl
                    from bmrga.data.loader import make_loader
                    from bmrga.models.network import BMRGANet
                    model=BMRGANet(cfg);model.load_state_dict(best['model']);model.eval()
                    test_loader=make_loader(cfg,'test1_nyt_mj',Tokenizer(),Processor(),False)
                    with self.assertRaisesRegex(ValueError,'validation-only'):
                        capture_diagnostics(model,test_loader,cfg,torch.device('cpu'),best['threshold'],run/'forbidden_oracle',{},oracle=True)
                    self.assertFalse((run/'forbidden_oracle').exists())
            finally:
                for handler in list(logger.handlers):
                    if handler not in previous:handler.close();logger.removeHandler(handler)
                for handler in previous:
                    if handler not in logger.handlers:logger.addHandler(handler)

    def test_twelve_pending_schemas_and_immutable_export(self):
        (ROOT/'outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.diverge-export-',dir=ROOT/'outputs') as temporary:
            cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
            cfg['experiments']['diverge']['reporting']['output_dir']=temporary
            with contextlib.redirect_stdout(io.StringIO()):first=export_tables(cfg);second=export_tables(cfg)
            self.assertEqual(first['output_dir'],second['output_dir']);self.assertEqual(first['measured_runs'],0)
            root=Path(first['output_dir'])
            self.assertEqual(len(list(root.glob('Table_*.csv'))),12)
            report=json.loads((root/'consistency_report.json').read_text(encoding='utf8'))
            self.assertEqual(report['status'],'incomplete')
            index=json.loads((root/'report_index.json').read_text(encoding='utf8'))
            self.assertTrue(index['single_seed_diagnostics_are_not_cohort_means'])
            for name in ('validation_matching_audit.csv','intervention_seed_metrics.csv','solver_seed_metrics.csv','curriculum_stage_metrics.csv'):
                self.assertIn(name,index['read_first']);self.assertTrue((root/name).is_file())
            import zipfile
            self.assertIn('word/document.xml',zipfile.ZipFile(root/'tables.docx').namelist())
            self.assertIn('N/A',(root/'tables.tex').read_text(encoding='utf8'))


if __name__=='__main__':unittest.main()
