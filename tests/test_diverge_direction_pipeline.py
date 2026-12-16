"""Eight unique synthetic pairs, batch two, THREE actual optimizer updates.

One joint main update + CAR and utility updates. This is not a completed
three-stage scientific run. The full curriculum is verified remotely.
"""
from __future__ import annotations
import contextlib
import copy
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

from diverge_v2_helpers import configuration,encoders
from diverge_v2_fixtures import Tokenizer,Processor
from diverge_v2.config import load
from diverge_direction.model import RecipientModel as DIVERGEv2
from diverge_v2.model import principal_variant
from diverge_direction.protocol import plan as direction_plan, load as load_study
from diverge_v2.data import official_dataset,role_loader
from bmrga.data.partition import TrainingRole
from bmrga.engine.runner import _scheduler,_grad_scaler
from diverge_v2.training import _optimizer,_aux_optimizers,_train_epoch,validate,UpdateBudget
from diverge_v2.auxiliary import refit
from diverge_v2 import checkpoint,canonical
from diverge_v2.diagnostics import development_diagnostics
from diverge_v2.provenance import (root_of,source_manifest,bound_source,config_identity,sealed,digest,
    write_json,write_csv,read_sealed,read_csv,file_hash,numerical_environment)
from diverge_v2.registry import build_plan


@contextlib.contextmanager
def temporary_fixture():
    with tempfile.TemporaryDirectory(prefix='phase_b_pipeline_') as directory:
        try:yield directory
        finally:
            for logger in (logging.getLogger(),logging.getLogger('bmrga')):
                for handler in list(logger.handlers):
                    filename=getattr(handler,'baseFilename',None)
                    if filename and Path(filename).resolve().is_relative_to(Path(directory).resolve()):
                        logger.removeHandler(handler);handler.close()


class DirectionBoundedPipelineTests(unittest.TestCase):
    def test_eight_pairs_three_updates_reload_diagnostics_eval_resume_and_tables(self):
        torch.set_num_threads(1);torch.manual_seed(42)
        scratch=Path(__file__).resolve().parents[1]/'outputs/tmp_direction'
        scratch.mkdir(parents=True,exist_ok=True);tempfile.tempdir=str(scratch)
        self.assertGreaterEqual(int(os.environ.get('DIVERGE_V2_SMOKE_MAX_SAMPLES','8')),8)
        self.assertGreaterEqual(int(os.environ.get('DIVERGE_V2_SMOKE_MAX_STEPS','3')),3)
        with temporary_fixture() as directory:
            directory=Path(directory);tiny,base=configuration();cfg,_=load('config/diverge_direction_45.yaml')
            for name in ('geometry','evidence','solver'):cfg[name]=copy.deepcopy(tiny[name])
            cfg.update(output_root=str(directory/'outputs'),protocol_id='bounded_fixture')
            cfg['execution']['require_cuda']=False;cfg['roles']['auxiliary_views']=['clean']
            cfg['calibration']['minimum_samples']=2
            cfg['training']['auxiliary_epochs']=1
            cfg['diagnostics'].update(reference_samples=1,max_cached_samples=8,solver_steps=[0,1,3],matching_iterations=2)
            cfg['statistics']['bootstrap_iterations']=2
            base['logging']['tqdm']=True;base['training']['threshold'].update(num_steps=3)
            storage=directory/'data';data=storage/'mirage_news';prepared=data/'prepared';images=prepared/'images'
            images.mkdir(parents=True);(data/'raw').mkdir()
            base['data'].update(storage_root=str(storage),root=str(data),raw_dir=str(data/'raw'),parquet_dir=str(data/'raw'),
                prepared_dir=str(prepared),image_dir=str(images),prepare_log=str(prepared/'preparation.log'))
            rows=[];rng=np.random.default_rng(42)
            for i in range(8):
                path=images/f'pair_{i}.png';Image.fromarray(rng.integers(0,255,(8,8,3),dtype=np.uint8)).save(path)
                rows.append({'id':f'fixture-{i}','text':f'authentic paired fixture {i}','label':i%2,'split':'train','image_path':str(path)})
            (prepared/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            dataset=official_dataset(base,'train',Tokenizer(),Processor())
            assignments={'fit':[0,1],'reliability_fit':[2,3],'calibration_A':[4],'calibration_B':[5],'development':[6,7]}
            roles={name:TrainingRole(dataset,indices,name) for name,indices in assignments.items()}
            role_record=sealed({'evidence_status':'smoke','roles':assignments,'total_unique_samples':8})
            study,_,_=load_study('config/diverge_direction_45_study.yaml')
            plan=direction_plan(study,cfg,base)
            item=next(r for r in plan['runs'] if r['arm']=='D8' and r['seed']==42)
            plan.update(runs=[item],evidence_status='smoke',selection_lock_sha256=digest('UNIT FIXTURE ONLY'),
                config_sha256=config_identity(cfg,base),numerical_sha256=bound_source(cfg)['numerical_sha256'],
                training_budget=cfg['training'],role_policy=cfg['roles'],statistics=cfg['statistics'],
                comparison_families={'primary':['B2','B9'],'matched_controls':['B9','B10'],'coupling':[]})
            plan=sealed(plan);run=root_of(cfg)/'core'/item['run_id']
            model=DIVERGEv2(cfg,base,item['variant'],encoders=encoders(base));model.configure_support([1,1]);model.configure_stage('joint')
            device=torch.device('cpu');optimizer=_optimizer(model,base,'joint');scheduler=_scheduler(optimizer,base,1)
            scaler=_grad_scaler('fp32',device);aux=_aux_optimizers(model,base);budget=UpdateBudget(3)
            before=checkpoint.main_snapshot(model)
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                train_loader=role_loader(roles['fit'],cfg,base,42,1,training=True,teacher=True)
                batch=next(iter(train_loader));self.assertEqual(tuple(batch['pixel_values'].shape),(2,3,8,8))
                self.assertEqual(tuple(batch['input_ids'].shape),(2,4));self.assertEqual(set(batch['id']),{'fixture-0','fixture-1'})
                _train_epoch(model,train_loader,base,device,optimizer,scheduler,scaler,None,'joint',1,budget)
                self.assertNotEqual(before,checkpoint.main_snapshot(model))
                auxiliary=refit(model,roles,cfg,base,42,1,device,aux,budget)
                self.assertEqual(budget.total,3);self.assertEqual(budget.by_role,{'joint':1,'CAR':1,'utility':1})
                self.assertFalse(auxiliary['qualified_transfer'])  # One-item calibration roles deliberately lack support.
                predictions,threshold,score=validate(model,roles['development'],cfg,base,42,1,device)
                binding={'mechanism':'diverge_v2','source_scope':'training','numerical_sha256':plan['numerical_sha256'],
                    'numerical_environment':numerical_environment(),'config_sha256':config_identity(cfg,base),
                    'plan_sha256':plan['sha256'],'roles_sha256':role_record['sha256'],'run_id':item['run_id'],
                    'variant_sha256':item['numerical_recipe_sha256'],'seed':42,'phase':'core','evidence_status':'smoke'}
                payload=checkpoint.state(model,optimizer,scheduler,scaler,aux,binding=binding,stage='joint',epoch=1,
                    history=[{'epoch':1,'score':score}],early={'best':score['mean_macro_f1']},threshold=threshold,auxiliary=auxiliary,
                    updates={'total':3,'by_role':budget.by_role})
                payload['resolved_runtime']={'training':base['training']}
                checkpoint.save(run/'best.pt',payload);checkpoint.save(run/'last.pt',payload)
                restored=copy.deepcopy(model)
                checkpoint.load(run/'last.pt',restored,binding,optimizer=optimizer,scheduler=scheduler,scaler=scaler,aux_optimizers=aux,resume=True)
                self.assertEqual(scheduler.state_dict(),payload['scheduler'])
                self.assertEqual(optimizer.state_dict()['state'].keys(),payload['optimizer']['state'].keys())
                write_csv(run/'development_predictions.csv',predictions)
                selected={'threshold':threshold,'epoch':1,'score':score};write_json(run/'selected_development.json',selected)
                metadata=canonical.write_bundle(run,model,payload,selected,cfg,base)
                canonical.load_bundle(run,restored,expected_binding=binding,cfg=cfg,base=base)
                actual=canonical.capture(restored,role_loader(roles['development'],cfg,base,42,1,views=cfg['selection']['views']),
                    base,device,adapt=True,role='development',threshold=threshold)
                check=canonical.parity(predictions,actual,cfg['phase_b']['parity'])
                self.assertEqual(check['status'],'passed');write_json(run/'prediction_parity.json',sealed(check))
                development_diagnostics(restored,roles,cfg,base,42,device,threshold,run/'diagnostics',auxiliary,
                    smoke=True,arm='D8',checkpoint_sha256=file_hash(run/'best.pt'),selected_epoch=1)
                self.assertEqual(read_sealed(run/'diagnostic_prediction_parity.json')['status'],'passed')
                self.assertTrue((run/'diagnostics/numerical_sample_coverage.csv').is_file())
                params={'total':sum(p.numel() for p in model.parameters()),'trainable_joint':sum(p.numel() for p in model.parameters() if p.requires_grad)}
                complete=checkpoint.completion(run,binding,[p for p in run.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.npz')],
                    evidence_status='smoke',checkpoint_sha256=file_hash(run/'best.pt'),threshold=threshold,
                    threshold_source='synthetic_train_development_only',parameter_counts=params,optimizer_updates={'total':3},qualified_transfer=False)
                # One two-item official-schema serialization smoke, reusing two
                # of the eight synthetic pairs; this is not a hold-out estimate.
                split=base['data']['test_splits'][0]
                (prepared/(split+'.jsonl')).write_text(''.join(json.dumps({**r,'split':split})+'\n' for r in rows[6:]),encoding='utf8')
                authorization=sealed({'kind':'phase_b_official_evaluation_authorization','plan_sha256':plan['sha256'],
                    'selection_lock_sha256':plan['selection_lock_sha256'],'run_ids':[item['run_id']],
                    'evaluation_source_sha256':source_manifest()['evaluation_sha256'],'official_test_authorized':True,
                    'extension_source_sha256':plan['extension_source_sha256'],
                    'evidence_status':'smoke_only_not_a_researcher_approval'})
                write_json(root_of(cfg)/'official_evaluation_authorization.json',authorization)
                from diverge_direction.evaluation import evaluate_run
                from diverge_direction import evaluation as phase_b_evaluation
                real_progress=phase_b_evaluation.progress
                # Keep the official production five-split configuration intact;
                # restrict the smoke iterator to one two-item fixture split.
                def bounded_progress(iterable,*args,**kwargs):
                    return real_progress([split] if iterable is base['data']['test_splits'] else iterable,*args,**kwargs)
                writer=phase_b_evaluation.write_csv
                def report_first(path,records):
                    if Path(path).name=='summary.csv':self.assertIn('V2 PHASE B TEST '+split,output.getvalue())
                    return writer(path,records)
                with patch.object(phase_b_evaluation,'progress',side_effect=bounded_progress),patch.object(phase_b_evaluation,'write_csv',side_effect=report_first):
                    evaluated=evaluate_run(cfg,base,item,plan,run,Tokenizer(),Processor(),model=restored,smoke=True)
                    again=evaluate_run(cfg,base,item,plan,run,Tokenizer(),Processor(),model=restored,smoke=True)
                self.assertEqual(evaluated,again);self.assertEqual(evaluated['threshold'],threshold)
                self.assertEqual(len(read_csv(run/'evaluation'/('predictions_'+split+'.csv'))),2)
                # New recipient factorial and native raw-metric checks use only the two fixture rows.
                matrix=read_csv(run/'evaluation/diagnostics'/split/'recipient_factorial.csv')
                self.assertEqual({r['inference_recipient'] for r in matrix},{'both','vision','text'})
                self.assertEqual({r['trained_recipient'] for r in matrix},{'vision'})
                from diverge_direction.reporting import checked_metric
                checked_metric(read_csv(run/'evaluation'/('predictions_'+split+'.csv')),base['data']['labels'],threshold)
                bad=copy.deepcopy(model);bad.variant['recipient']='both'
                with self.assertRaises(ValueError):canonical.load_bundle(run,bad,expected_binding=binding,cfg=cfg,base=base)
                self.assertTrue((run/'last.pt').exists())
                self.assertEqual(budget.total,3)
            self.assertIn('classification_report',output.getvalue())
        self.assertFalse(directory.exists())
        print(json.dumps({'evidence_status':'smoke','unique_synthetic_pairs':8,'batch_size':2,
            'main_updates':1,'CAR_updates':1,'utility_updates':1,'total_optimizer_updates':budget.total,
            'test_samples':2,'test_splits_executed':1,'actual_pretrained_encoder_validation':False,
            'full_curriculum_validation':'pending_Vast_ai','recipient_policy':'vision','extension':'direction45','temporary_archives_removed':True}))


if __name__=='__main__':unittest.main()
