"""Tiny independent matching/reference checks; no benchmark measurements."""
from __future__ import annotations
import copy
import csv
import hashlib
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.displacement import match_scale,calibrate_discriminative_gate,_observed,TrainingDisplacement,validate_training_matching
from bmrga.models.discriminative import DiscriminativeGeometry
from bmrga.reporting.diverge_loading import matching_qualification,matching_cohort,matching_checks
from bmrga.utils.config import read_config
from bmrga.utils.discriminative_config import validate_match_search


class TinyControl(torch.nn.Module):
    """Test adapter for actual geometry; never a production encoder substitute."""
    def __init__(self,cfg,mode):
        super().__init__();self.encodes=0
        self.geometry=DiscriminativeGeometry(8,2,2,4,cfg['geometry'],mode)

    def encode_modalities(self,input_ids,attention_mask,pixel_values):
        self.encodes+=1
        return {'text':input_ids,'vision':pixel_values}

    def classify_embeddings(self,encoded,**kwargs):
        return self.geometry(encoded['text'],encoded['vision'],**kwargs)


class TinyValidation:
    def __init__(self,batch):
        self.batch=batch
        self.dataset=SimpleNamespace(split='validation',rows=[{'id':sample} for sample in batch['id']])
        self.generator=torch.Generator().manual_seed(357)
    def __iter__(self):return iter([self.batch])
    def __len__(self):return 1


class DiscriminativeMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.cfg=read_config(ROOT/'config/diverge_mirage_news.yaml')
        self.settings=self.cfg['evaluation']['discriminative']['settings']['match_search']
        self.tolerance=self.cfg['evaluation']['discriminative']['settings']['match_relative_tolerance']

    def test_tiny_positive_linear_target_against_closed_form(self):
        target=np.array([.003908062992365376]);direction=np.array([[4.],[8.]])
        result=match_scale(lambda scale:scale*direction,target,self.tolerance,self.settings)
        self.assertEqual(result['status'],'matched')
        self.assertAlmostEqual(result['scale'],target[0]/6,delta=target[0]/6*2e-6)
        self.assertTrue(all(row['scale']>0 for row in result['candidate_trace']))
        # Historical 0.25 minimum would select zero for this target.
        self.assertLess(target[0],np.abs(.25*direction.mean(0)-target)[0])

    def test_two_component_minimax_against_analytic_infeasible_solution(self):
        target=np.array([.0001,.0002]);direction=np.full((2,2),.1)
        result=match_scale(lambda scale:scale*direction,target,self.tolerance,self.settings)
        allowance=self.tolerance*target+self.settings['absolute_displacement_tolerance']
        exact=(target[0]*allowance[1]+target[1]*allowance[0])/(.1*allowance.sum())
        self.assertAlmostEqual(result['scale'],exact,delta=exact*2e-6)
        self.assertEqual(result['status'],'outside_tolerance')
        self.assertGreater(result['scale'],0)

    def test_two_tiny_targets_feasible_box_profile(self):
        target=np.array([.00010769833326339722,.0001289779305458069])
        slopes=np.stack((target*500,target*1500))
        result=match_scale(lambda scale:np.minimum(scale*slopes,.45),target,self.tolerance,self.settings)
        self.assertEqual(result['status'],'matched')
        self.assertAlmostEqual(result['scale'],.001,delta=2e-9)

    def test_zero_direction_remains_positive_and_unattainable(self):
        result=match_scale(lambda scale:np.zeros((2,1)),[.0039],self.tolerance,self.settings)
        self.assertEqual((result['status'],result['scale']),('outside_tolerance',1.))
        parameter=torch.nn.Parameter(torch.tensor(0.))
        ((1+result['scale']*parameter)**2).backward()
        self.assertEqual(float(parameter.grad),2.)
        limited=match_scale(lambda scale:np.full((2,1),scale*1e-5),[.1],self.tolerance,self.settings)
        self.assertEqual(limited['scale'],self.settings['maximum_scale'])
        self.assertEqual(limited['status'],'outside_tolerance')

    def test_zero_target_and_invalid_values_fail_explicitly(self):
        zero=match_scale(lambda scale:np.full((2,2),scale),[0.,0.],self.tolerance,self.settings)
        self.assertEqual((zero['status'],zero['scale']),('matched',0.))
        for target in ([float('nan')],[-1.],[]):
            with self.assertRaises(ValueError):match_scale(lambda scale:np.zeros((2,1)),target,self.tolerance,self.settings)
        for values in (np.full((2,1),float('inf')),np.empty((0,1)),np.full((2,1),-1.)):
            with self.assertRaises(ValueError):match_scale(lambda scale:values,[1.],self.tolerance,self.settings)
        for key,value in (('minimum_scale',0.),('maximum_scale',.5),('relative_scale_tolerance',1.),('max_iterations',True),('absolute_displacement_tolerance',float('nan'))):
            invalid={**self.settings,key:value}
            with self.assertRaises(ValueError):validate_match_search(invalid)
        for dataset in ('mirage_news','mm_health'):
            old=read_config(ROOT/'config/archive'/f'diverge_{dataset}_backtracking.yaml')
            self.assertNotIn('match_search',old['evaluation']['discriminative']['settings'])

    def reference(self,directory,model,batch):
        cfg=copy.deepcopy(self.cfg);cfg['project']['protocol_sha256']='a'*64
        cfg['project']['evidence_status']='synthetic_test'
        cfg['training']['curriculum']['displacement_reference_run']=str(directory)
        root=directory/cfg['evaluation']['discriminative']['validation_output_subdir'];root.mkdir()
        with torch.inference_mode():
            output=model.classify_embeddings({'text':batch['input_ids'],'vision':batch['pixel_values']},displacement_scale=.001)
            displacement=_observed(output,model.geometry.mode=='direct_logit')
        fields=['id','centered_logit_displacement'] if model.geometry.mode=='direct_logit' else ['id','text_displacement','vision_displacement']
        with (root/'geometry.csv').open('w',encoding='utf8',newline='') as handle:
            writer=csv.writer(handle);writer.writerow(fields)
            for sample,values in zip(batch['id'],displacement):writer.writerow([sample,*values])
        binding={'seed':cfg['project']['seed'],'dataset':cfg['data']['dataset'],'protocol_sha256':'a'*64,
                 'source_sha256':'fixture_source','checkpoint_sha256':'c'*64}
        (root/'reference.yaml').write_text(yaml.safe_dump({'binding':binding}),encoding='utf8')
        (directory/'stage_completion.yaml').write_text(yaml.safe_dump({'checkpoint_sha256':'c'*64}),encoding='utf8')
        (root/'manifest.yaml').write_text(yaml.safe_dump({'status':'complete','files':{
            'geometry.csv':hashlib.sha256((root/'geometry.csv').read_bytes()).hexdigest()}}),encoding='utf8')
        return cfg

    def test_actual_heads_matching_native_shapes_backward_and_validation_guards(self):
        torch.manual_seed(73)
        batch={'id':['a','b'],'input_ids':torch.randn(2,8),'attention_mask':torch.ones(2,8),
               'pixel_values':torch.randn(2,8),'labels':torch.tensor([0,1])}
        for mode in ('direct_logit','displacement_matched_gating'):
            model=TinyControl(self.cfg,mode);model.eval();loader=TinyValidation(batch)
            with tempfile.TemporaryDirectory(prefix='.matching-unit-',dir=ROOT/'outputs') as temporary:
                cfg=self.reference(Path(temporary),model,batch)
                with patch('bmrga.engine.displacement.environment_identity',return_value={'source_sha256':'fixture_source'}):
                    result=calibrate_discriminative_gate(model,loader,cfg,torch.device('cpu'),1)
                    self.assertEqual(result['status'],'matched')
                    self.assertTrue(0<result['scale']<.25)
                    self.assertEqual(model.encodes,1)
                    self.assertEqual(result['search']['cached_native_maximum_absolute_discrepancy'],0.)
                    self.assertEqual(result['scale'],float(model.geometry._displacement_scale))
                    run={'identity':{},'definition':{'run_id':mode+'__seed_42'},'manifest':{'validation_calibration':result}}
                    scalar_only=copy.deepcopy(cfg)
                    scalar_only['evaluation']['discriminative']['settings'].pop('match_training')
                    run['matching']=matching_qualification(run,mode,scalar_only)
                    self.assertTrue(run['matching']['matching_claim_eligible'])
                    geometry_path=Path(temporary)/cfg['evaluation']['discriminative']['validation_output_subdir']/'geometry.csv'
                    with geometry_path.open(encoding='utf8',newline='') as handle:geometry=list(csv.DictReader(handle))
                    reference={'identity':{'checkpoint_sha256':'c'*64},'matching':{'matching_required':False},
                        'validation':{'geometry.csv':geometry}}
                    runs={('mirage_news',mode,42):run,('mirage_news','full',42):reference}
                    self.assertEqual(matching_checks(runs)[0]['status'],'pass')
                    first_column='centered_logit_displacement' if mode=='direct_logit' else 'text_displacement'
                    saved=geometry[0][first_column];geometry[0][first_column]='1.0'
                    with self.assertRaisesRegex(ValueError,'Full validation evidence'):matching_checks(runs)
                    geometry[0][first_column]=saved
                    # A validation label permutation cannot alter the scalar fit.
                    batch['labels']=1-batch['labels']
                    repeated=calibrate_discriminative_gate(model,loader,cfg,torch.device('cpu'),1)
                    self.assertEqual(result['scale'],repeated['scale'])
                    loader.dataset.split='test'
                    with self.assertRaisesRegex(ValueError,'validation data only'):
                        calibrate_discriminative_gate(model,loader,cfg,torch.device('cpu'),1)
                    loader.dataset.split='validation';cfg['project']['protocol_sha256']='b'*64
                    with self.assertRaisesRegex(ValueError,'seed/dataset/source/protocol'):
                        calibrate_discriminative_gate(model,loader,cfg,torch.device('cpu'),1)
                cfg['project']['protocol_sha256']='a'*64
                with patch('bmrga.engine.displacement.environment_identity',return_value={'source_sha256':'other_source'}):
                    with self.assertRaisesRegex(ValueError,'seed/dataset/source/protocol'):
                        calibrate_discriminative_gate(model,loader,cfg,torch.device('cpu'),1)
                with patch('bmrga.engine.displacement.environment_identity',return_value={'source_sha256':'fixture_source'}):
                    loader.dataset.rows[0]['id']='wrong-sample'
                    with self.assertRaisesRegex(ValueError,'sample IDs differ'):
                        calibrate_discriminative_gate(model,loader,cfg,torch.device('cpu'),1)
                    loader.dataset.rows[0]['id']='a'
                    legacy=copy.deepcopy(cfg)
                    legacy['evaluation']['discriminative']['settings'].pop('match_search')
                    old=calibrate_discriminative_gate(model,loader,legacy,torch.device('cpu'),1)
                    self.assertEqual((old['scale'],old['status']),(0.,'outside_tolerance'))
                model.geometry._displacement_scale.fill_(result['scale'])
                model.train();model.zero_grad()
                output=model.classify_embeddings({'text':batch['input_ids'],'vision':batch['pixel_values']})
                self.assertEqual(tuple(output['logits'].shape),(2,2))
                torch.nn.functional.cross_entropy(output['logits'],batch['labels']).backward()
                gradients=[p.grad for name,p in model.named_parameters() if 'heads.' in name and p.requires_grad]
                self.assertTrue(any(grad is not None and bool(grad.abs().sum()>0) for grad in gradients))
                self.assertTrue(all(bool(torch.isfinite(grad).all()) for grad in gradients if grad is not None))

    def test_full_and_controls_retain_pre_update_state_and_predictions(self):
        # Independent preserved implementation, not the same current function twice.
        code=subprocess.run(['git','-c','safe.directory='+ROOT.as_posix(),'show',
            '81fbe6172072c325a30350a8f1ab1b810e202e9b:src/bmrga/models/discriminative.py'],
            cwd=ROOT,capture_output=True,text=True,encoding='utf8',check=True).stdout
        namespace={'__package__':'bmrga.models','__name__':'bmrga.models.matching_reference'}
        exec(compile(code,'preserved_81fbe61_discriminative.py','exec'),namespace)
        original=namespace['DiscriminativeGeometry']
        for mode in ('bmrga','static','independent','direct_logit','displacement_matched_gating'):
            torch.manual_seed(19);before=original(8,2,2,4,self.cfg['geometry'],mode)
            torch.manual_seed(19);after=DiscriminativeGeometry(8,2,2,4,self.cfg['geometry'],mode)
            self.assertEqual(set(before.state_dict()),set(after.state_dict()))
            for key,value in before.state_dict().items():torch.testing.assert_close(value,after.state_dict()[key],atol=0,rtol=0)
            text,vision=torch.randn(2,8),torch.randn(2,8)
            old=before(text,vision,return_research_state=True);new=after(text,vision,return_research_state=True)
            for key in ('logits','base_logits','weights_t','weights_v','reliability_t','reliability_v'):
                torch.testing.assert_close(old[key],new[key],atol=0,rtol=0)

    def test_initial_matching_precedes_update_and_resume_restores_scale(self):
        torch.manual_seed(73)
        batch={'id':['a','b'],'input_ids':torch.randn(2,8),'attention_mask':torch.ones(2,8),
               'pixel_values':torch.randn(2,8),'labels':torch.tensor([0,1])}
        for mode in ('direct_logit','displacement_matched_gating'):
            model=TinyControl(self.cfg,mode);loader=TinyValidation(batch)
            with tempfile.TemporaryDirectory(prefix='.matching-unit-',dir=ROOT/'outputs') as temporary:
                cfg=self.reference(Path(temporary),model,batch)
                lifecycle=TrainingDisplacement(model,loader,cfg,torch.device('cpu'))
                with patch('bmrga.engine.displacement.environment_identity',return_value={'source_sha256':'fixture_source'}):
                    lifecycle.initialize()
                    self.assertTrue(model.training)
                    initial=float(model.geometry._displacement_scale)
                    self.assertTrue(0<initial<.25)
                    self.assertEqual(model.geometry.training_matching['initial']['fit_phase'],'before_joint')
                    start=lifecycle.before_epoch(1)
                    optimizer=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.01)
                    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.)
                    optimizer.zero_grad()
                    output=model.classify_embeddings({'text':batch['input_ids'],'vision':batch['pixel_values']})
                    torch.nn.functional.cross_entropy(output['logits'],batch['labels']).backward();optimizer.step();scheduler.step()
                    end=lifecycle.after_epoch(1)
                self.assertEqual(start['matching_scale_start'],initial)
                self.assertEqual(model.geometry.validation_calibration['scale_used_for_training'],initial)
                self.assertEqual(end['matching_scale_end'],float(model.geometry._displacement_scale))
                run={'identity':{},'manifest':{'validation_calibration':model.geometry.validation_calibration,
                    'training_matching':model.geometry.training_matching}}
                audit=matching_qualification(run,mode,cfg)
                self.assertEqual(audit['matching_training_status'],'initialized_before_joint')
                self.assertEqual(audit['matching_scale_used_for_training'],initial)
                from bmrga.engine.checkpoint import checkpoint_payload
                scaler=torch.amp.GradScaler('cpu',enabled=False)
                with torch.no_grad():
                    from sklearn.metrics import f1_score
                    validation=model.classify_embeddings({'text':batch['input_ids'],'vision':batch['pixel_values']})
                    prediction=(validation['logits'].softmax(-1)[:,1]>=.5).cpu().numpy()
                    score=float(f1_score(batch['labels'].cpu().numpy(),prediction,labels=[0,1],average='macro',zero_division=0))
                state={'threshold':.5,'best_threshold':.5,'best_epoch':1,'best_score':score,
                    'bad_epochs':0,'early_stopped':False,'optimizer_steps':1,'scheduler_updates':1,'car_optimizer_steps':0}
                checkpoint=checkpoint_payload(model,optimizer,scheduler,scaler,1,state,cfg,
                    [{'epoch':1,'macro_f1':score,**start,**end}],1,{'fixture':'two mathematical samples'},
                    {'source_sha256':'fixture_source'})
                self.assertEqual(checkpoint['training_matching'],model.geometry.training_matching)
                self.assertEqual(checkpoint['validation_calibration'],model.geometry.validation_calibration)
                resumed=TrainingDisplacement(model,loader,cfg,torch.device('cpu'))
                with patch('bmrga.engine.displacement.calibrate_discriminative_gate',side_effect=AssertionError('resume must not refit')):
                    resumed.initialize(checkpoint)
                    restored=resumed.before_epoch(2)
                self.assertEqual(restored['matching_scale_start'],end['matching_scale_end'])
                with self.assertRaisesRegex(ValueError,'lifecycle is missing'):resumed.initialize({'epoch':1})
                corrupt=copy.deepcopy(checkpoint['training_matching']);corrupt['last']['scale']*=2
                with self.assertRaisesRegex(ValueError,'model scale differs'):validate_training_matching(corrupt,model,1)

    def test_matching_preserves_global_loader_rng_and_training_mode(self):
        from bmrga.engine.checkpoint import capture_rng
        torch.manual_seed(73)
        batch={'id':['a','b'],'input_ids':torch.randn(2,8),'attention_mask':torch.ones(2,8),'pixel_values':torch.randn(2,8)}
        model=TinyControl(self.cfg,'direct_logit');loader=TinyValidation(batch)
        def consuming_iterator(current):
            random.random();np.random.rand();torch.rand(2);torch.rand(2,generator=current.generator)
            return iter([current.batch])
        with tempfile.TemporaryDirectory(prefix='.matching-unit-',dir=ROOT/'outputs') as temporary:
            cfg=self.reference(Path(temporary),model,batch);before=capture_rng();loader_before=loader.generator.get_state()
            with patch.object(TinyValidation,'__iter__',consuming_iterator),\
                 patch('bmrga.engine.displacement.environment_identity',return_value={'source_sha256':'fixture_source'}):
                TrainingDisplacement(model,loader,cfg,torch.device('cpu')).initialize()
            after=capture_rng()
            self.assertEqual(before['rng_python'],after['rng_python'])
            np.testing.assert_equal(before['rng_numpy'],after['rng_numpy'])
            torch.testing.assert_close(before['rng_torch'],after['rng_torch'],atol=0,rtol=0)
            torch.testing.assert_close(loader_before,loader.generator.get_state(),atol=0,rtol=0)
            self.assertTrue(model.training)

    def test_full_and_historical_protocol_have_no_startup_calibration(self):
        loader=TinyValidation({'id':['a','b']})
        full=TinyControl(self.cfg,'bmrga')
        with patch('bmrga.engine.displacement.calibrate_discriminative_gate',side_effect=AssertionError('Full must be unchanged')):
            control=TrainingDisplacement(full,loader,self.cfg,torch.device('cpu'));control.initialize()
            self.assertFalse(control.enabled)
            self.assertEqual(control.before_epoch(1),{})
            historical=copy.deepcopy(self.cfg)
            historical['evaluation']['discriminative']['settings'].pop('match_training')
            control=TrainingDisplacement(TinyControl(historical,'direct_logit'),loader,historical,torch.device('cpu'))
            control.initialize();self.assertFalse(control.enabled)

    def test_failed_receipts_remain_measured_but_not_matched_claims(self):
        for variant,target in (('direct_logit',[.003908062992365376]),
                ('displacement_matched_gating',[.00010769833326339722,.0001289779305458069])):
            run={'identity':{},'definition':{'run_id':variant+'__seed_42'},'manifest':{'validation_calibration':{'kind':'validation_displacement_match',
                'status':'outside_tolerance','scale':0.,'target':target,'achieved':[0.]*len(target),
                'relative_errors':[1.]*len(target),'reference_checkpoint_sha256':'c'*64}}}
            audit=matching_qualification(run,variant,self.cfg)
            self.assertFalse(audit['matching_claim_eligible']);self.assertTrue(audit['matching_zero_correction'])
            self.assertEqual(audit['matching_status'],'outside_tolerance')
            run['matching']=audit
            checks=matching_checks({('mirage_news',variant,42):run})
            self.assertEqual(checks[0]['status'],'pending_failed_validation_matching')
            reference={'identity':{'checkpoint_sha256':'wrong-reference'},'matching':{'matching_required':False}}
            with self.assertRaisesRegex(ValueError,'another Full checkpoint'):
                matching_checks({('mirage_news',variant,42):run,('mirage_news','full',42):reference})
            cohort=matching_cohort({('mirage_news',variant,42):run},self.cfg,variant)
            self.assertFalse(cohort['matching_claim_eligible'])
            run['manifest']['validation_calibration']['status']='matched'
            with self.assertRaisesRegex(ValueError,'declared tolerance'):matching_qualification(run,variant,self.cfg)


if __name__=='__main__':unittest.main()
