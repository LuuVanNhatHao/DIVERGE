"""Completed-run retirement on private two-record CSV/checkpoint fixtures.

No encoder, dataset or training is executed. All fixtures are synthetic_test,
never admitted to measured exports, and removed with their temporary root.
"""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config,output_dir
from bmrga.utils.io import dump_yaml,write_csv,lock_fingerprints
from bmrga.engine.curriculum import stage_configuration,config_digest,verified_completed_result,read_stage_receipt
from bmrga.engine.checkpoint import source_identity
from bmrga.experiments.diverge import run_configuration,run_suite
from bmrga.experiments.diverge_retention import CheckpointRetirement,verify_retirement,registered_cleanup,TARGETS
from bmrga.reporting.diverge_loading import load_run
from bmrga.reporting.diverge_metrics import binary_scores


class DivergeRetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='.diverge-retention-',dir=ROOT/'outputs');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=source_identity()
        self.cfg=read_config(ROOT/'config/diverge_mirage_news.yaml');suite=self.cfg['experiments']['diverge']
        suite.pop('execution',None)  # These units isolate cleanup, not source-process delegation.
        suite.update(output_dir=str(self.root),seeds=[42],pilot_seed=42)
        suite['variants']={key:suite['variants'][key] for key in ('full','static','direct_logit')}
        suite['multiseed_variants']=['full','static']
        suite['pilot_variants']=['full','static','direct_logit']
        suite['retention']['keep_best_variants']=['full'];self.cfg['logging']['tqdm']=False
        self.items=[];self.configs={}
        for variant in suite['variants']:
            cfg=run_configuration(self.cfg,variant,42,'synthetic_retention_protocol')
            cfg['project']['evidence_status']='synthetic_test'
            cfg['evaluation']['profile']['enabled']=False;cfg['evaluation']['discriminative']['enabled']=False
            cfg['diverge']['correctness']['enabled']=False;cfg['training']['verify_frozen_encoders']=False
            for field in ('history_file','validation_predictions_file'):cfg['training'].pop(field,None)
            name=f'{variant}__seed_42';self.configs[name]=cfg
            item={'run_id':name,'training_variant':variant,'seed':42,'config_sha256':config_digest(cfg),
                  'dependencies':['full__seed_42'] if variant=='direct_logit' else []}
            self.items.append(item);dump_yaml(self.root/'configs'/(name+'.yaml'),cfg)

    def complete(self,variant,*,commit=True):
        name=f'{variant}__seed_42';cfg=self.configs[name];run=output_dir(cfg);stages={}
        for stage in ('base','evidence','joint'):
            effective=stage_configuration(cfg,stage,stages.get('base' if stage=='evidence' else 'evidence'))
            directory=output_dir(effective);directory.mkdir(parents=True,exist_ok=True)
            for filename in ('best.pt','last.pt'):
                torch.save({'evidence_status':'synthetic_test','model':{'weight':torch.tensor([1.,2.])},'stage':stage,'kind':filename},directory/filename)
            record={'status':'complete','stage':stage,'config_sha256':config_digest(effective),
                    'source_sha256':self.source,'checkpoint':str(directory/'best.pt'),
                    'checkpoint_sha256':hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest(),
                    'initialization_sha256':effective['training']['curriculum']['initialization_sha256'],'threshold':.5}
            if stage=='evidence':
                path=directory/'car_handoff.pt';torch.save({'kind':'model_only_car_handoff','evidence_status':'synthetic_test'},path)
                record['car_handoff']={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            dump_yaml(directory/'stage_completion.yaml',record);stages[stage]=record
        (run/'notes.txt').write_text('Unknown user artifact must survive',encoding='utf8')
        if not commit:return run
        identity={'dataset':cfg['data']['dataset'],'variant':variant,'seed':42,'evidence_status':'synthetic_test',
                  'mechanism_version':cfg['project']['mechanism_version'],'checkpoint_sha256':stages['joint']['checkpoint_sha256'],
                  'threshold':.5,'threshold_source':'validation','checkpoint_kind':'best','source_sha256':self.source,
                  'label_mapping':json.dumps(dict(enumerate(cfg['data']['labels'])))}
        destination=run/'evaluation';destination.mkdir();summaries=[];fingerprints={}
        for split in cfg['data']['test_splits']:
            rows=[{**identity,'id':f'{split}_{i}','split':split,'target':i,'prediction':i,'prob_0':.8 if i==0 else .2,
                   'prob_1':.2 if i==0 else .8,'group_pair_sha256':hashlib.sha256(f'{split}_{i}'.encode()).hexdigest()} for i in (0,1)]
            scores=binary_scores(rows)
            summaries.append({**identity,'split':split,'accuracy':scores['accuracy'],'macro_f1':scores['macro_f1'],
                              'weighted_f1':scores['weighted_f1'],'positive_recall':scores['positive_recall'],
                              'class_0_f1_score':scores['negative_f1'],'class_1_f1_score':scores['positive_f1']})
            write_csv(destination/f'predictions_{split}.csv',rows)
            write_csv(destination/f'confusion_matrix_{split}.csv',[
                {**identity,'split':split,'target':i,'pred_0':int(i==0),'pred_1':int(i==1)} for i in (0,1)])
            fingerprints[split]={'samples':2,'sha256':hashlib.sha256(split.encode()).hexdigest()}
        write_csv(destination/'summary.csv',summaries);dump_yaml(destination/'evaluation_config.yaml',effective)
        dump_yaml(destination/'evaluation_manifest.yaml',{'status':'complete','identity':identity,'test_fingerprints':fingerprints,
            'training_versions':{'source_sha256':self.source},'train_validation_fingerprints':{}})
        files={path.relative_to(run).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in destination.iterdir()}
        dump_yaml(run/'result_completion.yaml',{'status':'complete','config_sha256':config_digest(cfg),
            'checkpoint_sha256':identity['checkpoint_sha256'],'checkpoint_retired':False,'files':files})
        return run

    def manager(self):return CheckpointRetirement(self.cfg,self.items,self.source)

    def test_completed_cleanup_keeps_only_required_best_and_leaves_incomplete(self):
        full=self.complete('full');static=self.complete('static');incomplete=self.complete('direct_logit',commit=False)
        before={path.relative_to(full):path.read_bytes() for path in (full/'evaluation').iterdir()}
        manager=self.manager();report=manager.sweep()
        self.assertGreater(report['reclaimed_bytes'],0)
        self.assertTrue((full/'best.pt').is_file())
        self.assertFalse(any((full/name).exists() for name in TARGETS if name!='best.pt'))
        self.assertFalse(any((static/name).exists() for name in TARGETS))
        self.assertTrue(all((incomplete/name).exists() for name in TARGETS))
        self.assertEqual(before,{path.relative_to(full):path.read_bytes() for path in (full/'evaluation').iterdir()})
        self.assertEqual((static/'notes.txt').read_text(),'Unknown user artifact must survive')
        self.assertTrue(verified_completed_result(self.configs['static__seed_42'])['checkpoint_retired'])
        base=stage_configuration(self.configs['full__seed_42'],'base')
        self.assertIsNotNone(read_stage_receipt(base))
        self.assertEqual(self.manager().sweep()['reclaimed_bytes'],0)

    def test_pending_dependency_protects_best_until_child_completion(self):
        self.cfg['experiments']['diverge']['retention']['keep_best_variants']=[]
        full=self.complete('full');manager=self.manager();manager.sweep()
        self.assertTrue((full/'best.pt').exists())
        self.assertIn('pending_dependency:direct_logit__seed_42',verify_retirement(full,self.configs['full__seed_42'])['retention_policy']['dependencies'])
        child=self.complete('direct_logit');manager.after_run(self.items[2])
        self.assertFalse((full/'best.pt').exists());self.assertFalse((child/'best.pt').exists())
        self.assertTrue(verify_retirement(full,self.configs['full__seed_42'])['decisions'])
        # A retired run still imports as excluded synthetic evidence; no fake
        # measured result is manufactured by cleanup.
        imported=load_run(full,self.items[0],self.configs['full__seed_42'],{})
        self.assertTrue(imported['excluded']);self.assertEqual(len(imported['predictions']),5)

    def test_tampered_or_missing_results_prevent_every_deletion(self):
        full=self.complete('full');static=self.complete('static')
        path=static/'evaluation/predictions_test1_nyt_mj.csv';path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaises(ValueError):self.manager().sweep()
        self.assertTrue(all((run/name).exists() for run in (full,static) for name in TARGETS))

    def test_missing_enabled_diagnostics_cannot_be_claimed_complete(self):
        cfg=self.configs['full__seed_42'];cfg['evaluation']['discriminative']['enabled']=True
        self.items[0]['config_sha256']=config_digest(cfg)
        dump_yaml(self.root/'configs/full__seed_42.yaml',cfg)
        run=self.complete('full')
        with self.assertRaises((ValueError,FileNotFoundError)):self.manager().sweep()
        self.assertTrue(all((run/name).exists() for name in TARGETS))

    def test_modified_checkpoint_and_retirement_receipt_are_rejected(self):
        run=self.complete('full');self.manager().sweep()
        path=run/'best.pt';original=path.read_bytes();path.write_bytes(original+b'changed')
        with self.assertRaises(ValueError):self.manager().sweep()
        path.write_bytes(original)
        receipt=run/'checkpoint_retention.json';document=json.loads(receipt.read_text());document['delete_targets']=[]
        receipt.write_text(json.dumps(document),encoding='utf8')
        with self.assertRaises(ValueError):self.manager().sweep()

    def test_disabled_cleanup_and_unknown_kept_variants_rejected_early(self):
        from bmrga.utils.diverge_config import validate_suite
        cfg=read_config(ROOT/'config/diverge_mirage_news.yaml');cfg['experiments']['diverge'].pop('retention')
        with self.assertRaisesRegex(ValueError,'explicit'):validate_suite(cfg)
        cfg=read_config(ROOT/'config/diverge_mm_health.yaml');cfg['experiments']['diverge']['retention']['keep_best_variants']=['unregistered']
        with self.assertRaises(ValueError):validate_suite(cfg)
        self.cfg['experiments']['diverge'].update(action='cleanup',cleanup_checkpoints=False)
        with self.assertRaisesRegex(ValueError,'Enable cleanup'):run_suite(self.cfg)

    def test_inconsistent_stage_and_unsafe_paths_refuse_cleanup(self):
        run=self.complete('full');outside=self.root/'outside.pt';outside.write_bytes(b'preserve')
        path=run/'stages/base/stage_completion.yaml';record=yaml.safe_load(path.read_text());record['checkpoint']=str(outside)
        dump_yaml(path,record)
        with self.assertRaises(ValueError):self.manager().sweep()
        self.assertEqual(outside.read_bytes(),b'preserve');self.assertTrue((run/'last.pt').exists())
        invalid=copy.deepcopy(self.items);invalid[0]['run_id']='../outside'
        with self.assertRaises(ValueError):CheckpointRetirement(self.cfg,invalid,self.source)

    def test_mixed_seed_inventory_and_legacy_policy_are_exact(self):
        self.cfg['experiments']['diverge']['seeds']=[7,42]
        mixed=copy.deepcopy(self.items)
        for item in self.items[:2]:
            mixed.append({**item,'run_id':f'{item["training_variant"]}__seed_7','seed':7})
        self.assertEqual(len(CheckpointRetirement(self.cfg,mixed,self.source).items),5)
        extra={**self.items[2],'run_id':'direct_logit__seed_7','seed':7}
        altered=copy.deepcopy(mixed);altered[0]['seed']=7
        unknown=copy.deepcopy(mixed);unknown[0]['dependencies']=['full__seed_99']
        for label,invalid in (('missing',mixed[:-1]),('extra',mixed+[extra]),
                              ('duplicate',mixed+[mixed[0]]),('identity',altered),('dependency',unknown)):
            with self.subTest(case=label):
                with self.assertRaises(ValueError):CheckpointRetirement(self.cfg,invalid,self.source)
        self.cfg['experiments']['diverge'].pop('multiseed_variants')
        with self.assertRaises(ValueError):CheckpointRetirement(self.cfg,mixed,self.source)
        self.assertEqual(len(CheckpointRetirement(self.cfg,mixed+[extra],self.source).items),6)

    def test_interrupted_unlink_recovers_from_sealed_intent(self):
        run=self.complete('full');original=Path.unlink;count=0
        def interrupt(path,*args,**kwargs):
            nonlocal count
            if path.suffix=='.pt' and path.is_relative_to(run):
                count+=1
                if count==2:raise OSError('simulated cleanup interruption')
            return original(path,*args,**kwargs)
        with patch.object(Path,'unlink',interrupt):
            with self.assertRaisesRegex(OSError,'simulated'):self.manager().sweep()
        self.assertEqual(verify_retirement(run,self.configs['full__seed_42'])['status'],'deleting')
        self.manager().sweep()
        self.assertEqual(verify_retirement(run,self.configs['full__seed_42'])['status'],'complete')
        self.assertTrue((run/'best.pt').exists())

    def test_cleanup_action_verifies_old_source_without_loading_or_training(self):
        self.source='1'*64;run=self.complete('full')
        # Rebind the tiny stored protocol, not any real scientific artifact.
        original=copy.deepcopy(self.cfg)
        lock=lock_fingerprints(self.root/'protocol.yaml',{'configuration':original,'source_sha256':self.source},'diverge_completion_protocol')
        dump_yaml(self.root/'plan.yaml',{'protocol_sha256':lock['sha256'],'source_sha256':self.source,'runs':self.items})
        self.cfg['experiments']['diverge']['action']='cleanup'
        with patch('bmrga.experiments.diverge.train_curriculum',side_effect=AssertionError('Training forbidden')),\
             patch('torch.load',side_effect=AssertionError('Checkpoint loading forbidden')):
            result=run_suite(self.cfg)
        self.assertEqual(result['completed_runs'],1);self.assertTrue((run/'best.pt').exists());self.assertFalse((run/'last.pt').exists())
        with self.assertRaisesRegex(ValueError,'current implementation'):
            verified_completed_result(self.configs['full__seed_42'])

    def test_controller_commits_before_cleanup_and_does_not_clean_failed_evaluation(self):
        for failure in (False,True):
            with self.subTest(evaluation_failure=failure):
                events=[];cfg=copy.deepcopy(self.cfg)
                # Pilot diagnostics have separate tests. This unit isolates the
                # per-run execute/commit/retire ordering, with no training.
                cfg['experiments']['diverge'].update(action='execute',pilot_seed=7)
                def train(effective):
                    events.append(('train',effective['project']['variant']))
                    return {'selected':{'checkpoint_sha256':'synthetic_test','data_fingerprints':{'train_roles':{'sha256':'synthetic_test'}}}}
                def evaluate(effective,result):
                    events.append(('evaluate',effective['project']['variant']))
                    if failure:raise ValueError('synthetic evaluation failure')
                def commit(effective,*args,**kwargs):events.append(('commit',effective['project']['variant']))
                class Retirement:
                    def __init__(self,*args):pass
                    def sweep(self):events.append(('startup_cleanup',None))
                    def after_run(self,item):events.append(('cleanup',item['training_variant']))
                with patch('bmrga.experiments.diverge.build_plan',return_value=self.items),\
                     patch('bmrga.experiments.diverge.run_configuration',side_effect=lambda base,variant,*args:copy.deepcopy(self.configs[f'{variant}__seed_42'])),\
                     patch('bmrga.experiments.diverge.init_runtime'),patch('bmrga.engine.workflow.ensure_prepared'),\
                     patch('bmrga.engine.curriculum.verified_completed_result',return_value=None),\
                     patch('bmrga.experiments.diverge.train_curriculum',side_effect=train),\
                     patch('bmrga.experiments.diverge._evaluate_or_resume',side_effect=evaluate),\
                     patch('bmrga.experiments.roadmap._commit_results',side_effect=commit),\
                     patch('bmrga.experiments.diverge_retention.CheckpointRetirement',Retirement),\
                     patch('bmrga.reporting.diverge.export_tables',return_value={'status':'synthetic_test'}):
                    if failure:
                        with self.assertRaisesRegex(ValueError,'synthetic evaluation failure'):run_suite(cfg)
                        self.assertFalse(any(action in ('commit','cleanup') for action,_ in events))
                    else:
                        run_suite(cfg)
                        for index,(action,variant) in enumerate(events):
                            if action=='cleanup':self.assertEqual(events[index-1],('commit',variant))
                        self.assertEqual(sum(action=='cleanup' for action,_ in events),3)


if __name__=='__main__':unittest.main()
