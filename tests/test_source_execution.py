"""Immutable-source orchestration; no epochs, encoders or benchmark samples."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config
from bmrga.utils.io import dump_yaml,lock_fingerprints
from bmrga.engine.checkpoint import source_identity
from bmrga.experiments.diverge import run_suite,build_plan
from bmrga.experiments import source_execution as execution


class SourceExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.output=tempfile.TemporaryDirectory(prefix='.source-execution-',dir=ROOT/'outputs')
        self.addCleanup(self.output.cleanup);self.root=Path(self.output.name)
        self.configs={}
        for dataset in ('mirage_news','mm_health'):
            parent=ROOT/'data'/dataset;parent.mkdir(parents=True,exist_ok=True)
            temporary=tempfile.TemporaryDirectory(prefix='.source-execution-',dir=parent)
            self.addCleanup(temporary.cleanup);data=Path(temporary.name)
            cfg=read_config(ROOT/'config'/f'diverge_{dataset}.yaml')
            cfg['project']['evidence_status']='synthetic_test'
            cfg['data'].update(root=str(data),raw_dir=str(data/'raw'),prepared_dir=str(data/'prepared'),
                image_dir=str(data/'prepared/images'),prepare_log=str(data/'prepared/preparation.log'),max_samples_per_split=2)
            if dataset=='mirage_news':cfg['data']['parquet_dir']=str(data/'raw')
            else:
                cfg['data'].update(raw_json=str(data/'raw/metadata.json'),extracted_image_root=str(data/'raw'),
                    image_search_roots=[str(data/'raw')],archives=[])
            suite=cfg['experiments']['diverge'];suite.update(action='plan',output_dir=str(self.root/dataset))
            cfg['project'].update(output_dir=str(self.root/dataset/'manual'),data_lock_file=str(self.root/dataset/'all_splits_lock.yaml'))
            cfg['training']['data_lock_file']=str(self.root/dataset/'train_validation_lock.yaml')
            cfg['training']['curriculum']['partition_file']=str(self.root/dataset/'train_partition.yaml')
            cfg['evaluation']['data_lock_file']=str(self.root/dataset/'test_lock.yaml')
            suite['execution']['cache_dir']=str(self.root/'sources')
            suite['reporting'].update(output_dir=str(self.root/'reports'),
                source_configs=[str(self.root/(name+'.yaml')) for name in ('mirage_news','mm_health')])
            cfg['logging']['tqdm']=False
            self.configs[dataset]=cfg
        for dataset,cfg in self.configs.items():dump_yaml(self.root/(dataset+'.yaml'),cfg)
        self.cfg=self.configs['mirage_news']

    def snapshot(self):
        return execution.materialize_source(self.cfg['experiments']['diverge']['execution'],self.cfg)

    def test_snapshot_git_identity_reuse_and_tamper_rejection(self):
        source,revision,digest=self.snapshot()
        original=json.loads((ROOT/'docs/verification/diverge_pilot_provenance.json').read_text(encoding='utf8'))
        self.assertEqual(digest,original['source_sha256'])
        self.assertEqual(revision,'636fe17363eaf6c33d98e5d037ef47314ed153f1')
        path=source/'src/bmrga/models/discriminative.py';payload=path.read_bytes();before=path.stat().st_mtime_ns
        self.assertEqual(self.snapshot(),(source,revision,digest));self.assertEqual(path.stat().st_mtime_ns,before)
        execution.verify_numerical_compatibility(source)
        path.write_bytes(payload+b'\n# test-only modified cache\n')
        with self.assertRaisesRegex(ValueError,'numerical code differs'):execution.verify_numerical_compatibility(source)
        with self.assertRaisesRegex(ValueError,'source bytes changed'):self.snapshot()
        self.assertTrue(path.read_bytes().endswith(b'# test-only modified cache\n'))

    def test_existing_protocol_configuration_and_source_are_not_migrated(self):
        source,_,digest=self.snapshot()
        root=Path(self.cfg['experiments']['diverge']['output_dir']);protocol=root/'protocol.yaml'
        lock_fingerprints(protocol,{'configuration':execution.canonical_protocol(self.cfg),'source_sha256':digest},'diverge_completion_protocol')
        before=protocol.read_bytes();execution.verify_registration(self.cfg,digest)
        operational=copy.deepcopy(self.cfg);operational['experiments']['diverge']['action']='execute'
        execution.verify_registration(operational,digest)
        changed=copy.deepcopy(operational);changed['geometry']['trust_radius']+=.01
        with self.assertRaisesRegex(ValueError,'Scientific configuration differs'):execution.verify_registration(changed,digest)
        with self.assertRaisesRegex(ValueError,'source does not match'):execution.verify_registration(self.cfg,'0'*64)
        self.assertEqual(protocol.read_bytes(),before)

    def test_real_pinned_plan_subprocess_preserves_identity_and_paths(self):
        before=source_identity();result=run_suite(self.cfg)
        self.assertEqual(result['status'],'planned');self.assertEqual(result['training_runs'],45)
        suite=Path(self.cfg['experiments']['diverge']['output_dir'])
        protocol=yaml.safe_load((suite/'protocol.yaml').read_text(encoding='utf8'))
        plan=yaml.safe_load((suite/'plan.yaml').read_text(encoding='utf8'))
        self.assertEqual(protocol['fingerprints']['configuration'],execution.canonical_protocol(self.cfg))
        expected=json.loads((ROOT/'docs/verification/diverge_pilot_provenance.json').read_text(encoding='utf8'))['source_sha256']
        self.assertEqual(plan['source_sha256'],expected)
        current=build_plan(self.cfg,plan['protocol_sha256'])
        self.assertEqual(plan['runs'],current)
        resolved=yaml.safe_load((suite/'configs/full__seed_42.yaml').read_text(encoding='utf8'))
        self.assertEqual(Path(resolved['project']['output_dir']),suite/'runs')
        self.assertEqual(resolved['data'],self.cfg['data'])
        receipt=yaml.safe_load(Path(result['execution_receipt']).read_text(encoding='utf8'))
        self.assertEqual(receipt['status'],'complete');self.assertEqual(receipt['numerical_source_sha256'],expected)
        self.assertEqual(receipt['controller_source_sha256'],before);self.assertEqual(source_identity(),before)
        self.assertFalse((suite/'runs').exists())

    def test_legacy_loop_skips_six_runs_then_delegates_real_reporter(self):
        run_suite(self.cfg)  # Real code-only registration, without data/model access.
        cfg=copy.deepcopy(self.cfg);cfg['experiments']['diverge']['action']='execute'
        root=Path(cfg['experiments']['diverge']['output_dir']);protocol_before=(root/'protocol.yaml').read_bytes()
        # Test-only boundary injection into the actual historical controller.
        # No model or measured completion receipt is fabricated. The real new
        # reporter consequently exports an honest 0-measured, pending report.
        injection=r'''
from unittest.mock import patch
import bmrga.experiments.diverge as controller
events=[]
done={name+'__seed_42' for name in ('full','static','independent','conditional_gating','displacement_matched_gating','direct_logit')}
def existing(settings):
    name=settings['project']['run_name']
    if name in done:events.append(['reuse',name]);return {'synthetic_controller_fixture':True}
def train(settings):
    name=settings['project']['run_name']
    if name in done:raise AssertionError('Completed pilot must not retrain')
    events.append(['train',name])
    return {'selected':{'checkpoint_sha256':'synthetic_boundary_only','data_fingerprints':{'train_roles':{'sha256':'synthetic_boundary_only'}}}}
class Retirement:
    def __init__(self,*args):pass
    def sweep(self):events.append(['sweep',None])
    def after_run(self,item):events.append(['retire',item['run_id']])
stack=__import__('contextlib').ExitStack()
stack.enter_context(patch.object(controller,'init_runtime'))
stack.enter_context(patch('bmrga.engine.workflow.ensure_prepared'))
stack.enter_context(patch('bmrga.engine.curriculum.verified_completed_result',side_effect=existing))
stack.enter_context(patch.object(controller,'train_curriculum',side_effect=train))
stack.enter_context(patch.object(controller,'_evaluate_or_resume',side_effect=lambda settings,result:events.append(['evaluate',settings['project']['run_name']])))
stack.enter_context(patch('bmrga.experiments.roadmap._commit_results',side_effect=lambda settings,*args,**kwargs:events.append(['commit',settings['project']['run_name']])))
stack.enter_context(patch('bmrga.experiments.diverge_retention.CheckpointRetirement',Retirement))
'''
        bootstrap=execution.BOOTSTRAP.replace('result=run_suite(cfg)',injection+'''
try:
    result=run_suite(cfg)
finally:
    stack.close()
pathlib.Path(payload['result_path']).with_name('boundary_events.json').write_text(json.dumps(events),encoding='utf8')
''')
        with patch.object(execution,'BOOTSTRAP',bootstrap):result=run_suite(cfg)
        self.assertEqual(result['completed_active'],45);self.assertEqual(result['failed_active'],[])
        self.assertEqual(result['report']['status'],'incomplete');self.assertEqual(result['report']['measured_runs'],0)
        audit=Path(result['execution_receipt']).parent
        events=json.loads((audit/'boundary_events.json').read_text(encoding='utf8'))
        self.assertEqual(sum(e[0]=='reuse' for e in events),6)
        for stage in ('train','evaluate','commit','retire'):self.assertEqual(sum(e[0]==stage for e in events),39)
        for index,(stage,name) in enumerate(events):
            if stage=='retire':self.assertEqual(events[index-1],['commit',name])
        self.assertEqual((root/'protocol.yaml').read_bytes(),protocol_before)
        latest=yaml.safe_load((self.root/'reports/latest.yaml').read_text(encoding='utf8'))
        report=Path(latest['output_dir'])
        self.assertEqual(len(list(report.glob('Table_*.csv'))),12)
        consistency=json.loads((report/'consistency_report.json').read_text(encoding='utf8'))
        self.assertEqual(consistency['measured_runs'],0)
        provenance=json.loads((report/'provenance.json').read_text(encoding='utf8'))
        self.assertEqual(provenance['evidence']['report_source_sha256'],source_identity())

    def test_execution_validation_rejects_unsafe_or_mutable_settings(self):
        options=self.cfg['experiments']['diverge']['execution']
        for key,value in (('source_revision','main'),('cache_dir','data/cache'),('audit_subdir','../outside')):
            with self.subTest(field=key):
                with self.assertRaises(ValueError):execution.validate_execution({**options,key:value})


if __name__=='__main__':unittest.main()
