"""Bounded confidence/calibration and source-attributed diagnostic recovery.

Four cached synthetic observations; tiny checkpoint fixtures; no encoder
downloads, dataset reads or optimizer steps. Fixtures are never paper evidence.
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import torch

from diverge_v2_helpers import ROOT,configuration,encoders
from diverge_v2 import probes,registry,checkpoint,training,CHECKPOINT_VERSION
from diverge_v2.model import DIVERGEv2
from diverge_v2.provenance import (source_manifest,source_continuation,probe_precision_patch,
    sealed,write_json,read_sealed,file_hash,root_of,numerical_environment,digest)


class ConfidencePrecisionTests(unittest.TestCase):
    def test_reproduces_original_fp32_saturation_failure(self):
        value=np.array([1.],dtype=np.float32)
        with np.errstate(divide='raise',invalid='raise'):
            with self.assertRaises(FloatingPointError):
                np.log(np.clip(value,1e-8,1-1e-8)/(1-np.clip(value,1e-8,1-1e-8)))

    def test_fp32_endpoints_are_finite_and_match_intended_fp64_clipping(self):
        value=np.array([0.,.5,np.nextafter(np.float32(1),np.float32(0)),1.],dtype=np.float32)
        with np.errstate(all='raise'):actual=probes._confidence_logit(value)
        clipped=np.clip(value.astype(np.float64),1e-8,1.-1e-8)
        np.testing.assert_allclose(actual,np.log(clipped/(1-clipped)),rtol=1e-14,atol=1e-14)
        self.assertEqual(actual.dtype,np.float64)
        self.assertTrue(np.isfinite(actual).all())

    def test_invalid_probabilities_fail_instead_of_being_replaced(self):
        for value in (np.nan,np.inf,-.1,1.1):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'finite and in'):
                probes._confidence_logit([value])

    def test_fit_and_evaluate_saturated_four_observation_baseline(self):
        cfg,base=configuration()
        labels=torch.tensor([0,1,1,1])
        logits=torch.tensor([[1000.,-1000.],[0.,0.],[-1000.,1000.],[3.,-3.]])
        logits=torch.stack((logits,logits),1)
        features=torch.arange(24,dtype=torch.float32).reshape(4,2,3)/10
        cache=[{'features':features,'labels':labels,'base_logits':logits}]
        roles={name:SimpleNamespace(role=name,split='train') for name in ('reliability_fit','calibration_A')}
        with patch.object(probes,'cache_role',return_value=cache) as caching,np.errstate(divide='raise',invalid='raise'):
            result=probes.fit(SimpleNamespace(legacy=False),roles,cfg,base,7,torch.device('cpu'))
        self.assertEqual([call.args[1].role for call in caching.call_args_list],list(roles))
        self.assertFalse(result['test_fitting'])
        output={'local':[{'features':features[:,m]} for m in range(2)],'base_modality_logits':logits}
        for model in result['models']:
            self.assertTrue(model['qualified'])
            self.assertTrue(model['confidence_calibration']['qualified'])
            with np.errstate(divide='raise',invalid='raise'):evaluated=probes.evaluate(output,model)
            for key,value in evaluated.items():
                self.assertIsNotNone(value,key);self.assertTrue(np.isfinite(value).all(),key)
            np.testing.assert_array_equal(evaluated['raw_confidence'],logits[:,model['modality']].softmax(-1).amax(-1).numpy())

    def test_one_class_and_nonfinite_calibration_contract_is_preserved(self):
        cfg,_=configuration()
        from diverge_v2.calibration import platt_fit
        result=platt_fit(probes._confidence_logit(np.ones(4,dtype=np.float32)),np.ones(4),cfg['calibration'])
        self.assertFalse(result['qualified'])
        with self.assertRaisesRegex(ValueError,'finite and paired'):
            platt_fit([np.inf,0.],[0,1],cfg['calibration'])


class ProbeContinuationTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory(prefix='.v2-probe-',dir=ROOT/'tests');self.addCleanup(temporary.cleanup)
        def close_fixture_logs():
            for logger in (logging.getLogger(),logging.getLogger('bmrga')):
                for handler in list(logger.handlers):
                    path=getattr(handler,'baseFilename',None)
                    if path is not None and Path(path).resolve().is_relative_to(Path(temporary.name).resolve()):
                        logger.removeHandler(handler);handler.close()
        self.addCleanup(close_fixture_logs)
        self.cfg,self.base=configuration()
        self.cfg.update(output_root=temporary.name,protocol_id='p')
        self.cfg['execution']['require_cuda']=False
        self.root=root_of(self.cfg);self.current=source_manifest()
        self.original=json.loads((ROOT/'docs/verification/diverge_v2_role_lock_fix.json').read_text(encoding='utf8'))['source']
        candidate=registry.register(self.cfg,self.base,'development',persist=False)
        self.plan=sealed({**{k:v for k,v in candidate.items() if k!='sha256'},'numerical_sha256':self.original['numerical_sha256']})
        self.roles=sealed({'settings':self.cfg['roles'],'fixture_status':'synthetic_metadata_only','roles':{}})
        self.preflight=sealed({'status':'production_preflight_passed','evidence_status':'synthetic_metadata_fixture',
            'plan_sha256':self.plan['sha256'],'config_sha256':self.plan['config_sha256'],
            'numerical_sha256':self.original['numerical_sha256'],'roles_sha256':self.roles['sha256']})
        write_json(self.root/'development/plan.json',self.plan)
        write_json(self.root/'development/preflight.json',self.preflight)
        write_json(self.root/'data_roles.json',self.roles)
        write_json(self.root/'source_manifests'/(self.original['numerical_sha256']+'.json'),
            {k:self.original[k] for k in ('mechanism','numerical_sha256','files','legacy_inventory_sha256')})

    def stage_fixture(self):
        item=self.plan['runs'][0];run=self.root/'development'/item['run_id']
        binding={'mechanism':'diverge_v2','numerical_sha256':self.original['numerical_sha256'],
            'numerical_environment':numerical_environment(),'config_sha256':self.plan['config_sha256'],
            'plan_sha256':self.plan['sha256'],'roles_sha256':self.roles['sha256'],'run_id':item['run_id'],
            'variant_sha256':item['numerical_recipe_sha256'],'seed':item['seed'],'phase':'development','evidence_status':'measured'}
        # These small metadata/checkpoint fixtures simulate an unfinished real
        # protocol. No training accuracy or completed empirical epoch is claimed.
        model=DIVERGEv2(self.cfg,self.base,item['variant'],encoders=encoders(self.base))
        model.configure_support([1,1])
        write_json(run/'source_manifest.json',self.original)
        write_json(run/'effective_config.json',{'binding':binding,'fixture_status':'synthetic_metadata_only'})
        for stage in ('base','evidence','joint'):
            directory=run if stage=='joint' else run/'stages'/stage
            model.configure_stage(stage)
            payload={'format_version':CHECKPOINT_VERSION,'mechanism':'diverge_v2','binding':binding,'resumable':True,
                'model':copy.deepcopy(model.state_dict()),'main_snapshot_sha256':checkpoint.main_snapshot(model),
                'stage':stage,'epoch':self.cfg['training']['stages'][stage]['epochs'],'auxiliary':None,
                'aux_optimizers':{},'threshold':.71,'optimizer_updates':{'total':0,'by_role':{}}}
            checkpoint.save(directory/'best.pt',payload)
            write_json(directory/'stage_completion.json',sealed({'binding':binding,'stage':stage,
                'completed_epochs':payload['epoch'],'epoch_fixture_only':True,'score':.5,
                'checkpoint_sha256':file_hash(directory/'best.pt'),'optimizer_updates':{'total':0,'by_role':{}}}))
        write_json(run/'failure.json',sealed({'status':'failed','exception':'ValueError','message':'synthetic prior calibration failure'}))
        return item,run,binding,model

    def test_requires_explicit_repair_and_preserves_all_original_lock_bytes(self):
        with self.assertRaisesRegex(ValueError,'explicit verified'):registry.register(self.cfg,self.base,'development')
        paths=[self.root/name for name in ('development/plan.json','development/preflight.json','data_roles.json')]
        before={p:p.read_bytes() for p in paths}
        record=registry.repair_diagnostics(self.cfg,self.base,'development')
        self.assertEqual(record['optimizer_steps_executed'],0)
        self.assertEqual(record,registry.repair_diagnostics(self.cfg,self.base,'development'))
        self.assertEqual({p:p.read_bytes() for p in paths},before)
        self.assertEqual(registry.register(self.cfg,self.base,'development'),self.plan)
        from diverge_v2.controller import _authorized
        self.assertEqual(_authorized(self.cfg,self.base,'development')[0],self.plan)

    def test_both_published_origin_inventories_match_only_the_exact_patch(self):
        for name in ('diverge_v2_release_c84acc6_tests.json','diverge_v2_role_lock_fix.json'):
            previous=json.loads((ROOT/'docs/verification'/name).read_text(encoding='utf8'))['source']
            descriptor=probe_precision_patch(previous,self.current)
            self.assertIn(previous['numerical_sha256'],descriptor['origins'])

    def test_portable_export_contains_self_contained_source_transition_proof(self):
        record=registry.repair_diagnostics(self.cfg,self.base,'development')
        # Metadata transport fixture only; no fabricated metrics/predictions.
        directory=self.root/'reports/development/transport_fixture'
        write_json(directory/'report_index.json',sealed({'files':{},'fixture':'metadata transport only'}))
        write_json(self.root/'reports/development/latest.json',{'relative_path':'reports/development/transport_fixture'})
        from diverge_v2.controller import export
        result=export(self.cfg,self.base,'development')
        name='development/source_continuations/'+self.original['numerical_sha256']+'_to_'+self.current['numerical_sha256']+'.json'
        with zipfile.ZipFile(self.root/'exports'/result['zip']) as archive:
            self.assertEqual(json.loads(archive.read(name)),record)
        self.assertEqual(record['original_inventory']['files'],self.original['files'])
        self.assertEqual(record['patch_descriptor']['execution_source_sha256'],self.current['numerical_sha256'])

    def test_old_checkpoint_requires_receipt_and_is_never_rewritten(self):
        _,run,binding,_=self.stage_fixture();path=run/'best.pt';original=path.read_bytes()
        with self.assertRaisesRegex(ValueError,'explicit verified'):checkpoint.inspect(path,binding)
        registry.repair_diagnostics(self.cfg,self.base,'development')
        saved=checkpoint.inspect(path,binding)
        self.assertEqual(path.read_bytes(),original);self.assertEqual(saved['binding'],binding)
        with self.assertRaisesRegex(ValueError,'binding mismatch'):
            checkpoint.inspect(path,{**binding,'roles_sha256':'different'})

    def test_completed_stages_resume_to_diagnostics_with_zero_training_steps(self):
        item,run,binding,model=self.stage_fixture()
        checkpoint_bytes={p:p.read_bytes() for p in run.rglob('*.pt')}
        receipt=registry.repair_diagnostics(self.cfg,self.base,'development')
        fit=SimpleNamespace(rows=[{'label':0},{'label':1}])
        with patch.object(training,'DIVERGEv2',return_value=model),\
             patch.object(training,'_train_epoch',side_effect=AssertionError('No retraining is authorized')),\
             patch.object(training,'role_loader',side_effect=AssertionError('Completed stage must skip batches')),\
             patch('diverge_v2.diagnostics.development_diagnostics',return_value={'fixture':'isolated diagnostic dispatch'}) as diagnostic:
            result=training.train_run(self.cfg,self.base,item,self.plan,{'fit':fit},self.roles,run,resume=True)
        self.assertEqual(diagnostic.call_count,1)
        self.assertEqual(result['optimizer_updates']['total'],0)
        self.assertEqual(result['binding'],binding)
        self.assertEqual(result['execution_source_sha256'],self.current['numerical_sha256'])
        self.assertEqual(result['source_continuation_sha256'],receipt['sha256'])
        self.assertNotIn('failure.json',result['files'])
        (run/'failure.json').unlink()
        self.assertEqual(checkpoint.verified_completion(run,binding),result)
        self.assertEqual({p:p.read_bytes() for p in checkpoint_bytes},checkpoint_bytes)
        self.assertTrue(receipt['prior_failures'])

    def test_extra_numerical_edit_and_role_tampering_are_rejected(self):
        changed=copy.deepcopy(self.current)
        changed['files']['src/diverge_v2/geometry.py']='0'*64
        changed['numerical_sha256']=digest(changed['files'])
        with self.assertRaisesRegex(ValueError,'exceed'):probe_precision_patch(self.original,changed)
        registry.repair_diagnostics(self.cfg,self.base,'development')
        write_json(self.root/'data_roles.json',sealed({**{k:v for k,v in self.roles.items() if k!='sha256'},'roles':{'fit':['changed']}}))
        with self.assertRaisesRegex(ValueError,'bound to the original'):source_continuation(self.original['numerical_sha256'],self.root)

    def test_changed_configuration_refuses_repair(self):
        self.cfg['geometry']['radius']=.3
        with self.assertRaisesRegex(ValueError,'protocol differs'):registry.repair_diagnostics(self.cfg,self.base,'development')

    def test_completed_or_frozen_evidence_refuses_repair(self):
        _,run,_,_=self.stage_fixture();write_json(run/'completion.json',{'fixture':'already complete'})
        with self.assertRaisesRegex(ValueError,'retroactively'):registry.repair_diagnostics(self.cfg,self.base,'development')
        (run/'completion.json').unlink();write_json(self.root/'selection_lock.json',{'fixture':'frozen'})
        with self.assertRaisesRegex(ValueError,'Frozen'):registry.repair_diagnostics(self.cfg,self.base,'development')

    def test_corrupt_retained_checkpoint_refuses_repair(self):
        _,run,_,_=self.stage_fixture();(run/'best.pt').write_bytes(b'damaged unit-test checkpoint')
        with self.assertRaisesRegex(ValueError,'checkpoint or binding'):registry.repair_diagnostics(self.cfg,self.base,'development')

    def test_cli_exposes_explicit_diagnostic_repair_only(self):
        from diverge_v2.cli import main
        with patch.object(registry,'repair_diagnostics',return_value={'status':'fixture_dispatch'}) as repair:
            self.assertEqual(main(['repair-diagnostics','--config','config/diverge_v2_mirage_news.yaml']),0)
            self.assertEqual(repair.call_args.args[2],'development')
        with self.assertRaisesRegex(ValueError,'unfinished development'):
            registry.repair_diagnostics(self.cfg,self.base,'core')


if __name__=='__main__':unittest.main()
