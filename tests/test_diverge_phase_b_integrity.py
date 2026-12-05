"""Tiny metadata and two-record evidence checks; no optimizer or real dataset."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diverge_v2_helpers import ROOT
from diverge_v2.config import load
from diverge_v2.provenance import (root_of,sealed,write_json,write_csv,file_hash,read_csv,
                                  read_sealed,config_identity,source_manifest)
from diverge_v2 import phase_b,controller
from diverge_v2.phase_b_membership import inspect_membership
from diverge_v2.phase_b_retention import storage_plan
from diverge_v2.phase_b_lifecycle import begin,finish
from diverge_v2.registry import build_plan,development_arms
from diverge_v2.metrics import score_records
from diverge_v2.reporting import recompute


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.cfg,self.base=load('config/diverge_v2_phase_b_mirage_news.yaml')
        self.temporary=tempfile.TemporaryDirectory(prefix='phase_b_integrity_')
        self.addCleanup(self.temporary.cleanup);self.cfg['output_root']=self.temporary.name

    def test_membership_label_blind_exact_coverage_and_material_overlap(self):
        records=[{'split':'train' if i<2 else 'test1','id':str(i),
            'text_sha256':'text'+str(i),'image_sha256':'image'+str(i)} for i in range(4)]
        roles={'samples':[{**r,'group_id':r['id']} for r in records[:2]],
            'roles':{'fit':['0'],'development':['1']},'source_grouping_status':'incomplete_source_ids'}
        good=inspect_membership(records,roles,self.cfg['roles'])
        self.assertEqual(good['status'],'passed_with_coverage_limitations');self.assertFalse(good['zero_global_leakage_claimed'])
        duplicate=copy.deepcopy(records);duplicate[2]['text_sha256']=records[0]['text_sha256']
        bad=inspect_membership(duplicate,roles,self.cfg['roles'])
        self.assertEqual(bad['material_overlap_count'],1);self.assertFalse(bad['labels_used'])
        altered=copy.deepcopy(roles);altered['roles']['development']=['0','1']
        with self.assertRaises(ValueError):inspect_membership(records,altered,self.cfg['roles'])

    def test_remote_gates_are_pending_or_fail_never_satisfied_by_smoke(self):
        plan=build_plan(self.cfg,self.base,'development')
        gates=phase_b.remote_development_gates(self.cfg,self.base,plan)
        self.assertTrue(all(g['status']=='pending' for g in gates.values()))
        path=root_of(self.cfg)/'membership_audit/fixture.json'
        write_json(path,sealed({'source_sha256':'wrong-source','config_sha256':config_identity(self.cfg,self.base)}))
        write_json(path.parent/'latest.json',{'path':path.relative_to(root_of(self.cfg)).as_posix()})
        gates=phase_b.remote_development_gates(self.cfg,self.base,plan)
        self.assertEqual(gates['membership']['status'],'fail')

    def test_run_qualification_rejects_source_config_phase_and_unqualified_directed_recipe(self):
        # Deliberately incomplete metadata fixtures must fail before any model
        # or bundle load. These are never installed in a real protocol store.
        plan=build_plan(self.cfg,self.base,'development')
        plan.update(config_sha256=config_identity(self.cfg,self.base),numerical_sha256='fixture-source')
        plan=sealed(plan);item=next(r for r in plan['runs'] if r['arm']=='A6')
        root=root_of(self.cfg)/'development'/item['run_id']
        binding={'plan_sha256':plan['sha256'],'run_id':item['run_id'],'variant_sha256':item['numerical_recipe_sha256'],
            'seed':item['seed'],'config_sha256':plan['config_sha256'],'numerical_sha256':plan['numerical_sha256'],
            'phase':'development','roles_sha256':'fixture-role'}
        for key,value in [('config_sha256','wrong'),('numerical_sha256','wrong'),('phase','core'),('seed',13)]:
            with self.subTest(field=key):
                write_json(root/'completion.json',sealed({'binding':{**binding,key:value},'files':{},
                    'evidence_status':'measured','qualified_transfer':True}))
                with self.assertRaisesRegex(ValueError,'identity'):phase_b.qualify_run(root,plan,item)
        write_json(root/'completion.json',sealed({'binding':binding,'files':{},'evidence_status':'measured','qualified_transfer':False}))
        with self.assertRaisesRegex(ValueError,'calibration'):phase_b.qualify_run(root,plan,item)

    def test_archive_mount_does_not_hide_retained_optimizer_growth(self):
        plan=build_plan(self.cfg,self.base,'core',candidate=development_arms(self.cfg)['A7'],approved_b11=True,approved_extras=[])
        archive=Path(self.temporary.name)/'archive';archive.mkdir()
        self.cfg['phase_b']['retention']['archive_root']=str(archive)
        native_stat=os.stat
        def separate_stat(path,*args,**kwargs):
            result=native_stat(path,*args,**kwargs)
            if str(path)==str(archive):
                values=list(result);values[2]+=1;return os.stat_result(values)
            return result
        with patch('diverge_v2.phase_b_retention.os.stat',side_effect=separate_stat):
            space=storage_plan(self.cfg,plan)
        self.assertTrue(space['archive_is_separate_filesystem'])
        self.assertIsNone(space['archive_required_bytes'])
        self.assertGreater(space['required_free_bytes'],space['working_set_bytes']+60*space['per_inference_bundle_bytes'])
        self.assertEqual(space['completed_resume_archives_per_run'],6)

    def test_attempts_preserve_failure_history_outside_run_inventory(self):
        item=build_plan(self.cfg,self.base,'development')['runs'][0]
        first=begin(self.cfg,item,'train',False);finish(first,'failed',ValueError('fixture failure'))
        second=begin(self.cfg,item,'train',True);finish(second,'trained_pending_evaluation')
        self.assertNotEqual(first[0],second[0])
        self.assertEqual(read_sealed(first[0]/'finished.json')['status'],'failed')
        self.assertFalse((root_of(self.cfg)/'development'/item['run_id']).exists())

    def test_local_audit_defers_all_historical_artifact_hashing(self):
        original=controller.file_hash
        def local_only(path):
            self.assertFalse(Path(path).resolve().is_relative_to((ROOT/'outputs').resolve()))
            return original(path)
        with patch.object(controller,'file_hash',side_effect=local_only):record=controller.audit(self.cfg,self.base)
        self.assertTrue(record['numerical_files_preserved']);self.assertTrue(record['historical_artifact_hashes_deferred_to_Vast_ai'])
        self.assertIn('not_checked',record['historical_export_availability'])
        self.assertGreater(record['historical_files_deferred'],0)

    def test_status_and_verify_local_do_not_recompute_a_cohort(self):
        with patch('diverge_v2.reporting.report',side_effect=AssertionError('No full local recomputation')):
            record=phase_b.verify(self.cfg,self.base,'development',persist=False)
        self.assertFalse(record['REMOTE_EXPERIMENT_VERIFIED'])
        self.assertEqual(len(record['status']['missing_training_run_ids']),24)

    def test_partial_cli_smoke_rejected_before_spawning_full_fixture(self):
        from diverge_v2.cli import main
        with patch('diverge_v2.cli.subprocess.run',side_effect=AssertionError('No fixture launched')):
            with self.assertRaisesRegex(ValueError,'8 pairs and 3'):
                main(['smoke','--config','config/diverge_v2_phase_b_mirage_news.yaml','--max-samples','2','--max-steps','1'])

    def test_preflight_cache_checks_never_download_and_reject_missing_shard(self):
        from diverge_v2.phase_b_preflight import cached_encoders
        root=Path(self.temporary.name)/'cache';root.mkdir()
        (root/'config.json').write_text('{}',encoding='utf8')
        (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'weight':'part.safetensors'}}),encoding='utf8')
        (root/'part.safetensors').write_bytes(b'unit fixture, not model weights')
        def cached(repo,name,**kwargs):return str(root/name) if (root/name).is_file() else None
        def processors(base):
            self.assertTrue(base['model']['local_files_only']);return object(),object()
        with patch('huggingface_hub.try_to_load_from_cache',side_effect=cached),patch('bmrga.models.encoders.load_processors',side_effect=processors):
            record=cached_encoders(self.base);self.assertEqual(record['downloads'],0)
            (root/'part.safetensors').unlink()
            with self.assertRaisesRegex(FileNotFoundError,'shard'):cached_encoders(self.base)

    def test_two_record_raw_recomputation_and_negative_nan_confusion_and_parity(self):
        run=Path(self.temporary.name)/'raw';evaluation=run/'evaluation';split=self.base['data']['test_splits'][0]
        self.base['data']['test_splits']=[split]
        rows=[{'id':str(i),'view':'clean','role':'test:'+split,'split':split,'target':i,
            'prediction':i,'threshold':.5,'prob_0':.5,'prob_1':.5,'logit_0':0.,'logit_1':0.,
            'input_sha256':'fixture'+str(i)} for i in range(2)]
        rows[0].update(prob_0=.75,prob_1=.25,logit_0=1.0986122886681098)
        rows[1].update(prob_0=.25,prob_1=.75,logit_1=1.0986122886681098)
        values,_,_=score_records(rows,self.base['data']['labels'],.5)
        summary=[{'split':split,'condition':'native',**values}]
        diagnostic=[{**r,'condition':'full'} for r in rows]
        confusion=[{'true_label':label,**{name:int(i==j) for j,name in enumerate(self.base['data']['labels'])}}
            for i,label in enumerate(self.base['data']['labels'])]
        write_csv(evaluation/('predictions_'+split+'.csv'),rows)
        write_csv(evaluation/'diagnostics'/split/'predictions.csv',diagnostic)
        write_csv(evaluation/('confusion_'+split+'.csv'),confusion);write_csv(evaluation/'summary.csv',summary)
        manifest={'training_sha256':'fixture','threshold':.5,'bundle_sha256':'fixture',
            'parity_settings':self.cfg['phase_b']['parity'],'precision':'fp32',
            'split_fingerprints':{split:[{'id':str(i),'label':i} for i in range(2)]},'files':{}}
        def verify():
            manifest['files']={p.relative_to(evaluation).as_posix():file_hash(p) for p in evaluation.rglob('*.csv')}
            return recompute(run,self.base,{'sha256':'fixture'},manifest)
        self.assertEqual(len(verify()[1]),2)
        bad=copy.deepcopy(summary);bad[0]['macro_f1']='nan';write_csv(evaluation/'summary.csv',bad)
        with self.assertRaisesRegex(ValueError,'recomputation'):verify()
        write_csv(evaluation/'summary.csv',summary)
        bad=copy.deepcopy(confusion);bad[0][self.base['data']['labels'][0]]=2
        write_csv(evaluation/('confusion_'+split+'.csv'),bad)
        with self.assertRaisesRegex(ValueError,'Confusion'):verify()
        write_csv(evaluation/('confusion_'+split+'.csv'),confusion)
        bad=copy.deepcopy(diagnostic);bad[0]['prediction']=1
        write_csv(evaluation/'diagnostics'/split/'predictions.csv',bad)
        with self.assertRaisesRegex(ValueError,'parity'):verify()


if __name__=='__main__':unittest.main()
