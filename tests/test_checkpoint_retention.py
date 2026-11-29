"""Destructive-path safety on tiny private fixtures; no model training."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tests'))
from bmrga.utils.config import read_config
from bmrga.experiments.retention import archive_checkpoints,verify_archived_result
from test_selective_retention_integration import complete_fixture,fixture_verify,csv_write


class CheckpointRetentionTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.retention-unit-',dir=ROOT/'outputs')
        self.root=Path(self.temporary.name).resolve()
        assert self.root.is_relative_to((ROOT/'outputs').resolve())
        self.addCleanup(self.temporary.cleanup)
        # These cases verify the historical, explicitly authorized retirement
        # protocol. Current scientific suites retain their selected weights and
        # are exercised separately; never disable their production guard here.
        self.cfg=read_config('config/archive/mirage_news_symmetric.yaml')
        self.cfg['project'].update(output_dir=str(self.root),run_name='fixture')
        self.cfg['logging']['tqdm']=False
        self.cfg['logging']['save_history_csv']=True  # Historical receipt/history protection remains supported.
        self.run=complete_fixture(self.cfg)
        self.destination=self.run/'evaluation'
        self.result=self.result_from_disk()
        self.original={name:(self.run/name).read_bytes() for name in ('best.pt','last.pt')}

    def result_from_disk(self):
        with (self.destination/'summary.csv').open(encoding='utf8',newline='') as handle:
            rows=list(csv.DictReader(handle))
        result={'config':self.cfg,'manifest':yaml.safe_load((self.destination/'evaluation_manifest.yaml').read_text(encoding='utf8')),
                'rows':rows,'profile':None}
        fixture_verify(self.cfg,result)
        return result

    def assert_weights_present(self):
        for name,data in self.original.items():self.assertEqual((self.run/name).read_bytes(),data)

    def test_scientific_policy_blocks_retirement_of_completed_legacy_evidence(self):
        self.cfg['training']['checkpoint']['retain_for_science']=True
        with self.assertRaisesRegex(ValueError,'Scientific checkpoint retention prohibits'):
            archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()
        self.assertFalse((self.run/'checkpoint_retention.json').exists())

    def test_success_preserves_results_cache_unknown_files_and_is_idempotent(self):
        before={p.relative_to(self.destination):p.read_bytes() for p in self.destination.iterdir()}
        cache=self.root/'cache';cache.mkdir();(cache/'pretrained.pt').write_bytes(b'pretrained cache must stay')
        (self.run/'other_checkpoint.pt').write_bytes(b'unknown research artifact must stay')
        receipt=archive_checkpoints(self.run,self.cfg,self.result)
        self.assertEqual(receipt['status'],'deleted')
        self.assertEqual(receipt['deleted_bytes'],sum(len(x) for x in self.original.values()))
        self.assertEqual(receipt['checkpoint_sha256'],self.result['manifest']['identity']['checkpoint_sha256'])
        self.assertEqual(receipt['selected_threshold'],.5)
        for name in self.original:self.assertFalse((self.run/name).exists())
        self.assertEqual({p.relative_to(self.destination):p.read_bytes() for p in self.destination.iterdir()},before)
        self.assertEqual((cache/'pretrained.pt').read_bytes(),b'pretrained cache must stay')
        self.assertEqual((self.run/'other_checkpoint.pt').read_bytes(),b'unknown research artifact must stay')
        self.assertEqual(archive_checkpoints(self.run,self.cfg,self.result),receipt)

    def test_missing_prediction_prevents_any_deletion(self):
        (self.destination/f'predictions_{self.cfg["data"]["test_splits"][0]}.csv').unlink()
        with self.assertRaises(FileNotFoundError):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present();self.assertFalse((self.run/'checkpoint_retention.json').exists())

    def test_missing_history_prevents_any_deletion(self):
        (self.run/'train_history.csv').unlink()
        with self.assertRaises(FileNotFoundError):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_incomplete_manifest_prevents_any_deletion(self):
        manifest=dict(self.result['manifest']);manifest['status']='running'
        (self.destination/'evaluation_manifest.yaml').write_text(yaml.safe_dump(manifest),encoding='utf8')
        self.result['manifest']=manifest
        with self.assertRaisesRegex(ValueError,'completed evaluation manifest'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_summary_metrics_recomputed_from_probabilities(self):
        rows=self.result['rows'];rows[0]['accuracy']='0.9'
        csv_write(self.destination/'summary.csv',rows)
        with self.assertRaisesRegex(ValueError,'Summary metric differs'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_same_count_wrong_sample_id_is_rejected(self):
        path=self.destination/f'predictions_{self.cfg["data"]["test_splits"][0]}.csv'
        with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
        rows[0]['id']='foreign-sample';csv_write(path,rows)
        with self.assertRaisesRegex(ValueError,'Prediction IDs'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_input_pair_hash_mismatch_is_rejected(self):
        path=self.destination/f'predictions_{self.cfg["data"]["test_splits"][0]}.csv'
        with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
        rows[0]['group_pair_sha256']='a'*64;csv_write(path,rows)
        with self.assertRaisesRegex(ValueError,'labels/input hashes differ'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_confusion_mismatch_is_rejected(self):
        path=self.destination/f'confusion_matrix_{self.cfg["data"]["test_splits"][0]}.csv'
        with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
        rows[0]['pred_0']='9';csv_write(path,rows)
        with self.assertRaisesRegex(ValueError,'Confusion matrix differs'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_changed_selected_checkpoint_is_not_deleted(self):
        (self.run/'best.pt').write_bytes(b'changed checkpoint')
        with self.assertRaisesRegex(ValueError,'selected checkpoint differs'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assertEqual((self.run/'best.pt').read_bytes(),b'changed checkpoint')
        self.assertEqual((self.run/'last.pt').read_bytes(),self.original['last.pt'])
        self.assertFalse((self.run/'checkpoint_retention.json').exists())

    def test_wrong_history_threshold_prevents_retirement(self):
        csv_write(self.run/'train_history.csv',[{'epoch':1,'macro_f1':1.,'threshold':.25}])
        with self.assertRaisesRegex(ValueError,'Training history disagrees'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_foreign_confusion_split_prevents_retirement(self):
        path=self.destination/f'confusion_matrix_{self.cfg["data"]["test_splits"][0]}.csv'
        with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
        rows[0]['split']='foreign';csv_write(path,rows)
        with self.assertRaisesRegex(ValueError,'Confusion matrix split/threshold'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assert_weights_present()

    def test_wrong_run_directory_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'configured run directory'):archive_checkpoints(self.root,self.cfg,self.result)
        self.assert_weights_present()

    def test_symlink_checkpoint_never_deletes_outside_target(self):
        outside=self.root/'outside.pt';outside.write_bytes(self.original['best.pt'])
        (self.run/'best.pt').unlink()
        try:(self.run/'best.pt').symlink_to(outside)
        except OSError as error:self.skipTest(f'Symlink privilege unavailable: {error}')
        with self.assertRaisesRegex(ValueError,'symbolic'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assertEqual(outside.read_bytes(),self.original['best.pt'])

    def test_interrupted_deletion_has_durable_intent_and_resumes(self):
        actual_unlink=Path.unlink
        def interrupt(path,*args,**kwargs):
            if path==self.run/'last.pt':raise OSError('explicit simulated unlink interruption')
            return actual_unlink(path,*args,**kwargs)
        with patch.object(Path,'unlink',autospec=True,side_effect=interrupt):
            with self.assertRaisesRegex(OSError,'simulated unlink'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assertFalse((self.run/'best.pt').exists());self.assertTrue((self.run/'last.pt').exists())
        self.assertEqual(verify_archived_result(self.run,self.cfg,self.result)['status'],'deleting')
        receipt=archive_checkpoints(self.run,self.cfg,self.result)
        self.assertEqual(receipt['status'],'deleted');self.assertFalse((self.run/'last.pt').exists())

    def test_mutated_remaining_checkpoint_after_interruption_is_preserved(self):
        actual_unlink=Path.unlink
        def interrupt(path,*args,**kwargs):
            if path==self.run/'last.pt':raise OSError('explicit interruption')
            return actual_unlink(path,*args,**kwargs)
        with patch.object(Path,'unlink',autospec=True,side_effect=interrupt):
            with self.assertRaises(OSError):archive_checkpoints(self.run,self.cfg,self.result)
        (self.run/'last.pt').write_bytes(b'new foreign checkpoint after interruption')
        with self.assertRaisesRegex(ValueError,'changed during interrupted'):archive_checkpoints(self.run,self.cfg,self.result)
        self.assertEqual((self.run/'last.pt').read_bytes(),b'new foreign checkpoint after interruption')

    def test_tampered_retained_csv_is_detected_after_deletion(self):
        archive_checkpoints(self.run,self.cfg,self.result)
        path=self.destination/'summary.csv';path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'checksum changed'):verify_archived_result(self.run,self.cfg,self.result)

    def test_receipt_tamper_and_checkpoint_reappearance_are_rejected(self):
        archive_checkpoints(self.run,self.cfg,self.result)
        path=self.run/'checkpoint_retention.json';original=path.read_bytes()
        receipt=json.loads(original);receipt['status']='foreign';path.write_text(json.dumps(receipt),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'receipt integrity/status'):verify_archived_result(self.run,self.cfg,self.result)
        path.write_bytes(original);(self.run/'best.pt').write_bytes(self.original['best.pt'])
        with self.assertRaisesRegex(ValueError,'reappeared'):verify_archived_result(self.run,self.cfg,self.result)

    def test_status_logging_can_append_without_invalidating_research_receipt(self):
        log=self.run/'training.log';log.write_text('existing training log\n',encoding='utf8')
        receipt=archive_checkpoints(self.run,self.cfg,self.result)
        with log.open('a',encoding='utf8') as handle:handle.write('cleanup status after retirement\n')
        self.assertEqual(verify_archived_result(self.run,self.cfg,self.result),receipt)


class DependencyRetentionTests(unittest.TestCase):
    """Two CSV examples per split; no encoders or training updates."""
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.dependency-retention-',dir=ROOT/'outputs')
        self.root=Path(self.temporary.name).resolve();self.addCleanup(self.temporary.cleanup)
        self.cfg=read_config('config/archive/mirage_news_symmetric.yaml')
        self.cfg['project'].update(output_dir=str(self.root),run_name='fixture')
        self.cfg['training']['epochs']=1
        self.cfg['training']['checkpoint']['retain_for_science']=True
        self.cfg['logging'].update(tqdm=False,save_history_csv=True)
        self.run=complete_fixture(self.cfg);destination=self.run/'evaluation'
        with (destination/'summary.csv').open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
        self.result={'config':self.cfg,'rows':rows,'profile':None,
            'manifest':yaml.safe_load((destination/'evaluation_manifest.yaml').read_text(encoding='utf8'))}
        fixture_verify(self.cfg,self.result)
        self.original={name:(self.run/name).read_bytes() for name in ('best.pt','last.pt')}

    def decision(self,keep):
        return {'mode':'dependency_aware','keep_best':keep,'dependencies':['post:solver'] if keep else []}

    def test_keep_best_then_release_and_reuse_csvs_without_retraining(self):
        from bmrga.experiments.suite import _evaluation
        from bmrga.reporting.loading import _verify_selected_checkpoint
        before={p:p.read_bytes() for p in self.run.rglob('*') if p.is_file() and p.suffix!='.pt'}
        receipt=archive_checkpoints(self.run,self.cfg,self.result,retention_policy=self.decision(True))
        self.assertEqual(receipt['status'],'retained_best')
        self.assertEqual((self.run/'best.pt').read_bytes(),self.original['best.pt'])
        self.assertFalse((self.run/'last.pt').exists())
        self.assertEqual(verify_archived_result(self.run,self.cfg,self.result),receipt)
        self.assertEqual(archive_checkpoints(self.run,self.cfg,self.result,retention_policy=self.decision(True)),receipt)
        self.assertEqual(_verify_selected_checkpoint(self.run,self.cfg,self.result['manifest'],{}),'retained')
        receipt=archive_checkpoints(self.run,self.cfg,self.result,retention_policy=self.decision(False))
        self.assertEqual(receipt['status'],'deleted')
        self.assertFalse((self.run/'best.pt').exists())
        self.assertEqual(_verify_selected_checkpoint(self.run,self.cfg,self.result['manifest'],{}),'retired_with_verified_receipt')
        config=self.root/'generated.yaml';config.write_text(yaml.safe_dump(self.cfg),encoding='utf8')
        entry={'id':'fixture','config':config.name,'run_dir':str(self.run),'seed':self.cfg['project']['seed']}
        self.assertIsNotNone(_evaluation(self.root,entry))
        self.assertEqual(before,{p:p.read_bytes() for p in before})
        (self.run/'checkpoint_retention.json').unlink()
        with self.assertRaisesRegex(ValueError,'verified retirement receipt'):
            _verify_selected_checkpoint(self.run,self.cfg,self.result['manifest'],{})

    def test_partial_training_and_corrupt_results_prevent_deletion(self):
        self.cfg['training']['epochs']=2
        for path in (self.run/'evaluation'/'evaluation_config.yaml',self.run/'resolved_config.yaml'):
            path.write_text(yaml.safe_dump(self.cfg),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'unfinished'):
            archive_checkpoints(self.run,self.cfg,self.result,retention_policy=self.decision(False))
        for name,data in self.original.items():self.assertEqual((self.run/name).read_bytes(),data)
        self.assertFalse((self.run/'checkpoint_retention.json').exists())
        self.cfg['training']['epochs']=1
        for path in (self.run/'evaluation'/'evaluation_config.yaml',self.run/'resolved_config.yaml'):
            path.write_text(yaml.safe_dump(self.cfg),encoding='utf8')
        path=self.run/'evaluation'/f'predictions_{self.cfg["data"]["test_splits"][0]}.csv'
        path.write_text(path.read_text(encoding='utf8').replace('0.8','0.9'),encoding='utf8')
        with self.assertRaises(ValueError):
            archive_checkpoints(self.run,self.cfg,self.result,retention_policy=self.decision(False))
        for name,data in self.original.items():self.assertEqual((self.run/name).read_bytes(),data)

    def test_interrupted_last_deletion_keeps_best_and_recovers(self):
        original_unlink=Path.unlink
        def fail_last(path,*args,**kwargs):
            if path==self.run/'last.pt':raise OSError('simulated interrupted last deletion')
            return original_unlink(path,*args,**kwargs)
        with patch.object(Path,'unlink',autospec=True,side_effect=fail_last):
            with self.assertRaisesRegex(OSError,'simulated'):
                archive_checkpoints(self.run,self.cfg,self.result,retention_policy=self.decision(True))
        self.assertEqual(verify_archived_result(self.run,self.cfg,self.result)['status'],'deleting')
        receipt=archive_checkpoints(self.run,self.cfg,self.result,retention_policy=self.decision(True))
        self.assertEqual(receipt['status'],'retained_best')
        self.assertEqual((self.run/'best.pt').read_bytes(),self.original['best.pt'])
        self.assertFalse((self.run/'last.pt').exists())

    def test_canonical_dependency_graph_and_non_destructive_planning(self):
        from bmrga.experiments.scientific import _suite_settings
        from bmrga.experiments.retention import validate_execution_retention
        for dataset in ('mirage_news','mm_health'):
            cfg=read_config(f'config/archive/{dataset}_alignment.yaml');settings=cfg['experiments']['scientific']
            variants=cfg['experiments']['variants']
            options=_suite_settings('base.yaml',cfg,settings,variants,'main','fine_tuned')
            self.assertTrue(options['cleanup_checkpoints'])
            policy=options['retention']
            self.assertEqual(len(policy['keep_best_run_ids']),12)
            expected={f'full__seed_{seed}' for seed in settings['protocol']['initial_seeds']}
            expected.update(f'{name}__seed_42' for name in settings['families']['robustness']['variants'])
            self.assertEqual(set(policy['keep_best_run_ids']),expected)
            identifiers={f'{name}__seed_{seed}' for name in variants for seed in settings['protocol']['initial_seeds']}
            validate_execution_retention(policy,identifiers)
            settings['action']='plan'
            planned=_suite_settings('base.yaml',cfg,settings,variants,'main','fine_tuned')
            self.assertFalse(planned['cleanup_checkpoints']);self.assertNotIn('retention',planned)

    def test_controller_cleans_completed_runs_and_suite_rerun_never_trains(self):
        from bmrga.experiments.controller import configure_experiments
        from bmrga.experiments.suite import execute_plan,load_plan
        base=self.root/'base.yaml';base.write_text(yaml.safe_dump(self.cfg),encoding='utf8')
        settings={'action':'configure','base_config':str(base),'suite_dir':str(self.root/'suite'),
            'preset':'custom','seeds':[42],'single_seed':42,'multiseed_variants':['full','static'],
            'cleanup_checkpoints':True,'continue_on_error':False,
            'restart_incomplete_after_code_update':False,
            'variants':{'full':{},'static':{'model.geometry_mode':'static'}},
            'retention':{'mode':'dependency_aware','keep_best_run_ids':['full__seed_42'],
                         'dependencies':{'full__seed_42':['post:solver']}}}
        configured=configure_experiments(str(base),settings_override=settings,verify_function=fixture_verify)
        root,plan=load_plan(configured['root'])
        original=(root/'plan.json').read_bytes()
        execute_plan(root,run_function=complete_fixture,verify_function=fixture_verify)
        full=Path(plan['runs'][0]['run_dir']);static=Path(plan['runs'][1]['run_dir'])
        self.assertTrue((full/'best.pt').is_file());self.assertFalse((full/'last.pt').exists())
        self.assertFalse((static/'best.pt').exists());self.assertFalse((static/'last.pt').exists())
        execute_plan(root,run_function=lambda _:self.fail('completed training must never run again'),
                     verify_function=fixture_verify)
        configure_experiments(str(base),settings_override=settings,verify_function=fixture_verify)
        self.assertEqual((root/'plan.json').read_bytes(),original)
        self.assertTrue((root/'summary.csv').is_file())


if __name__=='__main__':unittest.main(verbosity=2)
