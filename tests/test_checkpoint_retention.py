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


if __name__=='__main__':unittest.main(verbosity=2)
