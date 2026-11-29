"""Experiment definitions and aggregation, using declared synthetic artifacts.

These fixtures test bookkeeping/statistics; no value is a benchmark result.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.suite import (create_plan, execute_plan, load_plan,
                                     summarize_plan, variants)
from bmrga.utils.config import read_config


class ExperimentSuiteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='suite-test-', dir=ROOT/'outputs')
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def plan(self, *, seeds=(42, 123, 2026), preset='main', only=None):
        destination = self.root/'suite'
        plan = create_plan('config/archive/mirage_news_alignment.yaml', destination,
                           seeds=seeds, preset=preset, only=only)
        return destination, plan

    def artifact(self, root, entry, score=.8, fingerprints=None):
        """Write minimal structurally faithful, explicitly synthetic evaluation."""
        cfg = read_config(str(root/entry['config']))
        destination = Path(entry['run_dir'])/cfg['evaluation']['output_subdir']
        destination.mkdir(parents=True)
        identity = {'dataset': cfg['data']['dataset'], 'run_name': entry['id'],
                    'seed': entry['seed'], 'geometry_mode': cfg['model']['geometry_mode'],
                    'fusion_mode': cfg['model']['fusion_mode'], 'data_protocol': 'official',
                    'checkpoint_kind': 'best', 'threshold_source': 'validation',
                    'threshold': .5, 'checkpoint_sha256': '1'*64}
        rows = [{**identity, 'split': split, 'samples': 2,
                 'accuracy': score+index*.001, 'macro_f1': score,
                 'positive_f1': score-.01, 'test_loss': 1-score}
                for index, split in enumerate(cfg['data']['test_splits'])]
        if cfg['evaluation'].get('profile', {}).get('enabled', False):
            profile = {'timing_scope': 'model_forward_only_fixed_preprocessed_device_batch',
                       'device_name': 'test-only CPU', 'torch_version': 'fixture', 'cpu_threads': 1,
                       'precision': 'fp32', 'tf32': False, 'batch_size': 8,
                       'input_shapes': {'input_ids': [8, 256], 'pixel_values': [8, 3, 224, 224]},
                       'warmup_batches': 5, 'measured_batches': 20, 'latency_ms_per_sample': 1.25}
            (destination/'inference_profile.yaml').write_text(yaml.safe_dump(profile), encoding='utf8')
            for row in rows:
                row.update(profile_latency_ms_per_sample=1.25, profile_batch_size=8)
        fingerprints = fingerprints or {split: {'samples': 2, 'sha256': str(i)*64}
                                        for i, split in enumerate(cfg['data']['test_splits'])}
        manifest = {'status': 'complete', 'identity': identity, 'test_fingerprints': fingerprints}
        (destination/'evaluation_manifest.yaml').write_text(yaml.safe_dump(manifest), encoding='utf8')
        (destination/'evaluation_config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
        with (destination/'summary.csv').open('w', newline='', encoding='utf8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        return destination

    def test_main_materializes_all_unique_controls_with_matched_seeds(self):
        root, plan = self.plan()
        self.assertEqual(len(plan['runs']), 39)
        self.assertNotIn('no_joint', {run['variant'] for run in plan['runs']})
        self.assertEqual(len({run['run_dir'] for run in plan['runs']}), 39)
        for variant in {run['variant'] for run in plan['runs']}:
            self.assertEqual([run['seed'] for run in plan['runs'] if run['variant'] == variant], [42, 123, 2026])
        full = read_config(str(root/'configs/full__seed_42.yaml'))
        no_preserve = read_config(str(root/'configs/no_preservation__seed_42.yaml'))
        self.assertEqual(full['data'], no_preserve['data'])
        self.assertEqual(full['training'], no_preserve['training'])
        self.assertEqual(no_preserve['model']['geometry_mode'], 'no_preservation')
        self.assertTrue(full['workflow']['evaluate_after_training'])
        self.assertEqual(load_plan(root)[1], plan)
        with self.assertRaises(FileExistsError):
            create_plan('config/archive/mirage_news_alignment.yaml', root)

    def test_solver_retrains_static_and_deduplicates_default_steps(self):
        root, plan = self.plan(preset='solver', seeds=(42,))
        self.assertEqual({entry['variant'] for entry in plan['runs']},
                         {'full', 'static_0', 'steps_5', 'steps_20', 'steps_30', 'steps_50'})
        static = read_config(str(root/'configs/static_0__seed_42.yaml'))
        self.assertEqual(static['model']['geometry_mode'], 'static')
        self.assertTrue(static['evaluation']['profile']['enabled'])
        self.assertEqual(static['evaluation']['profile']['batch_size'], 8)
        self.assertFalse(static['training']['checkpoint']['resume'])

    def test_sensitivity_covers_both_interactions_without_duplicate_configs(self):
        cfg = read_config('config/archive/mirage_news_alignment.yaml')
        choices = variants(cfg, 'sensitivity')
        changes = [value for _, value in choices]
        self.assertIn({'geometry.trust_radius': .8, 'geometry.preservation_strength': .6}, changes)
        self.assertIn({'model.metric_rank': 32, 'model.subprototypes_per_class': 5}, changes)
        signatures = []
        for _, overrides in choices:
            copy = json.loads(json.dumps(cfg))
            for key, value in overrides.items():
                section, field = key.split('.')
                copy[section][field] = value
            signatures.append(json.dumps(copy, sort_keys=True))
        self.assertEqual(len(signatures), len(set(signatures)))

    def test_config_and_definition_tampering_refused(self):
        root, plan = self.plan(seeds=(42,), only=('full',))
        generated = root/plan['runs'][0]['config']
        generated.write_text(generated.read_text(encoding='utf8')+'\n# edited\n', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'configuration changed'):
            load_plan(root)
        path = root/'plan.json'
        broken = json.loads(path.read_text(encoding='utf8'))
        broken['runs'][0]['seed'] = 9
        path.write_text(json.dumps(broken), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'definition changed'):
            load_plan(root)

    def test_missing_runs_remain_tbd_and_paired_statistics_use_matched_seeds(self):
        root, plan = self.plan(only=('full', 'static'))
        for entry in plan['runs']:
            if entry['variant'] == 'full':
                self.artifact(root, entry, {42: .8, 123: .9, 2026: .7}[entry['seed']])
            elif entry['seed'] != 2026:
                self.artifact(root, entry, {42: .7, 123: .85}[entry['seed']])
        report = summarize_plan(root)
        self.assertEqual(sum(row['status'] == 'complete' for row in report['runs']), 5)
        metric = next(row for row in report['aggregate']
                      if row['variant'] == 'static' and row['scope'] == 'ood_mean' and row['metric'] == 'macro_f1')
        self.assertEqual(metric['completed_seeds'], 2)
        self.assertEqual(metric['expected_seeds'], 3)
        self.assertAlmostEqual(metric['mean'], .775)
        self.assertAlmostEqual(metric['sample_sd'], statistics.stdev([.7, .85]))
        self.assertEqual(metric['paired_seeds'], 2)
        self.assertAlmostEqual(metric['delta_vs_full'], -.075)
        self.assertAlmostEqual(metric['delta_sample_sd'], statistics.stdev([-.1, -.05]))
        missing = next(row for row in report['aggregate'] if row['metric'] == 'profile_latency_ms_per_sample')
        self.assertEqual(missing['mean'], 'TBD')
        self.assertEqual(missing['sample_sd'], 'TBD')
        self.assertTrue((root/'aggregate.csv').is_file())
        self.assertIn('TBD', (root/'report.md').read_text(encoding='utf8'))
        ood = next(row for row in report['aggregate']
                   if row['variant'] == 'full' and row['scope'] == 'ood_mean' and row['metric'] == 'accuracy')
        self.assertAlmostEqual(ood['mean'], .8025)

    def test_different_test_fingerprints_and_foreign_config_refused(self):
        root, plan = self.plan(seeds=(42,), only=('full', 'static'))
        self.artifact(root, plan['runs'][0])
        destination = self.artifact(root, plan['runs'][1])
        manifest_path = destination/'evaluation_manifest.yaml'
        manifest = yaml.safe_load(manifest_path.read_text(encoding='utf8'))
        manifest['test_fingerprints']['test1_nyt_mj']['sha256'] = 'f'*64
        manifest_path.write_text(yaml.safe_dump(manifest), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'different test records'):
            summarize_plan(root)
        config_path = destination/'evaluation_config.yaml'
        cfg = yaml.safe_load(config_path.read_text(encoding='utf8'))
        cfg['training']['learning_rate'] *= 2
        config_path.write_text(yaml.safe_dump(cfg), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            summarize_plan(root)

    def test_execute_records_failure_retry_completion_and_skips_only_audited_complete_run(self):
        root, plan = self.plan(seeds=(42,), only=('full',))
        calls = []
        def fails(cfg):
            calls.append(cfg)
            raise RuntimeError('fixture interruption')
        with self.assertRaisesRegex(RuntimeError, 'fixture interruption'):
            execute_plan(root, run_function=fails, verify_function=lambda cfg, result: None)
        ledger = json.loads((root/'execution.json').read_text(encoding='utf8'))
        self.assertEqual(ledger['runs']['full__seed_42']['status'], 'failed')
        self.assertFalse((root/'.execution.lock').exists())
        def completes(cfg):
            calls.append(cfg)
            self.artifact(root, plan['runs'][0])
        ledger = execute_plan(root, run_function=completes, verify_function=lambda cfg, result: None)
        self.assertEqual(ledger['runs']['full__seed_42']['status'], 'complete')
        self.assertEqual(ledger['runs']['full__seed_42']['attempt'], 2)
        completed_record = dict(ledger['runs']['full__seed_42'])
        verified = execute_plan(root, run_function=lambda cfg: self.fail('Complete run must not train again'),
                                verify_function=lambda cfg, result: None)
        for field, value in completed_record.items():
            self.assertEqual(verified['runs']['full__seed_42'][field], value)
        self.assertIn('verified_at', verified['runs']['full__seed_42'])
        self.assertEqual(len(calls), 2)

    def test_lock_and_workflow_without_evaluation_are_not_success(self):
        root, _ = self.plan(seeds=(42,), only=('full',))
        lock = root/'.execution.lock'
        lock.write_text('fixture lock', encoding='utf8')
        with self.assertRaises(FileExistsError):
            execute_plan(root, run_function=lambda cfg: None, verify_function=lambda cfg, result: None)
        lock.unlink()
        ledger = execute_plan(root, continue_on_error=True, run_function=lambda cfg: None,
                              verify_function=lambda cfg, result: None)
        self.assertEqual(ledger['runs']['full__seed_42']['status'], 'failed')
        self.assertIn('without complete evaluation', ledger['runs']['full__seed_42']['error'])

    def test_empty_core_scores_and_foreign_fusion_or_protocol_are_refused(self):
        root, plan = self.plan(seeds=(42,), only=('full',))
        destination = self.artifact(root, plan['runs'][0])
        path = destination/'summary.csv'
        with path.open(encoding='utf8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        original = [dict(row) for row in rows]
        for field, value in (('accuracy', ''), ('macro_f1', 'nan'), ('macro_f1', '1.5'),
                             ('fusion_mode', 'late_fusion'), ('data_protocol', 'foreign')):
            altered = [dict(row) for row in original]
            altered[0][field] = value
            with path.open('w', encoding='utf8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(altered[0]))
                writer.writeheader();writer.writerows(altered)
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                summarize_plan(root)

    def test_rejects_invalid_seeds_and_variant_names_before_writing(self):
        for seeds in ((), (42, 42), (True,), (-1,)):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                self.plan(seeds=seeds)
        with self.assertRaises(ValueError):
            self.plan(only=('no_joint',))
        self.assertFalse((self.root/'suite').exists())

    def test_solver_profiles_require_artifacts_and_common_hardware(self):
        root, plan = self.plan(preset='solver', seeds=(42, 123), only=('full',))
        first = self.artifact(root, plan['runs'][0])
        second = self.artifact(root, plan['runs'][1])
        report = summarize_plan(root)
        latency = next(row for row in report['aggregate'] if row['metric'] == 'profile_latency_ms_per_sample')
        self.assertEqual(latency['mean'], 1.25)
        path = second/'inference_profile.yaml'
        profile = yaml.safe_load(path.read_text(encoding='utf8'))
        profile['device_name'] = 'different test-only device'
        path.write_text(yaml.safe_dump(profile), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'different hardware'):
            summarize_plan(root)
        profile['device_name'] = 'CPU'
        path.write_text(yaml.safe_dump(profile), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'identifiable hardware'):
            summarize_plan(root)
        (first/'inference_profile.yaml').unlink()
        with self.assertRaisesRegex(ValueError, 'lacks its measured'):
            summarize_plan(root)

    def test_live_completed_reuse_rejects_changed_checkpoint_and_test_bytes(self):
        from bmrga.engine.evaluation import records_identity
        root, plan = self.plan(seeds=(42,), only=('full',))
        entry = plan['runs'][0]
        destination = self.artifact(root, entry)
        cfg = read_config(str(root/entry['config']))
        cfg['logging']['tqdm'] = False
        checkpoint = Path(entry['run_dir'])/'best.pt'
        checkpoint.write_bytes(b'test-only checkpoint identity, no torch payload needed for reuse hashing')
        original_checkpoint = checkpoint.read_bytes()
        checksum = hashlib.sha256(original_checkpoint).hexdigest()
        image = self.root/'test-only-image.bin'
        image.write_bytes(b'test-only image content')
        original_image = image.read_bytes()
        live_rows = {split: [{'id': f'{split}-{i}', 'split': split, 'text': f'test-only hypothesis {i}',
                              'label': i % 2, 'image_path': str(image)} for i in range(2)]
                     for split in cfg['data']['test_splits']}
        manifest_path = destination/'evaluation_manifest.yaml'
        manifest = yaml.safe_load(manifest_path.read_text(encoding='utf8'))
        manifest['identity']['checkpoint_sha256'] = checksum
        manifest['test_fingerprints'] = {split: records_identity(rows, cfg, split)
                                         for split, rows in live_rows.items()}
        manifest_path.write_text(yaml.safe_dump(manifest), encoding='utf8')
        summary_path = destination/'summary.csv'
        with summary_path.open(encoding='utf8', newline='') as handle:
            summaries = list(csv.DictReader(handle))
        for row in summaries:
            row['checkpoint_sha256'] = checksum
        with summary_path.open('w', encoding='utf8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader();writer.writerows(summaries)
        # Only schema decode/manifests are mocked. Both checkpoint SHA and the
        # production records_identity/fingerprint paths hash real tiny files.
        with patch('bmrga.data.schema.validate_records') as validate, \
             patch('bmrga.utils.io.read_jsonl', side_effect=lambda path: live_rows[path.stem]), \
             patch('bmrga.engine.evaluation.progress', side_effect=lambda rows, *a, **k: rows):
            execute_plan(root, run_function=lambda cfg: self.fail('Verified completion must skip training'))
            self.assertEqual(validate.call_count, len(cfg['data']['test_splits']))
            checkpoint.write_bytes(original_checkpoint+b'changed')
            with self.assertRaisesRegex(ValueError, 'checkpoint differs'):
                execute_plan(root, run_function=lambda cfg: self.fail('Changed checkpoint must not train'))
            checkpoint.write_bytes(original_checkpoint)
            image.write_bytes(original_image+b'changed')
            with self.assertRaisesRegex(ValueError, 'test records/images differ'):
                execute_plan(root, run_function=lambda cfg: self.fail('Changed image must not train'))
            image.write_bytes(original_image)
            live_rows[cfg['data']['test_splits'][0]][0]['text'] += ' changed'
            with self.assertRaisesRegex(ValueError, 'test records/images differ'):
                execute_plan(root, run_function=lambda cfg: self.fail('Changed text must not train'))
        # Archived aggregation deliberately uses original recorded measurements.
        self.assertEqual(summarize_plan(root)['runs'][0]['status'], 'complete')

    def test_synthetic_workflow_has_no_implicit_live_verification_bypass(self):
        root, plan = self.plan(seeds=(42,), only=('full',))
        self.artifact(root, plan['runs'][0])
        with self.assertRaisesRegex(FileNotFoundError, 'selected checkpoint'):
            execute_plan(root, run_function=lambda cfg: None)


if __name__ == '__main__':
    unittest.main(verbosity=2)
