"""Suite/controller integration with attributable two-row CSV fixtures, no epochs."""
from __future__ import annotations
import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_BASE = 'config/archive/mirage_news_symmetric.yaml'
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.suite import create_plan, load_plan, execute_plan, summarize_plan
from bmrga.experiments.controller import (configure_experiments, run_experiment_config,
    _current_source_identity, _preserve_changed_source_attempt)
from bmrga.utils.config import read_config
from bmrga.engine.metrics import report_and_metrics
from bmrga.engine.evaluation import _summary_metrics


def csv_write(path, rows):
    with path.open('w', encoding='utf8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def complete_fixture(cfg):
    """Actual sklearn metrics on two synthetic probabilities; never research data."""
    run = Path(cfg['project']['output_dir'])/cfg['project']['run_name']
    run.mkdir(parents=True, exist_ok=True)
    (run/'best.pt').write_bytes(b'explicit test-only checkpoint identity')
    (run/'last.pt').write_bytes(b'explicit test-only last checkpoint identity')
    checksum = hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()
    labels = cfg['data']['labels'];true = np.array([0, 1]);probabilities = np.array([[.8, .2], [.3, .7]])
    pred, _, metrics, cm = report_and_metrics(true, probabilities, labels, .5, 4)
    identity = {'project': cfg['project']['name'], 'dataset': cfg['data']['dataset'],
        'data_protocol': cfg['data'].get('split_protocol', 'official'),
        'run_name': cfg['project']['run_name'], 'seed': cfg['project']['seed'],
        'geometry_mode': cfg['model']['geometry_mode'], 'fusion_mode': cfg['model']['fusion_mode'],
        'checkpoint': str(run/'best.pt'), 'checkpoint_kind': 'best', 'checkpoint_sha256': checksum,
        'checkpoint_epoch': 1, 'checkpoint_best_epoch': 1, 'selection_metric': 'macro_f1',
        'selection_score': metrics['macro_f1'], 'checkpoint_validation_score': metrics['macro_f1'],
        'threshold': .5, 'threshold_source': 'validation', 'decision_rule': 'binary_threshold',
        'threshold_applied': True, 'label_mapping': json.dumps(dict(enumerate(labels))),
        'evaluation_id': hashlib.sha256((cfg['project']['run_name']+checksum).encode()).hexdigest()}
    destination = run/cfg['evaluation']['output_subdir'];destination.mkdir()
    fingerprints = {}
    summary = []
    for split in cfg['data']['test_splits']:
        fingerprints[split] = {'samples': 2, 'sha256': hashlib.sha256(split.encode()).hexdigest()}
        summary.append({**identity, 'split': split, 'samples': 2, 'test_loss': .2,
                        **_summary_metrics(metrics, labels)})
        predictions = []
        for index in range(2):
            predictions.append({**identity, 'split': split, 'id': f'{split}-{index}',
                'target': index, 'target_label': labels[index], 'prediction': int(pred[index]),
                'prediction_label': labels[pred[index]], 'prob_0': probabilities[index, 0],
                'prob_1': probabilities[index, 1],
                'group_pair_sha256': hashlib.sha256(f'{split}-{index}'.encode()).hexdigest(),
                'group_image_id': ''})
        csv_write(destination/f'predictions_{split}.csv', predictions)
        csv_write(destination/f'confusion_matrix_{split}.csv', [
            {**identity, 'split': split, 'target': index, 'target_label': labels[index],
             'pred_0': int(cm[index, 0]), 'pred_1': int(cm[index, 1])} for index in range(2)])
    csv_write(destination/'summary.csv', summary)
    (destination/'evaluation_config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
    (destination/'evaluation_manifest.yaml').write_text(yaml.safe_dump(
        {'status': 'complete', 'identity': identity, 'test_fingerprints': fingerprints}), encoding='utf8')
    (run/'resolved_config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
    (run/'environment_versions.yaml').write_text(yaml.safe_dump({'source_sha256': _current_source_identity()}), encoding='utf8')
    if cfg['logging']['save_history_csv']:
        csv_write(run/'train_history.csv', [{'epoch': 1, 'macro_f1': 1., 'threshold': .5}])
    return run


def fixture_verify(cfg, result):
    """Explicit synthetic-data verifier for orchestration units only."""
    result['_verified_test_records'] = {split: {
        f'{split}-{index}': {'target': index,
            'pair_sha256': hashlib.sha256(f'{split}-{index}'.encode()).hexdigest()}
        for index in range(2)} for split in cfg['data']['test_splits']}


class SelectiveRetentionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.selective-retention-', dir=ROOT/'outputs')
        self.root = Path(self.temporary.name).resolve()
        assert self.root.is_relative_to((ROOT/'outputs').resolve())
        self.addCleanup(self.temporary.cleanup)
        self.suite = self.root/'suite'
        self.control = self.root/'experiments.yaml'
        self.settings = {'action': 'configure', 'base_config': HISTORICAL_BASE,
            'suite_dir': str(self.suite), 'preset': 'main', 'seeds': [42, 123, 2026],
            'single_seed': 42, 'multiseed_variants': ['full', 'static', 'independent', 'conditional_gating'],
            'cleanup_checkpoints': True, 'continue_on_error': False,
            'restart_incomplete_after_code_update': True}
        self.write_settings()

    def write_settings(self):
        self.control.write_text(yaml.safe_dump(self.settings), encoding='utf8')

    def configure(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return configure_experiments(self.control, verify_function=fixture_verify)

    def test_fresh_one_yaml_plan_is_21_and_single_seed_has_no_sd(self):
        result = self.configure()
        _, plan = load_plan(self.suite)
        self.assertEqual(len(plan['runs']), 21)
        for variant in ('full', 'static', 'independent', 'conditional_gating'):
            self.assertEqual([r['seed'] for r in plan['runs'] if r['variant'] == variant], [42, 123, 2026])
        for row in result['report']['aggregate']:
            self.assertEqual(row['expected_seeds'], 3 if row['variant'] in self.settings['multiseed_variants'] else 1)
            self.assertEqual(row['sample_sd'], 'TBD')

    def test_old_39_configs_unchanged_completed_inactive_weights_reclaimed_and_reuse_skips(self):
        plan = create_plan(HISTORICAL_BASE, self.suite)
        before = {p.name: p.read_bytes() for p in (self.suite/'configs').glob('*.yaml')}
        original_plan = (self.suite/'plan.json').read_bytes()
        entries = {r['id']: r for r in plan['runs']}
        active = complete_fixture(read_config(str(self.suite/entries['full__seed_42']['config'])))
        inactive = complete_fixture(read_config(str(self.suite/entries['text_only__seed_123']['config'])))
        summaries = {run: (run/'evaluation'/'summary.csv').read_bytes() for run in (active, inactive)}
        partial = Path(entries['concat_mlp__seed_123']['run_dir']);partial.mkdir()
        (partial/'last.pt').write_bytes(b'incomplete training is preserved')
        result = self.configure()
        self.assertEqual((self.suite/'plan.json').read_bytes(), original_plan)
        self.assertEqual({p.name:p.read_bytes() for p in (self.suite/'configs').glob('*.yaml')}, before)
        self.assertEqual(len(result['report']['runs']), 21)
        for run in (active, inactive):
            self.assertFalse((run/'best.pt').exists());self.assertFalse((run/'last.pt').exists())
            self.assertEqual((run/'evaluation'/'summary.csv').read_bytes(), summaries[run])
            self.assertTrue((run/'checkpoint_retention.json').is_file())
        self.assertEqual((partial/'last.pt').read_bytes(), b'incomplete training is preserved')
        self.assertEqual(next(r for r in result['report']['inactive_runs'] if r['run_id']=='text_only__seed_123')['status'], 'complete')
        ledger = execute_plan(self.suite, only=['full__seed_42'],
            run_function=lambda cfg: self.fail('Archived complete run must not train again'),
            verify_function=fixture_verify)
        self.assertEqual(ledger['runs']['full__seed_42']['status'], 'complete')
        with self.assertRaises(ValueError):
            execute_plan(self.suite, only=['concat_mlp__seed_123'], run_function=lambda cfg: self.fail('Inactive run'))

    def test_new_selected_run_archives_after_complete_and_tamper_is_rejected(self):
        self.configure()
        execute_plan(self.suite, only=['static__seed_42'], run_function=complete_fixture,
                     verify_function=fixture_verify)
        run = self.suite/'runs'/'static__seed_42'
        self.assertTrue((run/'checkpoint_retention.json').is_file())
        self.assertFalse((run/'best.pt').exists())
        self.assertTrue((self.suite/'aggregate.csv').is_file())
        self.assertEqual(next(r for r in summarize_plan(self.suite)['runs'] if r['run_id']=='static__seed_42')['status'], 'complete')
        path = run/'evaluation'/'summary.csv';path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaises(ValueError):
            execute_plan(self.suite, only=['static__seed_42'], run_function=lambda cfg:self.fail('Tampered archive must not retrain'))

    def test_changed_source_partial_is_preserved_and_fresh_restart_is_explicit(self):
        self.configure()
        run = self.suite/'runs'/'full__seed_42';run.mkdir(parents=True)
        (run/'last.pt').write_bytes(b'old source partial weights')
        (run/'environment_versions.yaml').write_text(yaml.safe_dump({'source_sha256':'0'*64}), encoding='utf8')
        ledger = execute_plan(self.suite, only=['full__seed_42'], run_function=complete_fixture,
            verify_function=fixture_verify, restart_incomplete_after_code_update=True)
        old = Path(ledger['runs']['full__seed_42']['preserved_interrupted_attempt'])
        self.assertEqual((old/'last.pt').read_bytes(), b'old source partial weights')
        self.assertTrue(old.is_relative_to(self.suite/'interrupted_runs'))
        self.assertFalse((run/'last.pt').exists())

    def test_missing_archived_manifest_never_restarts_training(self):
        self.configure()
        execute_plan(self.suite, only=['full__seed_42'], run_function=complete_fixture,
                     verify_function=fixture_verify)
        run=self.suite/'runs'/'full__seed_42'
        (run/'evaluation'/'evaluation_manifest.yaml').unlink()
        with self.assertRaisesRegex(ValueError, 'Archived result is missing'):
            execute_plan(self.suite, only=['full__seed_42'],
                run_function=lambda cfg:self.fail('Missing archived output must never retrain'),
                restart_incomplete_after_code_update=True)

    def test_same_source_attempt_stays_for_exact_resume(self):
        self.configure();_,plan=load_plan(self.suite);entry=plan['runs'][0]
        run=Path(entry['run_dir']);run.mkdir(parents=True)
        (run/'last.pt').write_bytes(b'same source partial')
        (run/'environment_versions.yaml').write_text(yaml.safe_dump({'source_sha256':_current_source_identity()}),encoding='utf8')
        self.assertIsNone(_preserve_changed_source_attempt(self.suite,entry))
        self.assertEqual((run/'last.pt').read_bytes(),b'same source partial')

    def test_base_changes_or_live_suite_lock_prevent_cleanup(self):
        create_plan(HISTORICAL_BASE,self.suite)
        sentinel=self.suite/'runs'/'full__seed_42';sentinel.mkdir(parents=True);(sentinel/'last.pt').write_bytes(b'keep')
        lock=self.suite/'.execution.lock';lock.write_text('running suite')
        with self.assertRaises(FileExistsError):self.configure()
        self.assertEqual((sentinel/'last.pt').read_bytes(),b'keep');lock.unlink()
        altered=read_config(HISTORICAL_BASE);altered['training']['learning_rate']*=2
        base=self.root/'changed.yaml';base.write_text(yaml.safe_dump(altered),encoding='utf8')
        self.settings['base_config']=str(base);self.write_settings()
        with self.assertRaisesRegex(ValueError,'scientific base configuration differs'):self.configure()
        self.assertEqual((sentinel/'last.pt').read_bytes(),b'keep')

    def test_one_yaml_cli_dispatches_without_extra_arguments(self):
        report={'runs':[{'status':'complete'}]}
        with patch('bmrga.experiments.controller.run_experiment_config',return_value=report) as run, \
             patch.object(sys,'argv',['scripts/experiments.py',str(self.control)]), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as result:runpy.run_path(str(ROOT/'scripts/experiments.py'),run_name='__main__')
        self.assertEqual(result.exception.code,0);run.assert_called_once_with(str(self.control))

    def test_execute_yaml_connects_policy_execution_results_and_cleanup(self):
        self.settings['action']='execute';self.write_settings()
        def bounded_execution(directory, **options):
            self.assertTrue(options['restart_incomplete_after_code_update'])
            return execute_plan(directory, only=['full__seed_42'], run_function=complete_fixture,
                                verify_function=fixture_verify, **options)
        with patch('bmrga.experiments.controller.execute_plan', side_effect=bounded_execution) as execute, \
             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            report=run_experiment_config(self.control)
        execute.assert_called_once()
        self.assertEqual(len(report['runs']),21)
        self.assertEqual(sum(row['status']=='complete' for row in report['runs']),1)
        self.assertFalse((self.suite/'runs'/'full__seed_42'/'best.pt').exists())
        with (self.suite/'summary.csv').open(encoding='utf8',newline='') as handle:
            self.assertEqual(len(list(csv.DictReader(handle))),5)

    def test_real_evaluation_csv_archival_and_live_reuse_without_weights(self):
        # One short CPU evaluation through real loaders/geometry/report writer;
        # only the pretrained towers use the existing tiny test fixture.
        sys.path.insert(0, str(ROOT/'tests'))
        import test_evaluation as fixtures
        from bmrga.engine import evaluation, runner
        from bmrga.experiments.retention import archive_checkpoints
        from bmrga.experiments.suite import _verify_live_evaluation
        import torch
        from bmrga.utils.io import save_torch
        from PIL import Image
        prior_threads = torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, prior_threads)
        factory = fixtures.EvaluationTests();factory.setUp()
        self.addCleanup(factory.doCleanups)
        cfg, _, checkpoint, run = factory.fixture()
        # This regression exercises the explicitly historical retirement policy.
        # Current scientific runs retain their checkpoints for interventions.
        cfg['training']['checkpoint']['retain_for_science'] = False
        for field in ('verify_frozen_encoders','history_file','validation_predictions_file'):
            cfg['training'].pop(field,None)
        checkpoint['config'] = copy.deepcopy(cfg)
        save_torch(run/'best.pt', checkpoint)
        save_torch(run/'last.pt', checkpoint)
        csv_write(run/'train_history.csv', [{'epoch':1, 'macro_f1':checkpoint['best_score'], 'threshold':checkpoint['threshold']}])
        stdout = io.StringIO()
        with patch.object(evaluation, 'BMRGANet', fixtures.FixtureNetwork), \
             patch.object(evaluation, 'load_processors', return_value=fixtures.training_fixtures.TrainingEngineTests().processors()), \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            runner.evaluate(cfg)
        self.assertEqual(stdout.getvalue().count('=== TEST classification_report'), 5)
        destination = run/'evaluation'
        with (destination/'summary.csv').open(encoding='utf8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        result = {'config': cfg, 'manifest': yaml.safe_load((destination/'evaluation_manifest.yaml').read_text(encoding='utf8')),
                  'rows': rows, 'profile': None}
        _verify_live_evaluation(cfg, result)
        archive_checkpoints(run, cfg, result)
        self.assertFalse((run/'best.pt').exists());self.assertFalse((run/'last.pt').exists())
        _verify_live_evaluation(cfg, result)
        altered = Path(cfg['data']['prepared_dir'])/'images'/cfg['data']['test_splits'][0]/'0.jpg'
        Image.new('RGB',(12,12),(1,2,3)).save(altered)
        with self.assertRaisesRegex(ValueError, 'test records/images differ'):
            _verify_live_evaluation(cfg, result)


if __name__ == '__main__':
    unittest.main(verbosity=2)
