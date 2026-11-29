"""One connected clean-MM CPU epoch and evaluation, using tiny local fixtures.

Only the test network and locally constructed processors replace pretrained
loading. Preparation, geometry, training, checkpoints, resume and evaluation
use their real implementations. This is software evidence, not a benchmark run.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.data.prepare import prepare_dataset
from bmrga.data.schema import mm_article_identity
from bmrga.engine import evaluation, runner
from bmrga.utils.config import read_config
from bmrga.utils.io import write_csv
import test_training_engine as training_fixtures


class CleanTrainingIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='.clean-training-', dir=ROOT / 'data' / 'mm_health')
        self.root = Path(temporary.name)
        self.handlers = list(logging.getLogger().handlers)
        self.log_level = logging.getLogger().level
        self.threads = torch.get_num_threads()
        for handler in self.handlers:
            logging.getLogger().removeHandler(handler)
        self.addCleanup(temporary.cleanup)
        self.addCleanup(self.restore_runtime)

    def restore_runtime(self):
        # Close Windows file handles before TemporaryDirectory removes the run.
        logger = logging.getLogger()
        for handler in list(logger.handlers):
            if handler not in self.handlers:
                handler.close()
                logger.removeHandler(handler)
        for handler in self.handlers:
            if handler not in logger.handlers:
                logger.addHandler(handler)
        logger.setLevel(self.log_level)
        torch.set_num_threads(self.threads)

    def fixture(self):
        cfg = read_config(str(ROOT / 'config' / 'archive' / 'mm_health_alignment.yaml'))
        raw = self.root / 'raw'
        prepared = self.root / 'prepared_clean_original_v1'
        cfg['project'].update(output_dir=str(self.root / 'outputs'), run_name='clean-connected',
                              seed=731, deterministic=True)
        cfg['environment'].update(check_on_start=False, probe_on_start=False, require_cuda=False)
        cfg['data'].update(storage_root='data', root=str(self.root), raw_dir=str(raw),
            raw_json=str(raw / 'fixture.json'), extracted_image_root=str(raw),
            image_search_roots=[str(raw)], archives=[], auto_extract_archives=False,
            prepared_dir=str(prepared), image_dir=str(prepared / 'images'),
            prepare_log=str(prepared / 'preparation.log'), max_samples_per_split=4,
            split_protocol='clean_exact_pairs_v1', clean_split_priority=['test', 'validation', 'train'])
        cfg['model'].update(embed_dim=16, metric_rank=8, subprototypes_per_class=2,
            image_size=16, text_max_length=8, local_files_only=True,
            gradient_checkpointing=False, cache_dir=str(self.root / 'unused-cache'),
            text_id='test-only/text', vision_id='test-only/image',
            text_revision='fixture', vision_revision='fixture')
        cfg['training'].update(device='cpu', precision='fp32', epochs=1, batch_size=2,
            eval_batch_size=2, accumulation_steps=1, num_workers=0, cpu_threads=1,
            persistent_workers=False, use_fused_adamw=False,
            learning_rate=.001, head_learning_rate=.003, warmup_ratio=0.)
        # A selected value cannot equal the default .5: restoration is observable.
        cfg['training']['threshold'].update(enabled=True, min=.55, max=.75, num_steps=3)
        cfg['training']['checkpoint'].update(save_best=True, save_last=True, resume=False)
        cfg['evaluation'].update(test_only_best_checkpoint=True, save_predictions=True,
                                 save_confusion_matrix=True)
        cfg['logging'].update(tqdm=False, log_every_steps=1, save_history_csv=True)
        content = {'fixture': {}}
        for split_index, split in enumerate(cfg['data']['required_splits']):
            rows = []
            for index in range(2):
                label = 1 - index if split == 'validation' else index
                path = raw / 'images' / split / f'{index}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (12, 12), (30 + split_index * 45, 60 + index * 70, 110)).save(path)
                rows.append({'id': f'{split}-{index}', 'source': 'fixture',
                    'text': {'original': f'{split} article {index} {cfg["data"]["labels"][label]}'},
                    'image': {'original': [str(path)]}, 'label': cfg['data']['labels'][label]})
            content['fixture'][split] = rows
        duplicate = copy.deepcopy(content['fixture']['validation'][0])
        duplicate['id'] = 'train-validation-copy'
        content['fixture']['train'].append(duplicate)
        Path(cfg['data']['raw_json']).write_text(json.dumps(content), encoding='utf8')
        config = self.root / 'fixture.yaml'
        config.write_text(yaml.safe_dump(cfg), encoding='utf8')
        return read_config(str(config)), raw

    @staticmethod
    def read_csv(path):
        with path.open(encoding='utf8', newline='') as handle:
            reader = csv.DictReader(handle)
            return reader.fieldnames, list(reader)

    def test_clean_preparation_one_epoch_noop_resume_and_one_test_evaluation(self):
        cfg, raw = self.fixture()
        original_raw = {str(path.relative_to(raw)): path.read_bytes() for path in raw.rglob('*') if path.is_file()}
        models, initial, updates, batch_results, train_splits, test_splits, written = [], [], [], [], [], [], []
        stdout, stderr = io.StringIO(), io.StringIO()
        actual_loader = runner.make_loader
        actual_batches = runner._batches
        actual_update = runner._optimizer_update

        def network(settings):
            model = training_fixtures.FixtureNetwork(settings)
            initial.append(copy.deepcopy(model.state_dict()))
            models.append(model)
            return model

        def training_loader(settings, split, *args, **kwargs):
            self.assertIn(split, ('train', 'validation'), 'Training opened a test split')
            train_splits.append(split)
            return actual_loader(settings, split, *args, **kwargs)

        def test_loader(settings, split, *args, **kwargs):
            self.assertEqual(split, 'test')
            test_splits.append(split)
            return actual_loader(settings, split, *args, **kwargs)

        def batches(*args, **kwargs):
            result = actual_batches(*args, **kwargs)
            batch_results.append((args[4], result))
            return result

        def update(model, *args, **kwargs):
            gradients = [value.grad for value in model.parameters() if value.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
            self.assertGreater(sum(value.abs().sum().item() for value in gradients), 0.)
            result = actual_update(model, *args, **kwargs)
            updates.append(result[0])
            return result

        def writer(path, rows, fieldnames=None):
            self.assertEqual(reports.call_count, 2, 'Both direct sklearn reports must precede result CSVs')
            self.assertIn('VALIDATION classification_report', stdout.getvalue())
            self.assertIn('TEST classification_report | split test |', stdout.getvalue())
            written.append(path.name)
            return write_csv(path, rows, fieldnames)

        processors = training_fixtures.TrainingEngineTests().processors()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), \
             patch.object(runner, 'BMRGANet', side_effect=network), \
             patch.object(evaluation, 'BMRGANet', side_effect=network), \
             patch.object(runner, 'load_processors', return_value=processors), \
             patch.object(evaluation, 'load_processors', return_value=processors), \
             patch.object(runner, 'make_loader', side_effect=training_loader), \
             patch.object(evaluation, 'make_loader', side_effect=test_loader), \
             patch.object(runner, '_batches', side_effect=batches), \
             patch.object(runner, '_optimizer_update', side_effect=update), \
             patch.object(runner, 'tune_binary_threshold', wraps=runner.tune_binary_threshold) as tuner, \
             patch.object(evaluation, 'write_csv', side_effect=writer), \
             patch.object(runner.sklearn_metrics, 'classification_report', wraps=classification_report) as reports:
            prepared = prepare_dataset(cfg)
            self.assertEqual({split: len(rows) for split, rows in prepared.items()},
                             {'train': 2, 'validation': 2, 'test': 2})
            self.assertEqual([row['id'] for row in prepared['train']],
                             [mm_article_identity('fixture', f'train-{index}') for index in range(2)])
            for split, rows in prepared.items():
                self.assertTrue(all(row['data_protocol'] == 'clean_exact_pairs_v1' and
                                    row['official_split'] == split for row in rows))
            audit = yaml.safe_load((Path(cfg['data']['prepared_dir']) / 'cleaning_report.yaml').read_text(encoding='utf8'))
            self.assertEqual(audit['input_counts'], {'train': 3, 'validation': 2, 'test': 2})
            self.assertEqual(audit['excluded_total'], 1)
            self.assertEqual(audit['exclusions'][0]['id'], mm_article_identity('fixture', 'train-validation-copy'))
            self.assertEqual(audit['source_metadata']['sha256'], hashlib.sha256(original_raw['fixture.json']).hexdigest())

            trained = runner.train(cfg)
            self.assertEqual(updates, [True])
            self.assertEqual(trained['completed_epochs'], 1)
            self.assertEqual((models[0].training_calls, models[0].validation_calls), (1, 1))
            self.assertTrue(any(not torch.equal(value, initial[0][key]) for key, value in models[0].state_dict().items()))
            self.assertEqual(train_splits, ['train', 'validation'])
            self.assertEqual(reports.call_count, 1)
            self.assertEqual(tuner.call_count, 1)
            np.testing.assert_array_equal(tuner.call_args.args[0], batch_results[0][1][0])
            np.testing.assert_array_equal(tuner.call_args.args[1], batch_results[0][1][1])
            np.testing.assert_array_equal(tuner.call_args.args[0], [1, 0])
            run = Path(cfg['project']['output_dir']) / cfg['project']['run_name']
            best, last = (runner._safe_load(run / filename) for filename in ('best.pt', 'last.pt'))
            for checkpoint in (best, last):
                self.assertEqual(checkpoint['config']['data'], cfg['data'])
                self.assertEqual(checkpoint['epoch'], 1)
                self.assertEqual(checkpoint['best_epoch'], 1)
                self.assertEqual(checkpoint['optimizer_steps'], 1)
                self.assertEqual(checkpoint['threshold_source'], 'validation')
                self.assertEqual(checkpoint['threshold'], trained['threshold'])
                self.assertGreater(checkpoint['threshold'], .5)
                self.assertEqual(len(checkpoint['history']), 1)
                self.assertEqual(set(checkpoint['data_fingerprints']), {'train', 'validation'})
            saved_checkpoints = {name: (run / name).read_bytes() for name in ('best.pt', 'last.pt')}
            saved_history = (run / 'train_history.csv').read_bytes()
            resumed_cfg = copy.deepcopy(cfg)
            resumed_cfg['training']['checkpoint']['resume'] = True
            resumed = runner.train(resumed_cfg)
            self.assertTrue(resumed['resumed'])
            self.assertEqual(resumed['history'], trained['history'])
            self.assertEqual(models[1].forward_calls, 0)
            self.assertEqual(updates, [True])
            self.assertEqual(reports.call_count, 1)
            self.assertEqual(tuner.call_count, 1)
            self.assertEqual((run / 'train_history.csv').read_bytes(), saved_history)
            for name, contents in saved_checkpoints.items():
                self.assertEqual((run / name).read_bytes(), contents)

            with patch.object(runner, 'tune_binary_threshold', side_effect=AssertionError('Test tuning forbidden')), \
                 patch.object(evaluation, 'report_and_metrics', wraps=evaluation.report_and_metrics) as test_metrics:
                result = runner.evaluate(cfg)
                self.assertEqual(test_metrics.call_count, 1)
                self.assertEqual(test_metrics.call_args.args[3], best['threshold'])
            self.assertEqual(test_splits, ['test'])
            self.assertEqual([name for name, _ in batch_results], ['Epoch 1 validation', 'TEST test'])
            self.assertEqual((models[2].training_calls, models[2].validation_calls), (0, 1))
            self.assertEqual(reports.call_count, 2)
            self.assertEqual(written[-1], 'summary.csv')
            destination = Path(result['output_dir'])
            fields, summary = self.read_csv(destination / 'summary.csv')
            self.assertIn('data_protocol', fields)
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]['data_protocol'], 'clean_exact_pairs_v1')
            self.assertEqual(summary[0]['checkpoint_kind'], 'best')
            self.assertEqual(summary[0]['threshold_source'], 'validation')
            self.assertEqual(float(summary[0]['threshold']), best['threshold'])
            _, predictions = self.read_csv(destination / 'predictions_test.csv')
            self.assertEqual([row['id'] for row in predictions], [row['id'] for row in prepared['test']])
            self.assertEqual([int(row['target']) for row in predictions], [0, 1])
            for row in predictions:
                self.assertEqual(row['data_protocol'], 'clean_exact_pairs_v1')
                self.assertEqual(float(row['threshold']), best['threshold'])
                self.assertEqual(int(row['prediction']), int(float(row['prob_1']) >= best['threshold']))
            manifest = yaml.safe_load((destination / 'evaluation_manifest.yaml').read_text(encoding='utf8'))
            self.assertEqual(manifest['status'], 'complete')
            self.assertEqual(manifest['identity']['data_protocol'], 'clean_exact_pairs_v1')
            self.assertEqual(manifest['identity']['threshold'], best['threshold'])
            self.assertEqual(list(manifest['test_fingerprints']), ['test'])
            self.assertEqual(manifest['test_fingerprints']['test']['samples'], 2)
        self.assertEqual(original_raw, {str(path.relative_to(raw)): path.read_bytes()
                                       for path in raw.rglob('*') if path.is_file()})
        self.assertEqual(stdout.getvalue().count('VALIDATION classification_report'), 1)
        self.assertEqual(stdout.getvalue().count('TEST classification_report'), 1)


if __name__ == '__main__':
    unittest.main()
