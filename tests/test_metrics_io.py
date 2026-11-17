"""Tiny metric/protocol and atomic serialization checks; no benchmark results."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.engine.metrics import (
    apply_threshold, report_and_metrics, tune_binary_threshold, validate_threshold_settings,
)
from bmrga.utils.io import dump_yaml, read_jsonl, save_torch, write_csv, write_jsonl


class MetricsTests(unittest.TestCase):
    def settings(self, **change):
        return {'enabled': True, 'objective': 'macro_f1', 'min': .2, 'max': .8,
                'num_steps': 7, 'tie_break': 'closest_to_0.5', **change}

    def test_multiclass_report_and_summary_use_the_same_fixed_class_universe(self):
        true = np.array([0, 1])
        probabilities = np.array([[.9, .05, .05], [.05, .9, .05]])
        prediction, report, result, matrix = report_and_metrics(true, probabilities, ['a', 'b', 'c'], .5, 4)
        expected = classification_report(true, prediction, labels=[0, 1, 2],
                                         target_names=['a', 'b', 'c'], digits=4, zero_division=0)
        self.assertEqual(report, expected)
        self.assertAlmostEqual(result['macro_f1'], 2 / 3)
        self.assertAlmostEqual(result['macro_f1'], f1_score(true, prediction, labels=[0, 1, 2], average='macro', zero_division=0))
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(result['c_support'], 0)
        self.assertIsNone(result['roc_auc_ovr'])

    def test_binary_report_calls_sklearn_text_and_dictionary_apis(self):
        true = np.array([0, 1])
        probabilities = np.array([[.8, .2], [.2, .8]])
        with patch('bmrga.engine.metrics.classification_report', wraps=classification_report) as direct:
            prediction, report, result, matrix = report_and_metrics(true, probabilities, ['real', 'fake'], .5, 4)
        self.assertEqual(direct.call_count, 2)
        self.assertIn('precision', report)
        self.assertEqual(prediction.tolist(), [0, 1])
        self.assertEqual(result['samples'], 2)
        self.assertEqual(result['roc_auc'], 1.)
        self.assertEqual(matrix.tolist(), [[1, 0], [0, 1]])

    def test_precision_recall_averages_match_sklearn_and_keep_common_columns(self):
        true = np.array([0, 0, 0, 1])
        probabilities = np.array([[.8, .2], [.3, .7], [.4, .6], [.2, .8]])
        labels = ['real', 'fake']
        prediction, _, result, _ = report_and_metrics(true, probabilities, labels, .5, 4)
        expected = classification_report(true, prediction, labels=[0, 1], target_names=labels,
                                         output_dict=True, zero_division=0)
        for prefix, average in (('macro', 'macro avg'), ('weighted', 'weighted avg'),
                                ('positive', 'fake')):
            for metric in ('precision', 'recall'):
                self.assertAlmostEqual(result[f'{prefix}_{metric}'], expected[average][metric])
        self.assertIsNone(result['roc_auc_ovr'])
        common = {key for key in result if not key.startswith(('real_', 'fake_'))}
        for classes in (3, 4):
            with self.subTest(classes=classes):
                names = [f'class{index}' for index in range(classes)]
                probabilities = np.eye(classes)[np.array([0, 1])] * .8 + .2 / classes
                _, _, multiclass, _ = report_and_metrics(np.array([0, 1]), probabilities, names, .5, 4)
                self.assertEqual({key for key in multiclass if not key.startswith('class')}, common)
                self.assertIsNone(multiclass['roc_auc'])
                self.assertIsNone(multiclass['positive_precision'])
                self.assertIsNone(multiclass['positive_recall'])
                self.assertIsNone(multiclass['positive_f1'])
                self.assertAlmostEqual(multiclass['macro_precision'], 2 / classes)
                self.assertAlmostEqual(multiclass['macro_recall'], 2 / classes)

    def test_class_names_cannot_overwrite_aggregate_metric_columns(self):
        with self.assertRaisesRegex(ValueError, 'aggregate metric column'):
            report_and_metrics(np.array([0, 1]), np.array([[.8, .2], [.2, .8]]),
                               ['macro', 'other'], .5, 4)

    def test_missing_binary_class_has_explicit_undefined_auc_and_fixed_macro_f1(self):
        _, _, result, _ = report_and_metrics(np.array([0, 0]),
            np.array([[.8, .2], [.9, .1]]), ['a', 'b'], .5, 4)
        self.assertIsNone(result['roc_auc'])
        self.assertEqual(result['macro_f1'], .5)
        settings = self.settings(enabled=False)
        threshold, score = tune_binary_threshold(np.array([0, 0]), np.array([[.8, .2], [.9, .1]]), settings)
        self.assertEqual(threshold, .5)
        self.assertEqual(score, .5)

    def test_validation_threshold_grid_objectives_and_explicit_tie_breaking(self):
        true = np.array([0, 1])
        probabilities = np.array([[.9, .1], [.1, .9]])
        for objective in ('macro_f1', 'f1', 'balanced_accuracy'):
            for tie, expected in (('lowest', .2), ('highest', .8), ('closest_to_0.5', .5)):
                with self.subTest(objective=objective, tie=tie):
                    threshold, score = tune_binary_threshold(true, probabilities, self.settings(objective=objective, tie_break=tie))
                    self.assertAlmostEqual(threshold, expected)
                    self.assertEqual(score, 1.)

    def test_symmetric_distance_ties_choose_the_lower_threshold_deterministically(self):
        threshold, score = tune_binary_threshold(np.array([0, 1]),
            np.array([[.9, .1], [.1, .9]]), self.settings(min=.3, max=.7, num_steps=2))
        self.assertEqual(threshold, .3)
        self.assertEqual(score, 1.)

    def test_threshold_progress_receives_only_the_supplied_validation_grid(self):
        seen = []
        def progress(values, **kwargs):
            seen.extend(values.tolist())
            self.assertIn('validation', kwargs['desc'])
            return values
        threshold, score = tune_binary_threshold(np.array([0, 1]),
            np.array([[.8, .2], [.2, .8]]), self.settings(), progress=progress)
        self.assertEqual(len(seen), 7)
        self.assertAlmostEqual(threshold, .5)
        self.assertEqual(score, 1.)

    def test_threshold_and_probability_settings_fail_explicitly(self):
        for change in ({'enabled': 1}, {'objective': 'unknown'}, {'min': -.1}, {'max': 1.1},
                       {'min': .9, 'max': .1}, {'num_steps': 1}, {'num_steps': True},
                       {'tie_break': 'arbitrary'}, {'min': float('nan')}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_threshold_settings(self.settings(**change))
        for probabilities in (np.array([]), np.array([[1., 1.]]), np.array([[float('nan'), 0.]]),
                              np.array([[-.1, 1.1]]), np.array([[.9, .1, 0.]])):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                apply_threshold(probabilities, .5, 2)
        for true in (np.array([0.]), np.array([True]), np.array([2]), np.array([[0]]), np.array([], dtype=int)):
            with self.subTest(true=true), self.assertRaises(ValueError):
                report_and_metrics(true, np.array([[.9, .1]]), ['a', 'b'], .5, 4)


class AtomicIOTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.metrics-io-audit-', dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def assert_only(self, *names):
        self.assertEqual({path.name for path in self.root.iterdir()}, set(names))

    def test_jsonl_iterable_roundtrip_rejects_invalid_rows_without_overwriting(self):
        path = self.root / 'records.jsonl'
        records = [{'id': 'a', 'text': 'nội dung', 'label': np.int64(0)}, {'id': 'b', 'label': 1}]
        write_jsonl(path, iter(records))
        self.assertEqual(read_jsonl(path), [{'id': 'a', 'text': 'nội dung', 'label': 0}, {'id': 'b', 'label': 1}])
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            write_jsonl(path, iter([{'id': 'first'}, {'value': float('nan')}]))
        self.assertEqual(path.read_bytes(), original)
        self.assert_only('records.jsonl')

    def test_jsonl_read_is_strict_about_empty_invalid_and_duplicate_fields(self):
        path = self.root / 'records.jsonl'
        for payload in ('', '\n', '{"label": 0, "label": 1}\n', '{"x": NaN}\n', '{"x": 1e999}\n', '[1,2]\n'):
            path.write_text(payload, encoding='utf8')
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                read_jsonl(path)

    def test_empty_writes_publish_no_empty_files(self):
        for writer, value, name in ((write_jsonl, [], 'empty.jsonl'), (write_csv, [], 'empty.csv'),
                                    (dump_yaml, {}, 'empty.yaml'), (save_torch, {}, 'empty.pt')):
            with self.subTest(writer=writer.__name__), self.assertRaises(ValueError):
                writer(self.root / name, value)
            self.assertFalse((self.root / name).exists())
        self.assert_only()

    def test_csv_scalar_cleaning_and_undefined_metrics(self):
        path = self.root / 'history.csv'
        write_csv(path, [{'epoch': np.int64(1), 'score': np.float32(.25), 'auc': None,
                          'tensor_scalar': torch.tensor(.5)}])
        with path.open(newline='', encoding='utf8') as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row, {'epoch': '1', 'score': '0.25', 'auc': '', 'tensor_scalar': '0.5'})
        original = path.read_bytes()
        for bad in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                write_csv(path, [{'score': bad}])
            self.assertEqual(path.read_bytes(), original)
        self.assert_only('history.csv')

    def test_csv_does_not_silently_drop_columns_or_stringify_structures(self):
        path = self.root / 'history.csv'
        write_csv(path, [{'a': 1}])
        original = path.read_bytes()
        for rows, fields in (([{'a': 1, 'extra': 2}], ['a']), ([{'a': [1, 2]}], None)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                write_csv(path, rows, fields)
            self.assertEqual(path.read_bytes(), original)
        self.assert_only('history.csv')

    def test_yaml_atomic_roundtrip_and_nonfinite_snapshot_rejection(self):
        path = self.root / 'config.yaml'
        dump_yaml(path, {'seed': 42, 'root': Path('data/example'), 'values': [1, None, np.float64(.5)]})
        self.assertEqual(yaml.safe_load(path.read_text(encoding='utf8')),
                         {'seed': 42, 'root': str(Path('data/example')), 'values': [1, None, .5]})
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            dump_yaml(path, {'bad': float('inf')})
        self.assertEqual(path.read_bytes(), original)
        self.assert_only('config.yaml')

    def test_torch_checkpoint_roundtrip_and_atomic_save_failure(self):
        path = self.root / 'last.pt'
        payload = {'epoch': 1, 'state': torch.tensor([.25, .75]),
                   'numpy_rng': np.array([1, 2], dtype=np.uint32)}
        save_torch(path, payload)
        loaded = torch.load(path, weights_only=False, map_location='cpu')
        self.assertTrue(torch.equal(loaded['state'], payload['state']))
        self.assertTrue(np.array_equal(loaded['numpy_rng'], payload['numpy_rng']))
        original = path.read_bytes()
        with patch('bmrga.utils.io.torch.save', side_effect=OSError('simulated disk write failure')):
            with self.assertRaises(OSError):
                save_torch(path, {'epoch': 2})
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(ValueError):
            save_torch(path, {'state': torch.tensor([float('inf')])})
        self.assertEqual(path.read_bytes(), original)
        self.assert_only('last.pt')


if __name__ == '__main__':
    unittest.main(verbosity=2)
