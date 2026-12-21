"""Verify the read-only epoch monitor on two synthetic validation samples."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diverge.core.metrics import score_records
from diverge.records import ROOT, write_json
from tools import watch_validation


class ValidationMonitorTests(unittest.TestCase):
    def test_formats_saved_metrics_and_emits_new_epochs_once(self):
        labels = ['not_misogynous', 'misogynous']
        rows = [{'target': 0, 'prob_0': .55, 'prob_1': .45},
                {'target': 1, 'prob_0': .15, 'prob_1': .85}]
        threshold = .4
        metrics, _, _ = score_records(rows, labels, threshold)
        entry = {'epoch': 1, 'threshold': threshold, 'mean_macro_f1': metrics['macro_f1'],
                 'views': {'clean': metrics, 'stress': metrics}}
        folder = ROOT/'outputs/verification'
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temp:
            runs = Path(temp)/'runs'
            history = runs/'WARMUP__seed_7'/'stages'/'base'/'history.json'
            targets = [('mami', runs, labels)]
            seen = {}
            self.assertEqual(watch_validation.new_epochs(targets, seen), [])
            write_json(history, [entry])
            updates = watch_validation.new_epochs(targets, seen)
            self.assertEqual([u[2] for u in updates], [1])
            report = watch_validation.format_report('mami', history, labels, entry)
            self.assertIn('mami | WARMUP__seed_7 | base epoch 1 | validation clean | threshold=0.4000', report)
            self.assertIn('not_misogynous', report)
            self.assertIn('accuracy', report)
            self.assertIn('Stress Macro-F1 0.3333', report)
            self.assertEqual(watch_validation.new_epochs(targets, seen), [])
            write_json(history, [entry, {**entry, 'epoch': 2}])
            self.assertEqual([u[2] for u in watch_validation.new_epochs(targets, seen)], [2])
            self.assertEqual(watch_validation.new_epochs(targets, seen), [])

    def test_uses_the_current_benchmark_and_study_yaml_paths(self):
        dataset, runs, labels = watch_validation.study_runs('config/mami.yaml')[0]
        self.assertEqual(dataset, 'mami')
        self.assertEqual(runs.relative_to(ROOT).as_posix(), 'outputs/DIVERGE/mami_task_a/mami/runs')
        self.assertEqual(labels, ['not_misogynous', 'misogynous'])
        self.assertEqual([name for name, _, _ in watch_validation.study_runs('config/study.yaml')],
                         ['mirage_news', 'mm_health'])
