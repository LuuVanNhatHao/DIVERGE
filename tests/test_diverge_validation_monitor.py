"""Four synthetic prediction rows; no dataset, model, CUDA or optimizer access."""
import csv
from pathlib import Path
import tempfile
import unittest

from tools.diverge_core.common import ROOT, write_json
from tools.diverge_validation_monitor import PendingSnapshot, poll, render


class ValidationMonitorTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/tmp_validation_monitor'; parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent); self.root = Path(self.tmp.name).resolve()
        if not self.root.is_relative_to(parent.resolve()): raise ValueError('Fixture must stay on D:')
        self.folder = self.root/'runs/PR__seed_7/stages/base'; self.folder.mkdir(parents=True)
        self.labels = ['reliable', 'unreliable']
        # At 0.7, clean is perfect and stress predicts both examples as class 0.
        self.rows = [{'id': str(i), 'view': v, 'role': 'development', 'target': i,
            'prob_0': 1-p, 'prob_1': p, 'threshold': .7, 'prediction': int(p >= .7)}
            for v, probabilities in [('clean', [.2, .8]), ('stress', [.2, .6])] for i, p in enumerate(probabilities)]
        self.meta = {'epoch': 1, 'threshold': .7, 'score': {'mean_macro_f1': 2/3,
            'views': {'clean': {'samples': 2, 'macro_f1': 1.}, 'stress': {'samples': 2, 'macro_f1': 1/3}}}}
        self.write()
        self.registration = {'runs': [{'run_id': 'PR__seed_7'}], 'reference': {'data': {'labels': self.labels}}}

    def tearDown(self): self.tmp.cleanup()

    def write(self):
        with (self.folder/'development_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0])); writer.writeheader(); writer.writerows(self.rows)
        write_json(self.folder/'selected_development.json', self.meta)

    def test_01_reports_are_sklearn_tables_at_the_saved_threshold_with_no_file_writes(self):
        from sklearn.metrics import classification_report
        before = {f: f.read_bytes() for f in self.folder.iterdir()}
        text, signature = render(self.folder, self.labels)
        self.assertIn('selected epoch=1', text); self.assertIn('threshold=0.70000000', text)
        self.assertIn(classification_report([0, 1], [0, 0], labels=[0, 1], target_names=self.labels, digits=4, zero_division=0), text)
        self.assertIn('clean | samples=2', text); self.assertIn('stress | samples=2', text)
        self.assertEqual(len(signature), 64)
        self.assertEqual(before, {f: f.read_bytes() for f in self.folder.iterdir()})

    def test_02_unchanged_snapshots_are_not_printed_repeatedly(self):
        seen, waiting, printed = {}, {}, []
        self.assertEqual(poll(self.root, self.registration, seen, waiting, emit=printed.append), 1)
        self.assertEqual(poll(self.root, self.registration, seen, waiting, emit=printed.append), 0)
        self.meta['epoch'] = 2; self.write()
        self.assertEqual(poll(self.root, self.registration, seen, waiting, emit=printed.append), 1)
        self.assertEqual(len(printed), 2)

    def test_03_partial_or_stale_csv_cannot_be_mislabelled_as_the_selected_epoch(self):
        self.rows.pop(); self.write()
        with self.assertRaises(PendingSnapshot): render(self.folder, self.labels)
        self.rows[0]['threshold'] = .5; self.write()
        with self.assertRaisesRegex(PendingSnapshot, 'threshold differ'): render(self.folder, self.labels)

    def test_04_incorrect_saved_predictions_are_rejected_without_changing_inputs(self):
        self.rows[-1]['prediction'] = 1; self.write()
        with self.assertRaisesRegex(PendingSnapshot, 'Saved predictions differ'): render(self.folder, self.labels)
        text = []; self.assertEqual(poll(self.root, self.registration, {}, {}, emit=text.append), 0)
        self.assertEqual(len(text), 1); self.assertTrue(text[0].startswith('Waiting'))


if __name__ == '__main__': unittest.main()
