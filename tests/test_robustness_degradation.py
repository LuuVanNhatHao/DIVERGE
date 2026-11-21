"""Tiny, schema-attributable robustness helpers; no encoders or training epochs."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.data.degradation import condition_seed, degrade_image, degrade_tokens, PerturbedDataset
from bmrga.engine.robustness import disagreement_rows, normalized_robustness_auc, operating_region_rows


class LocalTokenizer:
    mask_token_id = 4
    all_special_ids = [0, 1, 2]


class LocalDataset:
    """Test-only preprocessor bridge matching ImageTextDataset.get_item."""
    split = 'test'
    cfg = {'test_fixture': True}
    tokenizer = LocalTokenizer()
    rows = [{'id': 'a'}, {'id': 'b'}]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.get_item(index)

    def get_item(self, index, *, image_transform=None):
        image = Image.fromarray(np.arange(8*8*3, dtype=np.uint8).reshape(8, 8, 3))
        if image_transform is not None:
            image = image_transform(image)
        return {'id': self.rows[index]['id'], 'labels': torch.tensor(index),
                'input_ids': torch.tensor([1, 7, 8, 9, 2, 0]),
                'attention_mask': torch.tensor([1, 1, 1, 1, 1, 0]),
                'pixel_values': torch.tensor(np.asarray(image).copy())}


def prediction_rows(predictions=(0, 0, 1, 1), *, run='candidate'):
    return [{'split': 'test', 'id': str(i), 'target': i % 2, 'prediction': prediction,
             'dataset': 'fixture', 'data_protocol': 'fixed', 'run_name': run, 'seed': 42,
             'checkpoint_sha256': hashlib.sha256(run.encode()).hexdigest(),
             'evaluation_id': hashlib.sha256((run+'evaluation').encode()).hexdigest(),
             'threshold_source': 'validation', 'label_mapping': json.dumps({'0': 'real', '1': 'fake'}),
             'group_pair_sha256': hashlib.sha256(str(i).encode()).hexdigest()}
            for i, prediction in enumerate(predictions)]


class DegradationTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.arange(8*8*3, dtype=np.uint8).reshape(8, 8, 3))

    def test_all_image_zero_severities_are_exact_identity(self):
        for kind in ('image_blur', 'image_noise', 'image_jpeg'):
            result = degrade_image(self.image, kind, 0, 42)
            self.assertEqual(result.mode, 'RGB')
            self.assertEqual(result.tobytes(), self.image.tobytes())
            self.assertIsNot(result, self.image)

    def test_image_corruptions_are_deterministic_and_require_explicit_quality(self):
        original = self.image.tobytes()
        for kind, severity, extra in [('image_blur', 1., {}), ('image_noise', .2, {}),
                                      ('image_jpeg', .5, {'jpeg_quality': 15})]:
            left = degrade_image(self.image, kind, severity, 7, **extra)
            right = degrade_image(self.image, kind, severity, 7, **extra)
            self.assertEqual(left.tobytes(), right.tobytes())
            self.assertNotEqual(left.tobytes(), original)
            self.assertEqual(left.size, self.image.size)
        self.assertEqual(self.image.tobytes(), original)
        with self.assertRaisesRegex(ValueError, 'explicit jpeg_quality'):
            degrade_image(self.image, 'image_jpeg', .5, 42)
        for severity in (-1, float('nan'), True, 2):
            with self.subTest(severity=severity), self.assertRaises(ValueError):
                degrade_image(self.image, 'image_noise', severity, 42)

    def test_text_corruptions_preserve_specials_inputs_and_nonempty_attention(self):
        ids = torch.tensor([1, 7, 8, 9, 2, 0]); mask = torch.tensor([1, 1, 1, 1, 1, 0])
        for kind in ('text_mask', 'text_truncate'):
            zero_ids, zero_mask = degrade_tokens(ids, mask, kind, 0, 42, 4, [0, 1, 2])
            self.assertTrue(torch.equal(zero_ids, ids)); self.assertTrue(torch.equal(zero_mask, mask))
            changed, attention = degrade_tokens(ids, mask, kind, 1., 42, 4, [0, 1, 2])
            self.assertEqual(changed[[0, 4, 5]].tolist(), [1, 2, 0])
            self.assertTrue(attention.any())
            self.assertEqual(attention[[0, 4, 5]].tolist(), [1, 1, 0])
        shortened, attention = degrade_tokens(torch.tensor([7, 8]), torch.ones(2), 'text_truncate', 1., 42, None, [])
        self.assertEqual(int(attention.sum()), 1)
        self.assertEqual(ids.tolist(), [1, 7, 8, 9, 2, 0])
        with self.assertRaisesRegex(ValueError, 'mask_token_id'):
            degrade_tokens(ids, mask, 'text_mask', .5, 42, None, [0, 1, 2])

    def test_sample_seed_and_wrapper_are_order_invariant_and_picklable(self):
        base = LocalDataset(); condition = {'kind': 'image_noise', 'severity': .2}
        wrapper = PerturbedDataset(base, condition, 42)
        before = wrapper[0]
        wrapper[1]
        after = pickle.loads(pickle.dumps(wrapper))[0]
        self.assertTrue(torch.equal(before['pixel_values'], after['pixel_values']))
        self.assertEqual(before['id'], 'a'); self.assertEqual(before['labels'].item(), 0)
        self.assertNotEqual(condition_seed(42, 'test', 'a', condition), condition_seed(42, 'test', 'b', condition))
        tokens = PerturbedDataset(base, {'kind': 'text_truncate', 'severity': 1.}, 42)[0]
        self.assertEqual(tokens['attention_mask'].tolist(), [1, 0, 0, 0, 1, 0])


class RobustnessTests(unittest.TestCase):
    labels = ['real', 'fake']

    def test_fixed_reference_partition_support_and_metrics(self):
        candidate = prediction_rows()
        text = prediction_rows((0, 1, 1, 0), run='text')
        image = prediction_rows((0, 0, 0, 0), run='image')
        result = disagreement_rows(candidate, text, image, self.labels)
        groups = {r['group']: r for r in result}
        self.assertEqual({k: r['support'] for k, r in groups.items()},
                         {'both_correct': 1, 'text_dominant': 1, 'image_dominant': 1, 'both_wrong': 1})
        self.assertEqual(sum(r['support'] for r in result), 4)
        self.assertEqual(groups['both_correct']['accuracy'], 1.)
        self.assertEqual(groups['text_dominant']['accuracy'], 0.)
        self.assertEqual(groups['both_wrong']['accuracy'], 1.)
        self.assertEqual(groups['both_correct']['text_reference_checkpoint_sha256'], text[0]['checkpoint_sha256'])

    def test_empty_groups_have_explicit_unavailable_metrics(self):
        rows = prediction_rows((0, 1, 0, 1))
        result = disagreement_rows(rows, rows, rows, self.labels)
        for row in result:
            if row['group'] != 'both_correct':
                self.assertEqual(row['status'], 'empty_group')
                self.assertEqual(row['support'], 0)
                self.assertIsNone(row['accuracy']); self.assertIsNone(row['macro_f1'])

    def test_reference_identity_coverage_and_provenance_fail_explicitly(self):
        rows = prediction_rows()
        for modification in ('missing', 'hash', 'target', 'protocol', 'mapping', 'duplicate'):
            reference = copy.deepcopy(rows)
            if modification == 'missing': reference.pop()
            elif modification == 'duplicate': reference.append(reference[0])
            elif modification == 'hash': reference[0]['group_pair_sha256'] = 'a'*64
            elif modification == 'target': reference[0]['target'] = 1
            elif modification == 'protocol':
                for row in reference: row['data_protocol'] = 'different'
            elif modification == 'mapping':
                for row in reference: row['label_mapping'] = json.dumps({'0': 'fake', '1': 'real'})
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                disagreement_rows(rows, reference, rows, self.labels)

    def test_robustness_area_uses_actual_severity_spacing_not_roc(self):
        rows = [{'kind': 'image_blur', 'modality': 'image', 'split': 'test', 'severity': x, 'macro_f1': y}
                for x, y in [(0., 1.), (.25, .8), (1., .4)]]
        result = normalized_robustness_auc(list(reversed(rows)))
        self.assertAlmostEqual(result['normalized_auc'], .675)
        self.assertEqual(result['measured_levels'], 3)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            normalized_robustness_auc([rows[0], rows[0]])
        mixed = copy.deepcopy(rows); mixed[1]['kind'] = 'image_noise'
        with self.assertRaisesRegex(ValueError, 'cannot mix kind'):
            normalized_robustness_auc(mixed)

    def test_validation_locked_operating_bins_report_beneficial_and_harmful_rates(self):
        rows = prediction_rows((0, 0, 0, 1))
        for row, base in zip(rows, [1, 1, 0, 0]):
            row.update(base_prediction=base, base_confidence_margin=.2,
                       baseline_disagreement=.5, delta_true_margin=.1)
        result = operating_region_rows(rows, self.labels, [None, 1., None], [0., 1.])
        occupied = next(row for row in result if row['support'])
        self.assertEqual(occupied['support'], 4)
        self.assertEqual(occupied['wrong_to_correct_rate'], .5)
        self.assertEqual(occupied['correct_to_wrong_rate'], .25)
        self.assertEqual(occupied['delta_accuracy'], .25)
        self.assertAlmostEqual(occupied['mean_delta_true_margin'], .1)
        empty = next(row for row in result if row['support'] == 0)
        self.assertIsNone(empty['delta_accuracy'])
        with self.assertRaisesRegex(ValueError, 'cover every observation'):
            operating_region_rows(rows, self.labels, [1., 2.], [0., 1.])


if __name__ == '__main__':
    unittest.main(verbosity=2)
