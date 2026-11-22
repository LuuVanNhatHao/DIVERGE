"""Paired statistical controls on synthetic predictions; no benchmark claims."""
from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.experiments.significance import compare_predictions, load_predictions, write_comparison


class PredictionComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.paired-test-', dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)

    def records(self, predictions, *, targets=None, split='test', checkpoint='a', dataset='mm_health', groups=None):
        targets = [0, 1] * (len(predictions) // 2) if targets is None else targets
        rows = []
        for index, (target, prediction) in enumerate(zip(targets, predictions)):
            labels = {0: 'real', 1: 'fake'}
            row = {'dataset': dataset, 'data_protocol': 'official', 'run_name': 'model-' + checkpoint,
                   'seed': 42, 'checkpoint_sha256': checkpoint * 64, 'evaluation_id': checkpoint * 64,
                   'label_mapping': json.dumps(labels), 'threshold': .5,
                   'threshold_source': 'validation', 'geometry_mode': 'bmrga', 'fusion_mode': 'bmrga',
                   'split': split, 'id': f'{split}-{index}', 'target': target, 'prediction': prediction,
                   'target_label': labels[target], 'prediction_label': labels[prediction],
                   'prob_0': .8 if prediction == 0 else .2, 'prob_1': .8 if prediction == 1 else .2}
            if groups is not None:
                row['cluster_id'] = groups[index]
            rows.append(row)
        return rows

    def write(self, name, rows):
        path = self.folder / name
        with path.open('w', encoding='utf8', newline='') as handle:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def compare(self, left, right, **kwargs):
        return compare_predictions([left], [right], iterations=200, **kwargs)

    def add_pair_hashes(self, rows, identities=None):
        for index, row in enumerate(rows):
            identity = identities[index] if identities is not None else row['split'] + ':' + row['id']
            row['group_pair_sha256'] = hashlib.sha256(identity.encode('utf8')).hexdigest()
        return rows

    def test_csv_order_and_file_order_do_not_change_pairing_or_fixed_rng(self):
        left_rows = self.records([0, 1, 1, 1, 0, 0])
        right_rows = self.records([1, 1, 0, 0, 0, 1], checkpoint='b')
        left = self.write('left.csv', left_rows)
        right = self.write('right.csv', list(reversed(right_rows)))
        first = self.compare(left, right)
        right = self.write('right.csv', right_rows)
        split_left = [self.write('left-part1.csv', left_rows[3:]), self.write('left-part2.csv', left_rows[:3])]
        second = compare_predictions(split_left, [right], iterations=200)
        self.assertEqual(first['metrics'], second['metrics'])
        self.assertEqual(first['pairing_audit'], second['pairing_audit'])
        self.assertEqual(first['mcnemar'], second['mcnemar'])
        self.assertEqual(first['groups'], 6)

    def test_perfect_equality_has_exact_zero_interval_and_p_one(self):
        left = self.write('left.csv', self.records([0, 1, 0, 1]))
        right = self.write('right.csv', self.records([0, 1, 0, 1], checkpoint='b'))
        result = self.compare(left, right)
        for metric in result['metrics']:
            self.assertEqual(metric['left'], 1.)
            self.assertEqual(metric['right'], 1.)
            self.assertEqual(metric['delta_left_minus_right'], 0.)
            self.assertEqual((metric['ci95_lower'], metric['ci95_upper']), (0., 0.))
        self.assertEqual(result['mcnemar']['pvalue'], 1.)

    def test_exact_mcnemar_uses_discordant_correctness_counts(self):
        left = self.write('left.csv', self.records([0, 1, 0, 1]))
        right = self.write('right.csv', self.records([1, 0, 1, 0], checkpoint='b'))
        result = self.compare(left, right)
        self.assertEqual(result['mcnemar']['left_correct_right_wrong'], 4)
        self.assertEqual(result['mcnemar']['right_correct_left_wrong'], 0)
        self.assertEqual(result['mcnemar']['pvalue'], .125)
        self.assertEqual(result['metrics'][0]['delta_left_minus_right'], 1.)

    def test_mismatched_targets_sample_sets_and_model_seeds_are_refused(self):
        left_rows = self.records([0, 1, 0, 1])
        left = self.write('left.csv', left_rows)
        variants = [('target', 1), ('seed', 123), ('data_protocol', 'custom'), ('id', 'unpaired')]
        for field, value in variants:
            with self.subTest(field=field):
                right_rows = self.records([0, 1, 0, 1], checkpoint='b')
                if field in ('seed', 'data_protocol'):
                    for row in right_rows:
                        row[field] = value
                else:
                    right_rows[0][field] = value
                if field == 'target':
                    right_rows[0]['target_label'] = 'fake'
                right = self.write('right.csv', right_rows)
                with self.assertRaises(ValueError):
                    self.compare(left, right)

    def test_within_model_mixed_checkpoint_and_duplicate_sample_are_refused(self):
        rows = self.records([0, 1, 0, 1])
        rows[1]['checkpoint_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'mix checkpoint'):
            load_predictions([self.write('mixed.csv', rows)])
        rows = self.records([0, 1, 0, 1])
        rows.append(copy.deepcopy(rows[0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate prediction'):
            load_predictions([self.write('duplicates.csv', rows)])

    def test_noninteger_targets_and_nonfinite_or_inconsistent_probabilities_are_refused(self):
        for value in ('0.0', '-1', 'NaN', 'inf', 'True', '2'):
            with self.subTest(value=value):
                rows = self.records([0, 1, 0, 1])
                rows[0]['target'] = value
                with self.assertRaises(ValueError):
                    load_predictions([self.write('invalid.csv', rows)])
        for value in ('NaN', 'inf', '-0.1', '0.5'):
            with self.subTest(probability=value):
                rows = self.records([0, 1, 0, 1])
                rows[0]['prob_0'] = value
                with self.assertRaises(ValueError):
                    load_predictions([self.write('invalid.csv', rows)])
        rows = self.records([0, 1, 0, 1])
        rows[0]['prediction'] = 1
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            load_predictions([self.write('invalid.csv', rows)])

    def test_multi_split_mirage_requires_groups_and_repeated_groups_disable_mcnemar(self):
        left_rows, right_rows = [], []
        for split in ('test2_bbc_dalle', 'test4_bbc_sdxl'):
            left_rows.extend(self.records([0, 1, 0, 1], split=split, dataset='mirage_news', groups=['real-A', 'fake-' + split, 'real-B', 'fake2-' + split]))
            right_rows.extend(self.records([1, 1, 0, 0], split=split, checkpoint='b', dataset='mirage_news', groups=['real-A', 'fake-' + split, 'real-B', 'fake2-' + split]))
        left, right = self.write('left.csv', left_rows), self.write('right.csv', right_rows)
        with self.assertRaisesRegex(ValueError, 'require explicit'):
            self.compare(left, right)
        result = self.compare(left, right, group_column='cluster_id', independent_groups=True)
        self.assertEqual(result['samples'], 8)
        self.assertEqual(result['groups'], 6)
        self.assertEqual(result['largest_group'], 2)
        self.assertFalse(result['mcnemar']['available'])
        self.assertIsNone(result['mcnemar']['pvalue'])
        self.assertEqual(len(result['per_split']), 2)
        # The two real-A copies are retained together in one bootstrap group.
        self.assertEqual(sum(row['group'] == 'real-A' for row in result['pairing_audit']), 2)

    def test_group_map_coverage_and_cross_model_group_agreement(self):
        left_rows = self.records([0, 1, 0, 1], dataset='snli_ve', groups=['imA', 'imA', 'imB', 'imB'])
        right_rows = self.records([0, 1, 0, 1], checkpoint='b', dataset='snli_ve', groups=['imA', 'imA', 'imB', 'imB'])
        left, right = self.write('left.csv', left_rows), self.write('right.csv', right_rows)
        with self.assertRaisesRegex(ValueError, 'require explicit'):
            self.compare(left, right)
        mapping = [{'split': row['split'], 'id': row['id'], 'group': row['cluster_id']} for row in left_rows]
        group_map = self.write('groups.csv', mapping)
        result = self.compare(left, right, group_map=group_map)
        self.assertEqual(result['groups'], 2)
        self.assertFalse(result['mcnemar']['available'])
        group_map = self.write('groups.csv', mapping[:-1])
        with self.assertRaisesRegex(ValueError, 'does not cover'):
            self.compare(left, right, group_map=group_map)
        right_rows[0]['cluster_id'] = 'different'
        right = self.write('right.csv', right_rows)
        with self.assertRaisesRegex(ValueError, 'grouping columns disagree'):
            self.compare(left, right, group_column='cluster_id')

    def test_confusion_bootstrap_matches_literal_group_resampling(self):
        left_rows = self.records([0, 1, 1, 0, 0, 1], groups=['a', 'a', 'b', 'b', 'c', 'c'])
        right_rows = self.records([1, 0, 0, 1, 0, 1], checkpoint='b', groups=['a', 'a', 'b', 'b', 'c', 'c'])
        left, right = self.write('left.csv', left_rows), self.write('right.csv', right_rows)
        report = self.compare(left, right, group_column='cluster_id', rng_seed=73)
        # Independent literal-row reference for the accuracy percentile bounds.
        rng, deltas = np.random.default_rng(73), []
        for _ in range(200):
            frequencies = rng.multinomial(3, [1/3] * 3)
            indices = [index for group, count in enumerate(frequencies)
                       for _ in range(int(count)) for index in (2*group, 2*group+1)]
            lc = [left_rows[i]['prediction'] == left_rows[i]['target'] for i in indices]
            rc = [right_rows[i]['prediction'] == right_rows[i]['target'] for i in indices]
            deltas.append(np.mean(lc) - np.mean(rc))
        low, high = np.quantile(deltas, [.025, .975])
        self.assertAlmostEqual(report['metrics'][0]['ci95_lower'], low)
        self.assertAlmostEqual(report['metrics'][0]['ci95_upper'], high)

    def test_three_class_macro_f1_keeps_all_configured_classes(self):
        from sklearn.metrics import f1_score
        targets, lp, rp = [0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2], [0, 1, 1, 0, 0, 1]
        labels = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
        def records(predictions, checkpoint):
            rows = self.records([0] * 6, checkpoint=checkpoint, dataset='snli_ve', groups=[f'image{i}' for i in range(6)])
            for row, target, prediction in zip(rows, targets, predictions):
                row.update(label_mapping=json.dumps(labels), target=target, prediction=prediction,
                           target_label=labels[target], prediction_label=labels[prediction])
                row.update({f'prob_{i}': .8 if i == prediction else .1 for i in range(3)})
            return rows
        left, right = self.write('left.csv', records(lp, 'a')), self.write('right.csv', records(rp, 'b'))
        result = self.compare(left, right, group_column='cluster_id')
        self.assertEqual(result['metrics'][1]['left'], 1.)
        self.assertAlmostEqual(result['metrics'][1]['right'], f1_score(targets, rp, labels=[0, 1, 2], average='macro', zero_division=0))

    def test_multisplit_singletons_need_explicit_independence_for_mcnemar(self):
        left_rows, right_rows = [], []
        for split in ('testA', 'testB'):
            groups = [split + str(i) for i in range(4)]
            left_rows.extend(self.records([0, 1, 0, 1], split=split, groups=groups))
            right_rows.extend(self.records([1, 1, 0, 1], split=split, checkpoint='b', groups=groups))
        left, right = self.write('left.csv', left_rows), self.write('right.csv', right_rows)
        result = self.compare(left, right, group_column='cluster_id')
        self.assertFalse(result['mcnemar']['available'])
        result = self.compare(left, right, group_column='cluster_id', independent_groups=True)
        self.assertTrue(result['mcnemar']['available'])
        self.assertEqual(result['mcnemar']['pvalue'], .5)

    def test_invalid_bootstrap_bounds_are_rejected_before_loading_files(self):
        for iterations in (0, 99, 100001, True, 100.0):
            with self.subTest(iterations=iterations), self.assertRaisesRegex(ValueError, 'iterations'):
                compare_predictions([], [], iterations=iterations)

    def test_pair_content_hashes_are_verified_independently_of_group_column(self):
        left_rows = self.add_pair_hashes(self.records([0, 1, 0, 1], groups=['a', 'b', 'c', 'd']))
        right_rows = self.add_pair_hashes(self.records([0, 1, 0, 1], checkpoint='b', groups=['a', 'b', 'c', 'd']))
        left, right = self.write('left.csv', left_rows), self.write('right.csv', right_rows)
        result = self.compare(left, right, group_column='cluster_id')
        self.assertEqual(result['input_pair_identity'], 'matched_exported_sha256')
        self.assertEqual(result['pairing_audit'][0]['group_pair_sha256'], left_rows[0]['group_pair_sha256'])
        # Same ID/label/group is insufficient when the processed input differs.
        right_rows[0]['group_pair_sha256'] = hashlib.sha256(b'changed-image-bytes').hexdigest()
        right = self.write('right.csv', right_rows)
        for options in ({}, {'group_column': 'cluster_id'}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'input hashes disagree'):
                self.compare(left, right, **options)

    def test_hash_coverage_and_hex_format_are_strict_within_and_between_models(self):
        hashed = self.add_pair_hashes(self.records([0, 1, 0, 1]))
        legacy = self.records([0, 1, 0, 1], checkpoint='b')
        left, right = self.write('left.csv', hashed), self.write('right.csv', legacy)
        with self.assertRaisesRegex(ValueError, 'mixed pair hash coverage'):
            self.compare(left, right)
        partially_legacy = copy.deepcopy(hashed[2:])
        for row in partially_legacy:
            row.pop('group_pair_sha256')
        first = self.write('part1.csv', hashed[:2])
        second = self.write('part2.csv', partially_legacy)
        with self.assertRaisesRegex(ValueError, 'mix pair hash coverage'):
            load_predictions([first, second])
        for invalid in ('', 'not-a-digest', 'g' * 64, 'a' * 63, 'A' * 64):
            with self.subTest(invalid=invalid):
                rows = copy.deepcopy(hashed)
                rows[0]['group_pair_sha256'] = invalid
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    load_predictions([self.write('invalid-hash.csv', rows)])
        legacy_result = self.compare(right, self.write('legacy-right.csv', legacy))
        self.assertEqual(legacy_result['input_pair_identity'], 'unverified_legacy_missing_hashes')

    def test_known_single_split_pair_duplicates_are_auto_clustered_and_cannot_be_split(self):
        pairs = ['same-real-pair', 'fake-A', 'same-real-pair', 'fake-B']
        left_rows = self.add_pair_hashes(self.records([0, 1, 0, 1], groups=['a', 'b', 'c', 'd']), pairs)
        right_rows = self.add_pair_hashes(self.records([1, 1, 1, 1], checkpoint='b', groups=['a', 'b', 'c', 'd']), pairs)
        left, right = self.write('left.csv', left_rows), self.write('right.csv', right_rows)
        result = self.compare(left, right)
        self.assertEqual(result['groups'], 3)
        self.assertEqual(result['largest_group'], 2)
        self.assertTrue(result['grouping_source']['automatic'])
        self.assertFalse(result['mcnemar']['available'])
        with self.assertRaisesRegex(ValueError, 'must not split identical pair hashes'):
            self.compare(left, right, group_column='cluster_id')
        mapping = [{'split': row['split'], 'id': row['id'], 'group': row['cluster_id']} for row in left_rows]
        group_map = self.write('groups.csv', mapping)
        with self.assertRaisesRegex(ValueError, 'must not split identical pair hashes'):
            self.compare(left, right, group_map=group_map, independent_groups=True)

    def test_optional_decision_rule_metadata_matches_class_semantics(self):
        rows = self.records([0, 1, 0, 1])
        for row in rows:
            row.update(decision_rule='binary_threshold', threshold_applied=True)
        loaded = load_predictions([self.write('binary.csv', rows)])
        self.assertTrue(loaded['identity']['threshold_applied'])
        for field, wrong in (('decision_rule', 'argmax'), ('threshold_applied', False), ('threshold_applied', '1')):
            with self.subTest(field=field, wrong=wrong):
                bad = copy.deepcopy(rows)
                for row in bad:
                    row[field] = wrong
                with self.assertRaisesRegex(ValueError, field):
                    load_predictions([self.write('invalid-rule.csv', bad)])
        multiclass = copy.deepcopy(rows)
        for row in multiclass:
            row.update(label_mapping=json.dumps({0: 'real', 1: 'fake', 2: 'other'}),
                       decision_rule='argmax', threshold_applied=False, prob_2=0.)
        loaded = load_predictions([self.write('multiclass.csv', multiclass)])
        self.assertFalse(loaded['identity']['threshold_applied'])

    def test_cli_writes_fresh_finite_artifacts_and_refuses_overwrite(self):
        left = self.write('left.csv', self.records([0, 1, 0, 1]))
        right = self.write('right.csv', self.records([0, 1, 0, 1], checkpoint='b'))
        destination = self.folder / 'results'
        namespace = runpy.run_path(str(ROOT / 'scripts' / 'compare_predictions.py'))
        import yaml
        config=self.folder/'comparison.yaml'
        config.write_text(yaml.safe_dump({'prediction_comparison':{'left':[str(left)],'right':[str(right)],
            'output_dir':str(destination),'group_map':None,'group_column':None,'iterations':100,
            'rng_seed':2026,'independent_groups':False}}),encoding='utf8')
        with redirect_stdout(io.StringIO()):
            report = namespace['main'](str(config))
        saved = json.loads((destination / 'comparison.json').read_text(encoding='utf8'))
        self.assertEqual(saved['metrics'], report['metrics'])
        self.assertEqual({p.name for p in destination.iterdir()}, {'comparison.json', 'metrics.csv', 'per_split.csv', 'paired_predictions.csv'})
        with self.assertRaises(FileExistsError):
            write_comparison(report, destination)
        with self.assertRaises(FileExistsError):namespace['main'](str(config))


if __name__ == '__main__':
    unittest.main(verbosity=2)
