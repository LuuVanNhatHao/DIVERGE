"""Pure table algebra on ten shared synthetic source IDs; no saved evidence."""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]
from diverge_core.registry import SEEDS, VARIANTS, load_settings, build_registry
from diverge_core.reporting import build_tables, _matching_row, _score_views


class CoreTableTests(unittest.TestCase):
    def test_P17_P18_P19_complete_and_partial_cohorts_preserve_ineligible_scores(self):
        settings, cfg = load_settings('config/diverge_core_validation.yaml')
        cfg['logging']['tqdm'] = False
        _, _, definitions = build_registry(settings, cfg)
        inventory = [{**row, 'origin': 'new', 'status': 'completed_verified'} for row in definitions]
        runs = {}
        for row in definitions:
            variant, seed = row['training_variant'], row['seed']
            predictions = {}
            for split_index, split in enumerate(cfg['data']['test_splits']):
                missed = variant != 'full' or 1 <= split_index <= SEEDS.index(seed)
                predictions[split] = [{'split': split, 'id': f'{split}_{index}', 'target': index,
                    'prediction': 0 if missed else index,
                    'prob_0': .8 if missed or index == 0 else .2,
                    'prob_1': .2 if missed or index == 0 else .8,
                    'group_pair_sha256': f'{split}_{index}'} for index in (0, 1)]
            checkpoint = f'{variant}_{seed}_synthetic_test'
            runs['mirage_news', variant, seed] = {
                'predictions': predictions, 'identity': {'checkpoint_sha256': checkpoint, 'threshold': .5,
                    'comparison_id': 'synthetic_test_only', 'evidence_status': 'synthetic_test'},
                'matching': {'matching_required': variant in ('direct_logit', 'displacement_matched_gating'),
                    'matching_claim_eligible': not (variant == 'direct_logit' and seed == 42),
                    'matching_reference_checkpoint_sha256': f'full_{seed}_synthetic_test'},
                'manifest': {}, 'summary': [{'split': 'test1_nyt_mj'}], 'equivalence': {},
                'original_config': {'training': {'curriculum': {'losses': {}}, 'auxiliary_losses': {}}}}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch('diverge_core.reporting.diagnostic_seed_records', return_value=([], [])))
            stack.enter_context(patch('diverge_core.reporting.curriculum_records', return_value=[]))
            stack.enter_context(patch('diverge_core.reporting.calibration_table', return_value=([], [])))
            stack.enter_context(patch('diverge_core.reporting._grouped', return_value=[]))
            tables = build_tables(settings, cfg, {}, runs, inventory, {})
            full = next(row for row in tables['core_main_results.csv'] if row['variant'] == 'full')
            import numpy as np
            expected = np.array([1., 5/6, 2/3, .5, 1/3])
            self.assertAlmostEqual(full['mean'], expected.mean())
            self.assertAlmostEqual(full['sample_sd'], expected.std(ddof=1))
            self.assertAlmostEqual(full['median'], 2/3)
            self.assertEqual(full['n'], 5)
            matched = next(row for row in tables['core_main_results.csv'] if row['variant'] == 'direct_logit')
            self.assertIsNotNone(matched['mean'])
            self.assertEqual(matched['n'], 5)
            self.assertTrue(all(row['holm_p'] is None for row in tables['core_paired_effects.csv']))
            self.assertEqual(len(tables['core_matching_audit.csv']), 10)
            self.assertEqual(tables['core_paired_effects.csv'][0]['nonzero_paired_differences'], 4)
            self.assertEqual(tables['core_paired_effects.csv'][0]['sign_flip_minimum_attainable_p'], .125)
            runs.pop(('mirage_news', 'full', 7))
            partial = build_tables(settings, cfg, {}, runs, inventory, {})
            full = next(row for row in partial['core_main_results.csv'] if row['variant'] == 'full')
            self.assertEqual(full['n'], 4)
            self.assertIsNone(full['mean']);self.assertIsNone(full['sample_sd'])
            self.assertIsNone(full['median']);self.assertIsNone(full['minimum'])

    def test_P12_missing_initial_matching_is_NA_and_ROC_undefined_has_reason(self):
        run = {'identity': {'checkpoint_sha256': 'synthetic_test'}, 'manifest': {},
               'matching': {'matching_required': True, 'matching_claim_eligible': False}}
        row = _matching_row('direct_logit', 42, run, None)
        self.assertIsNone(row['initial_zero_correction'])
        self.assertIsNone(row['initial_scale'])
        _, cfg = load_settings('config/diverge_core_validation.yaml')
        rows = {split: [{'target': 0, 'prediction': 0, 'prob_0': .8, 'prob_1': .2}]
                for split in cfg['data']['test_splits']}
        scores = _score_views({'predictions': rows})
        self.assertIsNone(scores['ood_pooled']['roc_auc'])
        self.assertEqual(scores['ood_pooled']['roc_auc_reason'], 'undefined_single_target_class')


if __name__ == '__main__':
    unittest.main()
