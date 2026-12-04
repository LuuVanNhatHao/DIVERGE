"""Scoped registry/provenance/report tests: no training or pretrained access."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]

from diverge_core.common import (digest, file_hash, read_sealed, read_yaml,
    write_json, sealed, writer_lock)
from diverge_core.registry import (SEEDS, VARIANTS, MATCHED, catalog,
    load_settings, register, build_registry, configuration)
from diverge_core.evidence import scientific_equivalence, select_origins, load_evidence
from diverge_core.reporting import paired_effects, export_report, statistical_plan, _score_views
from bmrga.experiments.diverge import build_plan
from bmrga.engine.curriculum import config_digest


class CoreCohortTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.core-unit-', dir=ROOT / 'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.settings, self.reference = load_settings('config/diverge_core_validation.yaml')
        self.settings.update(output_dir=str(self.root / 'cohort'), report_dir=str(self.root / 'reports'),
                             historical_root=str(self.root / 'historical'))
        self.settings['source']['cache_dir'] = str(self.root / 'code')
        self.reference['logging']['tqdm'] = False

    def plan(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return register(self.settings, self.reference)

    def test_P01_P02_exact_roster_and_dependency_order_no_other_training(self):
        _, _, rows = build_registry(self.settings, self.reference)
        self.assertEqual(len(rows), 35)
        self.assertEqual(len({row['run_id'] for row in rows}), 35)
        for variant in VARIANTS:
            self.assertEqual([r['seed'] for r in rows if r['training_variant'] == variant], SEEDS)
        order = {row['run_id']: i for i, row in enumerate(rows)}
        for row in rows:
            for dependency in row['dependencies']:
                self.assertLess(order[dependency], order[row['run_id']])
                self.assertEqual(dependency, f'full__seed_{row["seed"]}')
        self.assertEqual(len(build_plan(catalog(self.settings, self.reference))), 57)
        self.assertEqual(len(build_plan(self.reference)), 45)

    def test_P03_P04_common_numerics_and_historical_files_unchanged(self):
        paths = [ROOT / 'config/diverge_mirage_news.yaml', ROOT / 'config/diverge_mm_health.yaml',
                 ROOT / 'docs/diverge_run_plan.json', ROOT / 'outputs/DIVERGE_results/provenance.json']
        before = {str(path): file_hash(path) for path in paths}
        plan = self.plan()
        generated = []
        for variant in VARIANTS:
            value = configuration(self.settings, self.reference, variant, 42, plan['protocol_sha256'])
            self.assertEqual(value['data'], self.reference['data'])
            self.assertEqual(value['geometry'], self.reference['geometry'])
            self.assertEqual(value['training']['curriculum']['stages'], self.reference['training']['curriculum']['stages'])
            self.assertEqual(value['training']['threshold'], self.reference['training']['threshold'])
            self.assertEqual(value['training']['curriculum']['losses']['eta_utility'], 0.)
            self.assertEqual(value['model']['geometry_mode'], 'bmrga' if variant == 'full' else variant)
            generated.append(value)
        self.assertEqual({str(path): file_hash(path) for path in paths}, before)
        self.assertEqual(self.plan(), plan)
        changed = copy.deepcopy(self.settings)
        changed['execution']['continue_on_error'] = not changed['execution']['continue_on_error']
        with self.assertRaisesRegex(ValueError, 'outside operational storage'):
            register(changed, self.reference)

    def test_P04_storage_upgrade_preserves_legacy_plan_protocol_and_all_35_configs(self):
        original = copy.deepcopy(self.settings)
        original['storage']['keep_best_variants'] = list(VARIANTS)
        with contextlib.redirect_stdout(io.StringIO()):
            legacy = register(original, self.reference)
        root = Path(self.settings['output_dir'])
        protected = [root / 'core_plan.json', root / 'protocol.yaml', root / 'core_statistical_plan.json',
                     *sorted((root / 'configs').glob('*.yaml'))]
        before = {str(path): file_hash(path) for path in protected}
        self.assertEqual(len(protected), 38)
        self.assertEqual(self.settings['storage']['keep_best_variants'], ['full'])
        migrated = self.plan()
        self.assertEqual(migrated, legacy)
        self.assertEqual({str(path): file_hash(path) for path in protected}, before)
        policy = read_sealed(root / 'storage_policy.json')
        self.assertEqual(policy['cohort_sha256'], legacy['sha256'])
        self.assertEqual(policy['registered_storage'], original['storage'])
        self.assertEqual(policy['active_storage'], self.settings['storage'])
        self.assertEqual(len(list((root / 'storage_policy_revisions').glob('*.json'))), 2)
        self.assertEqual(self.plan(), legacy)
        self.assertEqual(read_sealed(root / 'storage_policy.json'), policy)
        self.assertEqual(len(list((root / 'storage_policy_revisions').glob('*.json'))), 2)

    def test_P03_scientific_comparison_only_enumerated_metadata_differences(self):
        _, sha, _ = build_registry(self.settings, self.reference)
        target = configuration(self.settings, self.reference, 'direct_logit', 42, sha)
        original = copy.deepcopy(target)
        original['project'].update(output_dir='outputs/old/runs', protocol_sha256='old', seed_cohort='single_seed_exploratory')
        proof = scientific_equivalence(original, target)
        self.assertEqual(len(proof['allowed_differences']), 3)
        for field in ('qp_steps', 'trust_radius', 'preservation_strength'):
            broken = copy.deepcopy(original)
            broken['geometry'][field] += 1
            with self.assertRaisesRegex(ValueError, 'Scientific configuration differs'):
                scientific_equivalence(broken, target)
        broken = copy.deepcopy(original)
        broken['training']['threshold']['min'] = .1
        with self.assertRaises(ValueError):
            scientific_equivalence(broken, target)

    def _verified_boundary(self, origin, *args):
        """Test double at raw-store verification; never written as evidence."""
        name = origin['run_id'];variant = name.rsplit('__seed_', 1)[0]
        predictions = {split: [{'split': split, 'id': split, 'target': '0', 'group_pair_sha256': split}]
                       for split in self.reference['data']['test_splits']}
        return {'origin': {**origin, 'receipt_sha256': digest(name), 'original_config_sha256': digest(name)},
                'identity': {'dataset': 'mirage_news', 'data_protocol': 'official', 'label_mapping': 'test_boundary',
                             'source_sha256': 'synthetic_test_boundary', 'checkpoint_sha256': 'same_full'},
                'manifest': {'train_validation_fingerprints': {}, 'test_fingerprints': {}},
                'predictions': predictions, 'validation': None,
                'definition': {'training_variant': variant, 'seed': 42, 'run_id': name},
                'matching': {'matching_required': variant in MATCHED,
                    'matching_claim_eligible': False, 'matching_reference_checkpoint_sha256': 'same_full'}}

    def test_P07_runtime_verified_reuse_six_is_conditional_not_assumed(self):
        plan = self.plan()
        Path(self.settings['historical_root']).mkdir()
        with patch('diverge_core.evidence.verify_physical', side_effect=self._verified_boundary) as verify:
            selection = select_origins(self.settings, self.reference, plan, {})
        self.assertEqual(verify.call_count, 6)
        self.assertEqual(sum(row['kind'] == 'historical' for row in selection['origins'].values()), 6)
        self.assertEqual(sum(row['kind'] == 'new' for row in selection['origins'].values()), 29)
        self.assertEqual(selection['selection_rule'], 'provenance_only_never_metrics')
        self.assertFalse((self.root / 'cohort/runs').exists())

    def test_P08_P09_unavailable_or_partial_reference_group_reruns_coherently(self):
        plan = self.plan()
        selection = select_origins(self.settings, self.reference, plan, {})
        self.assertTrue(all(row['kind'] == 'new' for row in selection['origins'].values()))
        self.assertTrue(any(row['reuse_status'] == 'reuse_unverified' for row in selection['reuse_audit']))
        Path(self.settings['historical_root']).mkdir()
        def selective(origin, *args):
            if origin['run_id'] == 'direct_logit__seed_42':
                raise ValueError('Missing completion, not a low score')
            return self._verified_boundary(origin, *args)
        with patch('diverge_core.evidence.verify_physical', side_effect=selective):
            selection = select_origins(self.settings, self.reference, plan, {})
        self.assertEqual(sum(row['kind'] == 'historical' for row in selection['origins'].values()), 3)
        for variant in ('full', *MATCHED):
            self.assertEqual(selection['origins'][variant + '__seed_42']['kind'], 'new')

    def test_P06_P20_duplicate_origin_roster_and_tampered_plan_rejected(self):
        plan = self.plan()
        selection = select_origins(self.settings, self.reference, plan, {})
        selection['origins'].pop('full__seed_7')
        with self.assertRaisesRegex(ValueError, 'canonical evidence origin'):
            load_evidence(self.settings, self.reference, plan, selection)
        marker = Path(self.settings['output_dir']) / 'core_plan.json'
        value = json.loads(marker.read_text(encoding='utf8'))
        value['runs'][0]['seed'] = 123
        write_json(marker, value)
        with self.assertRaisesRegex(ValueError, 'sealed record'):
            read_sealed(marker)

    def test_P17_split_mean_is_not_pooled_and_ID_is_excluded(self):
        predictions = {}
        splits = self.reference['data']['test_splits']
        for split in splits:
            decision = [0, 1] if split in (splits[0], splits[1]) else [0, 0]
            predictions[split] = [{'target': target, 'prediction': decision[index],
                'prob_1': .8 if decision[index] else .2, 'prob_0': .2 if decision[index] else .8}
                for index, target in enumerate([0, 1])]
        scores = _score_views({'predictions': predictions})
        self.assertAlmostEqual(scores['ood_split_mean']['macro_f1'], .5)
        self.assertNotAlmostEqual(scores['ood_split_mean']['macro_f1'], scores['ood_pooled']['macro_f1'])
        self.assertEqual(scores['test1_nyt_mj']['macro_f1'], 1.)

    def test_P18_P19_six_contrasts_signflip_Holm_missing_and_zero_variance(self):
        values = {name: dict(zip(SEEDS, [.70, .72, .71, .75, .73])) for name in VARIANTS}
        values['full'] = dict(zip(SEEDS, [.72, .74, .75, .76, .78]))
        qualification = {name: {seed: True for seed in SEEDS} for name in MATCHED}
        rows = paired_effects(values, qualification, self.reference)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row['holm_status'] == 'complete_six_contrast_family' for row in rows))
        self.assertTrue(all(row['p_exact_sign_flip'] == .0625 for row in rows))
        self.assertAlmostEqual(rows[0]['mean_difference_pp'], 2.8)
        self.assertGreater(rows[0]['sample_sd_difference_pp'], 0)
        qualification['direct_logit'][42] = False
        unqualified = paired_effects(values, qualification, self.reference)
        self.assertTrue(all(row['holm_p'] is None for row in unqualified))
        self.assertTrue(all(row['raw_p'] is not None for row in unqualified))
        values['full'].pop(7)
        incomplete = paired_effects(values, qualification, self.reference)
        self.assertEqual(incomplete[0]['n'], 4)
        self.assertIsNone(incomplete[0]['ci95_low_pp'])
        zeros = {name: {seed: .5 for seed in SEEDS} for name in VARIANTS}
        degenerate = paired_effects(zeros, qualification, self.reference)
        self.assertTrue(all(row['raw_p'] is None for row in degenerate))
        self.assertTrue(all(row['p_exact_sign_flip'] == 1. for row in degenerate))

    def test_P20_pending_report_idempotence_hash_integrity_and_read_only_inputs(self):
        plan = self.plan()
        root = Path(self.settings['output_dir'])
        before = {str(path): file_hash(path) for path in root.rglob('*') if path.is_file()}
        with patch('torch.load', side_effect=AssertionError('Reporter cannot load weights')), contextlib.redirect_stdout(io.StringIO()):
            first = export_report(self.settings, self.reference, plan)
            second = export_report(self.settings, self.reference, plan)
        self.assertEqual(first['revision'], second['revision'])
        self.assertEqual(first['measured_runs'], 0)
        self.assertEqual(before, {str(path): file_hash(path) for path in root.rglob('*') if path.is_file()})
        report = Path(first['output_dir'])
        import csv
        with (report / 'core_main_results.csv').open(encoding='utf8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(row['mean'] == '' for row in rows))
        with (report / 'core_matching_audit.csv').open(encoding='utf8', newline='') as handle:
            matching = list(csv.DictReader(handle))
        self.assertEqual(len(matching), 10)
        provenance = json.loads((report / 'core_provenance.json').read_text(encoding='utf8'))
        self.assertTrue(all(file_hash(report / name) == checksum for name, checksum in provenance['files'].items()))
        (report / 'core_main_results.csv').write_text('tampered', encoding='utf8')
        with self.assertRaises(ValueError):
            export_report(self.settings, self.reference, plan)

    def test_P22_safe_CLI_requires_action_and_no_training_defaults(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('core_cli', ROOT / 'tools/core_validation.py')
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            module.main([])
        with patch('diverge_core.controller.dispatch', return_value={'status': 'test_boundary'}) as call:
            module.main(['plan', 'config/diverge_core_validation.yaml'])
        call.assert_called_once_with('plan', 'config/diverge_core_validation.yaml')
        from diverge_core.controller import execute
        with self.assertRaisesRegex(RuntimeError, 'explicit production preflight'):
            execute(self.settings, self.reference)

    def test_P22_concurrent_writer_and_duplicate_yaml_keys_fail_closed(self):
        with writer_lock(self.root / 'lock'):
            with self.assertRaises(RuntimeError):
                with writer_lock(self.root / 'lock'):
                    self.fail('Concurrent lock was accepted')
        path = self.root / 'duplicate.yaml'
        path.write_text('name: a\nname: b\n', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'Duplicate YAML'):
            read_yaml(path)

    def test_P03_P21_production_configuration_rejects_fixture_budgets(self):
        import yaml
        value = read_yaml(ROOT / 'config/diverge_core_validation.yaml')
        value['expected_samples']['train'] = 4
        path = self.root / 'fixture_cannot_be_production.yaml'
        path.write_text(yaml.safe_dump(value), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'never fixtures'):
            load_settings(path)

    def test_P09_P24_scoped_retention_sees_35_keys_and_no_historical_directory(self):
        from bmrga.experiments.diverge_retention import CheckpointRetirement
        from bmrga.engine.checkpoint import source_identity
        cfg, _, plan = build_registry(self.settings, self.reference)
        suite = cfg['experiments']['diverge']
        suite['variants'] = {name: suite['variants'][name] for name in VARIANTS}
        suite['multiseed_variants'] = list(VARIANTS)
        manager = CheckpointRetirement(cfg, plan, source_identity())
        self.assertEqual(len(manager.items), 35)
        self.assertEqual(manager.root, Path(self.settings['output_dir']))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(manager.sweep(), {'completed_runs': 0, 'reclaimed_bytes': 0})
        self.assertFalse(Path(self.settings['historical_root']).exists())


if __name__ == '__main__':
    unittest.main()
