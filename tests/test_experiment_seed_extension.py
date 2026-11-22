"""Five-seed migration bookkeeping; no pretrained downloads or training epochs."""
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

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.controller import configure_experiments
from bmrga.experiments import extension
from bmrga.experiments.policy import load_execution_policy, variant_seed_selection
from bmrga.experiments.suite import create_plan, execute_plan, load_plan, variants
from bmrga.utils.config import read_config
from test_selective_retention_integration import complete_fixture, fixture_verify


class FiveSeedExtensionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.seed-extension-', dir=ROOT/'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.suite = self.root/'suite'
        self.control = self.root/'experiments.yaml'
        self.settings = yaml.safe_load((ROOT/'config/mirage_experiments.yaml').read_text(encoding='utf8'))
        self.settings.update(action='configure', suite_dir=str(self.suite))

    def configure(self):
        self.control.write_text(yaml.safe_dump(self.settings), encoding='utf8')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return configure_experiments(self.control, verify_function=fixture_verify)

    def legacy(self, selective=True):
        allocation = None
        if selective:
            allocation = variant_seed_selection(
                [name for name, _ in variants(read_config('config/archive/mirage_news_symmetric.yaml'), 'main')],
                [42, 123, 2026], 42, self.settings['multiseed_variants'])
        plan = create_plan('config/archive/mirage_news_symmetric.yaml', self.suite, variant_seeds=allocation)
        return plan, (self.suite/'plan.json').read_bytes(), {
            path.name: path.read_bytes() for path in (self.suite/'configs').glob('*.yaml')}

    def assert_original_unchanged(self, plan_bytes, configs):
        self.assertEqual((self.suite/'plan.json').read_bytes(), plan_bytes)
        for name, encoded in configs.items():
            self.assertEqual((self.suite/'configs'/name).read_bytes(), encoded)

    def test_shipped_five_seeds_materialize_twenty_nine_runs(self):
        self.assertEqual(self.settings['seeds'], [7, 13, 42, 44, 46])
        result = self.configure()
        _, plan = load_plan(self.suite)
        self.assertEqual(len(plan['runs']), 29)
        self.assertFalse((self.suite/'plan_extension.json').exists())
        for name, _ in variants(read_config('config/archive/mirage_news_symmetric.yaml'), 'main'):
            expected = self.settings['seeds'] if name in self.settings['multiseed_variants'] else [42]
            self.assertEqual([r['seed'] for r in plan['runs'] if r['variant'] == name], expected)
        self.assertEqual(result['report']['active_run_count'], 29)
        self.assertEqual({r['expected_seeds'] for r in result['report']['aggregate']}, {1, 5})

    def test_old_twenty_one_reuses_archived_seed_42_and_preserves_ledger(self):
        _, original, configs = self.legacy()
        self.settings['seeds'] = [42, 123, 2026]; self.configure()
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            execute_plan(self.suite, only=['full__seed_42'], run_function=complete_fixture,
                         verify_function=fixture_verify)
        run = self.suite/'runs/full__seed_42'
        receipt = (run/'checkpoint_retention.json').read_bytes()
        ledger_bytes = (self.suite/'execution.json').read_bytes()
        self.settings['seeds'] = [7, 13, 42, 44, 46]
        result = self.configure()
        self.assert_original_unchanged(original, configs)
        self.assertEqual((self.suite/'execution.json').read_bytes(), ledger_bytes)
        self.assertEqual((run/'checkpoint_retention.json').read_bytes(), receipt)
        self.assertFalse((run/'best.pt').exists())
        self.assertEqual(result['report']['original_run_count'], 21)
        self.assertEqual(result['report']['available_run_count'], 37)
        self.assertEqual(result['report']['active_run_count'], 29)
        self.assertEqual(len(result['report']['inactive_runs']), 8)
        self.assertEqual(result['policy']['format_version'], 2)
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            ledger = execute_plan(self.suite, only=['full__seed_42'], verify_function=fixture_verify,
                run_function=lambda cfg: self.fail('Completed archived seed 42 must never train again'))
        self.assertEqual(ledger['runs']['full__seed_42']['status'], 'complete')

    def test_old_thirty_nine_keeps_inactive_partial_and_all_original_configs(self):
        _, original, configs = self.legacy(selective=False)
        partial = self.suite/'runs/concat_mlp__seed_123'
        partial.mkdir(parents=True); (partial/'last.pt').write_bytes(b'preserved incomplete attempt')
        result = self.configure()
        self.assert_original_unchanged(original, configs)
        self.assertEqual((partial/'last.pt').read_bytes(), b'preserved incomplete attempt')
        self.assertEqual(result['report']['original_run_count'], 39)
        self.assertEqual(result['report']['available_run_count'], 55)
        self.assertEqual(result['report']['active_run_count'], 29)
        self.assertEqual(len(result['report']['inactive_runs']), 26)
        self.assertNotIn('full__seed_123', result['policy']['active_ids'])
        self.assertNotIn('static__seed_2026', result['policy']['active_ids'])

    def test_new_seed_execution_serializes_results_then_reclaims_weights(self):
        plan, _, _ = self.legacy()
        self.configure()
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            ledger = execute_plan(self.suite, only=['static__seed_7'], run_function=complete_fixture,
                                 verify_function=fixture_verify)
        run = self.suite/'runs/static__seed_7'
        self.assertEqual(ledger['definition_sha256'], plan['definition_sha256'])
        self.assertEqual(ledger['runs']['static__seed_7']['status'], 'complete')
        self.assertTrue((run/'evaluation/summary.csv').is_file())
        self.assertTrue((run/'checkpoint_retention.json').is_file())
        self.assertFalse((run/'best.pt').exists())
        self.assertFalse((run/'last.pt').exists())

    def test_interruption_during_config_materialization_recovers_from_owned_intent(self):
        _, original, configs = self.legacy()
        original_write = extension._write_config
        count = 0
        def interrupted_write(path, text):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError('test interruption before second configuration')
            original_write(path, text)
        with patch.object(extension, '_write_config', side_effect=interrupted_write):
            with self.assertRaisesRegex(OSError, 'test interruption'):
                self.configure()
        self.assertTrue((self.suite/'plan_extension.pending.json').is_file())
        self.assertFalse((self.suite/'plan_extension.json').exists())
        with self.assertRaisesRegex(ValueError, 'Pending plan extension'):
            load_plan(self.suite)
        result = self.configure()
        self.assertEqual(result['report']['active_run_count'], 29)
        self.assertFalse((self.suite/'plan_extension.pending.json').exists())
        self.assert_original_unchanged(original, configs)

    def test_interruption_after_overlay_publication_finishes_before_no_missing_return(self):
        self.legacy()
        original_write = extension._atomic_json
        def interrupted_publish(path, value):
            original_write(path, value)
            if path.name == 'plan_extension.json':
                raise OSError('test interruption after publication')
        with patch.object(extension, '_atomic_json', side_effect=interrupted_publish):
            with self.assertRaisesRegex(OSError, 'after publication'):
                self.configure()
        self.assertTrue((self.suite/'plan_extension.json').is_file())
        self.assertTrue((self.suite/'plan_extension.pending.json').is_file())
        before = {p.name:p.read_bytes() for p in (self.suite/'configs').glob('*.yaml')}
        result = self.configure()
        self.assertEqual(result['report']['active_run_count'], 29)
        self.assertFalse((self.suite/'plan_extension.pending.json').exists())
        self.assertEqual({p.name:p.read_bytes() for p in (self.suite/'configs').glob('*.yaml')}, before)

    def test_snapshot_write_failure_keeps_pending_intent_recoverable(self):
        self.legacy()
        original_replace = extension.os.replace
        def interrupted_snapshot(source, destination):
            if Path(destination).parent.name == 'plan_extension_revisions':
                raise OSError('test disk error before snapshot publication')
            original_replace(source, destination)
        with patch.object(extension.os, 'replace', side_effect=interrupted_snapshot):
            with self.assertRaisesRegex(OSError, 'test disk error'):
                self.configure()
        self.assertTrue((self.suite/'plan_extension.pending.json').is_file())
        self.assertEqual(list((self.suite/'plan_extension_revisions').iterdir()), [])
        self.assertEqual(self.configure()['report']['active_run_count'], 29)
        self.assertFalse((self.suite/'plan_extension.pending.json').exists())

    def test_policy_revision_disk_error_after_extension_is_recoverable(self):
        self.legacy()
        self.settings['seeds'] = [42, 123, 2026]
        prior = self.configure()['policy']
        self.settings['seeds'] = [7, 13, 42, 44, 46]
        original_replace = extension.os.replace
        def interrupted_revision(source, destination):
            if Path(destination).parent.name == 'execution_policy_revisions':
                raise OSError('test disk error before policy revision publication')
            original_replace(source, destination)
        with patch.object(extension.os, 'replace', side_effect=interrupted_revision):
            with self.assertRaisesRegex(OSError, 'before policy revision'):
                self.configure()
        self.assertTrue((self.suite/'plan_extension.json').is_file())
        self.assertEqual(list((self.suite/'execution_policy_revisions').iterdir()), [])
        self.assertEqual(json.loads((self.suite/'execution_policy.json').read_text(encoding='utf8')), prior)
        self.assertEqual(self.configure()['report']['active_run_count'], 29)

    def test_successive_extensions_keep_policy_ancestry_and_are_idempotent(self):
        self.legacy()
        self.settings['seeds'] = [7, 13, 42]
        first = self.configure()
        old_extension = first['plan']['plan_extension_sha256']
        old_policy = first['policy']
        self.settings['seeds'] = [7, 13, 42, 44, 46]
        second = self.configure()
        self.assertIn(old_extension, second['plan']['plan_extension_ancestors'])
        prior_policy = self.suite/'execution_policy_revisions'/f'{old_policy["definition_sha256"]}.json'
        self.assertEqual(json.loads(prior_policy.read_text(encoding='utf8')), old_policy)
        before = {name: (self.suite/name).read_bytes()
                  for name in ('plan.json', 'plan_extension.json', 'execution_policy.json')}
        self.configure()
        self.assertEqual({name: (self.suite/name).read_bytes() for name in before}, before)
        history = self.suite/'plan_extension_revisions'/f'{old_extension}.json'
        damaged = json.loads(history.read_text(encoding='utf8')); damaged['runs'].pop()
        history.write_text(json.dumps(damaged), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'seal or base-plan binding'):
            load_plan(self.suite)

    def test_unowned_configuration_collision_never_overwrites(self):
        _, original, configs = self.legacy()
        collision = self.suite/'configs/full__seed_7.yaml'
        collision.write_text('unrelated user configuration\n', encoding='utf8')
        with self.assertRaisesRegex(FileExistsError, 'without an owned append intent'):
            self.configure()
        self.assertEqual(collision.read_text(encoding='utf8'), 'unrelated user configuration\n')
        self.assertFalse((self.suite/'plan_extension.pending.json').exists())
        self.assert_original_unchanged(original, configs)

    def test_foreign_execution_ledger_blocks_extension_before_any_mutation(self):
        _, original, configs = self.legacy()
        ledger = self.suite/'execution.json'
        ledger.write_text(json.dumps({'definition_sha256': 'f'*64, 'runs': {}}), encoding='utf8')
        old_bytes = ledger.read_bytes()
        with self.assertRaisesRegex(ValueError, 'ledger belongs to a different'):
            self.configure()
        self.assertEqual(ledger.read_bytes(), old_bytes)
        self.assertFalse((self.suite/'plan_extension.pending.json').exists())
        self.assert_original_unchanged(original, configs)

    def test_added_configuration_or_extension_tampering_is_rejected(self):
        self.legacy(); result = self.configure()
        path = self.suite/'configs/full__seed_7.yaml'
        original = path.read_bytes(); path.write_bytes(original+b'\n')
        with self.assertRaisesRegex(ValueError, 'Generated configuration changed'):
            load_plan(self.suite)
        path.write_bytes(original)
        policy = copy.deepcopy(result['policy']); policy['plan_extension_sha256'] = 'f'*64
        from bmrga.experiments.policy import _definition
        policy['definition_sha256'] = _definition(policy)
        (self.suite/'execution_policy.json').write_text(json.dumps(policy), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'different plan extension'):
            load_execution_policy(self.suite, result['plan'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
