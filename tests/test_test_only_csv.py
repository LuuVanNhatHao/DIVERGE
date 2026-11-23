"""Test-only CSV reporting across fresh and immutable legacy suite configs."""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_BASE = 'config/archive/mirage_news_symmetric.yaml'
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.controller import configure_experiments
from bmrga.experiments.policy import apply_execution_policy
from bmrga.experiments.suite import create_plan, execute_plan, load_plan, summarize_plan
from bmrga.utils.config import read_config
from test_selective_retention_integration import complete_fixture, fixture_verify


class TestOnlyCsvTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.test-only-csv-', dir=ROOT/'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.suite = self.root/'suite'
        self.control = self.root/'experiments.yaml'
        self.settings = yaml.safe_load((ROOT/'config/mirage_experiments.yaml').read_text(encoding='utf8'))
        self.settings.update(action='configure', suite_dir=str(self.suite), seeds=[42])

    def configure(self):
        self.control.write_text(yaml.safe_dump(self.settings), encoding='utf8')
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return configure_experiments(self.control, verify_function=fixture_verify)

    def execute(self, identity, run_function=complete_fixture):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return execute_plan(self.suite, only=[identity], run_function=run_function,
                                verify_function=fixture_verify)

    def legacy(self):
        cfg = read_config(HISTORICAL_BASE)
        cfg['logging']['save_history_csv'] = True
        base = self.root/'legacy-base.yaml'
        base.write_text(yaml.safe_dump(cfg), encoding='utf8')
        return create_plan(base, self.suite, seeds=[42])

    def test_production_configs_disable_history_csv(self):
        for path in (ROOT/'config').glob('*.yaml'):
            cfg = yaml.safe_load(path.read_text(encoding='utf8'))
            if 'logging' in cfg:
                self.assertIs(cfg['logging']['save_history_csv'], False, path.name)

    def test_fresh_execution_retains_test_csvs_without_training_csv(self):
        result = self.configure()
        self.assertIs(result['policy']['settings']['save_history_csv'], False)
        self.execute('full__seed_42')
        run = self.suite/'runs/full__seed_42'
        self.assertFalse((run/'train_history.csv').exists())
        self.assertFalse((run/'best.pt').exists())
        receipt = json.loads((run/'checkpoint_retention.json').read_text(encoding='utf8'))
        self.assertNotIn('train_history.csv', receipt['retained_files'])
        with (self.suite/'summary.csv').open(encoding='utf8', newline='') as handle:
            reader = csv.DictReader(handle); rows = list(reader)
            self.assertNotIn('train_loss', reader.fieldnames)
            self.assertEqual([row['split'] for row in rows], read_config(HISTORICAL_BASE)['data']['test_splits'])

    def test_legacy_results_unchanged_future_runs_use_declared_override(self):
        self.legacy()
        # Archive one historical run with its original CSV/config/receipt.
        self.settings['base_config'] = str(self.root/'legacy-base.yaml')
        self.configure(); self.execute('full__seed_42')
        old = self.suite/'runs/full__seed_42'
        preserved = {path: path.read_bytes() for path in
            [self.suite/'plan.json', *list((self.suite/'configs').glob('*.yaml')),
             old/'train_history.csv', old/'checkpoint_retention.json', old/'evaluation/evaluation_config.yaml']}
        self.settings['base_config'] = HISTORICAL_BASE
        configured = self.configure()
        self.assertIs(configured['policy']['settings']['save_history_csv'], False)
        self.execute('static__seed_42')
        new = self.suite/'runs/static__seed_42'
        self.assertFalse((new/'train_history.csv').exists())
        saved = yaml.safe_load((new/'evaluation/evaluation_config.yaml').read_text(encoding='utf8'))
        self.assertIs(saved['logging']['save_history_csv'], False)
        self.execute('static__seed_42', lambda cfg: self.fail('Archived new run must not train again'))
        self.execute('full__seed_42', lambda cfg: self.fail('Historical run must not train again'))
        for path, encoded in preserved.items():
            self.assertEqual(path.read_bytes(), encoded, str(path))

    def test_other_base_configuration_changes_are_still_rejected(self):
        self.legacy()
        cfg = read_config(HISTORICAL_BASE); cfg['training']['learning_rate'] *= 2
        path = self.root/'altered-base.yaml'; path.write_text(yaml.safe_dump(cfg), encoding='utf8')
        self.settings['base_config'] = str(path)
        with self.assertRaisesRegex(ValueError, 'scientific base configuration differs'):
            self.configure()
        self.assertFalse((self.suite/'execution_policy.json').exists())

    def test_undeclared_effective_reporting_change_is_rejected(self):
        plan = self.legacy(); cfg = read_config(str(self.suite/plan['runs'][0]['config']))
        cfg['logging']['save_history_csv'] = False
        complete_fixture(cfg)
        with self.assertRaisesRegex(ValueError, 'configuration differs from plan'):
            summarize_plan(self.suite)

    def test_override_does_not_allow_unrelated_evaluation_config_changes(self):
        self.legacy(); self.configure(); self.execute('static__seed_42')
        path = self.suite/'runs/static__seed_42/evaluation/evaluation_config.yaml'
        saved = yaml.safe_load(path.read_text(encoding='utf8')); saved['logging']['log_every_steps'] += 1
        path.write_text(yaml.safe_dump(saved), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'configuration differs from plan'):
            summarize_plan(self.suite)

    def test_policy_rejects_non_boolean_reporting_override(self):
        result = self.configure(); settings = copy.deepcopy(result['policy']['settings'])
        settings['save_history_csv'] = 'false'
        with self.assertRaisesRegex(ValueError, 'save_history_csv must be a boolean'):
            apply_execution_policy(self.suite, result['plan'], settings)


if __name__ == '__main__':
    unittest.main(verbosity=2)
