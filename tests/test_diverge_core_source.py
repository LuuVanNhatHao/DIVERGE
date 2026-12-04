"""Actual pinned scoped import/config dispatch; zero epochs and zero samples."""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]

from diverge_core.registry import load_settings, register
from diverge_core.source import prepare_source, invoke, run_logged
from diverge_core.common import read_sealed, file_hash
from bmrga.engine.checkpoint import source_identity


class CoreSourceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.core-source-', dir=ROOT / 'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.settings, self.reference = load_settings('config/diverge_core_validation.yaml')
        self.settings.update(output_dir=str(self.root / 'cohort'), report_dir=str(self.root / 'reports'),
                             historical_root=str(self.root / 'old'))
        self.settings['source']['cache_dir'] = str(self.root / 'source')
        self.reference['logging']['tqdm'] = False

    def test_P05_actual_pinned_imports_and_exact_35_configurations(self):
        before = source_identity()
        with contextlib.redirect_stdout(io.StringIO()):
            plan = register(self.settings, self.reference)
            result = invoke(self.settings, self.reference, 'describe',
                            runs=plan['runs'], protocol_sha256=plan['protocol_sha256'])
        self.assertEqual(result['source_sha256'], self.settings['source']['expected_sha256'])
        self.assertEqual(result['training_dispatched'], 0)
        self.assertEqual(len(result['configurations']), 35)
        self.assertEqual({row['run_id'] for row in result['configurations']}, {row['run_id'] for row in plan['runs']})
        receipt = read_sealed(Path(result['execution_receipt']))
        self.assertEqual(receipt['status'], 'complete')
        self.assertTrue(Path(result['import_root']).is_relative_to(Path(receipt['source']['snapshot'])))
        self.assertFalse((self.root / 'cohort/runs').exists())
        self.assertEqual(source_identity(), before)

    def test_P05_missing_commit_and_changed_cache_fail_without_training(self):
        broken = copy.deepcopy(self.settings)
        broken['source']['source_revision'] = '0' * 40
        with self.assertRaisesRegex(RuntimeError, 'local Git'):
            prepare_source(broken, self.reference)
        with contextlib.redirect_stdout(io.StringIO()):
            register(self.settings, self.reference)
            source = prepare_source(self.settings, self.reference)
        path = Path(source['snapshot']) / 'src/bmrga/models/discriminative.py'
        path.write_bytes(path.read_bytes() + b'\n# private tampering test\n')
        with self.assertRaisesRegex(ValueError, 'source bytes changed'):
            prepare_source(self.settings, self.reference)

    def test_P22_worker_authorization_cannot_accept_a_synthetic_or_unsealed_job(self):
        from diverge_core.worker import _authorization
        with self.assertRaises(FileNotFoundError):
            _authorization({'cohort_root': str(self.root)}, {'project': {'evidence_status': 'synthetic_test'}})

    def test_P22_changed_storage_policy_requires_fresh_preflight_authorization(self):
        from diverge_core.worker import _authorization
        from diverge_core.common import orchestration_identity, sealed, write_json
        from diverge_core.evidence import select_origins
        from diverge_core.registry import configuration
        with contextlib.redirect_stdout(io.StringIO()):
            plan = register(self.settings, self.reference)
            selection = select_origins(self.settings, self.reference, plan, {})
        root = Path(self.settings['output_dir'])
        write_json(root / 'evidence_origins.json', selection)
        # A stale authorization at an isolated test boundary; no numerical job
        # is launched, and no predictions or production result are fabricated.
        write_json(root / 'preflight.json', sealed({'status': 'PRODUCTION_PREFLIGHT_PASSED',
            'cohort_sha256': plan['sha256'], 'selection_sha256': selection['sha256'],
            'orchestration_identity': orchestration_identity(), 'storage_policy_sha256': '0' * 64}))
        cfg = configuration(self.settings, self.reference, 'full', 7, plan['protocol_sha256'])
        with self.assertRaisesRegex(ValueError, 'preflight authorization'):
            _authorization({'cohort_root': str(root), 'settings': self.settings,
                            'numerical_source_sha256': self.settings['source']['expected_sha256']}, cfg)

    def test_P23_console_tee_preserves_both_streams_and_failure_return_code(self):
        log = self.root / 'console.log';captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            code = run_logged([sys.executable, '-B', '-c',
                "import sys; print('test-only stdout',flush=True); print('test-only stderr',file=sys.stderr,flush=True); sys.exit(7)"],
                log, 'Synthetic logging test, no model or dataset')
        self.assertEqual(code, 7)
        for value in ('test-only stdout', 'test-only stderr'):
            self.assertIn(value, log.read_text(encoding='utf8'))
            self.assertIn(value, captured.getvalue())

    def test_P09_after_run_retirement_uses_real_verifier_without_global_weight_rescan(self):
        from test_diverge_retention import DivergeRetentionTests
        from diverge_core.worker import _retire
        from diverge_core.common import sealed, write_json
        from bmrga.utils.io import dump_yaml
        from bmrga.experiments.diverge_retention import CheckpointRetirement
        fixture = DivergeRetentionTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        for variant in ('full', 'static', 'direct_logit'):
            fixture.complete(variant)
        root = fixture.root
        plan = sealed({'runs': fixture.items})
        write_json(root / 'core_plan.json', plan)
        for item in fixture.items:
            run = root / 'runs' / item['run_id']
            write_json(run / 'core_verification.json', sealed({'cohort_sha256': plan['sha256'],
                'completion_receipt_sha256': file_hash(run / 'result_completion.yaml'),
                'evidence_status': 'synthetic_test'}))
        # Keep the real validator's complete catalog, then let the production
        # scoped worker select the three fixture arms. Disabling execute alone
        # does not relax the required twelve-table registry.
        from bmrga.utils.config import read_config
        catalog = read_config('config/diverge_mirage_news.yaml')
        suite = catalog['experiments']['diverge']
        suite.update(output_dir=str(root), seeds=[42], pilot_seed=42,
                     multiseed_variants=['full', 'static', 'direct_logit'])
        suite['retention']['keep_best_variants'] = ['full', 'static', 'direct_logit']
        dump_yaml(root / 'catalog.yaml', catalog)
        payload = {'cohort_root': str(root), 'catalog_path': str(root / 'catalog.yaml'),
                   'settings': {'variants': ['full', 'static', 'direct_logit'],
                                'storage': {'keep_best_variants': ['full', 'static', 'direct_logit']}},
                   'numerical_source_sha256': fixture.source, 'retention_action': 'after_run'}
        cfg = fixture.configs['static__seed_42']
        with patch('diverge_core.worker._authorization'), \
             patch.object(CheckpointRetirement, 'sweep', side_effect=AssertionError('No global sweep after each run')), \
             contextlib.redirect_stdout(io.StringIO()):
            _retire(payload, cfg)
            self.assertTrue((root / 'runs/static__seed_42/best.pt').is_file())
            prior = (root / 'runs/static__seed_42/checkpoint_retention.json').read_bytes()
            suite['retention']['keep_best_variants'] = ['full']
            payload['settings']['storage']['keep_best_variants'] = ['full']
            dump_yaml(root / 'catalog.yaml', catalog)
            result = _retire(payload, cfg)
        self.assertGreater(result['reclaimed_bytes'], 0)
        self.assertFalse((root / 'runs/static__seed_42/last.pt').exists())
        self.assertFalse((root / 'runs/static__seed_42/best.pt').exists())
        self.assertTrue((root / 'runs/full__seed_42/best.pt').is_file())
        self.assertTrue((root / 'runs/direct_logit__seed_42/best.pt').is_file())
        receipt = (root / 'runs/static__seed_42/checkpoint_retention.json').read_bytes()
        self.assertNotEqual(receipt, prior)


if __name__ == '__main__':
    unittest.main()
