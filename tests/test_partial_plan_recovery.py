"""Tiny metadata-only plan recovery; no tensors, data scans or training."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.controller import configure_experiments
from bmrga.experiments.suite import create_plan, load_plan


class PartialPlanRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='.partial-plan-', dir=ROOT/'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)/'main'
        self.variants = {'full': {}, 'cross_attention': {'model.fusion_mode': 'cross_attention'}}
        self.arguments = {'preset': 'custom', 'seeds': [42], 'custom_variants': self.variants}

    def test_controller_completes_matching_partial_configs_and_is_idempotent(self):
        plan = create_plan('config/archive/mirage_news_alignment.yaml', self.root, **self.arguments)
        existing = self.root/plan['runs'][0]['config']
        original = (existing.read_bytes(), existing.stat().st_mtime_ns)
        (self.root/'plan.json').unlink()
        (self.root/plan['runs'][1]['config']).unlink()
        settings = {'action': 'configure', 'base_config': 'config/archive/mirage_news_alignment.yaml',
            'suite_dir': str(self.root), 'preset': 'custom', 'seeds': [42],
            'single_seed': 42, 'multiseed_variants': list(self.variants),
            'cleanup_checkpoints': False, 'continue_on_error': False,
            'restart_incomplete_after_code_update': False, 'variants': self.variants}
        configured = configure_experiments('config/archive/mirage_news_alignment.yaml', settings_override=settings)
        self.assertEqual(len(configured['plan']['runs']), 2)
        self.assertEqual((existing.read_bytes(), existing.stat().st_mtime_ns), original)
        self.assertEqual(load_plan(self.root)[1], configured['plan'])
        saved = (self.root/'plan.json').read_bytes()
        configure_experiments('config/archive/mirage_news_alignment.yaml', settings_override=settings)
        self.assertEqual((self.root/'plan.json').read_bytes(), saved)
        self.assertFalse((self.root/'runs').exists())

    def test_empty_recovery_and_refusal_preserve_existing_artifacts(self):
        self.root.mkdir()
        create_plan('config/archive/mirage_news_alignment.yaml', self.root, recover_incomplete=True, **self.arguments)
        with self.assertRaises(FileExistsError):
            create_plan('config/archive/mirage_news_alignment.yaml', self.root, **self.arguments)
        (self.root/'plan.json').unlink()
        generated = self.root/'configs'/'full__seed_42.yaml'
        original = generated.read_bytes()
        cases = ('runs', 'checkpoint', 'foreign_config', 'changed_config', 'lock')
        for case in cases:
            with self.subTest(case=case):
                if case == 'runs':
                    artifact = self.root/'runs'; artifact.mkdir()
                elif case == 'checkpoint':
                    artifact = self.root/'last.pt'; artifact.write_bytes(b'preserve checkpoint bytes')
                elif case == 'foreign_config':
                    artifact = self.root/'configs'/'foreign.yaml'; artifact.write_bytes(b'preserve foreign file')
                elif case == 'changed_config':
                    artifact = generated; artifact.write_bytes(original+b'# changed\n')
                else:
                    artifact = self.root.parent/f'.{self.root.name}.plan.lock'
                    artifact.write_bytes(b'active owner fixture')
                before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
                lock_bytes = artifact.read_bytes() if case == 'lock' else None
                with self.assertRaises(FileExistsError):
                    create_plan('config/archive/mirage_news_alignment.yaml', self.root, recover_incomplete=True, **self.arguments)
                self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
                self.assertFalse((self.root/'plan.json').exists())
                if case == 'changed_config': generated.write_bytes(original)
                elif case == 'runs': artifact.rmdir()
                else:
                    if case == 'lock': self.assertEqual(artifact.read_bytes(), lock_bytes)
                    artifact.unlink()

    def test_invalid_later_variant_does_not_create_a_partial_suite(self):
        invalid = {'full': {}, 'invalid_attention': {'model.fusion_mode': 'cross_attention',
                                                   'model.cross_attention_heads': 3}}
        with self.assertRaisesRegex(ValueError, 'divisible'):
            create_plan('config/archive/mirage_news_alignment.yaml', self.root, preset='custom',
                        seeds=[42], custom_variants=invalid)
        self.assertFalse(self.root.exists())
        self.assertFalse((self.root.parent/f'.{self.root.name}.plan.lock').exists())


if __name__ == '__main__': unittest.main()
