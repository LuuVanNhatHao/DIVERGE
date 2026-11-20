"""Execution-policy bookkeeping only: no datasets, weights or model training."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.policy import (
    apply_execution_policy, load_execution_policy, selected_run_ids, variant_seed_selection)


VARIANTS = ('full', 'text_only', 'image_only', 'concat_mlp', 'late_fusion',
            'cross_attention', 'static', 'independent', 'text_to_vision',
            'image_to_text', 'no_preservation', 'no_relation', 'conditional_gating')
SEEDS = [42, 123, 2026]


class ExecutionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='policy-unit-', dir=ROOT/'outputs')
        self.root = Path(self.temporary.name).resolve()
        if not self.root.is_relative_to((ROOT/'outputs').resolve()):
            raise AssertionError('Temporary policy test escaped outputs')
        self.addCleanup(self.temporary.cleanup)
        # Minimal plan metadata is sufficient here; production load_plan separately
        # verifies original plan/config bytes before invoking these policy helpers.
        self.plan = {'definition_sha256': 'a'*64,
                     'runs': [{'id': f'{name}__seed_{seed}', 'variant': name, 'seed': seed}
                              for name in VARIANTS for seed in SEEDS]}
        self.settings = {'seeds': list(SEEDS), 'single_seed': 42,
                         'multiseed_variants': ['full', 'static', 'independent', 'conditional_gating'],
                         'cleanup_checkpoints': True}

    def test_selective_allocation_has_twenty_one_paired_runs(self):
        before = copy.deepcopy(self.plan)
        allocation = variant_seed_selection(VARIANTS, **{
            key: self.settings[key] for key in ('seeds', 'single_seed', 'multiseed_variants')})
        self.assertEqual(sum(map(len, allocation.values())), 21)
        self.assertEqual(allocation['full'], SEEDS)
        self.assertEqual(allocation['independent'], SEEDS)
        self.assertEqual(allocation['concat_mlp'], [42])
        self.assertEqual(selected_run_ids(self.plan), [run['id'] for run in self.plan['runs']])
        policy = apply_execution_policy(self.root, self.plan, self.settings)
        self.assertEqual(len(selected_run_ids(self.plan, policy)), 21)
        self.assertNotIn('concat_mlp__seed_123', policy['active_ids'])
        self.assertEqual(self.plan, before)
        ids = selected_run_ids(self.plan, policy); ids.pop()
        self.assertEqual(len(policy['active_ids']), 21)

    def test_source_snapshot_survives_action_edit_and_removed_source(self):
        original = self.root/'controller.yaml'
        original.write_text('action: configure\ncomment: tài liệu\n', encoding='utf8')
        raw = original.read_bytes()
        first = apply_execution_policy(self.root, self.plan, self.settings, original)
        self.assertEqual(first['source_config']['sha256'], hashlib.sha256(raw).hexdigest())
        original.write_text('action: execute\n', encoding='utf8')
        second = apply_execution_policy(self.root, self.plan, self.settings, original)
        self.assertEqual(first, second)
        original.unlink()
        self.assertEqual(load_execution_policy(self.root, self.plan), first)

    def test_settings_change_preserves_immutable_prior_policy(self):
        original_plan = self.root/'plan.json'
        original_plan.write_text(json.dumps(self.plan), encoding='utf8')
        initial_bytes = original_plan.read_bytes()
        first = apply_execution_policy(self.root, self.plan, self.settings)
        modified = copy.deepcopy(self.settings); modified['cleanup_checkpoints'] = False
        second = apply_execution_policy(self.root, self.plan, modified)
        prior = self.root/'execution_policy_revisions'/f'{first["definition_sha256"]}.json'
        self.assertEqual(json.loads(prior.read_text(encoding='utf8')), first)
        self.assertNotEqual(first['definition_sha256'], second['definition_sha256'])
        self.assertEqual(load_execution_policy(self.root, self.plan), second)
        self.assertEqual(original_plan.read_bytes(), initial_bytes)

    def test_corrupted_revision_never_overwrites_current_policy(self):
        first = apply_execution_policy(self.root, self.plan, self.settings)
        revisions = self.root/'execution_policy_revisions'; revisions.mkdir()
        prior = revisions/f'{first["definition_sha256"]}.json'
        prior.write_text('{"foreign": true}', encoding='utf8')
        modified = copy.deepcopy(self.settings); modified['cleanup_checkpoints'] = False
        with self.assertRaisesRegex(ValueError, 'immutable policy revision'):
            apply_execution_policy(self.root, self.plan, modified)
        self.assertEqual(load_execution_policy(self.root, self.plan), first)
        self.assertEqual(prior.read_text(encoding='utf8'), '{"foreign": true}')

    def test_tampering_and_resealed_inconsistent_ids_are_rejected(self):
        first = apply_execution_policy(self.root, self.plan, self.settings)
        path = self.root/'execution_policy.json'
        damaged = copy.deepcopy(first); damaged['active_ids'].pop()
        path.write_text(json.dumps(damaged), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'definition changed'):
            load_execution_policy(self.root, self.plan)
        payload = {key: item for key, item in damaged.items() if key != 'definition_sha256'}
        damaged['definition_sha256'] = hashlib.sha256(json.dumps(
            payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()
        path.write_text(json.dumps(damaged), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'active IDs'):
            load_execution_policy(self.root, self.plan)

    def test_foreign_plan_and_missing_requested_seed_are_rejected(self):
        first = apply_execution_policy(self.root, self.plan, self.settings)
        foreign = copy.deepcopy(self.plan); foreign['definition_sha256'] = 'b'*64
        with self.assertRaisesRegex(ValueError, 'different plan'):
            load_execution_policy(self.root, foreign)
        modified = copy.deepcopy(self.settings); modified['seeds'].append(99)
        with self.assertRaisesRegex(ValueError, 'absent from the original plan'):
            apply_execution_policy(self.root, self.plan, modified)
        self.assertEqual(load_execution_policy(self.root, self.plan), first)

    def test_invalid_seed_and_variant_choices_do_not_publish_policy(self):
        changes = [('seeds', []), ('seeds', [42, 42]), ('seeds', [True]),
                   ('seeds', [-1]), ('seeds', [2**32]), ('single_seed', True),
                   ('single_seed', 99), ('multiseed_variants', ['static']),
                   ('multiseed_variants', ['full', 'foreign']),
                   ('multiseed_variants', ['full', 'full']), ('cleanup_checkpoints', 1)]
        for key, value in changes:
            settings = copy.deepcopy(self.settings); settings[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                apply_execution_policy(self.root, self.plan, settings)
        self.assertFalse((self.root/'execution_policy.json').exists())

    def test_changed_snapshot_and_nonregular_policy_are_rejected(self):
        source = self.root/'controller.yaml'; source.write_text('action: configure\n', encoding='utf8')
        first = apply_execution_policy(self.root, self.plan, self.settings, source)
        first['source_config']['snapshot_utf8'] = 'foreign snapshot'
        payload = {key: item for key, item in first.items() if key != 'definition_sha256'}
        first['definition_sha256'] = hashlib.sha256(json.dumps(
            payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()
        path = self.root/'execution_policy.json'; path.write_text(json.dumps(first), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'snapshot/checksum'):
            load_execution_policy(self.root, self.plan)
        path.unlink(); path.mkdir()
        with self.assertRaisesRegex(ValueError, 'regular JSON file'):
            load_execution_policy(self.root, self.plan)


if __name__ == '__main__':
    unittest.main(verbosity=2)
