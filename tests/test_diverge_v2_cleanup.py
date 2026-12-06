"""Disposable-input cleanup checks: two fake Mirage rows, zero optimizer steps."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import diverge_v2_cleanup as cleanup
from tools.diverge_core.common import file_hash, read_yaml, write_json


class CleanupTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / 'outputs/phase_b_local_tmp'; scratch.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='cleanup_unit_', dir=scratch)
        self.addCleanup(temporary.cleanup); self.root = Path(temporary.name).resolve()
        self.job = copy.deepcopy(read_yaml(ROOT / 'config/diverge_v2_cleanup_mirage_news.yaml'))
        self.job['model_config'] = 'config/model.yaml'
        (self.root / 'config').mkdir()
        (self.root / 'config/model.yaml').write_text('reference_config: config/base.yaml\nprotocol_id: unit\noutput_root: outputs/experiments/mirage_news/diverge_v2\n', encoding='utf8')
        (self.root / 'config/base.yaml').write_text('data:\n  dataset: mirage_news\n  root: data/Mirage-news\n  prepared_dir: data/Mirage-news/prepared\n  required_splits: [train]\n', encoding='utf8')
        prepared = self.root / 'data/Mirage-news/prepared'; prepared.mkdir(parents=True)
        rows = []
        for index in range(2):
            image = prepared / f'image_{index}.jpg'; image.write_bytes(b'UNIT_IMAGE_' + bytes([index]))
            rows.append({'image_path': str(image), 'label': index, 'text': 'UNIT FIXTURE'})
        self.manifest = prepared / 'train.jsonl'
        self.manifest.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf8')
        raw = self.root / 'data/Mirage-news/raw.bin'; raw.write_bytes(b'UNIT_RAW_MIRAGE')
        health = self.root / 'data/MM-Health'; health.mkdir(); (health / 'raw.bin').write_bytes(b'UNIT_RAW_HEALTH')
        with zipfile.ZipFile(self.root / 'data.zip', 'w') as archive:
            archive.write(raw, 'data/Mirage-news/raw.bin')
            archive.write(health / 'raw.bin', 'data/MM-Health/raw.bin')
        for name in ('outputs/pretrained_cache/unit.bin',
                     'outputs/experiments/mirage_news/diverge_v2/unit/development/completion.json',
                     'outputs/experiments/mm_health/unit/completion.json'):
            path = self.root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'UNIT_PROTECTED')

    def accepted(self):
        return {**self.job, 'action': 'apply', 'accept': True, 'remote_verification': True}

    def protected(self):
        return {str(path.relative_to(self.root)): file_hash(path) for folder in
                ('data/Mirage-news', 'outputs/pretrained_cache', 'outputs/experiments')
                for path in (self.root / folder).rglob('*') if path.is_file() and path.name != '.writer.lock'}

    def test_plan_is_read_only_and_apply_preserves_every_protected_file(self):
        before = self.protected(); plan = cleanup.save_plan(self.root, self.job)
        self.assertFalse(plan['deletes_files']); self.assertEqual(plan['actual_freed_bytes'], 0)
        self.assertTrue((self.root / 'data.zip').exists()); self.assertTrue((self.root / 'data/MM-Health').exists())
        result = cleanup.apply_cleanup(self.root, self.accepted())
        self.assertEqual(result['status'], 'completed'); self.assertEqual(result['removed_paths'], list(cleanup.ALLOWED))
        self.assertEqual(result['checks']['retained_archive_files_verified'], 1)
        self.assertEqual(sum(result['checks']['manifest_image_counts'].values()), 2)
        self.assertFalse(result['checks']['labels_used']); self.assertFalse(result['REMOTE_EXPERIMENT_VERIFIED'])
        self.assertEqual(self.protected(), before)

    def test_acceptance_is_explicit_and_scope_cannot_expand_to_outputs_or_other_paths(self):
        for change in ({'accept': False}, {'remote_verification': False}, {'accept': 'true'},
                       {'targets': ['outputs']}, {'targets': ['data.zip', 'data/../outputs']},
                       {'targets': ['data.zip', 'data/Mirage-news']}):
            with self.assertRaises(ValueError): cleanup.validate_job({**self.accepted(), **change})
        self.assertTrue((self.root / 'data.zip').exists())

    def test_no_plan_or_changed_target_cannot_be_deleted(self):
        with self.assertRaises(FileNotFoundError): cleanup.apply_cleanup(self.root, self.accepted())
        cleanup.save_plan(self.root, self.job)
        (self.root / 'data/MM-Health/new.bin').write_bytes(b'NEW')
        with self.assertRaisesRegex(ValueError, 'changed'): cleanup.apply_cleanup(self.root, self.accepted())
        self.assertTrue((self.root / 'data.zip').exists())

    def test_retained_raw_file_crc_failure_blocks_both_deletions(self):
        path = self.root / 'data/Mirage-news/raw.bin'
        path.write_bytes(b'X' * path.stat().st_size)
        cleanup.save_plan(self.root, self.job)
        with self.assertRaisesRegex(ValueError, 'CRC'): cleanup.apply_cleanup(self.root, self.accepted())
        self.assertTrue((self.root / 'data.zip').exists()); self.assertTrue((self.root / 'data/MM-Health/raw.bin').exists())

    def test_missing_or_wrong_dataset_image_blocks_both_deletions(self):
        rows = [json.loads(line) for line in self.manifest.read_text(encoding='utf8').splitlines()]
        rows[0]['image_path'] = str(self.root / 'data/MM-Health/raw.bin')
        self.manifest.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf8')
        cleanup.save_plan(self.root, self.job)
        with self.assertRaisesRegex(ValueError, 'outside retained Mirage'): cleanup.apply_cleanup(self.root, self.accepted())
        self.assertTrue((self.root / 'data.zip').exists())

    def test_model_or_evidence_inside_health_is_never_deleted(self):
        for name in ('best.pt', 'completion.json'):
            path = self.root / 'data/MM-Health' / name; path.write_bytes(b'UNIT')
            with self.assertRaisesRegex(ValueError, 'experimental evidence'): cleanup.save_plan(self.root, self.job)
            path.unlink()
        self.assertTrue((self.root / 'data.zip').exists())

    def test_changed_config_or_manifest_requires_a_new_plan(self):
        cleanup.save_plan(self.root, self.job)
        with self.manifest.open('a', encoding='utf8') as stream: stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'changed'): cleanup.apply_cleanup(self.root, self.accepted())
        self.assertTrue((self.root / 'data.zip').exists())

    def test_replanned_already_absent_targets_are_a_safe_noop(self):
        cleanup.save_plan(self.root, self.job); cleanup.apply_cleanup(self.root, self.accepted())
        cleanup.save_plan(self.root, self.job)
        result = cleanup.apply_cleanup(self.root, self.accepted())
        self.assertEqual(result['removed_paths'], []); self.assertEqual(result['status'], 'completed')
        self.assertEqual(cleanup.apply_cleanup(self.root, self.accepted()), result)

    def test_main_blocks_local_application_before_reading_real_data(self):
        with patch.object(cleanup.sys, 'platform', 'win32'), patch.object(cleanup, 'apply_cleanup', side_effect=AssertionError('No real apply')):
            path = self.root / 'apply.yaml'
            import yaml
            path.write_text(yaml.safe_dump(self.accepted()), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'Vast.ai/Linux'): cleanup.main([str(path)])

    def test_special_mount_and_link_targets_are_rejected(self):
        with patch.object(cleanup.os.path, 'ismount', return_value=True):
            with self.assertRaisesRegex(ValueError, 'mounted/special'): cleanup.save_plan(self.root, self.job)
        with patch.object(cleanup, 'regular_path', side_effect=ValueError('Symlink/junction artifact is not allowed')):
            with self.assertRaisesRegex(ValueError, 'Symlink'): cleanup.snapshot(self.root, 'data/MM-Health')


if __name__ == '__main__': unittest.main()
