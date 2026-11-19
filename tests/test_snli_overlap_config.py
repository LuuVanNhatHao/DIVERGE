"""Explicit SNLI image exceptions cannot widen into unrestricted leakage."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bmrga.utils.config import read_config, validate_data_paths, validate_snli_image_overlaps


class SNLIOverlapConfigTests(unittest.TestCase):
    def test_current_release_exception_is_explicit_and_keeps_strict_pair_checks(self):
        cfg = read_config('config/snli_ve.yaml')
        self.assertEqual(cfg['data']['snli_format'], 'parquet')
        self.assertTrue(cfg['data']['reject_cross_split_duplicates'])
        self.assertTrue(cfg['data']['reject_cross_split_source_ids'])
        self.assertEqual(len(cfg['data']['allowed_image_content_overlaps']), 1)
        validate_data_paths(cfg)
        validate_snli_image_overlaps(read_config('config/snli_ve_jsonl.yaml')['data'])

    def test_malformed_or_broad_exceptions_fail_before_data_writes(self):
        original = read_config('config/snli_ve.yaml')
        entry = original['data']['allowed_image_content_overlaps'][0]
        cases = [None, {}, [None], [{**entry, 'extra': True}],
                 [{**entry, 'splits': ['test', 'train']}],
                 [{**entry, 'splits': ['train', 'train']}],
                 [{**entry, 'splits': ['train', 'unknown']}],
                 [{**entry, 'image_ids': {'train': '2851198725'}}],
                 [{**entry, 'image_ids': {'train': '1', 'test': '1'}}],
                 [{**entry, 'image_ids': {'train': '../1', 'test': '2'}}],
                 [{**entry, 'source_image_sha256': '*'}],
                 [{**entry, 'processed_image_sha256': 'A' * 64}], [entry, entry]]
        for value in cases:
            cfg = copy.deepcopy(original)
            cfg['data']['allowed_image_content_overlaps'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_data_paths(cfg)

    def test_jsonl_cannot_claim_unavailable_encoded_source_hash_verification(self):
        cfg = read_config('config/snli_ve_jsonl.yaml')
        cfg['data']['allowed_image_content_overlaps'] = read_config('config/snli_ve.yaml')['data']['allowed_image_content_overlaps']
        with self.assertRaisesRegex(ValueError, 'Parquet source image hashes'):
            validate_data_paths(cfg)


if __name__ == '__main__':
    unittest.main(verbosity=2)
