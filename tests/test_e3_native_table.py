"""Checks for pairing, nullable groups and sealed native E3 table inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diverge.records import ROOT, file_hash, sealed, write_immutable
from tools import e3_native_table as table


def quartet(seed, group, scores, samples, errors):
    return [{'dataset': 'mirage_news', 'rank_group': group, 'seed': str(seed), 'arm': arm,
             'samples': str(samples), 'base_wrong': str(errors) if samples else '',
             'macro_f1': '' if score is None else str(score)} for arm, score in zip(table.ARMS, scores, strict=True)]


class NativeTableTests(unittest.TestCase):
    def test_report_uses_paired_deltas_with_sample_sd(self):
        units = [{'dataset': 'mirage_news', 'seed': seed} for seed in (7, 13)]
        scores = quartet(7, 'G1', [.7, .82, .84, .9], 2, 1) + quartet(13, 'G1', [.7, .83, .82, .78], 2, 1)
        scores += [row for seed in (7, 13) for row in quartet(seed, 'G2', [None]*4, 0, 0)]
        present, absent = table.paired_table(scores, units)
        self.assertAlmostEqual(present['delta_mean_pp'], 1.)
        self.assertAlmostEqual(present['delta_sd_pp'], 7.0710678119)
        self.assertEqual((present['paired_seeds'], present['seed_sample_cases'], present['base_errors']), (2, 4, 2))
        self.assertEqual(absent['paired_seeds'], 0)
        self.assertIsNone(absent['delta_mean_pp'])
        text = table.markdown_table([present, absent], 'clean_audit')
        self.assertIn('+1,00 ± 7,07', text)
        self.assertIn('Rank > 1 | — | — | — | — | — |', text)

    def test_missing_and_inconsistent_arms_are_rejected(self):
        units = [{'dataset': 'mirage_news', 'seed': 7}]
        scores = quartet(7, 'G1', [.7, .82, .84, .9], 2, 1) + quartet(7, 'G2', [None]*4, 0, 0)
        with self.assertRaisesRegex(ValueError, 'Missing native readout'):
            table.paired_table(scores[1:], units)
        scores[0]['base_wrong'] = '0'
        with self.assertRaisesRegex(ValueError, 'differ in coverage'):
            table.paired_table(scores, units)

    def test_clean_audit_requires_the_sealed_source_csv(self):
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            reg = sealed({'kind': 'rank_conditioned_efficacy'})
            request = sealed({'registration_sha256': reg['sha256'], 'test_fitting': False})
            write_immutable(root/'evaluation_request.json', request)
            folder = root/'paper_clean_audit'
            folder.mkdir()
            path = folder/'native_by_seed.csv'
            path.write_bytes(b'dataset,seed\nmirage_news,7\n')
            proof = sealed({'clean_registration_sha256': reg['sha256'], 'clean_request_sha256': request['sha256'],
                            'panel': 'clean_validation_audit', 'test_inference_dispatched': False,
                            'files': {path.name: file_hash(path)}})
            write_immutable(folder/'manifest.json', proof)
            self.assertEqual(table.source_table(root, 'clean_audit', reg), (path, path.read_bytes(), file_hash(path), proof['sha256']))
            with self.assertRaises(FileNotFoundError):
                table.source_table(root, 'clean_test', reg)
            path.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'aggregate changed'):
                table.source_table(root, 'clean_audit', reg)
