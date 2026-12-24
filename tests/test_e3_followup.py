"""Small fixtures for rank coverage, paired interactions and OOD scope."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diverge import panels, rank_validation
from diverge.artifacts import save_receipt, seed_directory
from diverge.records import ROOT, sealed, write_immutable, write_json
from tools import e3_followup as followup


LABELS = ['real', 'fake']
TEST_STATISTICS = {'alpha': .05, 'target_power': .8,
                   'primary_family': [f'{followup.MIRAGE}:{metric}:{contrast}' for metric in ('macro_f1', 'ECR')
                                      for contrast in ('G1', 'G2', 'G2_minus_G1')]}


def identity(seed):
    return {'dataset': followup.MIRAGE, 'seed': seed, 'threshold': .5}


def prediction(number, rank, target, base, full, rank1):
    row = {'rank_group': rank, 'role': followup.AUDIT, 'view': 'clean', 'id': str(number),
           'group_id': str(number), 'target': target, 'input_sha256': str(number),
           'base_prob_1': base, 'base_logit_0': 0., 'base_logit_1': base}
    for name, probability in (('native_base', base), ('native_affine', base), ('native_full', full),
                              ('native_rank1', rank1), ('matched_rank1_full', full),
                              ('matched_rank1_rank1', rank1)):
        for metric, value in (('prob_1', probability), ('logit_0', 0.), ('logit_1', probability),
                              ('centered_logit_delta_l2', 0.2 + 0.1*(number % 2))):
            row[f'{name}_{metric}'] = value
    return row


class FollowupTests(unittest.TestCase):
    def test_coverage_keeps_rank_zero_and_native_interaction_pairs_within_seed(self):
        results = followup.Results({'seeds': [7, 13], 'statistics': {'primary_family': []}})
        results.add([
            prediction(0, 'G0', 0, .2, .2, .2),
            prediction(1, 'G1', 0, .8, .2, .8),
            prediction(2, 'G1', 1, .8, .8, .8),
            prediction(3, 'G2', 0, .2, .2, .2),
        ], identity(7), LABELS, 'clean', followup.AUDIT, followup.AUDIT)
        results.add([
            prediction(0, 'G2', 0, .8, .2, .8),
            prediction(3, 'G2', 1, .8, .8, .8),
        ], identity(13), LABELS, 'clean', followup.AUDIT, followup.AUDIT)
        tables = results.tables()
        cover = {row['rank_group']: row for row in tables['coverage_summary']}
        self.assertEqual(cover['G0']['single_class_seed_cells'], 1)
        self.assertEqual(cover['G1']['empty_seed_cells'], 1)
        self.assertEqual(cover['G2']['nonempty_zero_base_error_cells'], 1)
        self.assertEqual(cover['G2']['base_wrong'], 1)
        self.assertAlmostEqual(cover['G2']['base_acc_pooled'], 2/3)
        mf1 = next(row for row in tables['e3a_native_by_seed']
                   if (row['seed'], row['rank_group'], row['arm']) == (7, 'G2', 'base'))
        self.assertAlmostEqual(mf1['macro_f1'], .5)
        effects = {row['metric']: row for row in tables['e3c_paired_summary']}
        self.assertEqual(effects['macro_f1']['seed_ids'], [7])
        self.assertAlmostEqual(effects['macro_f1']['mean_effect'], -2/3)
        self.assertIsNone(effects['macro_f1']['raw_p'])
        self.assertEqual(effects['ECR']['paired_seeds'], 0)

    def test_matched_interaction_retains_missing_seed_and_original_sign(self):
        rows = [
            prediction(1, 'G1', 0, .8, .2, .8),
            prediction(2, 'G1', 1, .8, .8, .8),
            prediction(3, 'G2', 0, .8, .8, .2),
            prediction(4, 'G2', 1, .8, .8, .8),
        ]
        settings = {'primary_preservation': .98, 'relative_tolerance': .1, 'absolute_floor': 1e-8,
                    'quantiles': [.1, .25, .5, .75, .9]}
        family = [f'{followup.MIRAGE}:{metric}:{contrast}' for metric in ('macro_f1', 'ECR')
                  for contrast in ('G1', 'G2', 'G2_minus_G1')]
        results = followup.Results({'seeds': [7, 13], 'dose': settings, 'statistics': {'primary_family': family}})
        points = {group: {'rank1': {'qualified': True, 'reason': 'fixture'}} for group in followup.POSITIVE_RANKS}
        audit = {(group, 'rank1'): True for group in followup.POSITIVE_RANKS}
        for seed, qualified in ((7, True), (13, False)):
            results.add(rows, identity(seed), LABELS, 'clean', followup.AUDIT, followup.AUDIT,
                        policy=points, audit_decisions=audit, fp64=qualified)
        matched = [row for row in results.interactions if row['method'] == 'matched_rank1'
                   and row['metric'] == 'ECR' and row['contrast'] == 'G2_minus_G1']
        self.assertEqual([row['effect'] for row in matched], [-2., None])
        summary = next(row for row in results.paired_summaries() if row['method'] == 'matched_rank1'
                       and row['metric'] == 'ECR' and row['contrast'] == 'G2_minus_G1')
        self.assertEqual(summary['paired_seeds'], 1)
        self.assertEqual(summary['status'], 'inconclusive')
        self.assertIsNone(summary['raw_p'])
        self.assertIsNone(summary['holm_p'])

    def test_ood_matching_requires_clean_matching_coverage_and_fp64(self):
        reg = {'seeds': [7]}
        results = followup.Results(reg)
        for group in followup.POSITIVE_RANKS:
            results.matching.append({**identity(7), 'panel': 'clean', 'rank_group': group, 'comparator': 'rank1',
                                     'qualified': True, 'fp64_qualified': True})
            results.coverage.extend({**identity(7), 'panel': 'clean', 'rank_group': group, 'role': role,
                                     'coverage_qualified': True} for role in (followup.FIT, followup.AUDIT))

        def eligible():
            return followup.matching_readiness(reg, results, (followup.MIRAGE,))['matched_ood_eligible']

        self.assertTrue(eligible())
        results.matching[-1]['fp64_qualified'] = False
        self.assertFalse(eligible())
        results.matching[-1].update(panel='stress', fp64_qualified=True)
        self.assertFalse(eligible())
        results.matching[-1]['panel'] = 'clean'
        results.coverage[-1]['coverage_qualified'] = False
        self.assertFalse(eligible())

    def test_native_approval_cannot_authorize_matching_or_open_without_review(self):
        reg = sealed({'test_splits': ['test2'], 'test_scope': 'retrospective'})
        report = {'report_sha256': 'development', 'matched_ood_eligible': False}
        request = followup.ood_request(reg, report)
        self.assertFalse(request['matched_rank1_authorized_scope'])
        self.assertEqual(followup.ood_policy({'points': {'G1': {'rank1': {}}}}, False)['points'], {})
        with TemporaryDirectory(dir=ROOT/'outputs') as folder, patch.object(followup, 'verify_export', return_value=report):
            root = Path(folder)
            write_immutable(root/'ood_request.json', request)
            with self.assertRaises(FileNotFoundError):
                followup.approved_request(root, reg)
            job = {'accept': True, 'request_sha256': request['sha256'], 'researcher': 'reviewer', 'rationale': 'scope'}
            _, consent = followup.approved_request(root, reg, job=job)
            self.assertEqual(followup.approved_request(root, reg), (request, consent))
            changed = sealed({**{key: value for key, value in request.items() if key != 'sha256'},
                              'matched_rank1_authorized_scope': True})
            write_json(root/'ood_request.json', changed)
            with self.assertRaisesRegex(ValueError, 'differs from the locked'):
                followup.approved_request(root, reg)

    def test_development_export_reuses_clean_and_stress_predictions(self):
        unit = {**identity(7), 'checkpoint_sha256': 'pr7'}
        point = {'qualified': False, 'reason': 'fixture'}
        points = {group: {'rank1': point, 'affine': point} for group in followup.POSITIVE_RANKS}
        checks = {'clean_unresolved': 0, 'stress_unresolved': 0, 'stress_critical': 0}
        rows = [prediction(1, 'G1', 0, .8, .2, .8), prediction(2, 'G2', 1, .8, .8, .8)]
        for row in rows:
            for arm in ('full', 'rank1', 'affine'):
                for comparator in ('rank1', 'affine'):
                    row[f'matched_{comparator}_{arm}_prob_1'] = None
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            clean_root, stress_root = root/'clean', root/'clean_stress'
            clean, stress = sealed({'kind': 'clean', 'test_splits': {followup.MIRAGE: ['test2']}}), sealed({'kind': 'stress'})
            stress_report = sealed({'test_access_authorized': False})
            clean_cell = seed_directory(clean_root, followup.MIRAGE, 7)/'selection'
            stress_cell = seed_directory(stress_root, followup.MIRAGE, 7)
            write_immutable(stress_root/'registration.json', stress)
            clean_lock = sealed({'points': points, 'audit': points})
            stress_lock = sealed({'points': points})
            write_immutable(clean_cell/'policy_lock.json', clean_lock)
            write_immutable(stress_cell/'policy_lock.json', stress_lock)
            write_immutable(stress_cell/'audit.json', sealed({'numerical': checks, 'policy_lock_sha256': stress_lock['sha256'],
                'matching': [{'rank_group': group, 'control': arm, 'audit_qualified': False}
                             for group in points for arm in points[group]]}))
            for folder, source, view in ((clean_cell, clean, 'clean'), (stress_cell, stress, 'stress')):
                for role in (followup.FIT, followup.AUDIT):
                    panels.write_predictions(folder/(role+'.parquet'), [{**row, 'role': role, 'view': view} for row in rows],
                                             identity={**identity(7), 'registration_sha256': source['sha256']})
            clean_proof = save_receipt(clean_cell, clean)
            save_receipt(stress_cell, stress, clean_selection_sha256=clean_proof['sha256'], checkpoint_sha256='pr7',
                         test_inference_dispatched=False)
            request = {'seed_locks': [{'selection_sha256': clean_proof['sha256']}]}
            reg = sealed({'test_splits': ['test2'], 'test_scope': 'retrospective', 'seeds': [7], 'units': [unit],
                'dose': {}, 'statistics': TEST_STATISTICS, 'stress_report_sha256': stress_report['sha256']})
            original = {'datasets': {followup.MIRAGE: {'reference_data_config': {'labels': LABELS}}}}
            path = root/'followup'
            ctx = (clean_root, clean, request, original)
            with patch.object(followup.development, 'verify_stress', return_value=stress_report):
                planned = followup.prepare(path, reg, ROOT/'config/study.yaml', ctx)
            self.assertFalse(planned['matched_rank1_in_scope'])
            self.assertEqual(followup.prepare(path, reg, ROOT/'config/study.yaml', ctx), planned)
            export = followup.verify_export(path, reg, 'development')
            self.assertFalse(export['test_inference_dispatched'])
            self.assertIn('development/coverage_summary.csv', export['files'])
            self.assertIn('development/manifest.json', export['files'])

    def test_approved_native_ood_exports_the_four_domains_and_resumes(self):
        unit = {**identity(7), 'checkpoint_sha256': 'pr7'}
        splits = [f'test{i}' for i in range(2, 6)]
        clean = sealed({'kind': 'clean'})
        reg = sealed({'seeds': [7], 'units': [unit], 'test_splits': splits, 'test_counts': dict.fromkeys(splits, 1),
                      'dose': {}, 'statistics': TEST_STATISTICS, 'test_scope': 'retrospective'})
        request = followup.ood_request(reg, {'report_sha256': 'development', 'matched_ood_eligible': False})
        consent = sealed({'request_sha256': request['sha256']})
        policy = sealed({**unit, 'test_used': False, 'points': {},
                         'audit': {group: {'rank1': {'qualified': False}} for group in followup.POSITIVE_RANKS}})
        original = {'datasets': {followup.MIRAGE: {'reference_data_config': {'labels': LABELS}}}}
        roles = {split: SimpleNamespace() for split in splits}
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            clean_root = root/'clean'
            selection = seed_directory(clean_root, followup.MIRAGE, 7)/'selection'
            write_immutable(selection/'policy_lock.json', policy)
            proof = save_receipt(selection, clean)
            clean_request = {'seed_locks': [{'dataset': followup.MIRAGE, 'seed': 7, 'selection_sha256': proof['sha256']}]}
            write_immutable(root/'registration.json', reg)
            write_immutable(root/'ood_request.json', request)
            write_immutable(root/'ood_approval.json', consent)

            def readouts(parent, registration, role, name, state):
                number = splits.index(name.split(':')[1])
                row = {**prediction(number, followup.POSITIVE_RANKS[number % 2], number % 2, .8, .2, .8), 'role': name}

                def render(arm):
                    return [{key: row[f'native_{arm}_{key}'] for key in (
                        'prob_1', 'logit_0', 'logit_1', 'centered_logit_delta_l2')}]

                return SimpleNamespace(rows=[row], render=render), []

            with patch.multiple(rank_validation, verify_inputs=lambda *a: None, check_runtime=lambda *a: None,
                                dataset_context=lambda *a: ({}, {}), inputs=lambda *a: (roles, []),
                                loaded=lambda *a: nullcontext(None)), patch(
                    'diverge.execution.progress', side_effect=lambda work, *a, **kwargs: work), patch(
                    'diverge.runtime.import_deberta'), patch('diverge.rank_reporting.panel_readouts', side_effect=readouts) as call:
                report = followup.evaluate_ood(root, reg, {}, root, original, clean_root, clean, clean_request, request, consent)
                self.assertEqual(call.call_count, 4)
                self.assertEqual(followup.evaluate_ood(root, reg, {}, root, original, clean_root, clean, clean_request,
                                                       request, consent), report)
                self.assertEqual(call.call_count, 4)
            self.assertTrue(report['NATIVE_OOD_VERIFIED'])
            self.assertFalse(report['REMOTE_EXPERIMENT_VERIFIED'])
            self.assertNotIn('ood/e3b_matching.csv', report['files'])
            self.assertIn(followup.POOL, (root/'ood/e3a_native_summary.csv').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
