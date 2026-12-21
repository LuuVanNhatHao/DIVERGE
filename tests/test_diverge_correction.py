"""Selective correction on bounded synthetic panels."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from diverge_v2_helpers import ROOT, batch, configuration, encoders
from diverge import model, panels, protocol as parent_protocol, training
from diverge import correction as policy, correction_protocol as protocol, correction_workflow as workflow
from diverge.artifacts import seed_directory
from tools.diverge_core.common import file_hash, read_sealed, sealed, write_immutable


def synthetic_tables(spec, role, view='clean'):
    # Six policy records and two audit records. Views reuse the same identities.
    indices = range(6) if role == policy.FIT_ROLE else range(6, 8)
    names = ('evidence', 'strong_evidence', *(k for keys in policy.actions(spec).values() for k in keys))
    tables = {}
    for name in names:
        rows = []
        for i in indices:
            target = i % 2
            margin = 1. if not name.endswith('_0.5') or target else -1.
            rows.append({'id': str(i), 'group_id': str(i), 'role': role, 'view': view, 'target': target,
                         'input_sha256': f'input-{view}-{i}', 'logit_0': -.5*margin, 'logit_1': .5*margin,
                         'base_text_margin': 1., 'base_vision_margin': -1., 'reliability_text': .7,
                         'reliability_vision': .6, 'evidence_text_margin': 1., 'evidence_vision_margin': -1.,
                         'g_t_to_v': .2})
        tables[name] = rows
    return tables


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.spec, self.parent = protocol.load('config/study.yaml')
        directory = ROOT/'outputs'
        directory.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=directory, prefix='tmp_pilot_test_')
        self.root = Path(temp.name).resolve()
        self.assertTrue(self.root.is_relative_to(directory.resolve()))
        self.addCleanup(temp.cleanup)
        self.threshold = {'enabled': True, 'min': .1, 'max': .9, 'num_steps': 9}

    def test_missing_base_errors_or_harmful_gate_keeps_evidence(self):
        scores = np.array([[1.], [1.]])
        base = np.array([1., 1.])
        alternative = np.array([[-1.], [-1.]])
        empty_errors = policy._fit_cutoff(scores, alternative, base, np.array([1, 1]), .5, .98)
        harmful = policy._fit_cutoff(scores, alternative, base, np.array([0, 1]), .5, .98)
        self.assertEqual(empty_errors['reason'], 'base_error_or_correct_support_missing')
        self.assertIsNone(harmful['cutoff'])
        np.testing.assert_array_equal(policy.choose_actions(scores, harmful['cutoff']), [0, 0])

    def test_group_separation_fit_uses_evidence_and_audit_is_never_a_fit_role(self):
        fit_rows = synthetic_tables(self.spec, policy.FIT_ROLE)
        audit_rows = synthetic_tables(self.spec, policy.AUDIT_ROLE)
        calibration = {'qualified': True, 'temperature': 1., 'bias': 0.}
        with patch.object(policy.metrics, 'fit_probability_calibration', return_value=calibration):
            fitted = policy.fit(fit_rows, self.spec, self.parent['dose'], self.threshold)
        groups = [group for values in fitted['group_roles'].values() for group in values]
        self.assertEqual(len(groups), len(set(groups)))
        self.assertEqual(fitted['fit_counts'], {'readout_calibration': 2, 'utility_fit': 2, 'gate_selection': 2})
        self.assertEqual(fitted['policies']['pr']['utility']['repair'], [1, 0])
        self.assertEqual(fitted['policies']['pr']['gate']['selection']['preservation'], 1.)
        self.assertEqual(fitted['policies']['pr']['gate']['selection']['ECR'], 1.)
        thresholds = {'PR': .5, 'EVIDENCE_ONLY': .5}
        summary, matching, pred = policy.evaluate(audit_rows, fitted, self.spec, self.parent['dose'],
                                                  ['neg', 'pos'], 'clean', thresholds)
        self.assertEqual(summary['pr_utility']['WC'], 1)
        self.assertEqual(summary['pr_utility']['CW'], 0)
        self.assertEqual([r['pr_utility_action'] for r in pred], [1, 1])
        self.assertTrue(matching['affine']['qualified'])
        for values in audit_rows.values():
            for row in values:
                row['target'] = 1-row['target']
        _, _, changed_labels = policy.evaluate(audit_rows, fitted, self.spec, self.parent['dose'],
                                               ['neg', 'pos'], 'clean', thresholds)
        self.assertEqual([r['pr_utility_prediction'] for r in pred],
                         [r['pr_utility_prediction'] for r in changed_labels])
        with self.assertRaisesRegex(ValueError, 'same-role'):
            policy.fit(audit_rows, self.spec, self.parent['dose'], self.threshold)
        for values in audit_rows.values():
            values[0]['group_id'] = next(iter(groups))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            policy.evaluate(audit_rows, fitted, self.spec, self.parent['dose'], ['neg', 'pos'], 'clean', thresholds)

    def test_real_two_sample_candidate_replay_checks_original_vision_mask(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cfg, runtime = configuration()
        cfg['phase_b'] = {'literal_target_mass': True}
        network = training.Model(cfg, runtime, parent_protocol.variants(cfg)['PR'], encoders=encoders(runtime))
        network.configure_stage('joint')
        examples = {**batch(), 'view': ['clean', 'clean']}
        device = torch.device('cpu')
        panel = panels.encode(network, [examples], runtime, device, role=policy.FIT_ROLE)
        with torch.no_grad():
            state = network.classify_embeddings(panel.encoded, adapt=False)
            size = network.control_features(state['local'], state['evidence']).shape[-1]
        heads = {'common_scalar': model.make_head(size, 1, 4).eval(),
                 'common_gate': model.make_head(size, 2*cfg['geometry']['rank'], 4).eval()}
        archived = workflow._archived_readouts(policy.FIT_ROLE, 'clean')
        receipt = {'files': {}}
        for key, name in archived.items():
            readout = model.primary_policies()['pr'] if key == 'pr_1' else {'readout': 'evidence'}
            rows, _ = panels.predict(panel, network, runtime, device, readout)
            panels.write_predictions(self.root/name, rows, identity={'synthetic': True})
            receipt['files'][name] = file_hash(self.root/name)
        with patch.object(workflow.evaluation, 'loader', return_value=[examples]):
            tables = workflow.candidate_tables(self.spec, self.parent, cfg, {policy.FIT_ROLE: None}, policy.FIT_ROLE,
                'clean', (network, runtime, device, {}), heads, self.root, receipt)
        for name in ('pr_0.5', 'affine_0.5', 'affine_1', 'gate_0.5', 'gate_1'):
            self.assertEqual([r['delta_w_text_l2'] for r in tables[name]], [0., 0.])
        with self.assertRaisesRegex(ValueError, 'cannot materialize'):
            workflow._archived_readouts('test:test', 'clean')

    def test_development_pipeline_writes_and_reuses_sealed_seed_and_export(self):
        unit = {'dataset': 'mirage_news', 'seed': 7, 'parent_seed_sha256': 'synthetic-parent'}
        reg = sealed({'runs': [unit], 'specification': self.spec, 'dose_settings': self.parent['dose'],
                      'source': protocol.source_identity(), 'parent_report_sha256': 'synthetic-report'})
        write_immutable(self.root/'registration.json', reg)
        write_immutable(self.root/'approval.json', sealed({'registration_sha256': reg['sha256'], 'approved': True}))
        base = {'training': {'threshold': self.threshold}, 'data': {'labels': ['neg', 'pos']}}
        seen = []

        @contextmanager
        def loaded(*args):
            yield None, {}, None, {}

        def materialize(spec, parent, cfg, roles, role, view, *args):
            if role == policy.AUDIT_ROLE:
                self.assertTrue((seed_directory(self.root, unit['dataset'], unit['seed'])/'policy_lock.json').is_file())
            seen.append((role, view))
            return synthetic_tables(spec, role, view)

        with patch.object(protocol, 'root', return_value=self.root), \
                patch.object(workflow, '_parent_seed', return_value=(self.root, {}, {'PR': .5, 'EVIDENCE_ONLY': .5})), \
                patch.object(workflow.training, 'loaded', side_effect=loaded), \
                patch.object(workflow.controls, 'load_heads', return_value={}), \
                patch.object(workflow, 'candidate_tables', side_effect=materialize), \
                patch.object(policy.metrics, 'fit_probability_calibration', return_value={'qualified': True, 'temperature': 1., 'bias': 0.}):
            done = workflow.run_seed(self.spec, reg, self.parent, {}, unit, {}, {}, base)
            result = workflow.verify(self.spec, reg)
            repeated = workflow.verify(self.spec, reg)
            self.assertEqual(result['export']['sha256_zip'], repeated['export']['sha256_zip'])
            self.assertEqual(protocol.status(self.spec, self.parent)['completed_seed_units'], 1)
        self.assertEqual(seen, [(policy.FIT_ROLE, 'clean'), (policy.AUDIT_ROLE, 'clean'), (policy.AUDIT_ROLE, 'stress')])
        self.assertFalse(result['official_test_inference_executed'])
        self.assertFalse(result['REMOTE_EXPERIMENT_VERIFIED'])
        self.assertFalse(result['export']['checkpoints_included'])
        folder = seed_directory(self.root, unit['dataset'], unit['seed'])
        self.assertEqual(done['audit_sha256'], read_sealed(folder/'audit.json')['sha256'])


if __name__ == '__main__':
    unittest.main()
