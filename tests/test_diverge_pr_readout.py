"""Two-sample synthetic batches and small metadata fixtures, no optimizer steps."""
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tools.diverge_core.common import ROOT, read_sealed, write_json, sealed
from tools import diverge_pr_readout as audit
from diverge_v2.canonical import capture, parity, state_hash

PARITY = {'fp32_atol': 1e-6, 'fp32_rtol': 1e-5, 'amp_atol': 5e-4, 'amp_rtol': 5e-4, 'boundary_distance': 1e-6}


class ToyPR(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer('offset', torch.tensor(0.)); self.calls = 0

    def forward(self, input_ids, attention_mask, pixel_values, **options):
        self.calls += 1; n = len(input_ids); device = input_ids.device
        geometry = torch.tensor([[2., -2.], [-.5, .5]], device=device)[:n]+self.offset
        evidence = torch.tensor([[1., -1.], [-1.5, 1.5]], device=device)[:n]
        base = torch.tensor([[1., -1.], [.2, -.2]], device=device)[:n]
        return {'logits': geometry, 'base_logits': base, 'legacy': False,
            'evidence': {'calibrated_class_logits': torch.stack([evidence/2, evidence/2], 1)},
            'present': torch.ones(n, 2, dtype=torch.bool, device=device)}


def runtime():
    return {'training': {'non_blocking_transfer': False, 'precision': 'fp32'},
        'logging': {'tqdm': False, 'tqdm_mininterval': .2}, 'data': {'labels': ['reliable', 'unreliable']}}


def loader(role='development'):
    batch = {'id': [role+'_0', role+'_1'], 'labels': torch.tensor([0, 1]),
        'input_ids': torch.tensor([[1, 2], [3, 4]]), 'attention_mask': torch.ones(2, 2, dtype=torch.long),
        'pixel_values': torch.zeros(2, 3, 4, 4)}
    return [{**batch, 'view': [view]*2} for view in ('clean', 'stress')]


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/tmp_pr_readout'; parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent); self.root = Path(self.tmp.name).resolve()
        if not self.root.is_relative_to(parent.resolve()): raise ValueError('Keep bounded fixtures on D:')

    def tearDown(self): self.tmp.cleanup()

    def test_01_one_forward_supplies_all_readouts_with_original_native_parity(self):
        model = ToyPR(); before = state_hash(model.state_dict())
        rows, proof = audit.capture_readouts(model, loader(), runtime(), torch.device('cpu'), role='development', threshold=.8)
        self.assertEqual(model.calls, 2); self.assertEqual(proof['model_forward_calls'], 2)
        expected = capture(ToyPR(), loader(), runtime(), torch.device('cpu'), adapt=True, role='development', threshold=.8)
        self.assertEqual(parity(expected, rows['geometric'], PARITY)['status'], 'passed')
        self.assertEqual(state_hash(model.state_dict()), before); self.assertTrue(model.training)
        self.assertEqual(rows['geometric'][1]['prediction'], 0); self.assertEqual(rows['evidence'][1]['prediction'], 1)
        self.assertEqual([r['input_sha256'] for r in rows['geometric']], [r['input_sha256'] for r in rows['evidence']])

    def test_02_same_frozen_and_fixed_threshold_metrics_without_fitting(self):
        rows, _ = audit.capture_readouts(ToyPR(), loader(), runtime(), torch.device('cpu'), role='development', threshold=.8)
        with patch('diverge_v2.metrics.choose_threshold', side_effect=AssertionError('No threshold fitting')):
            metrics, contrasts, report = audit.measure(rows, runtime()['data']['labels'], .8, 7)
        shared = next(r for r in contrasts if r['view'] == 'clean' and r['threshold_mode'] == 'shared_PR_threshold')
        fixed = next(r for r in contrasts if r['view'] == 'clean' and r['threshold_mode'] == 'fixed_05')
        self.assertAlmostEqual(shared['evidence_minus_geometric_f1_pp'], 100*(1-1/3))
        self.assertEqual(fixed['evidence_minus_geometric_f1_pp'], 0)
        self.assertEqual(len(metrics), 12); self.assertIn('precision', report); self.assertIn('reliable', report)

    def test_03_official_validation_test_or_incomplete_seed_requests_are_rejected_before_loading(self):
        job = audit.arguments(ROOT/'config/diverge_pr_readout.yaml')
        for update in ({'roles': ['test']}, {'roles': ['validation']}, {'seeds': [7]}, {'threshold_refit': True}):
            bad = {**job, **update}
            with patch('diverge_external.protocol.registered') as registered:
                with self.assertRaises(ValueError): audit.run(bad, ROOT/'config/diverge_pr_readout.yaml')
                registered.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'train holdouts'):
            audit.capture_readouts(ToyPR(), loader(), runtime(), torch.device('cpu'), role='test', threshold=.5)

    def test_04_summaries_require_all_original_seeds(self):
        rows, _ = audit.capture_readouts(ToyPR(), loader(), runtime(), torch.device('cpu'), role='development', threshold=.8)
        a, b, _ = audit.measure(rows, runtime()['data']['labels'], .8, 7)
        with self.assertRaisesRegex(ValueError, 'All five'): audit.summarize(a, b)

    def test_05_two_sample_real_PR_evidence_uses_the_same_checkpoint_and_does_not_change_native(self):
        from test_diverge_external import tiny, batch
        cfg, base, model = tiny('PR'); before = state_hash(model.state_dict())
        raw = batch(); batches = [{**raw, 'view': [v]*2} for v in ('clean', 'stress')]
        expected = capture(model, batches, base, torch.device('cpu'), adapt=True, role='development', threshold=.5)
        with patch.object(model, 'forward', wraps=model.forward) as forward:
            records, proof = audit.capture_readouts(model, batches, base, torch.device('cpu'), role='development', threshold=.5)
            self.assertEqual(forward.call_count, 2)
        self.assertEqual(parity(expected, records['geometric'], cfg['phase_b']['parity'])['status'], 'passed')
        self.assertEqual(state_hash(model.state_dict()), before); self.assertEqual(proof['unique_ids'], 2)

    def test_06_five_mocked_snapshots_resume_and_export_only_diagnostic_results(self):
        import zipfile
        from diverge_external import protocol as p, data, training
        from diverge_v2.provenance import write_csv
        job = audit.arguments(ROOT/'config/diverge_pr_readout.yaml'); job['print_classification_reports'] = False
        job_path = self.root/'job.yaml'; job_path.write_bytes(json.dumps(job).encode('utf-8'))
        items = [{'arm': 'PR', 'seed': s, 'run_id': 'PR__seed_'+str(s)} for s in job['seeds']]
        reg = {'sha256': '6acfa4b437f124faeb1201f3a3ed94a0b03e11f1f192ad3ed5e075afcbfad442', 'runs': items, 'roles_sha256': 'roles'}
        spec = {'panel_seed': 2026, 'panel_epoch': 0}; cfg = {'phase_b': {'parity': PARITY}}
        values = (spec, cfg, runtime(), {}, reg); models = []
        for item in items:
            for role in job['roles']:
                native = capture(ToyPR(), loader(role), runtime(), torch.device('cpu'), adapt=True, role=role, threshold=.8)
                write_csv(self.root/role/item['run_id']/'native_predictions.csv', native)
            write_json(self.root/'development'/item['run_id']/'thresholds.json', sealed({
                'conditions': {'native': {'selection_refit': .8}}, 'source_completion_sha256': item['run_id']}))
        original_receipt = p.receipt
        def receipt(folder, reg):
            return original_receipt(folder, reg) if 'readout_audit' in Path(folder).parts else {'source_completion_sha256': Path(folder).name}
        @contextmanager
        def loaded(values, item, target):
            model = ToyPR(); models.append(model)
            yield model, runtime(), torch.device('cpu'), {'threshold': .8}, {'sha256': item['run_id'], 'state_sha256': state_hash(model.state_dict())}
        class Role:
            def __len__(self): return 2
        roles = {r: Role() for r in job['roles']}
        original_files = {f: f.read_bytes() for f in self.root.rglob('*') if f.is_file()}
        with patch.object(p, 'remote_only'), patch.object(p, 'load', return_value=spec), patch.object(p, 'output', return_value=self.root), \
             patch.object(p, 'registered', return_value=values), patch.object(p, 'receipt', side_effect=receipt), \
             patch.object(data, 'prepare_roles', return_value=(roles, {'sha256': 'roles'})), \
             patch.object(training, 'loaded', side_effect=loaded), patch('diverge_v2.data.role_loader', side_effect=lambda role,*a,**kw: loader(next(k for k,v in roles.items() if v is role))), \
             patch.object(training, 'train') as train:
            result = audit.run(job, job_path)
            self.assertEqual(len(models), 5); self.assertTrue(all(m.calls == 4 for m in models))
            again = audit.run(job, job_path); self.assertEqual(len(models), 5); train.assert_not_called()
        self.assertEqual(result['summary_sha256'], again['summary_sha256'])
        self.assertFalse(result['training_rerun']); self.assertFalse(result['threshold_refit']); self.assertFalse(result['official_test_inference_executed'])
        self.assertEqual(original_files, {f: f.read_bytes() for f in original_files})
        with zipfile.ZipFile(result['zip']) as z:
            names = z.namelist(); self.assertFalse(any(n.endswith('.pt') for n in names))
            self.assertTrue(any(n.endswith('development_evidence_predictions.csv') for n in names))
            self.assertTrue(any(n.endswith('classification_reports.txt') for n in names))


if __name__ == '__main__': unittest.main()
