"""Small fixtures for DGM4 acquisition and final validation gates."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

from test_diverge_study import tiny_model, tiny_panel
from diverge import dose, final_reports, final_validation, independent_validation, model, validation_protocol
from diverge.datasets import releases
from diverge.records import ROOT
from tools.diverge import main


class FinalValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (ROOT/'outputs').mkdir(exist_ok=True)
        cls.study = 'config/study.yaml'
        cls.spec = validation_protocol.load(cls.study)

    def test_roster_and_remote_entry(self):
        e1 = validation_protocol.plan(self.study, 'e1')
        e2 = validation_protocol.plan(self.study, 'e2')
        self.assertEqual(e1['seeds'], e2['seeds'])
        self.assertEqual(e1['evaluated_checkpoints'], 10)
        self.assertEqual(e2['evaluated_checkpoints'], 30)
        self.assertEqual(e2['newly_trained_branches'], 20)
        self.assertEqual(len(validation_protocol.protocol.roster(self.spec)), 30)
        with patch.dict('os.environ', {'DIVERGE_REMOTE_EXECUTION': ''}):
            for action in (('e1', 'run_training'), ('e2', 'run_evaluation')):
                with self.assertRaisesRegex(RuntimeError, 'remote only'):
                    main([self.study, *action])

    def test_drive_archive_preserves_official_order_and_label_scope(self):
        with TemporaryDirectory(dir=ROOT/'outputs') as folder:
            root = Path(folder)
            annotations = root/'test.json'
            names = ['origin/bbc/0249/1.jpg', 'manipulation/HFGI/4-HFGI.jpg']
            annotations.write_text(json.dumps([
                {'image': 'DGM4/'+name, 'id': index, 'text': 'caption '+str(index), 'fake_cls': label}
                for index, (name, label) in enumerate(zip(names, ['orig', 'face_attribute&text_swap'], strict=True))
            ]), encoding='utf8')
            inner = BytesIO()
            with ZipFile(inner, 'w') as shard:
                shard.writestr('wrapped/HFGI/4-HFGI.jpg', b'image-b')
                shard.writestr('wrapped/HFGI/ignored.jpg', b'ignored')
            archive = root/'data_DGM4.zip'
            with ZipFile(archive, 'w') as wrapper:
                wrapper.writestr('source/DGM4/'+names[0], b'image-a')
                wrapper.writestr('source/DGM4/manipulation/HFGI.zip', inner.getvalue())
            wanted = {'origin/bbc.zip': {'bbc/0249/1.jpg': root/names[0]},
                      'manipulation/HFGI.zip': {'HFGI/4-HFGI.jpg': root/names[1]}}
            base = {'logging': {'tqdm': False, 'tqdm_mininterval': .2}}
            releases.extract_dgm4_bundle(archive, root, wanted, base)
            releases.extract_dgm4_bundle(archive, root, wanted, base)
            self.assertEqual([(root/name).read_bytes() for name in names], [b'image-a', b'image-b'])
            self.assertFalse((root/'manipulation/HFGI/ignored.jpg').exists())
            with patch.object(releases, 'dgm4_root', return_value=root), patch.object(
                    releases, 'dgm4_annotations', return_value=annotations):
                blind = releases.dgm4_rows(base)
                gold = releases.dgm4_rows(base, labelled=True)
            self.assertEqual([row['id'] for row in blind], ['test-000000', 'test-000001'])
            self.assertEqual([row['label'] for row in blind], [None, None])
            self.assertEqual([row['label'] for row in gold], [0, 1])
            with self.assertRaisesRegex(ValueError, 'lacks 1 official test image'):
                releases.extract_dgm4_bundle(archive, root, {'origin/guardian.zip': {
                    'guardian/1.jpg': root/'guardian/1.jpg'}}, base)

    def test_cross_dataset_material_pairs(self):
        findings = [{'left_split': 'train', 'left_id': str(i), 'right_split': 'test', 'right_id': 'x', 'kind': kind}
                    for i, kinds in enumerate((('image_sha256', 'text_sha256', 'bounded_near_duplicate'),
                                              ('bounded_near_duplicate',), ('text_sha256',))) for kind in kinds]
        self.assertEqual(independent_validation.cross_findings(findings), {
            'exact_pair_overlaps': 1, 'bounded_near_pair_overlaps': 1,
            'component_only_pairs': 1, 'material_overlap_count': 2})

    def test_positive_dose_search_keeps_floor_and_reports_attempts(self):
        settings = self.spec['dose']
        start = {'qualified': False, 'reason': 'output_distribution_matching_failed', 'target_output_dose': .4}
        matched = {'qualified': True, 'reason': 'qualified', 'target_output_dose': .2}
        with patch.object(dose, 'choose_operating_pair', side_effect=[start, start, matched]) as choose:
            result = dose.search_operating_pair({}, {}, None, settings, ['real', 'fake'], .5)
        self.assertEqual([round(row['dose'], 2) for row in result['attempted_budgets']], [.4, .3, .2])
        self.assertTrue(all(call.args[-1] == .98 for call in choose.call_args_list))
        self.assertEqual(settings['relative_tolerance'], .1)

    def test_two_tensor_pairs_share_inputs_and_base_decisions(self):
        network, _, runtime = tiny_model()
        runtime['logging']['tqdm'] = False
        runtime['training']['eval_batch_size'] = 2
        panel = tiny_panel('test:mirage_ood')
        readouts = final_validation.e1_policies()
        encoded = {k: value[:1] for k, value in panel.encoded.items()}
        with torch.no_grad():
            output = network.classify_embeddings(encoded, adapt=False)
            width = network.control_features(output['local'], output['evidence']).shape[-1]
        heads = {'common_scalar': model.make_head(width, 1, 4),
                 'common_gate': model.make_head(width, 2*network.cfg['geometry']['rank'], 4)}
        with TemporaryDirectory(dir=ROOT/'outputs') as folder:
            scores = final_validation.measure_e1(panel, network, runtime, torch.device('cpu'), heads, readouts,
                    Path(folder), {'seed': 7}, ['real', 'fake'], .5, self.spec['dose'])
            self.assertEqual(set(scores), set(readouts))
            self.assertTrue(all(row['samples'] == 2 for row in scores.values()))
            left = final_reports.prediction_rows(Path(folder), 'pr')
            right = final_reports.prediction_rows(Path(folder), 'affine')
            cells = final_reports.compare_cells(left, right, .5, .5, 'ECR', common_base=True)
            self.assertEqual(cells[0].group_names, cells[1].group_names)
            bad = [{**right[0], 'input_sha256': 'changed'}, right[1]]
            with self.assertRaisesRegex(ValueError, 'inputs, order or targets differ'):
                final_reports.compare_cells(left, bad, .5, .5, 'ECR', common_base=True)

    def test_missing_matching_precludes_inference(self):
        got = final_reports.infer(self.spec, {'scalar': []}, {'scalar': ['no common dose']}, .02, 0)[0]
        self.assertEqual(got['status'], 'inconclusive')
        self.assertIsNone(got['holm_p'])
        self.assertFalse(got['scientific_superiority_supported'])


if __name__ == '__main__':
    unittest.main()
