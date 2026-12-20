"""Real V2.5 stage loop on four synthetic samples and three CPU updates."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from diverge_v2_helpers import ROOT, configuration, encoders
from bmrga.data.partition import TrainingRole
from diverge_v2 import checkpoint
from diverge_v2.config import load as model_load
from diverge_v2.provenance import numerical_environment
from diverge_v25 import protocol, training
from tools.diverge_core.common import digest, read_sealed

OPTIMIZER_UPDATES = []


def predecessor(source, repair):
    files = {**source['files'], **repair['original_file_hashes']}
    return {**source, 'files': files, 'sha256': digest([files, source['parent_files']])}


class TinyInputPairs:
    split = 'train'

    def __init__(self):
        self.rows = [{'id': f'synthetic-{i}', 'label': i % 2} for i in range(4)]

    def get_item(self, index, *, image_transform=None):
        row = self.rows[index]
        image = Image.new('RGB', (8, 8), (24+index*36, 130-index*17, 42))
        if image_transform is not None:
            image = image_transform(image)
        return {'id': row['id'], 'labels': torch.tensor(row['label']),
            'input_ids': torch.tensor([1, index+2, 3, 0]), 'attention_mask': torch.tensor([1, 1, 1, 0]),
            'pixel_values': torch.tensor(np.array(image)).permute(2, 0, 1).float()/255}


class StageRepairTests(unittest.TestCase):
    def test_real_warmup_then_full_joint_branch(self):
        torch.set_num_threads(1)
        torch.manual_seed(25)
        cfg, base = configuration()
        parent_cfg, _ = model_load('config/diverge_v2_phase_b_compact_mirage_news.yaml')
        cfg['phase_b'] = parent_cfg['phase_b']
        for stage in cfg['training']['stages'].values():
            stage['epochs'] = 1
        base['training']['threshold']['num_steps'] = 3
        dataset = TinyInputPairs()
        roles = {'fit': TrainingRole(dataset, [0, 1], 'fit'),
                 'development': TrainingRole(dataset, [2, 3], 'development')}
        spec = protocol.load('config/v25/study.yaml')
        registration = {'sha256': 'synthetic-stage-test', 'source': protocol.source_identity(),
                        'numerical_environment': numerical_environment(),
                        'datasets': {'mirage_news': {'roles_sha256': 'synthetic-roles'}}}
        model_factory = training.Model

        def create_model(cfg, runtime, variant):
            return model_factory(cfg, runtime, variant, encoders=encoders(runtime))

        def auxiliary_fixture(model, *args, **kwargs):
            # Preserve the checkpoint snapshot contract without fitting CAR/utility.
            return {'main_snapshot_sha256': checkpoint.main_snapshot(model),
                    'qualified_transfer': False, 'synthetic_auxiliary_fixture': True}

        step = torch.optim.AdamW.step

        def counted_step(optimizer, *args, **kwargs):
            if len(OPTIMIZER_UPDATES) >= 3:
                raise AssertionError('Three-update synthetic limit reached')
            result = step(optimizer, *args, **kwargs)
            OPTIMIZER_UPDATES.append(1)
            return result

        parent = ROOT/'outputs/tmp_v25_local'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(parent.resolve()))
            with patch.object(protocol, 'root', return_value=root), \
                    patch.object(training, '_runtime', side_effect=lambda *args: (copy.deepcopy(base), torch.device('cpu'))), \
                    patch.object(training, 'Model', side_effect=create_model), \
                    patch.object(training.stages, 'refit', side_effect=auxiliary_fixture), \
                    patch.object(training.shutil, 'disk_usage', return_value=SimpleNamespace(free=10**12)), \
                    patch.object(torch.optim.AdamW, 'step', new=counted_step), \
                    patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                    patch.object(torch.cuda, 'max_memory_allocated', return_value=0):
                warmup = training.warmup(spec, registration, 'mirage_news', cfg, base, roles, 7)
                joint = training.train_branch(spec, registration, 'mirage_news', cfg, base, roles, 7, 'PR')
                self.assertEqual(joint['shared_warmup_completion_sha256'], warmup['sha256'])
                self.assertEqual(training.train_branch(spec, registration, 'mirage_news', cfg, base, roles, 7, 'PR'), joint)

            observed = {**warmup['stage_records'], **joint['stage_records']}
            self.assertEqual(set(observed), {'base', 'evidence', 'joint'})
            for stage in observed.values():
                self.assertEqual(stage['optimizer_updates']['total'], 1)
                self.assertFalse(stage['frozen_representation_verified'])
            self.assertGreater(observed['joint']['initial']['trainable_encoder_projector_parameters'], 0)
            self.assertEqual(len(OPTIMIZER_UPDATES), 3)

    def test_source_continuation_only_accepts_exact_approved_and_repaired_source(self):
        current = protocol.source_identity()
        stage = read_sealed(protocol.STAGE_REPAIR)
        panel = read_sealed(protocol.PANEL_REPAIR)
        staged_source = predecessor(current, panel)
        original = predecessor(staged_source, stage)
        self.assertEqual(protocol.require_execution_source(original),
                         (current, [(protocol.STAGE_REPAIR, stage), (protocol.PANEL_REPAIR, panel)]))
        self.assertEqual(protocol.require_execution_source(staged_source), (current, [(protocol.PANEL_REPAIR, panel)]))
        self.assertEqual(protocol.require_execution_source(current), (current, []))
        with self.assertRaisesRegex(ValueError, 'outside the published repairs'):
            protocol.require_execution_source({**original, 'sha256': 'wrong'})
        edited = copy.deepcopy(current)
        edited['files']['config/v25/study.yaml'] = 'edited'
        edited['sha256'] = digest([edited['files'], edited['parent_files']])
        with patch.object(protocol, 'source_identity', return_value=edited):
            with self.assertRaisesRegex(ValueError, 'outside the published repairs'):
                protocol.require_execution_source(original)
