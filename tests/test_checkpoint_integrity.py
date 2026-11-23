"""Serialization-only corruption checks; no training epoch or encoder loading."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from bmrga.engine.checkpoint import validate_checkpoint_finiteness,validate_resume
import test_selection_protocol as selection_fixtures


class CheckpointIntegrityTests(unittest.TestCase):
    def state(self):
        return {'model':{'weights':torch.tensor([.1,.2])},
            'optimizer':{'state':{0:{'exp_avg':torch.tensor([.3,.4]),'step':torch.tensor(1.)}}},
            'scheduler':{'base_lrs':[.001],'last_epoch':1},'scaler':{},
            'history':[{'epoch':1,'train_loss':.5}]}

    def test_nonfinite_model_tensor_is_rejected(self):
        state=self.state();state['model']['weights'][0]=float('nan')
        with self.assertRaisesRegex(ValueError,'model.weights'):validate_checkpoint_finiteness(state)

    def test_nonfinite_optimizer_moment_is_rejected(self):
        state=self.state();state['optimizer']['state'][0]['exp_avg'][1]=float('inf')
        with self.assertRaisesRegex(ValueError,'optimizer.state.0.exp_avg'):validate_checkpoint_finiteness(state)

    def test_nonfinite_scheduler_scalar_is_rejected(self):
        state=self.state();state['scheduler']['base_lrs'][0]=float('-inf')
        with self.assertRaisesRegex(ValueError,'scheduler.base_lrs'):validate_checkpoint_finiteness(state)

    def test_nonfinite_scaler_scalar_is_rejected(self):
        state=self.state();state['scaler']={'scale':float('nan')}
        with self.assertRaisesRegex(ValueError,'scaler.scale'):validate_checkpoint_finiteness(state)

    def test_nonfinite_earlier_history_is_not_hidden_by_a_finite_last_epoch(self):
        state=self.state();state['history'][0]['train_loss']=float('inf')
        state['history'].append({'epoch':2,'train_loss':.1})
        with self.assertRaisesRegex(ValueError,'history'):validate_checkpoint_finiteness(state)

    def test_nonfinite_numpy_state_is_rejected(self):
        state=self.state();state['optimizer']['auxiliary']=np.asarray([float('nan')])
        with self.assertRaisesRegex(ValueError,'optimizer.auxiliary'):validate_checkpoint_finiteness(state)

    def test_disabled_scaler_integer_buffers_and_validation_are_nonmutating(self):
        state=self.state();state['model']['counter']=torch.tensor([1,2],dtype=torch.int64)
        before=copy.deepcopy(state);rng=torch.get_rng_state().clone()
        validate_checkpoint_finiteness(state)
        self.assertTrue(torch.equal(state['model']['weights'],before['model']['weights']))
        self.assertTrue(torch.equal(state['optimizer']['state'][0]['exp_avg'],before['optimizer']['state'][0]['exp_avg']))
        self.assertEqual(state['scheduler'],before['scheduler']);self.assertEqual(state['scaler'],{})
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))

    def test_completed_epoch_resume_rejects_corruption_before_noop_success(self):
        fixture=selection_fixtures.SelectionProtocolTests('runTest');fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        cfg,checkpoint=fixture.selected_checkpoint([.8])
        validate_resume(checkpoint,cfg,checkpoint['data_fingerprints'],checkpoint['total_steps'],checkpoint['versions'])
        next(iter(checkpoint['model'].values())).flatten()[0]=float('nan')
        with self.assertRaisesRegex(ValueError,'Nonfinite checkpoint tensor'):
            validate_resume(checkpoint,cfg,checkpoint['data_fingerprints'],checkpoint['total_steps'],checkpoint['versions'])


if __name__=='__main__':unittest.main()
