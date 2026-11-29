"""Tiny sampler/optimizer continuation units, with no training epoch or encoder."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.runner import _optimizer,_scheduler,_seed_loader_epoch
from bmrga.utils.config import read_config


class ExperimentResumeTests(unittest.TestCase):
    def test_epoch_sampler_reconstruction_does_not_depend_on_old_worker_stream(self):
        data=torch.utils.data.TensorDataset(torch.arange(4))
        original=torch.utils.data.DataLoader(data,batch_size=2,shuffle=True,num_workers=0)
        resumed=torch.utils.data.DataLoader(data,batch_size=2,shuffle=True,num_workers=0)
        before=torch.get_rng_state().clone()
        for epoch in (0,1):
            _seed_loader_epoch(original,42,epoch)
            list(original)
        _seed_loader_epoch(original,42,2);_seed_loader_epoch(resumed,42,2)
        left=torch.cat([batch[0] for batch in original]);right=torch.cat([batch[0] for batch in resumed])
        self.assertTrue(torch.equal(left,right));self.assertEqual(sorted(left.tolist()),[0,1,2,3])
        self.assertNotEqual(original.generator.initial_seed(),original.sampler.generator.initial_seed())
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_frozen_backbone_empty_encoder_group_keeps_head_schedule_on_resume(self):
        cfg=read_config('config/archive/mirage_news_alignment.yaml');cfg['training'].update(use_fused_adamw=False,warmup_ratio=0.)
        def model():
            value=nn.Module();value.encoders=nn.Module()
            value.encoders.text=nn.Linear(2,2);value.encoders.text.requires_grad_(False)
            value.encoders.text_proj=nn.Linear(2,2);value.geometry=nn.Linear(2,2)
            return value
        torch.manual_seed(551);original=model();optimizer=_optimizer(cfg,original);scheduler=_scheduler(optimizer,cfg,4)
        self.assertFalse(optimizer.param_groups[0]['params'])
        expected={id(value) for value in original.parameters() if value.requires_grad}
        self.assertEqual({id(value) for value in optimizer.param_groups[1]['params']},expected)
        frozen={key:value.detach().clone() for key,value in original.encoders.text.state_dict().items()}
        def update(value,opt,schedule):
            opt.zero_grad(set_to_none=True)
            inputs=value.encoders.text(torch.tensor([[.2,-.3],[.4,.1]]))
            value.geometry(value.encoders.text_proj(inputs)).square().sum().backward()
            opt.step();schedule.step()
        update(original,optimizer,scheduler)
        restored=model();restored.load_state_dict(copy.deepcopy(original.state_dict()))
        next_optimizer=_optimizer(cfg,restored);next_scheduler=_scheduler(next_optimizer,cfg,4)
        next_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()));next_scheduler.load_state_dict(copy.deepcopy(scheduler.state_dict()))
        update(original,optimizer,scheduler);update(restored,next_optimizer,next_scheduler)
        for left,right in zip(original.parameters(),restored.parameters()):torch.testing.assert_close(left,right,rtol=0,atol=0)
        self.assertEqual(scheduler.state_dict(),next_scheduler.state_dict())
        self.assertEqual(scheduler.last_epoch,2)
        for key,value in frozen.items():self.assertTrue(torch.equal(original.encoders.text.state_dict()[key],value))


if __name__=='__main__':unittest.main()
