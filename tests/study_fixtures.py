"""Test-only tiny deterministic encoders and bounded v2 configurations."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from diverge.protocol import load, model_context
from diverge.encoders import DualEncoders


class TinyText(nn.Module):
    def __init__(self):
        super().__init__();self.config=SimpleNamespace(hidden_size=4);self.tokens=nn.Embedding(32,4)
    def forward(self,input_ids,attention_mask,return_dict):return {'last_hidden_state':self.tokens(input_ids)}


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__();self.config=SimpleNamespace(hidden_size=4,model_type='siglip_vision_model');self.projection=nn.Linear(3,4)
    def forward(self,pixel_values,return_dict):return {'pooler_output':self.projection(pixel_values.mean((-1,-2)))}


def configuration():
    cfg,base=model_context(load('config/study.yaml'), 'mirage_news')
    cfg=copy.deepcopy(cfg);base=copy.deepcopy(base)
    cfg['geometry'].update(dim=8,rank=4,prototypes=2,temperature=.8)
    cfg['evidence'].update(hidden=5,car_hidden=4,utility_hidden=4,control_hidden=5,minimum_class_support=1)
    cfg['solver'].update(steps=3,policy='safe_fixed')
    cfg['calibration']['minimum_samples']=2
    base['model'].update(embed_dim=8,metric_rank=4,subprototypes_per_class=2,text_max_length=4,
                         image_size=8,gradient_checkpointing=False,local_files_only=True)
    base['training'].update(device='cpu',precision='fp32',batch_size=2,eval_batch_size=2,
        effective_batch_size=2,accumulation_steps=1,num_workers=0,cpu_threads=1,persistent_workers=False,use_fused_adamw=False)
    base['logging']['tqdm']=False
    return cfg,base


def encoders(base):return DualEncoders(base,TinyText(),TinyVision())


def batch():
    return {'input_ids':torch.tensor([[1,2,3,0],[3,5,2,0]]),
        'attention_mask':torch.tensor([[1,1,1,0],[1,1,1,0]]),
        'pixel_values':torch.randn(2,3,8,8),'labels':torch.tensor([0,1]),'id':['fixture-a','fixture-b']}
