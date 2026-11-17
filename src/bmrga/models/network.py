"""End-to-end BMRGA network; no graph or generative LLM."""
from __future__ import annotations
from torch import nn
import torch
from .encoders import DualEncoders
from .geometry import BMRGAGeometry
from ..utils.runtime import autocast_context


class BMRGANet(nn.Module):
    def __init__(self,cfg:dict):
        super().__init__()
        m=cfg['model']
        self.precision=cfg['training']['precision']
        self.encoders=DualEncoders(cfg)
        self.geometry=BMRGAGeometry(m['embed_dim'],m['num_classes'],
                                    m['subprototypes_per_class'],m['metric_rank'],
                                    cfg['geometry'],mode=m['geometry_mode'])

    def forward(self,input_ids,attention_mask,pixel_values,*,return_solver_state=False,**kwargs):
        with autocast_context(self.precision,input_ids.device):
            t,v=self.encoders(input_ids,attention_mask,pixel_values)
        # Keep the pre-existing objective and its parameters in FP32.
        with torch.autocast(device_type=input_ids.device.type,enabled=False):
            return self.geometry(t.float(),v.float(),return_solver_state=return_solver_state)
