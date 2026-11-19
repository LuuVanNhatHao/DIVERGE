"""End-to-end BMRGA network; no graph or generative LLM."""
from __future__ import annotations
from torch import nn
import torch
from .encoders import DualEncoders
from .geometry import BMRGAGeometry
from .fusion import FusionBaseline
from ..utils.config import validate_fusion_settings
from ..utils.runtime import autocast_context


class BMRGANet(nn.Module):
    def __init__(self,cfg:dict):
        super().__init__()
        m=cfg['model']
        self.precision=cfg['training']['precision']
        validate_fusion_settings(m)
        self.fusion_mode=m.get('fusion_mode','bmrga')
        self.encoders=DualEncoders(cfg)
        if self.fusion_mode=='bmrga':
            self.geometry=BMRGAGeometry(m['embed_dim'],m['num_classes'],
                                    m['subprototypes_per_class'],m['metric_rank'],
                                    cfg['geometry'],mode=m['geometry_mode'])
        else:
            # All classification heads retain the common head optimizer group.
            self.geometry=FusionBaseline(m['embed_dim'],m['num_classes'],self.fusion_mode,
                hidden_dim=m.get('fusion_hidden_dim'),dropout=m.get('fusion_dropout',.1),
                attention_heads=m.get('cross_attention_heads',4))

    def forward(self,input_ids,attention_mask,pixel_values,*,return_solver_state=False,**kwargs):
        with autocast_context(self.precision,input_ids.device):
            if self.fusion_mode=='cross_attention':
                t,v,tt,vt=self.encoders(input_ids,attention_mask,pixel_values,return_tokens=True)
            else:
                t,v=self.encoders(input_ids,attention_mask,pixel_values)
        # Keep both the geometric objective and supervised control heads in FP32.
        with torch.autocast(device_type=input_ids.device.type,enabled=False):
            extra={'text_tokens':tt.float(),'vision_tokens':vt.float(),'text_mask':attention_mask} if self.fusion_mode=='cross_attention' else {}
            return self.geometry(t.float() if t is not None else None,
                                 v.float() if v is not None else None,
                                 return_solver_state=return_solver_state,**extra)
