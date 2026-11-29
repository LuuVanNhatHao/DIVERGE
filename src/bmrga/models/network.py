"""End-to-end BMRGA network; no graph or generative LLM."""
from __future__ import annotations
from torch import nn
import torch
from .encoders import DualEncoders
from .geometry import BMRGAGeometry
from .fusion import FusionBaseline
from ..utils.config import validate_model_settings
from ..utils.runtime import autocast_context


class BMRGANet(nn.Module):
    def __init__(self,cfg:dict):
        super().__init__()
        m=cfg['model']
        self.precision=cfg['training']['precision']
        if self.precision not in ('auto','fp32','fp16','bf16'):
            raise ValueError('training.precision must be auto, fp32, fp16 or bf16')
        validate_model_settings(m,geometry=cfg['geometry'],project=cfg.get('project'))
        self.fusion_mode=m.get('fusion_mode','bmrga')
        self.encoders=DualEncoders(cfg)
        self.discriminative=cfg['geometry'].get('objective')=='discriminative_utility'
        self._configured_freeze=(m['freeze_text'],m['freeze_vision'])
        if self.fusion_mode=='bmrga':
            geometry_type=BMRGAGeometry
            if self.discriminative:
                from .discriminative import DiscriminativeGeometry
                geometry_type=DiscriminativeGeometry
            self.geometry=geometry_type(m['embed_dim'],m['num_classes'],
                                    m['subprototypes_per_class'],m['metric_rank'],
                                    cfg['geometry'],mode=m['geometry_mode'])
        else:
            # All classification heads retain the common head optimizer group.
            self.geometry=FusionBaseline(m['embed_dim'],m['num_classes'],self.fusion_mode,
                hidden_dim=m.get('fusion_hidden_dim'),dropout=m.get('fusion_dropout',.1),
                attention_heads=m.get('cross_attention_heads',4))
        if self.discriminative:
            self.configure_stage(cfg['training'].get('curriculum',{}).get('stage','joint'))

    def configure_stage(self,stage):
        if not self.discriminative:
            raise ValueError('Training stages require discriminative geometry')
        self.geometry.configure_stage(stage)
        for name,parameter in self.encoders.named_parameters():
            frozen=(name.startswith('text.') and self._configured_freeze[0] or
                    name.startswith('vision.') and self._configured_freeze[1])
            parameter.requires_grad_(stage in ('base','joint') and not frozen)
        self.train(self.training)

    def train(self,mode=True):
        super().train(mode)
        if getattr(self,'discriminative',False):
            if self.geometry.stage in ('evidence','car'):
                self.encoders.eval()
            if self.geometry.has_car and self.geometry.stage!='car':
                self.geometry.heads.correctness.eval()
        return self

    def encode_modalities(self, input_ids, attention_mask, pixel_values):
        """Encode once for paired within-checkpoint interventions in eval mode."""
        with autocast_context(self.precision,input_ids.device):
            if self.fusion_mode=='cross_attention':
                t,v,tt,vt=self.encoders(input_ids,attention_mask,pixel_values,return_tokens=True)
            else:
                t,v=self.encoders(input_ids,attention_mask,pixel_values)
        encoded = {'text': t, 'vision': v}
        if self.fusion_mode == 'cross_attention':
            encoded.update(text_tokens=tt, vision_tokens=vt, text_mask=attention_mask)
        return encoded

    def classify_embeddings(self, encoded, *, return_solver_state=False,
                            return_research_state=False, intervention='full',
                            solver_steps=None, relation_override=None, reference_options=None,
                            adaptive_stopping=None,displacement_scale=None,
                            evidence_override=None,reliability_override=None,radius_scale=1.,
                            evidence_temperature=None):
        """Apply the existing FP32 head without recomputing encoder features."""
        if not isinstance(encoded, dict) or 'text' not in encoded or 'vision' not in encoded:
            raise ValueError('Encoded modalities must contain text and vision entries')
        t, v = encoded['text'], encoded['vision']
        for name,value in (('text',t),('vision',v)):
            if value is not None and (not isinstance(value,torch.Tensor) or not value.is_floating_point()):
                raise TypeError(f'Encoded {name} embeddings must be floating-point tensors')
        active = t if t is not None else v
        if not isinstance(active, torch.Tensor):
            raise ValueError('At least one encoded modality must be a tensor')
        # Keep both the geometric objective and supervised control heads in FP32.
        with torch.autocast(device_type=active.device.type,enabled=False):
            extra = {}
            if self.fusion_mode == 'cross_attention':
                if not {'text_tokens', 'vision_tokens', 'text_mask'}.issubset(encoded):
                    raise ValueError('Cross-attention requires both token sequences and the text mask')
                extra.update(text_tokens=encoded['text_tokens'].float(),
                             vision_tokens=encoded['vision_tokens'].float(), text_mask=encoded['text_mask'])
            if self.fusion_mode == 'bmrga':
                extra.update(return_research_state=return_research_state,
                             intervention=intervention, solver_steps=solver_steps,
                             relation_override=relation_override, reference_options=reference_options)
                if adaptive_stopping is not None:
                    extra['adaptive_stopping']=adaptive_stopping
                if displacement_scale is not None:extra['displacement_scale']=displacement_scale
                if getattr(self,'discriminative',False):
                    extra.update(evidence_override=evidence_override,reliability_override=reliability_override,
                                 radius_scale=radius_scale)
                    if evidence_temperature is not None:extra['evidence_temperature']=evidence_temperature
                elif evidence_override is not None or reliability_override is not None or radius_scale!=1.:
                    raise ValueError('Evidence overrides require discriminative geometry')
            elif (intervention != 'full' or solver_steps is not None or relation_override is not None
                    or reference_options is not None or adaptive_stopping is not None or displacement_scale is not None):
                raise ValueError('Geometric interventions require the BMRGA fusion mode')
            return self.geometry(t.float() if t is not None else None,
                                 v.float() if v is not None else None,
                                 return_solver_state=return_solver_state,**extra)

    def forward(self,input_ids,attention_mask,pixel_values,*,return_solver_state=False,
                return_research_state=False, intervention='full', solver_steps=None,
                relation_override=None, reference_options=None, adaptive_stopping=None,
                displacement_scale=None, **kwargs):
        if kwargs:raise TypeError('Unsupported model forward arguments: '+', '.join(sorted(kwargs)))
        encoded = self.encode_modalities(input_ids, attention_mask, pixel_values)
        return self.classify_embeddings(encoded, return_solver_state=return_solver_state,
            return_research_state=return_research_state, intervention=intervention,
            solver_steps=solver_steps, relation_override=relation_override,
            reference_options=reference_options, adaptive_stopping=adaptive_stopping,
            displacement_scale=displacement_scale)


# Serialization and old imports retain the original class name/state keys.
DIVERGE = BMRGANet
