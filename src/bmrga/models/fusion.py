"""Trainable controls with the same pretrained encoders and projected features.

These heads contain no geometric solver. Cross-attention uses pooled queries
against the opposite encoder's complete token sequence; text padding is masked.
"""
from __future__ import annotations

import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F
from ..utils.config import FUSION_MODES


class FusionBaseline(nn.Module):
    """A supervised fusion control with the engine's common output contract."""

    def __init__(self, dim: int, classes: int, mode: str, *, hidden_dim: int | None = None,
                 dropout: float = 0.1, attention_heads: int = 4):
        super().__init__()
        if mode not in FUSION_MODES[1:]:
            raise ValueError(f'Unknown fusion baseline {mode!r}')
        if type(dim) is not int or dim < 2 or type(classes) is not int or classes < 2:
            raise ValueError('Fusion dimensions and class count must be positive integers >=2')
        hidden_dim = dim if hidden_dim is None else hidden_dim
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError('fusion_hidden_dim must be a positive integer')
        if isinstance(dropout, bool) or not isinstance(dropout, Real) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('fusion_dropout must be finite and in [0,1)')
        self.mode, self.dim, self.classes = mode, dim, classes
        self.stage='joint'
        self.has_car=False
        if mode in ('text_only', 'image_only'):
            self.classifier = nn.Linear(dim, classes)
        elif mode == 'late_fusion':
            self.text_classifier = nn.Linear(dim, classes)
            self.vision_classifier = nn.Linear(dim, classes)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(2 * dim, hidden_dim), nn.GELU(),
                nn.Dropout(float(dropout)), nn.Linear(hidden_dim, classes))
        if mode == 'cross_attention':
            if type(attention_heads) is not int or attention_heads < 1 or dim % attention_heads:
                raise ValueError('cross_attention_heads must be a positive divisor of embed_dim')
            self.text_cross = nn.MultiheadAttention(dim, attention_heads, dropout=float(dropout), batch_first=True)
            self.vision_cross = nn.MultiheadAttention(dim, attention_heads, dropout=float(dropout), batch_first=True)
            self.text_norm = nn.LayerNorm(dim)
            self.vision_norm = nn.LayerNorm(dim)

    def configure_stage(self,stage):
        if stage not in ('base','evidence','joint'):
            raise ValueError('Conventional controls have no CAR stage')
        self.stage=stage
        self.requires_grad_(True)

    def _embedding(self, value, name):
        if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[0] < 1 or value.shape[1] != self.dim:
            raise ValueError(f'{name} must have nonempty [batch,{self.dim}] shape')
        if not torch.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite {name} features')
        return F.normalize(value.float(), dim=-1)

    def _tokens(self, value, batch, name):
        if (not isinstance(value, torch.Tensor) or value.ndim != 3
                or value.shape[0] != batch or value.shape[1] < 1 or value.shape[2] != self.dim):
            raise ValueError(f'{name} must have [batch,nonempty_tokens,{self.dim}] shape')
        if not torch.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite {name}')
        return F.normalize(value.float(), dim=-1)

    def forward(self, text, vision, *, text_tokens=None, vision_tokens=None,
                text_mask=None, return_solver_state=False):
        """Late fusion averages class logits; all other controls learn one head."""
        text_logits=vision_logits=None
        if self.mode == 'text_only':
            logits = self.classifier(self._embedding(text, 'text'))
            text_logits=logits
        elif self.mode == 'image_only':
            logits = self.classifier(self._embedding(vision, 'vision'))
            vision_logits=logits
        else:
            text, vision = self._embedding(text, 'text'), self._embedding(vision, 'vision')
            if text.shape != vision.shape or text.device != vision.device:
                raise ValueError('Fusion requires paired text and vision embeddings on the same device')
            if self.mode == 'late_fusion':
                text_logits, vision_logits = self.text_classifier(text), self.vision_classifier(vision)
                logits = (text_logits + vision_logits) / 2
            else:
                if self.mode == 'cross_attention':
                    tt = self._tokens(text_tokens, text.shape[0], 'text_tokens')
                    vt = self._tokens(vision_tokens, text.shape[0], 'vision_tokens')
                    if (not isinstance(text_mask, torch.Tensor) or text_mask.shape != tt.shape[:2]
                            or not ((text_mask == 0) | (text_mask == 1)).all()
                            or (text_mask.sum(dim=1) <= 0).any()):
                        raise ValueError('Cross-attention text_mask requires nonempty binary token masks')
                    t_context, _ = self.text_cross(text[:, None], vt, vt, need_weights=False)
                    v_context, _ = self.vision_cross(vision[:, None], tt, tt,
                                                  key_padding_mask=~text_mask.bool(), need_weights=False)
                    text = self.text_norm(text + t_context[:, 0])
                    vision = self.vision_norm(vision + v_context[:, 0])
                logits = self.classifier(torch.cat((text, vision), dim=-1))
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite fusion logits')
        # The same head is the base because conventional controls perform no
        # metric adaptation. Missing modality classifiers/geometry are explicit
        # None values, never fabricated confidence scores or unused heads.
        output = {'logits': logits, 'base_logits': logits,'training_stage':self.stage,
                  'text_logits': text_logits, 'vision_logits': vision_logits,
                  'base_text_logits': text_logits, 'base_vision_logits': vision_logits,
                  'weights_t': None, 'weights_v': None,
                  'base_weights_t': None, 'base_weights_v': None,
                  'reliability_t': None, 'reliability_v': None,
                  'relation_regularizer': logits.new_zeros(()),
                  'diagnostics': {'optimization_ran': logits.new_zeros(())}}
        if return_solver_state:
            output['solver_state'] = {'optimization_ran': False, 'iterations': 0,
                                      'objective_kind': 'not_applicable'}
        return output
