"""Explicit DeBERTa-v3 and SigLIP 2 FixRes adapters; no silent loader retries."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import nullcontext
import torch
from torch import nn
from ..utils.config import path_of


def _load_options(cfg: dict, modality: str) -> dict:
    model = cfg['model']
    return {'trust_remote_code': model['trust_remote_code'],
            'revision': model[f'{modality}_revision'],
            'cache_dir': str(path_of(model['cache_dir'])),
            'local_files_only': model['local_files_only']}


def load_processors(cfg: dict):
    """Explicit Auto APIs or YAML-selected Siglip fallback; loading errors propagate."""
    from transformers import AutoImageProcessor, AutoTokenizer, SiglipImageProcessor
    model = cfg['model']
    logging.info('Loading tokenizer %s | fast=%s | local_only=%s',
                 model['text_id'], model['text_tokenizer_use_fast'], model['local_files_only'])
    use_text=model.get('fusion_mode','bmrga')!='image_only'
    use_vision=model.get('fusion_mode','bmrga')!='text_only'
    tokenizer = (AutoTokenizer.from_pretrained(model['text_id'],
        use_fast=model['text_tokenizer_use_fast'], **_load_options(cfg, 'text')) if use_text else None)
    backend = model['image_processor_backend']
    logging.info('Loading image processor %s | backend=%s | fast=%s',
                 model['vision_id'], backend, model['image_processor_use_fast'])
    if not use_vision:
        processor=None
    elif backend == 'siglip':
        if model['image_processor_use_fast']:
            raise ValueError('SiglipImageProcessor fallback is slow; disable image_processor_use_fast')
        processor = SiglipImageProcessor.from_pretrained(model['vision_id'], **_load_options(cfg, 'vision'))
    elif backend == 'auto':
        processor = AutoImageProcessor.from_pretrained(model['vision_id'],
            use_fast=model['image_processor_use_fast'], **_load_options(cfg, 'vision'))
    else:
        raise ValueError('Image processor backend must be auto or siglip')
    if (use_text and not callable(tokenizer)) or (use_vision and not callable(processor)):
        raise TypeError('Loaded tokenizer and image processor must be callable')
    return tokenizer, processor


def _load_auto(name: str, trust: bool, *, modality: str, family=None, **options):
    """Load complete weights for just the required tower; never use random fallbacks."""
    from transformers import AutoConfig, AutoModel
    logging.info('Loading %s backbone %s | local_only=%s', modality, name, options['local_files_only'])
    config = AutoConfig.from_pretrained(name, trust_remote_code=trust, **options)
    families={'text':{'deberta':('deberta-v2',),'roberta':('roberta',)},
              'vision':{'siglip':('siglip','siglip_vision_model'),'vit':('vit',)}}
    if family is not None and (modality not in families or family not in families[modality] or
                              config.model_type not in families[modality][family]):
        raise ValueError(f'Explicit {modality} family {family!r} disagrees with model_type {config.model_type!r}')
    if modality == 'vision':
        if config.model_type == 'siglip':
            config = config.vision_config
        elif config.model_type=='vit' and family=='vit':
            logging.info('Explicit ViT adapter: CLS pooling, no SigLIP text tower')
        elif config.model_type != 'siglip_vision_model':
            raise ValueError(f'Expected SigLIP FixRes, got {config.model_type!r}. Native Siglip2/NaFlex is outside this adapter contract.')
    elif modality == 'text':
        if config.model_type=='roberta' and family=='roberta':
            # MLM checkpoint has no trained pooler. Do not initialize and use a
            # random pooler merely to satisfy AutoModel's default constructor.
            options['add_pooling_layer']=False
        elif config.model_type != 'deberta-v2':
            raise ValueError(f'Expected DeBERTa-v3 using deberta-v2, got {config.model_type!r}')
    else:
        raise ValueError(f'Unknown encoder modality: {modality!r}')
    model, info = AutoModel.from_pretrained(name, config=config, trust_remote_code=trust,
                                           output_loading_info=True, **options)
    for key in ('missing_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(key):
            raise RuntimeError(f'{modality} backbone {name} incomplete weights: {key}={info[key]}')
    unexpected = info.get('unexpected_keys', [])
    if modality == 'vision' and config.model_type!='vit':
        invalid = [key for key in unexpected if key not in ('logit_bias', 'logit_scale')
                   and not key.startswith('text_model.')]
        if invalid:
            raise RuntimeError(f'Unexpected vision checkpoint weights: {invalid}')
    if modality=='text' and config.model_type=='roberta' and any(not key.startswith('lm_head.') for key in unexpected):
        raise RuntimeError(f'Unexpected RoBERTa checkpoint weights: {unexpected}')
    if unexpected:
        logging.info('%s ignores %d checkpoint keys outside the selected tower: %s', modality, len(unexpected), unexpected)
    return model


def _field(output, name):
    return output.get(name) if isinstance(output, Mapping) else getattr(output, name, None)


def _pooled(output, mask=None, expected_dim=None):
    """Prefer compatible pooled fields; otherwise use FP32 masked-mean hidden states."""
    if expected_dim is not None and (type(expected_dim) is not int or expected_dim < 1):
        raise ValueError('expected_dim must be a positive integer')
    pooled = None
    for key in ('pooler_output', 'image_embeds', 'text_embeds'):
        value = _field(output, key)
        if isinstance(value, torch.Tensor) and value.ndim == 2:
            if expected_dim is None or value.shape[-1] == expected_dim:
                pooled = value
                break
    if pooled is None:
        hidden = output if isinstance(output, torch.Tensor) else _field(output, 'last_hidden_state')
        if hidden is None and isinstance(output, (tuple, list)) and output:
            hidden = output[0]
        if not isinstance(hidden, torch.Tensor) or hidden.ndim not in (2, 3):
            raise RuntimeError('Unsupported transformer output: need compatible pooled features or rank-2/3 hidden states')
        if expected_dim is not None and hidden.shape[-1] != expected_dim:
            raise RuntimeError(f'Encoder width {hidden.shape[-1]} does not match {expected_dim}')
        if hidden.ndim == 2:
            pooled = hidden
        elif hidden.shape[1] == 0:
            raise ValueError('Cannot pool an empty encoder sequence')
        elif mask is None:
            pooled = hidden.float().mean(dim=1)
        else:
            if tuple(mask.shape) != tuple(hidden.shape[:2]):
                raise ValueError('Attention mask shape does not match encoder hidden states')
            weights = mask.to(device=hidden.device, dtype=torch.float32).unsqueeze(-1)
            denominator = weights.sum(dim=1)
            if (denominator <= 0).any():
                raise ValueError('Each text example needs at least one unmasked token')
            pooled = (hidden.float() * weights).sum(dim=1) / denominator
    if not torch.isfinite(pooled).all():
        raise FloatingPointError('Nonfinite pooled encoder features')
    return pooled


def _width(config) -> int:
    width = getattr(config, 'hidden_size', None)
    if type(width) is not int or width < 1:
        raise ValueError('Encoder config must declare positive hidden_size; no default is assumed')
    return width


def _adapter_pool(output,mask,width,policy):
    if policy=='auto':return _pooled(output,mask,expected_dim=width)
    hidden=_field(output,'last_hidden_state')
    if not isinstance(hidden,torch.Tensor) or hidden.ndim!=3 or hidden.shape[-1]!=width or hidden.shape[1]<1:
        raise RuntimeError('Explicit pooling requires compatible last_hidden_state tokens')
    if policy=='cls':
        pooled=hidden[:,0]
        if not torch.isfinite(pooled).all():raise FloatingPointError('Nonfinite CLS features')
        return pooled
    if policy=='masked_mean':return _pooled({'last_hidden_state':hidden},mask,expected_dim=width)
    raise ValueError('Unknown explicit encoder pooling policy')


class DualEncoders(nn.Module):
    def __init__(self, cfg: dict, text_model: nn.Module | None = None, vision_model: nn.Module | None = None):
        """Optional module injection isolates tests; no YAML synthetic-model fallback exists."""
        super().__init__()
        model = cfg['model']
        mode = model.get('fusion_mode', 'bmrga')
        self.use_text, self.use_vision = mode != 'image_only', mode != 'text_only'
        self.text = self.vision = None
        if self.use_text:
            options = _load_options(cfg, 'text')
            trust = options.pop('trust_remote_code')
            self.text = text_model if text_model is not None else _load_auto(
                model['text_id'], trust, modality='text',family=model.get('text_family'), **options)
        vision = None
        if self.use_vision:
            options = _load_options(cfg, 'vision')
            trust = options.pop('trust_remote_code')
            vision = vision_model if vision_model is not None else _load_auto(
                model['vision_id'], trust, modality='vision',family=model.get('vision_family'), **options)
        if model['gradient_checkpointing']:
            for name, backbone in (('text', self.text), ('vision', vision)):
                if backbone is None:
                    continue
                if not getattr(backbone, 'supports_gradient_checkpointing', False):
                    raise RuntimeError(f'{name} backbone does not support requested gradient checkpointing')
                backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={'use_reentrant': model['checkpoint_use_reentrant']})
                logging.info('%s checkpointing enabled | use_reentrant=%s', name, model['checkpoint_use_reentrant'])
        # Drop the unused text tower if a full Siglip model was explicitly injected.
        if vision is not None:
            vision_config = getattr(vision.config, 'vision_config', vision.config)
            self.vision = vision.vision_model if getattr(vision.config, 'model_type', None) == 'siglip' else vision
            self.vision_dim = _width(vision_config)
        else:
            self.vision_dim = None
        self.text_dim = _width(self.text.config) if self.text is not None else None
        self.embed_dim = int(model['embed_dim'])
        self.text_proj = (nn.Sequential(nn.Linear(self.text_dim, self.embed_dim), nn.LayerNorm(self.embed_dim))
                          if self.use_text else None)
        self.vision_proj = (nn.Sequential(nn.Linear(self.vision_dim, self.embed_dim), nn.LayerNorm(self.embed_dim))
                            if self.use_vision else None)
        self._text_trainable = self._vision_trainable = True
        self.text_pooling=model.get('text_pooling','auto')
        self.vision_pooling=model.get('vision_pooling','auto')
        self.set_encoder_trainable(text=not model['freeze_text'], vision=not model['freeze_vision'])
        logging.info('Encoder dimensions text=%s vision=%s shared=%d | fusion=%s',
                     self.text_dim, self.vision_dim, self.embed_dim, mode)

    def set_encoder_trainable(self, *, text: bool | None = None, vision: bool | None = None):
        """Change trainability before optimizer creation; rebuild groups if changed later."""
        for name, enabled in (('text', text), ('vision', vision)):
            if enabled is None:
                continue
            if type(enabled) is not bool:
                raise ValueError('Encoder trainability settings must be boolean')
            backbone = getattr(self, name)
            if backbone is None:
                setattr(self, f'_{name}_trainable', False)
                continue
            backbone.requires_grad_(enabled)
            setattr(self, f'_{name}_trainable', enabled)
            backbone.train(self.training and enabled)
            logging.info('%s encoder trainable=%s', name, enabled)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if self.text is not None and not self._text_trainable:
            self.text.eval()
        if self.vision is not None and not self._vision_trainable:
            self.vision.eval()
        return self

    def forward(self, input_ids, attention_mask, pixel_values, *, return_tokens=False, **extra):
        if self.use_text and (input_ids.ndim != 2 or attention_mask.shape != input_ids.shape):
            raise ValueError('input_ids and attention_mask need matching [batch,length] shapes')
        if self.use_vision and (pixel_values.ndim != 4 or pixel_values.shape[1] != 3 or self.use_text and pixel_values.shape[0]!=input_ids.shape[0]):
            raise ValueError('pixel_values must have shape [batch,3,height,width] matching text batch size')
        if self.use_text and (attention_mask.sum(dim=1) <= 0).any():
            raise ValueError('Each text example needs at least one unmasked token')
        text = vision = t = v = None
        if self.use_text:
            with nullcontext() if self._text_trainable else torch.no_grad():
                text = self.text(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                text_features = _adapter_pool(text,attention_mask,self.text_dim,self.text_pooling)
            t = self.text_proj(text_features)
        if self.use_vision:
            with nullcontext() if self._vision_trainable else torch.no_grad():
                vision = self.vision(pixel_values=pixel_values, return_dict=True)
                vision_features = _adapter_pool(vision,None,self.vision_dim,self.vision_pooling)
            v = self.vision_proj(vision_features)
        expected = (input_ids.shape[0], self.embed_dim)
        for embedding in (t, v):
            if embedding is not None:
                if tuple(embedding.shape) != expected:
                    raise RuntimeError(f'Projected embeddings must have shape {expected}')
                if not torch.isfinite(embedding).all():
                    raise FloatingPointError('Nonfinite projected encoder embeddings')
        if return_tokens:
            if text is None or vision is None:
                raise ValueError('Token-level fusion requires both encoder towers')
            sequences = []
            for output, width, projection, name in ((text, self.text_dim, self.text_proj, 'text'),
                                                     (vision, self.vision_dim, self.vision_proj, 'vision')):
                hidden = _field(output, 'last_hidden_state')
                if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3
                        or hidden.shape[0] != expected[0] or hidden.shape[1] < 1 or hidden.shape[2] != width):
                    raise RuntimeError(f'{name} cross-attention requires encoder last_hidden_state tokens')
                projected = projection(hidden)
                if not torch.isfinite(projected).all():
                    raise FloatingPointError(f'Nonfinite projected {name} tokens')
                sequences.append(projected)
            return t, v, sequences[0], sequences[1]
        return t, v
