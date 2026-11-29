"""Deterministic, label-free modality corruptions for controlled evaluation."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
from numbers import Real

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset


KINDS = ('text_mask', 'text_truncate', 'image_blur', 'image_noise', 'image_jpeg')


def _seed(value):
    if type(value) is not int or not 0 <= value <= 2**64-1:
        raise ValueError('Corruption seed must be a uint64 integer')
    return value


def _severity(value, *, normalized=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError('Corruption severity must be finite and nonnegative')
    if normalized and value > 1:
        raise ValueError('Normalized corruption severity must lie in [0,1]')
    return float(value)


def condition_seed(seed, split, sample_id, condition):
    """Derive per-example randomness independently of batch order and workers."""
    _seed(seed)
    if not isinstance(split, str) or not split or sample_id is None or not str(sample_id):
        raise ValueError('Corruption seed identity requires split and sample ID')
    encoded = json.dumps([seed, split, str(sample_id), condition], sort_keys=True,
                         ensure_ascii=False, allow_nan=False).encode('utf8')
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'big')


def degrade_image(image, kind, severity, seed, *, jpeg_quality=None):
    """Return a new RGB image, before model-specific image processing.

    Blur severity is Gaussian radius in pixels; noise severity is standard
    deviation on a [0,1] pixel scale. JPEG severity is a normalized curve
    coordinate: its actual integer quality must be supplied explicitly by YAML.
    Severity zero is an exact RGB identity for every image corruption.
    """
    if not isinstance(image, Image.Image) or kind not in KINDS[2:]:
        raise ValueError('Image corruption requires a PIL image and an image kind')
    severity = _severity(severity, normalized=kind in ('image_noise', 'image_jpeg'))
    _seed(seed)
    if jpeg_quality is not None and (kind != 'image_jpeg' or type(jpeg_quality) is not int
                                     or not 1 <= jpeg_quality <= 100):
        raise ValueError('JPEG quality must be an integer in [1,100], for image_jpeg only')
    source = image.convert('RGB').copy()
    if severity == 0:
        return source
    if kind == 'image_blur':
        return source.filter(ImageFilter.GaussianBlur(radius=severity))
    if kind == 'image_noise':
        pixels = np.asarray(source, dtype=np.float64)
        noise = np.random.default_rng(seed).normal(0., severity*255., size=pixels.shape)
        return Image.fromarray(np.clip(np.rint(pixels+noise), 0, 255).astype(np.uint8))
    if jpeg_quality is None:
        raise ValueError('Nonzero JPEG corruption requires explicit jpeg_quality from YAML')
    buffer = io.BytesIO()
    source.save(buffer, format='JPEG', quality=jpeg_quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        compressed.load()
        return compressed.convert('RGB').copy()


def degrade_tokens(input_ids, attention_mask, kind, severity, seed, mask_token_id, special_token_ids):
    """Corrupt one padded token sequence without changing special token IDs.

    Severity is the fraction of attended non-special tokens to mask/remove,
    rounded down. Truncation clears attention on suffix tokens, retaining shape
    and at least one attended token. Input tensors and global RNGs are unchanged.
    """
    if (not isinstance(input_ids, torch.Tensor) or not isinstance(attention_mask, torch.Tensor)
            or input_ids.ndim != 1 or input_ids.numel() == 0
            or input_ids.shape != attention_mask.shape
            or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.device != attention_mask.device
            or not bool(((attention_mask == 0) | (attention_mask == 1)).all())
            or not bool(attention_mask.any()) or bool((input_ids < 0).any())):
        raise ValueError('Token corruption requires aligned nonempty integer IDs and binary attention')
    if kind not in KINDS[:2]:
        raise ValueError('Unknown text corruption kind')
    severity = _severity(severity, normalized=True); _seed(seed)
    specials = list(special_token_ids)
    if any(type(value) is not int or value < 0 for value in specials):
        raise ValueError('Special token IDs must be nonnegative integers')
    ids, mask = input_ids.clone(), attention_mask.clone()
    if severity == 0:
        return ids, mask
    eligible = [i for i, (token, active) in enumerate(zip(ids.detach().cpu().tolist(), mask.cpu().tolist()))
                if active and token not in specials]
    count = int(severity*len(eligible))
    if kind == 'text_mask':
        if type(mask_token_id) is not int or mask_token_id < 0:
            raise ValueError('Mask corruption requires a valid tokenizer mask_token_id')
        chosen = np.random.default_rng(seed).choice(eligible, size=count, replace=False).tolist()
        if chosen:
            ids[chosen] = mask_token_id
    else:
        count = min(count, int(mask.sum())-1)
        if count:
            mask[eligible[-count:]] = 0
    return ids, mask


class PerturbedDataset(Dataset):
    """Picklable wrapper preserving source identities, labels and clean rows."""
    def __init__(self, base, condition, seed):
        if (not isinstance(condition, dict) or set(condition)-{'kind', 'severity', 'jpeg_quality'}
                or not {'kind', 'severity'}.issubset(condition) or condition['kind'] not in KINDS):
            raise ValueError('Corruption condition requires a known kind and explicit severity')
        self.base, self.seed = base, _seed(seed)
        self.condition = dict(condition)
        self.condition['severity'] = _severity(condition['severity'], normalized=condition['kind'] != 'image_blur')
        quality = condition.get('jpeg_quality')
        if quality is not None and (condition['kind'] != 'image_jpeg' or type(quality) is not int
                                    or not 1 <= quality <= 100):
            raise ValueError('Invalid explicit JPEG quality')
        if condition['kind'] == 'image_jpeg' and self.condition['severity'] > 0 and quality is None:
            raise ValueError('JPEG condition must declare jpeg_quality')
        self.rows, self.split = base.rows, base.split
        self.cfg = base.cfg
        mode = self.cfg.get('model', {}).get('fusion_mode', 'bmrga')
        self.modality_active = not (
            condition['kind'].startswith('text_') and mode == 'image_only'
            or condition['kind'].startswith('image_') and mode == 'text_only')
        if not self.modality_active:
            logging.info('Corruption %s is an identity for %s: the target modality is absent',
                         condition['kind'], mode)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        if not self.modality_active:
            return self.base[index]
        seed = condition_seed(self.seed, self.split, self.rows[index]['id'], self.condition)
        kind, severity = self.condition['kind'], self.condition['severity']
        if kind.startswith('image_'):
            return self.base.get_item(index, image_transform=lambda image: degrade_image(
                image, kind, severity, seed, jpeg_quality=self.condition.get('jpeg_quality')))
        item = dict(self.base[index])
        item['input_ids'], item['attention_mask'] = degrade_tokens(
            item['input_ids'], item['attention_mask'], kind, severity, seed,
            getattr(self.base.tokenizer, 'mask_token_id', None),
            getattr(self.base.tokenizer, 'all_special_ids', []))
        return item
