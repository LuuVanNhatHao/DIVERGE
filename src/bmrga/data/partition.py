"""Immutable, grouped calibration roles inside the official training split."""
from __future__ import annotations
import hashlib
from collections import Counter, defaultdict
import numpy as np
from torch.utils.data import Dataset

from ..utils.config import path_of
from ..utils.io import lock_fingerprints
from ..utils.runtime import progress
from .schema import fingerprint


class TrainingRole(Dataset):
    def __init__(self, dataset, indices, role):
        self.dataset, self.indices, self.role = dataset, list(indices), role
        self.rows = [dataset.rows[index] for index in self.indices]
        self.split = 'train'

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def get_item(self, index, **kwargs):
        return self.dataset.get_item(self.indices[index], **kwargs)


def training_roles(dataset, cfg):
    if dataset.split != 'train':
        raise ValueError('Calibration roles may only partition official train')
    settings = cfg['training']['curriculum']
    groups, identities, image_cache = defaultdict(list), [], {}
    for index, row in enumerate(progress(dataset.rows, cfg, desc='Bind train calibration roles', unit='sample')):
        path = path_of(row['image_path'])
        if path not in image_cache:
            with path.open('rb') as handle:
                digest = hashlib.sha256()
                while chunk := handle.read(1024*1024):
                    digest.update(chunk)
            image_cache[path] = digest.hexdigest()
        # Sharing an exact image also shares its role, even when text differs.
        group = image_cache[path]
        groups[group].append(index)
        identities.append({'id': row['id'], 'label': row['label'], 'pair_sha256': fingerprint(row), 'image_sha256': group})
    strata = defaultdict(list)
    for group, indices in sorted(groups.items()):
        counts = Counter(dataset.rows[index]['label'] for index in indices)
        strata[min(counts, key=lambda value: (-counts[value], value))].append(group)
    rng = np.random.default_rng(settings['partition_seed'])
    calibration_groups = set()
    for label, values in sorted(strata.items()):
        if len(values) < 2:
            raise ValueError(f'Train class {label} needs at least two independent image groups for CAR')
        count = min(len(values)-1, max(1, round(len(values)*settings['calibration_fraction'])))
        calibration_groups.update(rng.permutation(values)[:count])
    fit, calibration = [], []
    for group, indices in groups.items():
        (calibration if group in calibration_groups else fit).extend(indices)
    roles = {'fit': sorted(fit), 'calibration': sorted(calibration)}
    expected = set(range(cfg['model']['num_classes']))
    for role, indices in roles.items():
        if {dataset.rows[index]['label'] for index in indices} != expected:
            raise ValueError(f'{role} role lacks a configured class; review the grouped partition')
    if set(fit) & set(calibration) or sorted(fit+calibration) != list(range(len(dataset))):
        raise RuntimeError('Calibration partition does not cover train exactly once')
    inventory = {'dataset': cfg['data']['dataset'], 'protocol': cfg['data'].get('split_protocol','official'),
        'partition_seed': settings['partition_seed'], 'calibration_fraction': settings['calibration_fraction'],
        'samples': identities, 'roles': {name: [dataset.rows[i]['id'] for i in indices] for name, indices in roles.items()}}
    lock = lock_fingerprints(path_of(settings['partition_file']), inventory, 'official_train_calibration_roles')
    return {name: TrainingRole(dataset, indices, name) for name, indices in roles.items()}, lock['sha256']
