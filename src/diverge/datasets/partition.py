"""Immutable, grouped calibration roles inside the official training split."""

from __future__ import annotations


from torch.utils.data import Dataset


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
