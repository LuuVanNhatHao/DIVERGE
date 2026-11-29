"""Shared positive-definite metric and exact prototype-classifier primitives."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class PrototypeMetric(nn.Module):
    def __init__(self, dim, classes, subprototypes, rank, params):
        super().__init__()
        if any(type(x) is not int for x in (dim, classes, subprototypes, rank)):
            raise ValueError('Geometry dimensions must be integers')
        if dim < 2 or classes not in (2, 3, 4) or not 2 <= subprototypes <= 16 or not 1 <= rank <= dim:
            raise ValueError('Require dim>=2, classes=2..4, subprototypes=2..16, rank=1..dim')
        self.classes, self.k, self.rank, self.dim = classes, subprototypes, rank, dim
        self.temperature = float(params['prototype_softmin_temperature'])
        self.eps = float(params['metric_epsilon'])
        self.base_offset = float(params['base_weight_offset'])
        self.stability_thresh = float(params['margin_stability_threshold'])
        self.drift_budget_fraction = float(params.get('drift_budget_fraction', .45))
        prototype_std = float(params['prototype_init_std'])
        self.prototypes_t = nn.Parameter(torch.randn(classes, subprototypes, dim) * prototype_std)
        self.prototypes_v = nn.Parameter(torch.randn(classes, subprototypes, dim) * prototype_std)
        self.basis_t = nn.Parameter(torch.empty(dim, rank))
        self.basis_v = nn.Parameter(torch.empty(dim, rank))
        nn.init.orthogonal_(self.basis_t)
        nn.init.orthogonal_(self.basis_v)
        self.raw_base_t = nn.Parameter(torch.full((rank,), float(params['base_weight_init'])))
        self.raw_base_v = nn.Parameter(torch.full((rank,), float(params['base_weight_init'])))
        self.anchors = classes * subprototypes

    @staticmethod
    def _finite(name, *tensors):
        # Reduce on the device and synchronize once, rather than once per tensor.
        if tensors and not torch.stack([torch.isfinite(value).all() for value in tensors]).all():
            raise FloatingPointError(f'Nonfinite {name} in BMRGA geometry')

    @staticmethod
    def _expand_base(base, batch):
        if base.ndim == 1:
            return base.unsqueeze(0).expand(batch, -1)
        if base.ndim == 2 and base.shape[0] == batch:
            return base
        raise ValueError('Base weights must have shape [rank] or [batch,rank]')

    def _anchors(self, z, prototypes, basis):
        """D(w)=Qw+offset for M=(d/r) Uhat diag(w) Uhat^T+eps I."""
        proto = F.normalize(prototypes, dim=-1)
        basis = F.normalize(basis, dim=0)
        diff = z[:, None, None, :] - proto[None, :, :, :]
        projection = torch.einsum('bckd,dr->bckr', diff, basis)
        q = projection.square() * (self.dim / self.rank)
        offset = self.eps * diff.square().sum(dim=-1)
        return q.flatten(1, 2), offset.flatten(1, 2)

    def _drift_data(self, q, offset, base):
        """Two linear hinges per anchor bound actual softmin logit changes."""
        base=self._expand_base(base,len(q))
        logits=self._class_logits(torch.einsum('bar,br->ba',q,base)+offset)
        top=logits.topk(2,dim=-1)
        margin=top.values[:,0]-top.values[:,1]
        selected=((margin>=self.stability_thresh)&(margin>0)).to(q.dtype)
        budget=self.drift_budget_fraction*margin
        qb=torch.einsum('bar,br->ba',q,base)
        return {'coeff':torch.cat((-q,q),dim=1),
            'target':torch.cat((-qb-budget[:,None],qb-budget[:,None]),dim=1),
            'selected':selected,'winner':top.indices[:,0],
            'baseline_margin':margin,'drift_budget':budget}

    @staticmethod
    def _project(weights, problem):
        return torch.maximum(torch.minimum(weights, problem['upper']), problem['lower'])

    def _class_logits(self, distances):
        shape = (distances.shape[0], self.classes, self.k)
        return self.temperature * torch.logsumexp(-distances.reshape(shape) / self.temperature, dim=-1)
