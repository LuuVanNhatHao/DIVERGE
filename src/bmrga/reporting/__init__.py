"""Normalized, attributable evidence shared by every paper-table renderer."""
from __future__ import annotations

from dataclasses import dataclass,field
from typing import Any


@dataclass(frozen=True,order=True)
class ExperimentKey:
    dataset:str
    method:str
    encoder_regime:str
    mechanism_version:str
    seed:int
    split:str
    checkpoint_sha256:str
    intervention:str='full'
    solver_budget:int|None=None
    protocol_sha256:str=''


@dataclass(frozen=True)
class EvidenceRecord:
    key:ExperimentKey
    metrics:dict[str,Any]
    provenance:dict[str,Any]
    samples:tuple[dict,...]=()
    diagnostics:dict[str,Any]=field(default_factory=dict)


@dataclass
class EvidenceBundle:
    records:list[EvidenceRecord]=field(default_factory=list)
    dataset_statistics:list[dict]=field(default_factory=list)
    sources:list[dict]=field(default_factory=list)
    statuses:list[dict]=field(default_factory=list)
    published:list[dict]=field(default_factory=list)


def load_evidence(config_path_or_cfg,*,strict=True):
    """Read measured predictions without model construction or development targets."""
    from .loading import load_evidence as load
    return load(config_path_or_cfg,strict=strict)


__all__=['ExperimentKey','EvidenceRecord','EvidenceBundle','load_evidence']
