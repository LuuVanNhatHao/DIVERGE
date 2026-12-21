"""Executable source fingerprints and scientific result tables."""

from __future__ import annotations


import json

from pathlib import Path

import subprocess

import importlib.metadata

from diverge.records import (
    ROOT,
    digest,
    file_hash,
    read_sealed,
    sealed,
    write_json,
    write_immutable,
    regular_path,
)

def numerical_environment():
    result={}
    for name in ('torch','transformers','tokenizers','numpy','scipy','scikit-learn','Pillow','sentencepiece'):
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    return result

def config_identity(cfg,base):
    return digest({'model':cfg,'reference_data':base['data'],'reference_model':base['model'],
                   'runtime':base['training'],'project_rng':{k:base['project'][k] for k in ('deterministic',)}})

def verify_files(root, inventory):
    for name,expected in inventory.items():
        if file_hash(regular_path(root/name,root))!=expected:raise ValueError('DIVERGE artifact bytes differ: '+name)

def write_csv(path,rows):
    import csv
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Empty scientific tables require explicit pending records')
    print(f'Serialize DIVERGE {path.name}: {len(rows)} records',flush=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:(json.dumps(v,sort_keys=True,allow_nan=False) if isinstance(v,(dict,list,tuple)) else v) for k,v in row.items()})

def read_csv(path):
    import csv
    with Path(path).open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))


def source_manifest():
    paths = sorted((ROOT/'src/diverge').rglob('*.py'))
    inventory = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths
                 if not path.stem.startswith('correction')}
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True, check=False)
    identity = digest(inventory)
    return {'files': inventory, 'training_files': inventory, 'training_sha256': identity,
            'numerical_sha256': identity,
            'git_revision': revision.stdout.strip() if revision.returncode == 0 else None}


def require_source(expected, current):
    if expected != current['numerical_sha256']:
        raise ValueError('Checkpoint source differs from the study registration')
