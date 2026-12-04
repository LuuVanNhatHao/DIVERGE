"""Version-separated numerical identities and atomic immutable artifact records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import importlib.metadata

from tools.diverge_core.common import (ROOT, digest, file_hash, project_path, read_yaml,
    read_sealed, sealed, write_json, write_immutable, writer_lock, regular_path)


def source_manifest():
    # V1 itself is untouched. Its reporting code is not a v2 numerical dependency.
    files=[*ROOT.glob('src/diverge_v2/*.py'),*ROOT.glob('src/bmrga/models/*.py'),
           *ROOT.glob('src/bmrga/data/*.py'),*ROOT.glob('src/bmrga/utils/*.py'),
           *ROOT.glob('src/bmrga/engine/*.py'),ROOT/'requirements.txt',ROOT/'tools/diverge_core/common.py']
    excluded={'src/diverge_v2/reporting.py','src/diverge_v2/statistics.py','src/diverge_v2/profiling.py','src/diverge_v2/registry.py','src/diverge_v2/cli.py'}
    inventory={p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(set(files))
               if p.relative_to(ROOT).as_posix() not in excluded}
    result=subprocess.run(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],capture_output=True,text=True)
    revision=result.stdout.strip() if result.returncode==0 else None
    from bmrga.engine.checkpoint import source_identity
    reporter=[ROOT/'src/diverge_v2/reporting.py',ROOT/'src/diverge_v2/statistics.py',ROOT/'src/diverge_v2/profiling.py',ROOT/'src/bmrga/reporting/export.py']
    return {'mechanism':'diverge_v2','numerical_sha256':digest(inventory),'files':inventory,
            'git_revision':revision,'legacy_inventory_sha256':source_identity(),
            'reporter_sha256':digest({p.relative_to(ROOT).as_posix():file_hash(p) for p in reporter if p.is_file()})}


def numerical_environment():
    result={}
    for name in ('torch','transformers','tokenizers','numpy','scipy','scikit-learn','Pillow','sentencepiece'):
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    return result


def root_of(cfg):
    return project_path(cfg['output_root'])/cfg['protocol_id']


def config_identity(cfg,base):
    return digest({'v2':cfg,'reference_data':base['data'],'reference_model':base['model'],
                   'runtime':base['training'],'project_rng':{k:base['project'][k] for k in ('deterministic',)}})


def record_files(root, paths):
    return {str(Path(p).relative_to(root).as_posix()):file_hash(regular_path(Path(p),root)) for p in paths}


def verify_files(root, inventory):
    for name,expected in inventory.items():
        if file_hash(regular_path(root/name,root))!=expected:raise ValueError('V2 artifact bytes differ: '+name)


def write_csv(path,rows):
    import csv
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError('Empty scientific tables require explicit pending records')
    print(f'Serialize v2 {path.name}: {len(rows)} records',flush=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:(json.dumps(v,sort_keys=True,allow_nan=False) if isinstance(v,(dict,list,tuple)) else v) for k,v in row.items()})


def read_csv(path):
    import csv
    with Path(path).open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))
