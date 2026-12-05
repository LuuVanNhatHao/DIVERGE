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
    excluded={'src/diverge_v2/reporting.py','src/diverge_v2/phase_b_reporting.py','src/diverge_v2/statistics.py','src/diverge_v2/profiling.py','src/diverge_v2/registry.py','src/diverge_v2/cli.py'}
    inventory={p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(set(files))
               if p.relative_to(ROOT).as_posix() not in excluded}
    result=subprocess.run(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],capture_output=True,text=True)
    revision=result.stdout.strip() if result.returncode==0 else None
    from bmrga.engine.checkpoint import source_identity
    reporter=[ROOT/'src/diverge_v2/reporting.py',ROOT/'src/diverge_v2/phase_b_reporting.py',ROOT/'src/diverge_v2/statistics.py',ROOT/'src/diverge_v2/profiling.py',ROOT/'src/bmrga/reporting/export.py']
    post_training={'activation.py','controller.py','diagnostics.py','evaluation.py','phase_b_evaluation.py','matching.py','phase_b.py',
                   'phase_b_audit.py','phase_b_lifecycle.py','phase_b_membership.py','phase_b_preflight.py','phase_b_retention.py','phase_b_verification.py','phase_b_replay.py','reference.py','probes.py'}
    training={name:value for name,value in inventory.items()
              if not (name.startswith('src/diverge_v2/') and Path(name).name in post_training)}
    dispatch_files=[ROOT/'src/diverge_v2/registry.py',ROOT/'src/diverge_v2/cli.py',ROOT/'tools/diverge_v2.py']
    dispatch={p.relative_to(ROOT).as_posix():file_hash(p) for p in dispatch_files}
    evaluation={**{name:value for name,value in inventory.items() if not name.endswith('/phase_b_audit.py')},**dispatch}
    return {'mechanism':'diverge_v2','numerical_sha256':digest(inventory),'files':inventory,
            'training_sha256':digest(training),'training_files':training,
            'evaluation_sha256':digest(evaluation),'evaluation_files':evaluation,
            'orchestration_sha256':digest(dispatch),
            'git_revision':revision,'legacy_inventory_sha256':source_identity(),
            'reporter_sha256':digest({p.relative_to(ROOT).as_posix():file_hash(p) for p in reporter if p.is_file()})}


def bound_source(cfg):
    source=source_manifest()
    if 'phase_b' in cfg:
        source={**source,'full_numerical_sha256':source['numerical_sha256'],
                'numerical_sha256':source['training_sha256'],'files':source['training_files']}
    return source


def numerical_environment():
    result={}
    for name in ('torch','transformers','tokenizers','numpy','scipy','scikit-learn','Pillow','sentencepiece'):
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    return result


def probe_precision_patch(previous, current):
    """Recognize only the published, reviewed probe hotfix, never arbitrary edits.

    Keep the full current byte identity. The descriptor authorizes a specific
    old/new pair; it does not declare their complete source hashes identical.
    """
    descriptor=read_sealed(ROOT/'docs/verification/diverge_v2_probe_precision_patch.json')
    origin=descriptor['origins'].get(previous['numerical_sha256'])
    changed={name:{'before':previous['files'].get(name),'after':current['files'].get(name)}
             for name in set(previous['files'])|set(current['files'])
             if previous['files'].get(name)!=current['files'].get(name)}
    if (descriptor['kind']!='post_training_probe_precision' or origin is None or
        digest(previous['files'])!=previous['numerical_sha256'] or
        digest(current['files'])!=current['numerical_sha256'] or
        descriptor['execution_source_sha256']!=current['numerical_sha256'] or
        previous['legacy_inventory_sha256']!=current['legacy_inventory_sha256'] or
        changed!=origin['changes']):
        raise ValueError('Source changes exceed the reviewed post-training probe precision patch')
    return descriptor


def source_continuation(expected, location, current=None):
    """Validate an explicit diagnostic-continuation receipt near a run/checkpoint.

    None means an exact source match. A differing source requires an immutable
    original inventory, the installed exact patch descriptor and a researcher-
    invoked repair receipt. Config/data/role/recipe/environment guards stay intact.
    """
    current=source_manifest() if current is None else current
    if expected==current['numerical_sha256']:return None
    location=Path(location).resolve()
    for root in (location,*location.parents):
        path=root/'source_continuations'/(expected+'_to_'+current['numerical_sha256']+'.json')
        # Phase-export copies are evidence, not protocol roots. Keep searching
        # for the canonical receipt beside the actual role/source inventories.
        if not path.is_file() or not (root/'data_roles.json').is_file():continue
        record=read_sealed(path)
        original_path=regular_path(root/'source_manifests'/(expected+'.json'),root)
        original=json.loads(original_path.read_text(encoding='utf8'))
        descriptor=probe_precision_patch(original,current)
        if (record.get('kind')!='post_training_probe_precision' or
            record.get('original_source_sha256')!=expected or
            record.get('execution_source_sha256')!=current['numerical_sha256'] or
            record.get('patch_sha256')!=descriptor['sha256'] or
            record.get('original_inventory_file_sha256')!=file_hash(original_path) or
            record.get('plan_sha256')!=read_sealed(root/record['phase']/'plan.json')['sha256'] or
            record.get('roles_sha256')!=read_sealed(root/'data_roles.json')['sha256']):
            raise ValueError('Diagnostic source continuation is not bound to the original protocol')
        return record
    raise ValueError('V2 numerical source changed; explicit verified diagnostic continuation is required')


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
