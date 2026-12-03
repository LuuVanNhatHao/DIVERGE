"""Run an immutable numerical checkout with the current read-only reporter.

The source snapshot contains code only. Project data/output paths and the Python
environment stay unchanged. No checkpoint, protocol or source hash is rewritten.
"""
from __future__ import annotations
import copy
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import re
import subprocess
import sys
import tarfile
import tempfile
from uuid import uuid4

import yaml

from ..utils.config import ROOT,path_of
from ..utils.io import dump_yaml
from ..utils.runtime import progress


OPERATIONAL=('action','reporting','continue_on_error','cleanup_checkpoints','retention','execution')
# These files orchestrate execution/validate the new operational setting. They
# are not used by the pinned numerical process. Every other non-reporting byte
# must match the selected checkout, including all model/data/engine utilities.
CONTROLLER={'src/bmrga/experiments/diverge.py','src/bmrga/experiments/source_execution.py',
            'src/bmrga/utils/diverge_config.py'}


def validate_execution(settings):
    if (not isinstance(settings,dict) or set(settings)!={'source_revision','cache_dir','audit_subdir'} or
            not isinstance(settings['source_revision'],str) or not re.fullmatch('[0-9a-f]{7,40}',settings['source_revision'])):
        raise ValueError('DIVERGE execution requires an immutable source_revision, cache_dir and audit_subdir')
    cache=path_of(settings['cache_dir']).resolve()
    if cache==(ROOT/'outputs').resolve() or not cache.is_relative_to((ROOT/'outputs').resolve()):
        raise ValueError('Numerical source cache must be a dedicated directory under outputs')
    name=settings['audit_subdir']
    if not isinstance(name,str) or not re.fullmatch('[a-z][a-z0-9_]*',name):
        raise ValueError('Execution audit_subdir must be one confined directory name')


def canonical_protocol(cfg):
    value=copy.deepcopy(cfg)
    for name in OPERATIONAL:value['experiments']['diverge'].pop(name,None)
    return value


def source_files(root):
    return sorted((root/'src/bmrga').rglob('*.py'))+sorted((root/'scripts').glob('*.py'))+[root/'requirements.txt']


def source_hash(root):
    digest=hashlib.sha256()
    for path in source_files(root):
        if path.is_symlink() or not path.is_file():raise ValueError('Numerical source must contain regular code files')
        for payload in (path.relative_to(root).as_posix().encode('utf8'),path.read_bytes()):
            digest.update(len(payload).to_bytes(8,'big'));digest.update(payload)
    return digest.hexdigest()


def _git(*arguments):
    result=subprocess.run(['git','-c',f'safe.directory={ROOT.as_posix()}','-C',str(ROOT),*arguments],
                          capture_output=True,check=False)
    if result.returncode:
        raise RuntimeError('Cannot read pinned numerical source from local Git: '+result.stderr.decode('utf8',errors='replace').strip())
    return result.stdout


def materialize_source(settings,cfg):
    """Extract local Git bytes safely, then independently recompute source ID."""
    validate_execution(settings)
    revision=_git('rev-parse','--verify',settings['source_revision']+'^{commit}').decode().strip()
    if not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('Pinned Git revision did not resolve to an immutable commit ID')
    cache=path_of(settings['cache_dir']).resolve();cache.mkdir(parents=True,exist_ok=True)
    destination=cache/revision
    if not destination.resolve().is_relative_to(cache):raise ValueError('Numerical source destination escapes cache')
    archive=_git('archive','--format=tar',revision,'src/bmrga','scripts','requirements.txt')
    expected={}
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        members=bundle.getmembers()
        for member in members:
            name=PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or member.issym() or member.islnk():
                raise ValueError('Pinned source archive contains unsafe paths or links')
            if member.isdir():continue
            if not member.isfile():raise ValueError('Pinned source archive must contain regular files')
            allowed=(member.name=='requirements.txt' or member.name.startswith(('src/bmrga/','scripts/')))
            if not allowed:raise ValueError('Pinned source archive escapes its code inventory')
            expected[member.name]=bundle.extractfile(member).read()
    if destination.is_symlink():raise ValueError('Numerical source cache cannot be a symlink')
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix='.source-',dir=cache) as temporary:
            staging=Path(temporary).resolve()
            if not staging.is_relative_to(cache):raise ValueError('Source staging directory escapes cache')
            payload=staging/'code';payload.mkdir()
            for name,data in progress(expected.items(),cfg,desc='Cache pinned numerical code',unit='file'):
                target=payload/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            if not destination.exists():payload.rename(destination)
    observed={path.relative_to(destination).as_posix() for path in destination.rglob('*') if path.is_file()}
    if observed!=set(expected):raise ValueError('Cached numerical source inventory changed; preserve it for inspection')
    for name,data in progress(expected.items(),cfg,desc='Verify pinned numerical code',unit='file'):
        target=destination/name
        if target.is_symlink() or target.read_bytes()!=data:raise ValueError('Cached numerical source bytes changed')
    return destination,revision,source_hash(destination)


def verify_numerical_compatibility(snapshot):
    """Reject numerical edits instead of silently running an older algorithm."""
    def inventory(root):
        return {p.relative_to(root).as_posix():p.read_bytes() for p in source_files(root)
                if p.relative_to(root).as_posix() not in CONTROLLER and
                not p.relative_to(root).as_posix().startswith('src/bmrga/reporting/')}
    if inventory(ROOT)!=inventory(snapshot):
        raise ValueError('Current numerical code differs from the pinned source; register an explicit new-source protocol')


def verify_registration(cfg,numerical_source):
    path=path_of(cfg['experiments']['diverge']['output_dir'])/'protocol.yaml'
    if not path.exists():return
    if path.is_symlink():raise ValueError('Protocol registration cannot be a symlink')
    record=yaml.safe_load(path.read_text(encoding='utf8'))
    unsigned={key:value for key,value in record.items() if key!='sha256'}
    seal=hashlib.sha256(json.dumps(unsigned,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if record.get('sha256')!=seal or record.get('purpose')!='diverge_completion_protocol':
        raise ValueError('Existing DIVERGE protocol seal is invalid')
    fingerprints=record['fingerprints']
    if fingerprints['configuration']!=canonical_protocol(cfg):
        raise ValueError('Scientific configuration differs from the registered protocol; source delegation cannot change it')
    if fingerprints['source_sha256']!=numerical_source:
        raise ValueError('Pinned numerical source does not match the existing protocol; no locks or results were changed')


BOOTSTRAP=r'''
import json, pathlib, sys
payload=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf8'))
source=pathlib.Path(payload['source_root']);project=pathlib.Path(payload['project_root'])
sys.path.insert(0,str(source/'src'))
import bmrga.utils.config as config
# Data, output and configuration belong to the original project. Source hashing
# belongs to the actual immutable code tree imported by this fresh process.
config.ROOT=project
import bmrga.engine.checkpoint as checkpoint
checkpoint.ROOT=source
if checkpoint.source_identity()!=payload['numerical_source_sha256']:
    raise ValueError('Loaded numerical source differs from the verified snapshot')
from bmrga.experiments.diverge import run_suite
import bmrga.reporting.diverge as reporting
for name,module in list(sys.modules.items()):
    filename=getattr(module,'__file__',None)
    if name.startswith('bmrga') and filename and not pathlib.Path(filename).resolve().is_relative_to(source/'src'):
        raise ValueError('Numerical process imported code from another checkout')
def current_reporter(_cfg):
    # Commit an actual handoff request. The current controller must export it
    # after this numerical process exits, releasing encoder/optimizer memory.
    request={'reporter_config':payload['reporter_config'],'controller_source_sha256':payload['controller_source_sha256']}
    pathlib.Path(payload['report_request']).write_text(json.dumps(request),encoding='utf8')
    return {'status':'requested_current_reporter','request':payload['report_request']}
reporting.export_tables=current_reporter
cfg=config.read_config(payload['training_config'])
result=run_suite(cfg)
pathlib.Path(payload['result_path']).write_text(json.dumps(result,allow_nan=False),encoding='utf8')
'''


def run_pinned_source(cfg):
    """Keep original model provenance while independently updating reports."""
    suite=cfg['experiments']['diverge'];settings=suite.get('execution')
    if settings is None:return None
    snapshot,revision,numerical=materialize_source(settings,cfg)
    verify_numerical_compatibility(snapshot)
    verify_registration(cfg,numerical)
    from ..engine.checkpoint import source_identity
    root=path_of(suite['output_dir']).resolve()
    audit=root/settings['audit_subdir']/uuid4().hex
    if not audit.resolve().is_relative_to(root):raise ValueError('Execution audit escapes suite')
    audit.mkdir(parents=True)
    training=copy.deepcopy(cfg);training['experiments']['diverge'].pop('execution')
    dump_yaml(audit/'training.yaml',training);dump_yaml(audit/'reporter.yaml',cfg)
    payload={'source_root':str(snapshot),'project_root':str(ROOT),'numerical_source_sha256':numerical,
        'controller_source_sha256':source_identity(),'training_config':str(audit/'training.yaml'),
        'reporter_config':str(audit/'reporter.yaml'),'result_path':str(audit/'numerical_result.json'),
        'report_request':str(audit/'report_request.json')}
    request=audit/'request.json';request.write_text(json.dumps(payload),encoding='utf8')
    receipt={'status':'running','source_git_revision':revision,**payload,
        'started_utc':datetime.now(timezone.utc).isoformat(),'python_executable':sys.executable,
        'scientific_configuration_sha256':hashlib.sha256(json.dumps(canonical_protocol(cfg),sort_keys=True).encode()).hexdigest()}
    dump_yaml(audit/'execution.yaml',receipt)
    print(f'Numerical source pinned: {revision} | sha256={numerical}',flush=True)
    print(f'Project data/output unchanged: {ROOT}; current reporter runs after numerical completion',flush=True)
    try:
        completed=subprocess.run([sys.executable,'-B','-c',BOOTSTRAP,str(request)],cwd=ROOT,check=False)
    except BaseException:
        dump_yaml(audit/'execution.yaml',{**receipt,'status':'interrupted','finished_utc':datetime.now(timezone.utc).isoformat()})
        raise
    dump_yaml(audit/'execution.yaml',{**receipt,'status':'numerical_complete' if completed.returncode==0 else 'failed',
        'returncode':completed.returncode,'finished_utc':datetime.now(timezone.utc).isoformat()})
    if completed.returncode:raise RuntimeError(f'Registered numerical execution exited with code {completed.returncode}; see {audit}')
    result=json.loads(Path(payload['result_path']).read_text(encoding='utf8'))
    if suite['action']!='plan':
        try:
            request=json.loads((audit/'report_request.json').read_text(encoding='utf8'))
            expected={key:payload[key] for key in ('reporter_config','controller_source_sha256')}
            if request!=expected or source_identity()!=payload['controller_source_sha256']:
                raise ValueError('Reporter request or current code changed after numerical execution')
            from ..reporting.diverge import export_tables
            result['report']=export_tables(cfg)
        except BaseException:
            dump_yaml(audit/'execution.yaml',{**receipt,'status':'report_failed',
                'finished_utc':datetime.now(timezone.utc).isoformat()})
            raise
    (audit/'result.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
    dump_yaml(audit/'execution.yaml',{**receipt,'status':'complete','returncode':0,
        'finished_utc':datetime.now(timezone.utc).isoformat(),'result_file':'result.json'})
    return {**result,'execution_receipt':str(audit/'execution.yaml')}
