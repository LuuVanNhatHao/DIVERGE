"""Run one explicit Phase B action using: python tools/diverge_v2_phase_b.py job.yaml.

A scientific model YAML performs source audit only. Job YAMLs select a single
action and pass typed arguments to the existing, unchanged approval gates.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

from tools.diverge_core.common import read_yaml,project_path

JOB_MECHANISM='diverge_v2_phase_b_job'
OPTIONS={
    'audit':set(), 'audit-phase-a':{'results','remote_verification'},
    'audit-membership':{'remote_verification'}, 'plan':{'candidate','core_amendment'}, 'preflight':{'core_amendment'},
    'prepare-development':{'run_ids'}, 'prepare-replay':{'run_ids','results'},
    'replay-development':{'run_ids','results','approval','remote_verification'},
    'prepare-selection':{'candidate','core_amendment','archive_root'}, 'approve':{'request','researcher','rationale','accept'},
    'freeze':{'candidate','approval','core_amendment'}, 'train':{'run_ids','seeds','resume','approval','core_amendment'},
    'prepare-evaluation':{'run_ids'}, 'authorize-evaluation':{'approval'},
    'evaluate':{'run_ids','seeds','resume'}, 'diagnostics':{'run_ids','seeds','resume'},
    'status':set(), 'verify':{'remote_verification'}, 'report':set(), 'export':set(),
    'verify-numerics':{'results','remote_verification'}, 'smoke':{'device','max_samples','max_steps'},
    'storage-plan':{'candidate','core_amendment','archive_root'}, 'export-development-review':{'remote_verification'},
    'approve-core-amendment':{'researcher','rationale','accept'},
}
FLAGS={'resume','remote_verification','accept'}
STRINGS={'candidate','approval','request','researcher','rationale','results','device','core_amendment','archive_root'}


def text_value(value,name):
    if not isinstance(value,str) or not value.strip():raise ValueError(f'{name} must be a nonempty string')
    def replace(match):
        variable=match.group(1);resolved=os.environ.get(variable)
        if not resolved or not resolved.strip():resolved=match.group(2)
        if not resolved or not resolved.strip():raise ValueError(f'Set {variable} or replace ${{{variable}}} in the job YAML')
        return resolved
    result=re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^{}]*))?\}',replace,value)
    if '${' in result:raise ValueError(f'Invalid environment reference in {name}')
    return result


def arguments(path):
    path=project_path(path)
    if path.suffix.lower() not in ('.yaml','.yml'):raise ValueError('Supply exactly one YAML configuration file')
    document=read_yaml(path)
    if document.get('mechanism')!=JOB_MECHANISM:
        from diverge_v2.config import load
        cfg,_=load(path)
        if 'phase_b' not in cfg:raise ValueError('This entry point accepts Phase B configs only')
        return ['audit','--config',str(path),'--phase','development']
    expected={'schema_version','mechanism','config','action','phase','options'}
    if set(document)!=expected or type(document['schema_version']) is not int or document['schema_version']!=1:
        raise ValueError('Phase B job requires exactly schema_version, mechanism, config, action, phase, options')
    action=document['action'];phase=document['phase'];options=document['options']
    if not isinstance(action,str) or action not in OPTIONS:raise ValueError('Unknown or unsupported Phase B job action')
    if phase not in ('development','core'):raise ValueError('Job phase must be development or core; Phase C is separate')
    if not isinstance(options,dict) or set(options)-OPTIONS[action]:raise ValueError('Unknown or inapplicable job options')
    if action in ('evaluate','diagnostics','prepare-evaluation','authorize-evaluation') and phase!='core':
        raise ValueError('Official evaluation actions require phase core; development never opens official test')
    if action in ('prepare-development','prepare-replay','replay-development','prepare-selection','export-development-review') and phase!='development':
        raise ValueError('Development recovery/selection requires phase development')
    if action=='storage-plan' and phase!='core':raise ValueError('Core storage planning requires phase core')
    if action=='approve-core-amendment' and phase!='core':raise ValueError('Core-amendment approval requires phase core')
    if options.get('core_amendment') is not None and action!='prepare-selection' and phase!='core':
        raise ValueError('A core amendment cannot expand development execution')
    config=project_path(text_value(document['config'],'config'))
    from diverge_v2.config import load
    cfg,_=load(config)
    if 'phase_b' not in cfg:raise ValueError('The referenced model config must use the Phase B protocol')
    argv=[action,'--config',str(config),'--phase',phase]
    for name,value in options.items():
        flag='--'+name.replace('_','-')
        if name in FLAGS:
            if type(value) is not bool:raise ValueError(name+' must be a YAML boolean')
            if value:argv.append(flag)
        elif name in ('run_ids','seeds'):
            if not isinstance(value,list) or not value:raise ValueError(name+' must be a nonempty explicit list, or omit the option')
            values=[text_value(x,name) if name=='run_ids' else x for x in value]
            if name=='seeds' and any(type(x) is not int for x in values):raise ValueError('seeds must contain integers')
            if len(set(values))!=len(values):raise ValueError('Duplicate '+name)
            for item in values:argv.extend(['--run-id' if name=='run_ids' else '--seed',str(item)])
        elif name in STRINGS:
            if value is not None:argv.extend([flag,text_value(value,name)])
        else:
            if type(value) is not int or value<1:raise ValueError(name+' must be a positive integer')
            argv.extend([flag,str(value)])
    # Parse with the authoritative interface before any execution. Authorization,
    # source/config/roles, candidate and official access checks stay in that CLI.
    from diverge_v2.cli import parser
    parser().parse_args(argv)
    return argv


def dispatch(argv):
    from diverge_v2.cli import main
    return main(argv)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file',help='Phase B model YAML (audit only) or one explicit Phase B job YAML')
    args=parser.parse_args(argv)
    resolved=arguments(args.yaml_file)
    print(f'Phase B YAML action: {resolved[0]} | {args.yaml_file}',flush=True)
    print('Model config: '+resolved[resolved.index('--config')+1],flush=True)
    return dispatch(resolved)


if __name__=='__main__':raise SystemExit(main())
