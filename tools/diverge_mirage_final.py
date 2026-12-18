"""Complete official Mirage scoring of the frozen final five-arm recipe."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
ACTIONS={'plan','restore_data','release_health_controls','prepare','approve_training','preflight','train',
    'run_development','prepare_evaluation','approve_evaluation','run_evaluation','verify','export'}


def arguments(path):
    from tools.diverge_core.common import project_path, read_yaml
    job=read_yaml(project_path(path)); action=job.get('action')
    if action not in ACTIONS: raise ValueError('Explicit supported final Mirage action required')
    keys={'action','specification'}
    if action.startswith('approve_'): keys|={'request_sha256','accept','researcher','rationale'}
    if set(job)!=keys: raise ValueError('Incomplete or unknown final Mirage job fields')
    return job


def dispatch(job):
    from diverge_mirage_final import protocol as p
    p.load(job['specification']); action=job['action']; path=job['specification']
    if action=='plan': return p.plan(path)
    p.remote_only()
    if action=='restore_data':
        from diverge_mirage_final.data_restore import restore
        return restore()
    if action=='release_health_controls':
        from tools.diverge_core.common import writer_lock
        from diverge_external.reporting import retire_controls
        from diverge_external.protocol import load, output
        with writer_lock(output(load('config/diverge_external_modality_clean.yaml'))):
            return retire_controls('config/diverge_external_modality_clean.yaml')
    from tools.diverge_core.common import writer_lock
    from diverge_mirage_final import execution as e
    with writer_lock(p.output(p.load(path))):
        if action=='prepare': return p.prepare(path)
        if action=='approve_training': return p.approve_training(path,job)
        if action=='preflight': return e.preflight(path)
        if action=='train': return e.train(path)
        if action=='run_development':
            e.preflight(path); e.train(path); e.phase(path); e.numerics(path)
            return e.prepare_evaluation(path)
        if action=='prepare_evaluation': return e.prepare_evaluation(path)
        if action=='approve_evaluation': return e.approve_evaluation(path,job)
        if action=='run_evaluation': e.phase(path,official=True); return e.export(path)
        if action=='verify': return e.verify_report(path)
        if action=='export': return e.export(path)
    raise ValueError('Unsupported final Mirage action')


def main(argv=None):
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job=arguments(parser.parse_args(argv).yaml_file)
    print('DIVERGE final Mirage | '+job['action'],flush=True)
    print(json.dumps(dispatch(job),ensure_ascii=False,indent=2,allow_nan=False),flush=True)
    return 0


if __name__=='__main__': raise SystemExit(main())
