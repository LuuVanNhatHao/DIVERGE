"""Python + YAML entry point for the separately approved 45-run study."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

ACTIONS={'plan','prepare','approve_training','freeze','membership','storage','preflight','train',
         'numerics','prepare_evaluation','approve_evaluation','authorize','evaluate','report',
         'verify','export','status','train_all','finish_all'}


def arguments(path):
    import yaml
    path=Path(path)
    if not path.is_absolute(): path=ROOT/path
    job=yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(job,dict) or set(job)-{'action','study','accept','researcher','rationale'}:
        raise ValueError('Unknown direction job fields')
    if job.get('action') not in ACTIONS or not isinstance(job.get('study'),str):
        raise ValueError('Explicit supported action and study YAML required')
    if not job['action'].startswith('approve_') and set(job)-{'action','study'}:
        raise ValueError('Approval-only fields cannot be supplied to an execution job')
    return job


def dispatch(job):
    from diverge_direction import protocol as p, execution as e, reporting as r
    study,cfg,base=p.load(job['study']); action=job['action']
    print('DIVERGE recipient study | action='+action+' | 9 arms x 5 seeds | '+cfg['protocol_id'],flush=True)
    if action=='plan': return p.plan(study,cfg,base)
    if action=='prepare': return p.prepare(study,cfg,base)
    if action.startswith('approve_'):
        kind='training' if action=='approve_training' else 'evaluation'
        return p.approve(study,cfg,base,kind,accept=job.get('accept',False),
                         researcher=job.get('researcher'),rationale=job.get('rationale'))
    if action=='freeze': return p.freeze(study,cfg,base)
    if action in {'membership','storage','preflight','train','numerics','prepare_evaluation','authorize','evaluate'}:
        return getattr(e,action)(study,cfg,base)
    if action in {'report','verify'}:
        result=r.report(study,cfg,base)
        if action=='verify' and not result['readiness']['REMOTE_EXPERIMENT_VERIFIED']:
            raise ValueError('Remote experiment verification incomplete')
        return result
    if action=='export': return r.export(study,cfg,base)
    if action=='status':
        from diverge_v2.provenance import root_of,read_sealed
        plan=p.registered(study,cfg,base);rows=[]
        for item in plan['runs']:
            path=root_of(cfg)/'core'/item['run_id']
            state='planned'
            if (path/'failure.json').exists(): state='interrupted_or_failed'
            if (path/'completion.json').exists(): state='trained_pending_evaluation'
            if (path/'evaluation/manifest.json').exists(): state='evaluated_pending_report_verification'
            rows.append({'run_id':item['run_id'],'status':state})
        return {'runs':rows,'required':45,'REMOTE_EXPERIMENT_VERIFIED':'use verify.yaml; status is metadata only'}
    if action=='train_all':
        e.remote_only();e.membership(study,cfg,base);e.preflight(study,cfg,base)
        e.train(study,cfg,base);e.numerics(study,cfg,base)
        return e.prepare_evaluation(study,cfg,base)
    if action=='finish_all':
        e.remote_only();e.authorize(study,cfg,base);e.evaluate(study,cfg,base)
        result=r.report(study,cfg,base)
        if not result['readiness']['REMOTE_EXPERIMENT_VERIFIED']: raise ValueError('G7 failed')
        return r.export(study,cfg,base)
    raise ValueError('Unsupported action')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    args=parser.parse_args(argv)
    result=dispatch(arguments(args.yaml_file))
    # Large immutable file inventories stay in the receipt rather than flooding SSH logs.
    shown={k:v for k,v in result.items() if k not in ('files','arms','source','runs','training_budget','role_policy')}
    if 'files' in result: shown['inventory_files']=len(result['files'])
    if 'runs' in result: shown['run_count']=len(result['runs'])
    print(json.dumps(shown,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
    return 0


if __name__=='__main__': raise SystemExit(main())
