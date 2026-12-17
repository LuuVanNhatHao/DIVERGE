"""Python + YAML entry point for PTS-0, with no fresh-training/test dispatch."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
ACTIONS={'plan','inventory','evaluate','verify','report','export','run_all'}


def arguments(path):
    import yaml
    p=Path(path);p=p if p.is_absolute() else ROOT/p
    job=yaml.safe_load(p.read_text(encoding='utf-8'))
    if not isinstance(job,dict) or set(job)!={'action','specification'} or job['action'] not in ACTIONS or not isinstance(job['specification'],str):
        raise ValueError('PTS-0 jobs accept only the supported action and specification YAML; training, freeze and test actions are unavailable')
    return job


def dispatch(job):
    from diverge_pts import protocol as p
    spec,study,cfg,base,origin,mrv,dest=p.load(job['specification']);action=job['action']
    if action=='plan':return {'scope':'PTS-0 common-panel diagnostics only','source':str(origin),'mrv':str(mrv),'output':str(dest),
        'retained_D8_bundles':5,'D8_readouts_per_bundle':8,'retained_metric_controls':10,'total_policy_evaluations':50,
        'new_training_runs':0,'optimizer_steps':0,'panel_seed':spec['panel_seed'],'panel_epoch':spec['panel_epoch'],
        'thresholds':['saved D8 shared per seed','fixed 0.5','secondary policy-refitted development','secondary saved control threshold'],
        'joint_training_comparison_executed':False,'phase_c_authorized':False,'architecture_freeze_authorized':False}
    from diverge_direction.protocol import remote_only
    remote_only()
    from diverge_v2.provenance import writer_lock
    from diverge_pts import workflow as w,reporting as r
    with writer_lock(dest):
        if action in ['inventory','evaluate']:return getattr(w,action)(job['specification'])
        if action in ['verify','report','export']:return getattr(r,action)(job['specification'])
        if action=='run_all':
            w.inventory(job['specification']);w.evaluate(job['specification']);r.verify(job['specification'])
            return r.export(job['specification'])
    raise ValueError('Unsupported PTS action')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('yaml_file');args=parser.parse_args(argv)
    job=arguments(args.yaml_file);print('DIVERGE PTS-0 | '+job['action'],flush=True)
    result=dispatch(job);shown={k:v for k,v in result.items() if k not in ['files','execution_source','models']}
    print(json.dumps(shown,indent=2,ensure_ascii=False,allow_nan=False),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
