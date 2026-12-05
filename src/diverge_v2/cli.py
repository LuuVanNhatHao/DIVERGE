"""No implicit execution: every action, phase and researcher freeze is explicit."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from .config import load
from .provenance import ROOT,root_of,read_sealed


def parser():
    result=argparse.ArgumentParser(description='DIVERGE v2: isolated development, frozen cohorts and honest reporting')
    result.add_argument('action',choices=['audit','plan','preflight','repair-preflight','repair-diagnostics','run','run-evaluate','evaluate','summarize','freeze','status','report','export','prune','smoke'])
    result.add_argument('--config',required=True,help='v2 YAML (not a v1 training YAML)')
    result.add_argument('--phase',choices=['development','core','external','combined'],default='development')
    result.add_argument('--run-id',action='append',dest='run_ids',help='Explicit registered run ID; repeatable')
    result.add_argument('--seed',type=int,action='append',dest='seeds',help='Explicit registered seed; repeatable')
    result.add_argument('--resume',action='store_true',help='Restore compatible epoch-boundary optimizer/RNG state')
    result.add_argument('--candidate',help='Explicit researcher decision after reading development diagnostics')
    result.add_argument('--with-external',help='External v2 YAML, for the combined twelve-table report')
    result.add_argument('--device',choices=['cpu'],default='cpu',help='Bounded smoke device; production device comes from YAML')
    result.add_argument('--max-samples',type=int,default=32,help='Smoke hard total-item limit (maximum 32)')
    result.add_argument('--max-steps',type=int,default=10,help='Smoke hard optimizer-update limit (complete three-stage test needs 7)')
    return result


def main(argv=None):
    arguments=parser().parse_args(argv)
    cfg,base=load(arguments.config)
    action=arguments.action;phase=arguments.phase
    if phase=='combined' and action not in ('report','export'):raise ValueError('Combined phase only aggregates/exports reports')
    if action=='smoke':
        minimum=22 if base['data']['dataset']=='mirage_news' else 14
        if not minimum<=arguments.max_samples<=32 or not 7<=arguments.max_steps<=10:
            raise ValueError(f'Complete fixture requires {minimum} total items and 7 updates; limits are <=32 items / <=10 updates')
        pattern='test_diverge_v2_pipeline_'+('mirage' if base['data']['dataset']=='mirage_news' else 'health')+'.py'
        environment={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1',
            'DIVERGE_V2_SMOKE_MAX_STEPS':str(arguments.max_steps),'DIVERGE_V2_SMOKE_MAX_SAMPLES':str(arguments.max_samples)}
        command=[sys.executable,'-B','-m','unittest','discover','-s','tests','-p',pattern,'-v']
        print('Bounded CPU fixture only; injected tiny encoders, no real pretrained validation. '+str(command),flush=True)
        return subprocess.run(command,cwd=ROOT,env=environment,check=False).returncode
    from . import controller
    if action=='audit':
        result=controller.audit(cfg,base)
        result['source']={k:v for k,v in result['source'].items() if k!='files'}
        code=0 if result['numerical_files_preserved'] and not result['mismatches'] else 1
    elif action=='plan':
        from .registry import register
        plan=register(cfg,base,phase)
        result={k:v for k,v in plan.items() if k not in ('training_budget','role_policy','retention','threshold_policy')};code=0
    elif action=='preflight':result=controller.preflight(cfg,base,phase);code=0
    elif action=='repair-preflight':
        from .registry import repair_preflight
        result=repair_preflight(cfg,base,phase);code=0
    elif action=='repair-diagnostics':
        from .registry import repair_diagnostics
        result=repair_diagnostics(cfg,base,phase);code=0
    elif action in ('run','run-evaluate','evaluate'):
        result=controller.execute(cfg,base,phase,run_ids=arguments.run_ids,seeds=arguments.seeds,
            resume=arguments.resume,evaluate=action=='evaluate',evaluate_after=action=='run-evaluate');code=1 if any(r['status']=='failed' for r in result['runs']) else 0
    elif action=='summarize':result=controller.development_summary(cfg,base);code=0
    elif action=='freeze':
        if arguments.candidate is None:raise ValueError('freeze requires the researcher-selected --candidate')
        result=controller.freeze(cfg,base,arguments.candidate);code=0
    elif action=='status':result=controller.status(cfg,base,phase);code=0
    elif action=='report':
        from .reporting import report,combined
        if arguments.with_external:
            external,external_base=load(arguments.with_external)
            result=combined(cfg,base,external,external_base)
        else:
            if phase=='combined':raise ValueError('Combined report requires --with-external')
            result=report(cfg,base,phase)
        code=0
    elif action=='export':result=controller.export(cfg,base,phase);code=0
    elif action=='prune':
        from .retention import retire
        from .registry import register
        from .provenance import writer_lock
        plan=register(cfg,base,phase);rows=[]
        with writer_lock(root_of(cfg)):
            for item in controller.selected_runs(plan,arguments.run_ids,arguments.seeds):
                root=root_of(cfg)/phase/item['run_id']
                if (root/'completion.json').exists():rows.append(retire(root,item,cfg,require_test=phase!='development'))
        result={'retention':rows};code=0
    else:raise ValueError('Unimplemented action')
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),flush=True)
    return code
