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
    result.add_argument('action',choices=['audit','audit-phase-a','audit-membership','approve','approve-core-amendment','plan','preflight','prepare-development','prepare-replay','prepare-selection',
        'prepare-evaluation','authorize-evaluation','verify-numerics','replay-development','train','diagnostics','verify','repair-preflight','repair-diagnostics',
        'run','run-evaluate','evaluate','summarize','freeze','status','report','export','export-development-review','storage-plan','prune','smoke'])
    result.add_argument('--config',required=True,help='v2 YAML (not a v1 training YAML)')
    result.add_argument('--phase',choices=['development','core','external','combined'],default='development')
    result.add_argument('--run-id',action='append',dest='run_ids',help='Explicit registered run ID; repeatable')
    result.add_argument('--seed',type=int,action='append',dest='seeds',help='Explicit registered seed; repeatable')
    result.add_argument('--resume',action='store_true',help='Restore compatible epoch-boundary optimizer/RNG state')
    result.add_argument('--candidate',help='Explicit researcher decision after reading development diagnostics')
    result.add_argument('--core-amendment',choices=['exact_a2_reference'],help='Explicit prospective A7/A6/exact-A2 65-run cohort')
    result.add_argument('--archive-root',help='Existing absolute archive mount proposed in the core approval; never changes development config')
    result.add_argument('--approval',help='Researcher response to one sealed Phase B approval request')
    result.add_argument('--request',help='Exact sealed approval request printed by prepare-*')
    result.add_argument('--researcher',help='Researcher explicitly approving the named request')
    result.add_argument('--rationale',help='Prospective rationale, including any selection or partial-cohort deviation')
    result.add_argument('--accept',action='store_true',help='Explicitly accept only the supplied request; does not auto-freeze or evaluate')
    result.add_argument('--results',help='Read-only Phase A exported artifact root for audit')
    result.add_argument('--remote-verification',action='store_true',help='Explicit researcher execution of expensive artifact verification on Vast.ai')
    result.add_argument('--with-external',help='External v2 YAML, for the combined twelve-table report')
    result.add_argument('--device',choices=['cpu'],default='cpu',help='Bounded smoke device; production device comes from YAML')
    result.add_argument('--max-samples',type=int,help='Smoke hard item limit: Phase B 2–8; legacy V2 at most 32')
    result.add_argument('--max-steps',type=int,help='Smoke optimizer-update cap: Phase B at most 3; legacy complete fixture needs 7')
    return result


def main(argv=None):
    arguments=parser().parse_args(argv)
    cfg,base=load(arguments.config)
    action=arguments.action;phase=arguments.phase
    if 'phase_b' in cfg:
        return phase_b_main(arguments,cfg,base)
    if phase=='combined' and action not in ('report','export'):raise ValueError('Combined phase only aggregates/exports reports')
    if action=='smoke':
        if arguments.max_samples is None:arguments.max_samples=32
        if arguments.max_steps is None:arguments.max_steps=10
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


def phase_b_main(arguments,cfg,base):
    from . import phase_b,controller
    from .registry import register
    action=arguments.action;phase=arguments.phase;code=0
    if phase in ('external','combined') or arguments.with_external:raise ValueError('Phase C execution is outside Phase B; use its separately frozen historical interface')
    if arguments.archive_root is not None and action not in ('prepare-selection','storage-plan'):
        raise ValueError('Archive storage must be proposed before approval, not changed at execution time')
    if arguments.core_amendment is not None and action not in ('prepare-selection','plan','storage-plan','freeze','preflight','train'):
        raise ValueError('Core amendment is not applicable to this action')
    if arguments.core_amendment is not None and action in ('preflight','train'):
        if phase!='core':raise ValueError('An amended core job cannot execute development')
        lock=read_sealed(root_of(cfg)/'selection_lock.json')
        if lock.get('core_amendment')!=arguments.core_amendment:raise ValueError('The requested 65-run core amendment is not frozen')
        phase_b.require_core_amendment(cfg,base,lock)
    if action=='audit':
        result=controller.audit(cfg,base)
        result['source']={k:v for k,v in result['source'].items() if not k.endswith('files')}
        result['G1_readiness']='see PHASE_B_HANDOFF.json; audit alone does not verify encoders or experiments'
        code=0 if result['numerical_files_preserved'] else 1
    elif action=='audit-phase-a':
        if not arguments.remote_verification:raise ValueError('Full historical CSV audit is remote-only; explicitly pass --remote-verification on Vast.ai')
        from .phase_b_audit import audit
        result=audit(cfg,base,arguments.results)
        result={'directory':result['directory'],'summary':{k:v for k,v in result['summary'].items() if k not in ('runs','source_records')}}
    elif action=='verify-numerics':
        if not arguments.remote_verification:raise ValueError('Full numerical verification is remote-only; pass --remote-verification on Vast.ai')
        from .phase_b_verification import verify_numerics
        result=verify_numerics(cfg,base,arguments.results,phase)
    elif action=='audit-membership':
        if not arguments.remote_verification:raise ValueError('Full membership audit is remote-only; pass --remote-verification on Vast.ai')
        from .phase_b_membership import audit_membership
        result=audit_membership(cfg,base)
    elif action=='replay-development':
        if not arguments.remote_verification:raise ValueError('Historical encoder replay is remote-only; pass --remote-verification on Vast.ai')
        from .phase_b_replay import replay
        result=replay(cfg,base,arguments.run_ids,arguments.approval,arguments.results)
    elif action=='prepare-development':result=phase_b.prepare_development(cfg,base,arguments.run_ids)
    elif action=='approve':result=phase_b.record_approval(cfg,base,arguments.request,arguments.researcher,arguments.rationale,arguments.accept)
    elif action=='approve-core-amendment':
        if phase!='core':raise ValueError('Core-amendment approval requires phase core')
        result=phase_b.approve_core_amendment(cfg,base,arguments.researcher,arguments.rationale,arguments.accept)
    elif action=='prepare-replay':
        from .phase_b_replay import prepare
        result=prepare(cfg,base,arguments.run_ids,arguments.results)
    elif action=='prepare-selection':result=phase_b.prepare_selection(cfg,base,arguments.candidate,arguments.core_amendment,arguments.archive_root)
    elif action=='storage-plan':
        if phase!='core':raise ValueError('Prospective amended storage planning requires phase core')
        result=phase_b.storage_preview(cfg,base,arguments.candidate,arguments.core_amendment,arguments.archive_root)
    elif action=='export-development-review':
        if phase!='development' or not arguments.remote_verification:
            raise ValueError('Full development review export is remote-only; explicitly authorize --remote-verification on Vast.ai')
        result=phase_b.export_development_review(cfg,base)
    elif action=='plan':
        result=(phase_b.preview(cfg,base,arguments.candidate,arguments.core_amendment) if phase=='core' and not (root_of(cfg)/'selection_lock.json').exists()
                else register(cfg,base,phase))
        if arguments.core_amendment is not None and result.get('plan',result).get('core_amendment')!=arguments.core_amendment:
            raise ValueError('The registered plan is not the requested core amendment')
    elif action=='preflight':result=controller.preflight(cfg,base,phase)
    elif action in ('train','run','evaluate','diagnostics'):
        result=phase_b.execute(cfg,base,phase,run_ids=arguments.run_ids,seeds=arguments.seeds,
            resume=arguments.resume,evaluate=action in ('evaluate','diagnostics'),approval=arguments.approval,core_amendment=arguments.core_amendment)
        code=1 if any(r['status']=='failed' for r in result['runs']) else 0
    elif action=='summarize':result=phase_b.prepare_selection(cfg,base)
    elif action=='freeze':
        if arguments.candidate is None:raise ValueError('Freeze requires the explicitly approved --candidate')
        result=phase_b.freeze(cfg,base,arguments.candidate,arguments.approval,arguments.core_amendment)
    elif action=='prepare-evaluation':result=phase_b.evaluation_request(cfg,base,arguments.run_ids)
    elif action=='authorize-evaluation':result=phase_b.authorize_evaluation(cfg,base,arguments.approval)
    elif action=='verify':
        result=phase_b.verify(cfg,base,phase,remote=arguments.remote_verification)
        if arguments.remote_verification:code=0 if result['G5_passed'] and (phase=='development' or result['G7_passed']) else 1
    elif action=='status':result=phase_b.status(cfg,base,phase)
    elif action=='report':
        from .reporting import report
        result=report(cfg,base,phase)
    elif action=='export':result=controller.export(cfg,base,phase)
    elif action=='prune':
        from .retention import retire
        from .provenance import writer_lock
        phase_b.approved(cfg,base,'development' if phase=='development' else 'selection',arguments.approval)
        plan=register(cfg,base,phase);rows=[]
        with writer_lock(root_of(cfg)):
            for item in controller.selected_runs(plan,arguments.run_ids,arguments.seeds):
                rows.append(retire(root_of(cfg)/phase/item['run_id'],item,cfg,require_test=phase!='development'))
        result={'retention':rows}
    elif action=='smoke':
        if arguments.max_samples is None:arguments.max_samples=8
        if arguments.max_steps is None:arguments.max_steps=3
        if not 2<=arguments.max_samples<=8 or not 1<=arguments.max_steps<=3:
            raise ValueError('Phase B local smoke requires 2–8 samples, batch 1–2, at most 1–3 optimizer steps')
        if arguments.max_samples!=8 or arguments.max_steps!=3:
            raise ValueError('The complete Phase B lifecycle fixture needs 8 pairs and 3 total updates; use bounded unit tests for smaller cases')
        environment={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1',
            'DIVERGE_V2_SMOKE_MAX_STEPS':str(arguments.max_steps),'DIVERGE_V2_SMOKE_MAX_SAMPLES':str(arguments.max_samples)}
        return subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests',
            '-p','test_diverge_phase_b_pipeline.py','-v'],cwd=ROOT,env=environment,check=False).returncode
    else:raise ValueError('Phase B forbids implicit run-evaluate and legacy source-repair shortcuts; use the gated runbook')
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),flush=True)
    return code
