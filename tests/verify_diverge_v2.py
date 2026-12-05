"""Record actual bounded verification commands/results; never dispatch a cohort."""
from __future__ import annotations

import ast
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'tests')]


def numerical_receipt():
    import numpy as np
    import torch
    from test_diverge_v2_mathematics import tiny_problem
    from diverge_v2.geometry import objective_gradient,solve,task_hessian
    from diverge_v2.reference import numpy_problem,value_gradient,solve_reference
    torch.set_num_threads(1);cfg,_,_,p=tiny_problem(batch=1)
    delta=(torch.randn_like(p['base'])*.02).requires_grad_()
    value,gradient,_=objective_gradient(p,delta);auto=torch.autograd.grad(value.sum(),delta)[0]
    flat=delta.detach().numpy().ravel();problem=numpy_problem(p,0)
    numeric=[]
    for j in range(len(flat)):
        direction=np.zeros_like(flat);direction[j]=1e-6
        numeric.append((value_gradient(problem,flat+direction)[0]-value_gradient(problem,flat-direction)[0])/2e-6)
    reference=solve_reference(problem,cfg['reference'])
    with torch.no_grad():
        high,state=solve(p,{**cfg['solver'],'steps':2500,'policy':'safe_fixed'})
        fp32={k:v.float() if isinstance(v,torch.Tensor) else v for k,v in p.items()}
        native,native_state=solve(fp32,cfg['solver'])
    native_reference=solve_reference(numpy_problem(fp32,0),cfg['reference'])
    return {'evidence_status':'synthetic_numerical_verification_not_empirical',
        'shape':list(p['base'].shape),'gradient_autograd_max_absolute_error':float((gradient-auto).detach().abs().max()),
        'gradient_finite_difference_max_absolute_error':float(np.max(np.abs(np.asarray(numeric)-gradient.detach().numpy().ravel()))),
        'FP64_reference_qualified':reference['qualified'],'FP64_reference_residual':reference['projected_residual'],
        'high_budget_PGD_steps':2500,'high_budget_PGD_residual':float(state['residual'][0]),
        'high_budget_signed_objective_gap':float(state['objective'][0])-reference['objective'],
        'high_budget_max_solution_difference':float(np.max(np.abs(high[0].numpy()-reference['delta']))),
        'FP32_native_steps':native_state['steps'],'FP32_native_residual':float(native_state['residual'][0]),
        'FP32_native_signed_objective_gap':float(native_state['objective'][0])-native_reference['objective'],
        'FP32_native_converged':bool(native_state['converged'][0]),'FP32_hard_violation':float(native_state['hard_violation'][0]),
        'task_only_rank_text':int(torch.linalg.matrix_rank(task_hessian(p,torch.zeros_like(p['base']),0)[0],tol=1e-10)),
        'no_default_ten_step_convergence_guarantee':True,'optimizer_updates':0}


def main():
    from diverge_v2.provenance import source_manifest,file_hash
    destination=ROOT/'docs/verification';destination.mkdir(parents=True,exist_ok=True)
    environment={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    commands=[[sys.executable,'-B','-m','unittest','discover','-s','tests','-p',pattern,'-v'] for pattern in
        ('test_diverge_v2_mathematics.py','test_diverge_v2_model.py','test_diverge_v2_protocol.py','test_diverge_v2_role_lock.py','test_diverge_v2_probe_precision.py','test_diverge_v2_reporting.py','test_diverge_v2_hardware.py')]
    commands += [[sys.executable,'-B','tools/diverge_v2.py','smoke','--config','config/diverge_v2_'+dataset+'.yaml',
        '--device','cpu','--max-samples','32','--max-steps','10'] for dataset in ('mirage_news','mm_health')]
    commands += [[sys.executable,'-B','tools/diverge_v2.py','--help'],
        [sys.executable,'-B','tools/diverge_v2.py','audit','--config','config/diverge_v2_mirage_news.yaml']]
    results=[];logs=[]
    for command in commands:
        print('VERIFY '+subprocess.list2cmdline(command),flush=True);start=time.perf_counter()
        completed=subprocess.run(command,cwd=ROOT,env=environment,capture_output=True,text=True,encoding='utf8',errors='replace')
        output=completed.stdout+'\n'+completed.stderr
        counts=re.search(r'Ran (\d+) tests? in',output);skips=re.search(r'OK \(skipped=(\d+)\)',output)
        record={'command':command,'exit_code':completed.returncode,'elapsed_seconds':time.perf_counter()-start,
            'tests':int(counts.group(1)) if counts else None,'skipped':int(skips.group(1)) if skips else 0}
        results.append(record);logs.append(subprocess.list2cmdline(command)+'\n'+output)
        print(json.dumps(record),flush=True)
        if completed.returncode:
            print(output[-10000:],flush=True);break
    syntax=[]
    for path in [*ROOT.glob('src/diverge_v2/*.py'),ROOT/'tools/diverge_v2.py',*ROOT.glob('tests/*diverge_v2*.py')]:
        ast.parse(path.read_text(encoding='utf8'),filename=str(path));syntax.append(path.relative_to(ROOT).as_posix())
    receipt={'date_utc':datetime.now(timezone.utc).isoformat(),'user_timezone':'Asia/Saigon','commands':results,
        'all_executed_commands_passed':all(r['exit_code']==0 for r in results),'planned_commands':len(commands),
        'total_tests':sum(r['tests'] or 0 for r in results),'skipped_tests':sum(r['skipped'] for r in results),
        'source':source_manifest(),'syntax_checked_files':syntax,'CUDA_masked':True,'real_pretrained_validation':False,
        'full_dataset_training_or_evaluation':False,'cloud_jobs':0,
        'smoke_update_budget_per_invocation':10,'intended_actual_updates_each_complete_pipeline':7}
    if receipt['all_executed_commands_passed'] and len(results)==len(commands):receipt['numerical']=numerical_receipt()
    (destination/'diverge_v2_tests.txt').write_text('\n\n'.join(logs),encoding='utf8')
    receipt['log_sha256']=file_hash(destination/'diverge_v2_tests.txt')
    (destination/'diverge_v2_tests.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:receipt[k] for k in ('all_executed_commands_passed','total_tests','skipped_tests')},indent=2),flush=True)
    return 0 if receipt['all_executed_commands_passed'] and len(results)==len(commands) else 1


if __name__=='__main__':raise SystemExit(main())
