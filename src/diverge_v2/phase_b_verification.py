"""Researcher-invoked FP64 verification of archived, source-bound problems."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from bmrga.utils.runtime import progress
from .reference import value_gradient,value_hessian,solve_reference
from .provenance import (ROOT,root_of,file_hash,source_manifest,sealed,write_json,write_csv,read_csv,digest,config_identity,read_sealed)


def independent_derivatives(p,x,settings):
    """Literal CE autograd implementation, independent of both solver gradients."""
    variable=torch.tensor(np.asarray(x).reshape(p['base'].shape),dtype=torch.float64,requires_grad=True)
    tensors={k:torch.as_tensor(v,dtype=torch.float64) for k,v in p.items() if isinstance(v,np.ndarray) and v.dtype.kind not in 'OUS'}
    def literal(flat):
        delta=flat.reshape_as(variable);a=tensors['a0']+torch.einsum('mar,mr->ma',tensors['j'],delta)
        conditional=a.reshape(2,int(p['classes']),-1);q=tensors['targets'].reshape_as(conditional).sum(-1)
        if p['objective']=='anchor':loss=-(tensors['targets']*a.log_softmax(-1)).sum(-1)
        else:
            scores=(tensors['a0'].reshape_as(conditional).logsumexp(-1)+torch.einsum('mcr,mr->mc',tensors['class_j'],delta)
                    if p['objective']=='affine_class' else conditional.logsumexp(-1))
            loss=-(q*scores.log_softmax(-1)).sum(-1)
        difference=tensors['maps'][0]@delta[0]-tensors['maps'][1]@delta[1]
        return (tensors['omega']*loss).sum()+.5*(tensors['lam']*delta.square().sum(-1)).sum()+.5*tensors['gamma']*difference.square().sum()
    value=literal(variable.flatten());automatic=torch.autograd.grad(value,variable)[0].numpy().ravel()
    hessian=torch.autograd.functional.hessian(literal,variable.detach().flatten()).numpy()
    actual,gradient=value_gradient(p,np.asarray(x).ravel());analytic=value_hessian(p,np.asarray(x).ravel())
    step=settings['finite_difference_step'];identity=np.eye(len(gradient));flat=np.asarray(x).ravel()
    finite=np.asarray([(value_gradient(p,flat+step*e)[0]-value_gradient(p,flat-step*e)[0])/(2*step) for e in identity])
    gradient_ok=np.allclose(gradient,automatic,atol=settings['gradient_atol'],rtol=settings['gradient_rtol'])
    finite_ok=np.allclose(gradient,finite,atol=settings['gradient_atol'],rtol=settings['gradient_rtol'])
    hessian_ok=np.allclose(analytic,hessian,atol=settings['hessian_atol'],rtol=settings['hessian_rtol'])
    objective_ok=np.isclose(actual,float(value.detach()),atol=settings['gradient_atol'],rtol=settings['gradient_rtol'])
    return {'gradient_autograd_max_error':float(np.max(abs(gradient-automatic))),
        'gradient_finite_difference_max_error':float(np.max(abs(gradient-finite))),
        'hessian_autograd_max_error':float(np.max(abs(analytic-hessian))),
        'objective_autograd_error':abs(actual-float(value.detach())),
        'minimum_hessian_eigenvalue':float(np.linalg.eigvalsh(analytic).min()),
        'derivatives_qualified':bool(gradient_ok and finite_ok and hessian_ok and objective_ok),
        'finite_difference_step':step,'convex_objective':p['objective']!='exact_class'}


def verify_numerics(cfg,base,results=None,phase='development'):
    origin=Path(results) if results else root_of(cfg)/phase
    if not origin.is_absolute():origin=ROOT/origin
    origin=origin.resolve();paths=sorted(origin.rglob('frozen_problems.npz'))
    if not paths:raise FileNotFoundError('No authentic frozen problems at '+str(origin))
    rows=[];inventory={}
    for path in progress(paths,base,desc='Remote source-bound FP64 verification',unit='archive'):
        inventory[str(path.relative_to(origin).as_posix())]=file_hash(path)
        originals=read_csv(path.parent/'reference.csv')
        with np.load(path,allow_pickle=False) as saved:
            indices=sorted({int(key.split('__')[0].removeprefix('sample_')) for key in saved.files})
            for index in indices:
                prefix=f'sample_{index}__'
                problem={k.removeprefix(prefix):saved[k] for k in saved.files if k.startswith(prefix) and '__' not in k.removeprefix(prefix) and k.removeprefix(prefix)!='native_delta'}
                for key in ('objective','classes'):problem[key]=problem[key].item()
                selected=solve_reference(problem,cfg['reference']);derivatives=independent_derivatives(problem,selected['delta'],cfg['phase_b']['verification'])
                original=next((r for r in originals if int(r.get('sample_index',-1))==index and r.get('native_comparable')=='True'),None)
                native=value_gradient(problem,saved[prefix+'native_delta'].ravel())[0]
                rows.append({'archive':str(path.relative_to(origin).as_posix()),'sample_index':index,
                    **{k:v for k,v in selected.items() if k!='delta'},**derivatives,
                    'reference_delta':selected['delta'].tolist(),'native_objective_recomputed_fp64':native,
                    'signed_native_reference_gap':native-selected['objective'],'native_comparable':True,
                    'original_qualified':original.get('qualified') if original else None,
                    'original_reference_residual':original.get('projected_residual') if original else None,
                    'old_artifact_preserved':True,'used_for_test_selection':False})
    development=(root_of(cfg)/'development').resolve()
    covered=sorted({p.relative_to(development).parts[0] for p in paths if p.is_relative_to(development)})
    roles_path=root_of(cfg)/'data_roles.json'
    summary=sealed({'kind':'phase_b_remote_fp64_verification','source_sha256':source_manifest()['evaluation_sha256'],
        'config_sha256':config_identity(cfg,base),'input_root':str(origin),'phase':phase,
        'current_development_evidence':origin==development,'covered_run_ids':covered,
        'roles_sha256':read_sealed(roles_path)['sha256'] if roles_path.is_file() else None,
        'settings':cfg['reference'],'derivative_settings':cfg['phase_b']['verification'],'input_files':inventory,
        'cases':len(rows),'qualified_references':sum(r['qualified'] for r in rows),
        'derivative_failures':sum(not r['derivatives_qualified'] for r in rows),
        'status':'passed' if all(r['qualified'] and r['derivatives_qualified'] for r in rows) else 'unqualified_cases_preserved',
        'default_unrolled_solver_is_approximate':True,'official_test_used_for_selection':False})
    destination=root_of(cfg)/'numerical_verification'/summary['sha256']
    write_csv(destination/'reference_verification.csv',rows);write_json(destination/'verification.json',summary)
    if origin==development and phase=='development':
        write_json(root_of(cfg)/'numerical_verification/latest.json',
            {'path':str((destination/'verification.json').relative_to(root_of(cfg)).as_posix())})
    return {'directory':str(destination),'summary':summary}
