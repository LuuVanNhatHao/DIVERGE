"""Researcher-invoked FP64 verification of archived, source-bound problems."""

from __future__ import annotations


import numpy as np

import torch


from diverge.core.reference import value_gradient, value_hessian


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
