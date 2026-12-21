"""FP64-from-input task spectra and honest replay of archived references."""

from __future__ import annotations


import numpy as np

from scipy.special import softmax, logsumexp

def task_spectrum(problem, delta, modality, tolerance):
    """No rank cap: compare observed FP64 rank against its analytic upper bound.

    Binary affine CE uses p0*p1*dd^T. Anchor CE uses a centered, weighted
    Jacobian Gram matrix, avoiding diag(p)-pp^T cancellation. All operations,
    including logits/probabilities and Hessian construction, are FP64.
    """
    p={k:np.asarray(v,dtype=np.float64) if isinstance(v,np.ndarray) and v.dtype.kind not in 'OUS' else v
       for k,v in problem.items()}
    delta=np.asarray(delta,dtype=np.float64);m=modality;classes=int(p['classes'])
    if p['objective'] not in ('anchor','affine_class'):raise ValueError('Rank audit covers the registered convex task objectives')
    if p['objective']=='affine_class':
        j=p['class_j'][m];a=logsumexp(p['a0'][m].reshape(classes,-1),axis=-1)+j@delta[m]
    else:j=p['j'][m];a=p['a0'][m]+j@delta[m]
    probability=softmax(a);mass=float(p['targets'][m].sum());weight=float(p['omega'][m])*mass
    free=np.asarray(p['upper'][m]>p['lower'][m])
    if classes==2 and p['objective']=='affine_class':
        difference=j[1]-j[0];hessian=(weight*probability[0]*probability[1])*np.outer(difference,difference)
    else:
        centered=j-(probability[:,None]*j).sum(0,keepdims=True)
        factor=np.sqrt(probability)[:,None]*centered
        hessian=weight*(factor.T@factor)
    hessian=hessian[np.ix_(free,free)]
    eigen=np.linalg.eigvalsh((hessian+hessian.T)*.5) if free.any() else np.zeros(0)
    scale=float(np.max(np.abs(eigen))) if eigen.size else 0.
    relative=tolerance*scale;cutoff=max(tolerance,relative)
    rank=int((eigen>cutoff).sum());bound=min(int(free.sum()),len(probability)-1)
    positive=np.maximum(eigen,0.);den=float(positive@positive)
    return {'modality':('text','vision')[m],'objective':p['objective'],'free_coordinates':int(free.sum()),
        'task_rank_fp64':rank,'relative_only_rank_fp64':int((eigen>relative).sum()),
        'analytic_rank_upper_bound':bound,'rank_bound_violated':rank>bound,
        'minimum_eigenvalue':float(eigen.min()) if eigen.size else 0.,'maximum_eigenvalue':scale,
        'rank_cutoff':cutoff,'rank_rule':'max(original_absolute_tolerance, original_relative_tolerance * spectral_scale)',
        'tolerance_unchanged':tolerance,'effective_rank':float(positive.sum()**2/den) if den else 0.,
        'eigenvalues_fp64':eigen.tolist(),'includes_proximal_or_coupling':False,
        'construction':'FP64 inputs, probabilities and Hessian; no post-hoc rank clipping'}
