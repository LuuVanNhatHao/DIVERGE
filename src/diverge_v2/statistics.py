"""Paired training-seed uncertainty; group bootstrap is a different estimand."""
from __future__ import annotations

import itertools
import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import f1_score
from tqdm.auto import tqdm


def paired(values,confidence=.95):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or not np.isfinite(values).all() or not len(values):raise ValueError('Finite nonempty seed pairs required')
    n=len(values);mean=float(values.mean());sd=float(values.std(ddof=1)) if n>1 else None
    if n>1 and sd:
        half=float(student_t.ppf((1+confidence)/2,n-1)*sd/np.sqrt(n))
        p=float(2*student_t.sf(abs(mean)/(sd/np.sqrt(n)),n-1))
    elif n>1:half=0.;p=None
    else:half=None;p=None
    # At most five paired seeds in this registered cohort; enumerate exactly.
    signs=np.asarray(list(itertools.product((-1,1),repeat=n)))
    permutation=np.abs((signs*values).mean(-1))
    exact=float(np.mean(permutation>=abs(mean)-1e-14))
    return {'paired_seeds':n,'mean_delta':mean,'sample_sd_delta':sd,'median_delta':float(np.median(values)),
        'paired_standardized_effect_dz':mean/sd if sd else None,
        't_ci_low':mean-half if half is not None else None,'t_ci_high':mean+half if half is not None else None,
        'paired_t_p':p,'exact_sign_flip_p':exact,'wins':int((values>0).sum()),'losses':int((values<0).sum()),
        'paired_t_status':'defined' if p is not None else 'unavailable_single_pair_or_zero_variance',
        'ties':int((values==0).sum()),'unit':'fraction','uncertainty_unit':'training_seed',
        'status':'exploratory_five_seed' if n==5 else 'incomplete_seed_roster',
        'minimum_exact_p_if_five_nonzero_pairs':.0625,'sign_flip_is_sensitivity_not_primary_test':True}


def holm(rows,family,alpha):
    lookup={r['control']:r for r in rows}
    ordered=sorted([(float(lookup[k]['paired_t_p']) if k in lookup and lookup[k].get('eligible_for_holm') and
                    lookup[k].get('paired_t_p') is not None else 1.,k) for k in family])
    running=0.;result=[]
    for i,(p,name) in enumerate(ordered):
        running=max(running,min(1.,(len(family)-i)*p))
        row=lookup.get(name,{'control':name,'status':'pending','eligible_for_holm':False})
        result.append({**row,'holm_family_size':len(family),'holm_adjusted_p':running if row.get('eligible_for_holm') else None,
            'holm_reject_exploratory':running<alpha if row.get('eligible_for_holm') else False,
            'missing_members_remain_in_family':True})
    return result


def group_bootstrap(left,right,options,*,splits):
    def index(rows):return {(r['split'],r['id']):r for r in rows}
    a,b=index(left),index(right)
    if set(a)!=set(b):raise ValueError('Paired bootstrap sample membership differs')
    for key in a:
        if a[key]['target']!=b[key]['target'] or a[key]['group_id']!=b[key]['group_id']:raise ValueError('Paired targets/groups differ')
    groups=sorted({r['group_id'] for r in a.values()});rng=np.random.default_rng(options['bootstrap_seed'])
    if len(groups)<2:return {'status':'unqualified_fewer_than_two_groups','groups':len(groups)}
    by_group={g:[key for key,row in a.items() if row['group_id']==g] for g in groups};deltas=[]
    for _ in tqdm(range(options['bootstrap_iterations']),desc='Paired source-group bootstrap',unit='draw'):
        keys=[key for g in rng.choice(groups,len(groups),replace=True) for key in by_group[g]]
        per=[]
        for split in splits:
            selected=[key for key in keys if key[0]==split]
            if not selected:break
            y=[a[key]['target'] for key in selected]
            per.append(f1_score(y,[a[key]['prediction'] for key in selected],labels=[0,1],average='macro',zero_division=0)-
                       f1_score(y,[b[key]['prediction'] for key in selected],labels=[0,1],average='macro',zero_division=0))
        if len(per)==len(splits):deltas.append(float(np.mean(per)))
    if not deltas:return {'status':'unqualified_empty_resampled_splits','groups':len(groups)}
    tail=(1-options['confidence'])/2
    return {'status':'conditional_on_trained_models','groups':len(groups),'valid_draws':len(deltas),
        'requested_draws':options['bootstrap_iterations'],'ci_low':float(np.quantile(deltas,tail)),
        'ci_high':float(np.quantile(deltas,1-tail)),'uncertainty_unit':'exact-image group; incomplete source grouping',
        'not_a_substitute_for_seed_uncertainty':True,'unit':'fraction'}
