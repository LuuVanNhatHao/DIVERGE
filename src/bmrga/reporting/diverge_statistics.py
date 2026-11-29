"""Prespecified six-contrast seed inference, independent of legacy Holm output."""
from __future__ import annotations
import itertools
import json
import math
import numpy as np
from scipy.stats import t as student_t,nct


def paired_analysis(left,right,seeds,settings):
    complete=set(left)==set(right)==set(seeds)
    paired=sorted(set(left)&set(right)&set(seeds))
    a=np.asarray([left[s] for s in paired],dtype=float);b=np.asarray([right[s] for s in paired],dtype=float);d=a-b
    if not np.isfinite(d).all():raise ValueError('Nonfinite paired seed scores')
    n=len(d);mean=float(d.mean()) if n else None;sd=float(d.std(ddof=1)) if n>1 else None
    row={'n':n,'expected_n':len(seeds),'paired_seeds':json.dumps(paired),'missing_seeds':json.dumps(sorted(set(seeds)-set(paired))),
         'paired_differences':json.dumps(dict(zip(paired,d.tolist()))),'mean_difference':mean,'sample_sd_difference':sd,
         'wins':int((d>0).sum()),'ties':int((d==0).sum()),'losses':int((d<0).sum()),
         'ci_low':None,'ci_high':None,'effect_size_dz':None,'raw_p':None,'p_paired_t':None,'p_exact_sign_flip':None,
         'variance_identity_discrepancy':None,'status':'pending_incomplete_cohort' if not complete else 'insufficient_pairs',
         'test':settings['test'],'assumptions':settings['assumptions']}
    if n>1:
        covariance=float(np.cov(a,b,ddof=1)[0,1]);identity=float(a.var(ddof=1)+b.var(ddof=1)-2*covariance)
        error=abs(sd**2-identity)
        if error>1e-12:raise ValueError('Paired variance/covariance identity failed')
        row['variance_identity_discrepancy']=error
    if not complete or n<2:return row
    if n<=20:
        observed=abs(float(d.mean()));extreme=0;total=2**n
        for signs in itertools.product((-1.,1.),repeat=n):
            extreme+=abs(float(np.dot(signs,d)/n))>=observed-1e-15
        row['p_exact_sign_flip']=extreme/total
    if sd==0:
        row['status']='degenerate_zero_paired_variance'
        if settings['test']=='exact_sign_flip':row['raw_p']=row['p_exact_sign_flip']
        return row
    se=sd/math.sqrt(n);critical=float(student_t.ppf((1+settings['confidence'])/2,n-1))
    row.update(ci_low=mean-critical*se,ci_high=mean+critical*se,effect_size_dz=mean/sd,
        p_paired_t=float(2*student_t.sf(abs(mean/se),n-1)),status='measured_pilot')
    row['raw_p']=row['p_paired_t'] if settings['test']=='paired_t' else row['p_exact_sign_flip']
    if row['raw_p'] is None:row['status']='pending_exact_enumeration_budget'
    return row


def holm_family(rows,size=6):
    if len(rows)!=size:raise ValueError('Primary family must include all six declared contrasts, including missing ones')
    for row in rows:row.update(holm_p=None,holm_family_size=size,holm_status='pending_incomplete_or_undefined_family')
    if all(row['raw_p'] is not None for row in rows):
        previous=0.
        for i,row in enumerate(sorted(rows,key=lambda row:row['raw_p'])):
            previous=max(previous,min(1.,(size-i)*row['raw_p']))
            row.update(holm_p=previous,holm_status='complete_six_contrast_family')
    return rows


def noncentral_t_power(n,effect,sd,alpha):
    if n<2 or effect<=0 or sd<=0 or not 0<alpha<1:raise ValueError('Invalid noncentral-t design')
    critical=student_t.ppf(1-alpha/2,n-1);nc=effect*np.sqrt(n)/sd
    return float(nct.cdf(-critical,n-1,nc)+nct.sf(critical,n-1,nc))


def required_pairs(effect,sd,alpha,power,maximum):
    if not 0<power<1 or maximum<2:raise ValueError('Invalid power target or search budget')
    if sd is None or sd<=0:return {'status':'unavailable_paired_variance','required_n':None}
    for n in range(2,maximum+1):
        achieved=noncentral_t_power(n,effect,sd,alpha)
        if achieved>=power:return {'status':'conditional_planning_not_evidence','required_n':n,'achieved_power':achieved}
    return {'status':'exceeds_declared_compute_limit','required_n':None,'maximum_n':maximum}
