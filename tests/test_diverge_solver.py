"""Small numerical/gradient contracts; no encoders, datasets or benchmark claims."""
from __future__ import annotations
import copy
import io
import sys
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.discriminative import DiscriminativeGeometry
from bmrga.utils.discriminative_config import validate_discriminative_geometry
from bmrga.utils.optimization import solve_discriminative_reference
from bmrga.engine.diverge_diagnostics import trace_records
from bmrga.reporting.diverge_validation import verify_numerical_store


def settings():
    return yaml.safe_load((ROOT/'config/diverge_mirage_news.yaml').read_text(encoding='utf8'))['geometry']


def stiff_problem(dtype=torch.float64,aligned=False):
    base=torch.ones(2,4,dtype=dtype)
    j=torch.zeros(2,2,4,dtype=dtype);j[:,0,0]=1.;j[:,1,0]=-1.
    a=torch.zeros(2,1,4,dtype=dtype);a[:,:,0 if aligned else 3]=50.
    lower,upper=base-.45,base+.45
    h=torch.full((2,1),49.,dtype=dtype);penalty=torch.full((2,1),.3,dtype=dtype)
    maximum=(h-torch.minimum(a*lower[:,None],a*upper[:,None]).sum(-1)).clamp_min(0)
    bound=1.+.5*j.square().sum((1,2))+(6*penalty*maximum.square()*a.square().sum(-1)).sum(-1)
    return {'base':base,'jacobian':j,'target':torch.tensor([[.1,.9],[.2,.8]],dtype=dtype),
        'baseline':torch.zeros(2,2,dtype=dtype),'constraints':a,'rhs':h,'penalty':penalty,
        'lower':lower,'upper':upper,'preservation_power':4,'independent':False,'lipschitz_bound':bound}


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):torch.manual_seed(314)

    def test_stiff_unused_hinge_progress_and_independent_reference(self):
        options=settings();head=DiscriminativeGeometry(4,2,2,2,options).double()
        problem=stiff_problem()
        new,state=head.solve(problem,10,trace=True)
        head.step_policy='lipschitz';old,old_state=head.solve(problem,10)
        reference,records=solve_discriminative_reference(problem,head.lam,head.rank,max_iterations=300,tolerance=1e-8)
        self.assertTrue(all(r['converged'] for r in records))
        optimum=head.objective_and_grad(problem,reference)[0]
        gap=state['objective']-optimum;old_gap=old_state['objective']-optimum
        self.assertLess(float(gap.max()),1e-7)
        self.assertTrue((gap<old_gap*.01).all())
        self.assertTrue((state['projected_residual']<old_state['projected_residual']).all())
        self.assertTrue((new>=problem['lower']).all() and (new<=problem['upper']).all())
        print(' synthetic stiff case: max gap old/new =',float(old_gap.max()),float(gap.max()),
              '; residual old/new =',float(old_state['projected_residual'].max()),float(state['projected_residual'].max()))

    def test_rejected_trials_armijo_and_batch_independence(self):
        head=DiscriminativeGeometry(4,2,2,2,settings()).double();problem=stiff_problem(aligned=True)
        result,state=head.solve(problem,5,trace=True)
        self.assertTrue((state['backtracks']>0).all())
        self.assertLessEqual(float((torch.stack(state['trace'])[1:]-torch.stack(state['trace'])[:-1]).max()),1e-12)
        for k in range(1,6):
            before,after=state['weight_trace'][k-1:k+1]
            value,gradient=head.objective_and_grad(problem,before)
            limit=value+head.backtracking['armijo']*(gradient*(after-before)).sum(-1)
            self.assertTrue((state['trace'][k]<=limit+1e-12).all())
        singles=[]
        for index in range(2):
            sub={key:value[index:index+1] if isinstance(value,torch.Tensor) else value for key,value in problem.items()}
            singles.append(head.solve(sub,5)[0])
        torch.testing.assert_close(result,torch.cat(singles),atol=1e-12,rtol=1e-12)
        head.backtracking={**head.backtracking,'max_trials':1}
        with self.assertRaisesRegex(RuntimeError,'exhausted'):head.solve(problem,1)

    def test_outer_gradient_and_every_attached_iterate(self):
        head=DiscriminativeGeometry(4,2,2,2,settings()).double();problem=stiff_problem()
        problem['base']=problem['base'].clone().requires_grad_()
        target=problem['target'].clone().requires_grad_();problem['target']=target
        weights,state=head.solve(problem,4,trace=True)
        for iterate in state['weight_trace']:iterate.retain_grad()
        loss=weights.square().sum();derivative=torch.autograd.grad(loss,target,retain_graph=True)[0]
        direction=torch.tensor([[.3,-.3],[-.2,.2]],dtype=torch.double)
        def value(t):return head.solve({**problem,'target':t},4)[0].square().sum()
        epsilon=1e-5
        finite=(value(target+epsilon*direction)-value(target-epsilon*direction))/(2*epsilon)
        torch.testing.assert_close(finite,(derivative*direction).sum(),atol=1e-8,rtol=1e-7)
        loss.backward()
        self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0 for w in state['weight_trace']))

    def test_fp32_modes_dimensions_and_constraints(self):
        for classes,rank in ((2,8),(3,16),(4,8)):
            for mode in ('bmrga','independent','alignment'):
                head=DiscriminativeGeometry(16,classes,2,rank,settings(),mode)
                t=torch.randn(2,16,requires_grad=True);v=torch.randn(2,16,requires_grad=True)
                out=head(t,v,solver_steps=2,return_solver_state=True)
                out['logits'].square().sum().backward()
                self.assertTrue(torch.isfinite(out['logits']).all() and torch.isfinite(t.grad).all() and torch.isfinite(v.grad).all())
                self.assertEqual(float(out['diagnostics']['constraint_violation'].detach()),0.)
                zero=head(t,v,solver_steps=0)
                torch.testing.assert_close(zero['logits'],zero['base_logits'],atol=0,rtol=0)
        options=settings();options['trust_radius']=0.
        head=DiscriminativeGeometry(8,2,2,4,options)
        out=head(torch.randn(2,8),torch.randn(2,8))
        torch.testing.assert_close(out['logits'],out['base_logits'],atol=0,rtol=0)

    def test_policy_schema_and_legacy_default(self):
        options=settings();validate_discriminative_geometry(options)
        for key,value in (('contraction',1.),('max_trials',0),('armijo',.5),('roundoff_factor',float('nan'))):
            invalid=copy.deepcopy(options);invalid['backtracking'][key]=value
            with self.assertRaises(ValueError):validate_discriminative_geometry(invalid)
        legacy=copy.deepcopy(options);legacy['qp_step_policy']='lipschitz';legacy.pop('backtracking')
        validate_discriminative_geometry(legacy)
        missing=copy.deepcopy(options);missing.pop('backtracking')
        with self.assertRaises(ValueError):validate_discriminative_geometry(missing)

    def test_independent_saved_step_policy_verification(self):
        for policy in ('backtracking','lipschitz'):
            options=settings();options['qp_step_policy']=policy
            head=DiscriminativeGeometry(4,2,2,2,options)
            # Use the actual geometric problem so exact trace logits are defined.
            out=head(torch.randn(2,4),torch.randn(2,4),solver_steps=3,return_solver_state=True)
            state=out['solver_state'];ids=['a','b']
            with torch.no_grad():rows=trace_records(head,state,ids,{},'test','full',set(ids))
            arrays={}
            for index,sample in enumerate(ids):
                prefix='sample_'+sample
                for key,value in state['problem'].items():
                    if isinstance(value,torch.Tensor):arrays[prefix+'__'+key]=value[index].detach().numpy()
                arrays[prefix+'__trace__full']=torch.stack(state['weight_trace'])[:,index].detach().numpy()
            roster={'numerical_store_version':2,'reference_ids':[],
                'array_prefix_to_id':{'sample_'+s:s for s in ids},'initial_problem_lam':head.lam,
                'preservation_power':4,'independent_objective':False,
                'solver_policy':{'policy':policy,'step_cap':head.step,'safety':head.step_safety,
                    'lipschitz_floor':head.lipschitz_floor,'backtracking':head.backtracking}}
            cfg={'evaluation':{'discriminative':{'settings':{'reference_tolerance':1e-6}}}}
            buffer=io.BytesIO();np.savez(buffer,**arrays);buffer.seek(0)
            with np.load(buffer,allow_pickle=False) as loaded:
                checks=verify_numerical_store(loaded,roster,{'solver_traces.csv':rows},cfg)
                self.assertEqual(checks[0]['status'],'pass')
                if policy=='backtracking':
                    corrupted=copy.deepcopy(rows)
                    next(row for row in corrupted if row['iteration']>0)['backtracks']+=1
                    with self.assertRaisesRegex(ValueError,'contraction grid'):
                        verify_numerical_store(loaded,roster,{'solver_traces.csv':corrupted},cfg)


if __name__=='__main__':unittest.main()
