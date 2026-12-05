"""Two synthetic pairs; all trained branches and control gradient invariance."""
import copy
import unittest
import torch
from diverge_v2_helpers import configuration,encoders,batch
from diverge_v2.config import load
from diverge_v2.registry import development_arms,build_plan
from diverge_v2.model import DIVERGEv2
from diverge_v2.loss import teacher_targets,main_numerator,unchanged_eval
from diverge_v2.canonical import classify


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(13)
        self.cfg,self.base=configuration()
        phase_b,_=load('config/diverge_v2_phase_b_mirage_news.yaml');self.cfg['phase_b']=phase_b['phase_b']
        self.inputs=batch()

    def test_all_twelve_trained_configurations_forward_backward(self):
        selected=development_arms(self.cfg)['A7']
        plan=build_plan(self.cfg,self.base,'core',candidate=selected,approved_b11=True,approved_extras=[])
        self.assertEqual(len(plan['arms']),12)
        for name,variant in plan['arms'].items():
            with self.subTest(arm=name):
                model=DIVERGEv2(self.cfg,self.base,variant,encoders=encoders(self.base));model.configure_support([2,2]);model.configure_stage('joint')
                with unchanged_eval(model):
                    output=model(**{k:self.inputs[k] for k in ('input_ids','attention_mask','pixel_values')})
                    loss=main_numerator(output,self.inputs['labels'],teacher_targets(model,self.inputs),model.cfg,legacy_cfg=self.base)
                    loss.backward()
                self.assertEqual(tuple(output['logits'].shape),(2,2));self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))
                if not model.legacy:self.assertTrue((output['weights']>=0).all())

    def test_non_solver_historical_branches_unchanged_logits_loss_and_gradients(self):
        for name in ('A0','A1','A10','A11'):
            with self.subTest(arm=name):
                cfg=copy.deepcopy(self.cfg);cfg['phase_b']['literal_target_mass']=False
                old=DIVERGEv2(cfg,self.base,development_arms(cfg)[name],encoders=encoders(self.base))
                old.configure_support([2,2]);old.configure_stage('joint');new=copy.deepcopy(old);new.cfg['phase_b']['literal_target_mass']=True
                results=[]
                for model in (old,new):
                    with unchanged_eval(model):
                        output=model(**{k:self.inputs[k] for k in ('input_ids','attention_mask','pixel_values')})
                        loss=main_numerator(output,self.inputs['labels'],teacher_targets(model,self.inputs),model.cfg,legacy_cfg=self.base)
                        loss.backward()
                    results.append((output['logits'],loss,[p.grad for p in model.parameters()]))
                torch.testing.assert_close(results[0][0],results[1][0],atol=0,rtol=0)
                torch.testing.assert_close(results[0][1],results[1][1],atol=0,rtol=0)
                for a,b in zip(results[0][2],results[1][2]):
                    self.assertEqual(a is None,b is None)
                    if a is not None:torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_legacy_cached_chunk_merging_keeps_per_sample_predictions(self):
        self.base['training']['eval_batch_size']=1
        for name in ('A1',):
            model=DIVERGEv2(self.cfg,self.base,development_arms(self.cfg)[name],encoders=encoders(self.base));model.configure_stage('joint')
            with unchanged_eval(model),torch.no_grad():
                encoded=model.encode_modalities(**{k:self.inputs[k] for k in ('input_ids','attention_mask','pixel_values')})
                result=classify(model,encoded,self.base,adapt=True)
                actual=torch.cat([model.classify_embeddings({k:v[i:i+1] for k,v in encoded.items()},adapt=True)['logits'] for i in range(2)])
            torch.testing.assert_close(result['logits'],actual,atol=0,rtol=0)


if __name__=='__main__':unittest.main()
