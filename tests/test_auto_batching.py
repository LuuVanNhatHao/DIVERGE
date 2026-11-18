"""CPU tensor/state tests and mocked CUDA accounting; no real GPU claims."""
from __future__ import annotations

import copy
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine import batching


class ProbeNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(2,2)
        self.dropout=nn.Dropout(.2)
        self.register_buffer('counter',torch.tensor(0.))

    def forward(self,input_ids,attention_mask,pixel_values):
        self.counter.add_(1)
        self.register_buffer('temporary',torch.ones(1),persistent=False)
        random.random();np.random.rand()
        features=torch.stack((input_ids.float().mean(dim=1),pixel_values.mean(dim=(1,2,3))),dim=-1)
        logits=self.linear(self.dropout(features))
        return {'logits':logits,'relation_regularizer':.01*self.linear.weight.square().mean()}


class AutoBatchingTests(unittest.TestCase):
    def config(self):
        return {'model':{'text_max_length':4,'image_size':2,'num_classes':2},
                'training':{'batch_size':'auto','eval_batch_size':'auto','accumulation_steps':'auto',
                    'effective_batch_size':32,'cpu_batch_size':2,
                    'batch_size_candidates':[2,4,8,16,32],
                    'eval_batch_size_candidates':[2,4,8,16,32,64,128],
                    'auto_batch_memory_fraction':.9,'auto_batch_reserve_gb':0.,'precision':'fp32'},
                'logging':{'tqdm':False,'tqdm_mininterval':0.}}

    def example(self):
        return {'input_ids':torch.ones(2,4,dtype=torch.long),
                'attention_mask':torch.ones(2,4,dtype=torch.long),
                'pixel_values':torch.randn(2,3,2,2),
                'labels':torch.tensor([999,999]),'id':['not-used-a','not-used-b']}

    def mock_cuda(self):
        return (patch('torch.cuda.empty_cache'),patch('torch.cuda.reset_peak_memory_stats'),
                patch('torch.cuda.mem_get_info',return_value=(1000,1000)),
                patch('torch.cuda.memory_allocated',return_value=100))

    def test_cpu_auto_and_explicit_batches_never_probe_or_change_configuration(self):
        cfg=self.config();before=copy.deepcopy(cfg)
        with patch.object(batching,'_cuda_probe') as probe,patch('torch.cuda.mem_get_info') as memory:
            train=batching.resolve_batching(cfg,None,None,torch.device('cpu'))
            evaluation=batching.resolve_batching(cfg,None,None,torch.device('cpu'),phase='evaluation')
            self.assertEqual((train['batch_size'],train['accumulation_steps'],train['effective_batch_size']),(2,16,32))
            self.assertEqual(evaluation['batch_size'],2)
            self.assertEqual(train['selection'],'cpu_fallback')
            probe.assert_not_called();memory.assert_not_called()
        self.assertEqual(cfg,before)
        cfg['training'].update(batch_size=4,accumulation_steps=2)
        with patch.object(batching,'_cuda_probe') as probe:
            explicit=batching.resolve_batching(cfg,None,None,torch.device('cuda'))
            probe.assert_not_called()
        self.assertEqual((explicit['batch_size'],explicit['accumulation_steps'],explicit['effective_batch_size']),(4,2,8))
        self.assertEqual(explicit['selection'],'configured')

    def test_real_tiny_forward_backward_restores_weights_buffers_modes_and_rng(self):
        torch.manual_seed(71);random.seed(72);np.random.seed(73)
        model=ProbeNetwork().eval();model.dropout.train()
        example=self.example();cfg=self.config()
        state={key:value.clone() for key,value in model.state_dict().items()}
        modes=[module.training for module in model.modules()]
        torch_rng=torch.get_rng_state().clone();python_rng=random.getstate();numpy_rng=np.random.get_state()
        with batching._preserve_probe_state(model):
            batching._run_model_probe(model,example,cfg,torch.device('cpu'),2,True)
            self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        self.assertEqual(list(model.state_dict()),list(state))
        self.assertTrue(all(torch.equal(value,state[key]) for key,value in model.state_dict().items()))
        self.assertNotIn('temporary',model._buffers)
        self.assertEqual([module.training for module in model.modules()],modes)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertTrue(torch.equal(torch.get_rng_state(),torch_rng))
        self.assertEqual(random.getstate(),python_rng)
        current=np.random.get_state()
        self.assertEqual(current[0],numpy_rng[0]);np.testing.assert_array_equal(current[1],numpy_rng[1])
        self.assertEqual(current[2:],numpy_rng[2:])

    def test_probe_activates_full_token_length_without_changing_real_masks(self):
        cfg=self.config();example=self.example()
        example['attention_mask'][:,2:]=0
        original_mask=example['attention_mask'].clone()
        original_ids=example['input_ids'].clone()
        inputs,targets=batching._repeat_inputs(example,cfg,4,torch.device('cpu'))
        self.assertEqual(tuple(inputs['attention_mask'].shape),(4,4))
        self.assertTrue(torch.equal(inputs['attention_mask'],torch.ones(4,4,dtype=original_mask.dtype)))
        self.assertTrue(torch.equal(example['attention_mask'],original_mask))
        self.assertTrue(torch.equal(example['input_ids'],original_ids))
        self.assertEqual(targets.tolist(),[0,1,0,1])
        self.assertEqual(example['labels'].tolist(),[999,999])

    def test_probe_state_is_restored_on_error_and_existing_gradients_are_protected(self):
        model=ProbeNetwork().eval();cfg=self.config();example=self.example()
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with batching._preserve_probe_state(model):
                batching._run_model_probe(model,example,cfg,torch.device('cpu'),2,True)
                raise RuntimeError('intentional model failure')
        self.assertFalse(model.training)
        self.assertEqual(model.counter.item(),0.)
        self.assertNotIn('temporary',model._buffers)
        gradient=torch.ones_like(model.linear.weight);model.linear.weight.grad=gradient
        with self.assertRaisesRegex(ValueError,'existing gradients'):
            with batching._preserve_probe_state(model):
                self.fail('Existing gradient guard was bypassed')
        self.assertIs(model.linear.weight.grad,gradient)

    def test_cuda_memory_budget_includes_future_adam_and_preserves_effective_batch(self):
        cfg=self.config();model=ProbeNetwork()
        peaks={2:200,4:400,8:700,16:860,32:960}
        contexts=self.mock_cuda()
        with contexts[0],contexts[1],contexts[2],contexts[3], \
             patch.object(batching,'_cuda_probe',side_effect=lambda _m,_e,_c,_d,size,_t:peaks[size]) as probe:
            result=batching.resolve_batching(cfg,model,self.example(),torch.device('cuda'))
        self.assertEqual(result['memory_budget_bytes'],900)
        self.assertEqual(result['optimizer_reserve_bytes'],48)
        self.assertEqual((result['batch_size'],result['accumulation_steps'],result['effective_batch_size']),(8,4,32))
        self.assertEqual(result['probes'][0]['status'],'headroom_exceeded')
        self.assertEqual(result['probes'][-1]['status'],'fits')
        self.assertEqual([item['batch_size'] for item in result['probes']],[32,16,8])
        self.assertEqual(probe.call_count,3)

    def test_cuda_oom_keeps_smaller_candidate_but_other_errors_propagate(self):
        cfg=self.config();model=ProbeNetwork();contexts=self.mock_cuda()
        with contexts[0],contexts[1],contexts[2],contexts[3], \
             patch.object(batching,'_cuda_probe',side_effect=[torch.cuda.OutOfMemoryError('synthetic unit OOM'),200]):
            result=batching.resolve_batching(cfg,model,self.example(),torch.device('cuda'))
        self.assertEqual(result['batch_size'],16)
        self.assertEqual(result['probes'][0]['status'],'cuda_oom')
        contexts=self.mock_cuda()
        with contexts[0],contexts[1],contexts[2],contexts[3], \
             patch.object(batching,'_cuda_probe',side_effect=RuntimeError('shape/backend failure')):
            with self.assertRaisesRegex(RuntimeError,'shape/backend'):
                batching.resolve_batching(cfg,model,self.example(),torch.device('cuda'))

    def test_validation_reserve_differs_from_standalone_evaluation(self):
        cfg=self.config();model=ProbeNetwork()
        for reserve,expected in ((False,128),(True,8)):
            contexts=self.mock_cuda()
            with contexts[0],contexts[1],contexts[2],contexts[3], \
                 patch.object(batching,'_cuda_probe',side_effect=lambda _m,_e,_c,_d,size,_t:700 if size<=8 else 880):
                result=batching.resolve_batching(cfg,model,self.example(),torch.device('cuda'),phase='evaluation',reserve_optimizer=reserve)
            self.assertEqual(result['batch_size'],expected)
            self.assertIsNone(result['accumulation_steps'])
        contexts=self.mock_cuda()
        with contexts[0],contexts[1],contexts[2],contexts[3],patch.object(batching,'_cuda_probe',return_value=880):
            result=batching.resolve_batching(cfg,model,self.example(),torch.device('cuda'),phase='evaluation',reserve_optimizer=True,optimizer_state_bytes=48)
        self.assertEqual(result['batch_size'],128)
        self.assertEqual(result['optimizer_reserve_bytes'],0)

    def test_invalid_candidates_and_no_fit_fail_without_silent_cpu_fallback(self):
        cfg=self.config();model=ProbeNetwork()
        for values in ([3,8],[64],[0,2],[True,2],[]):
            bad=copy.deepcopy(cfg);bad['training']['batch_size_candidates']=values
            with self.subTest(values=values),self.assertRaises(ValueError):
                batching.resolve_batching(bad,model,self.example(),torch.device('cuda'))
        contexts=self.mock_cuda()
        with contexts[0],contexts[1],contexts[2],contexts[3],patch.object(batching,'_cuda_probe',return_value=1000):
            with self.assertRaisesRegex(RuntimeError,'No CUDA microbatch candidate fits'):
                batching.resolve_batching(cfg,model,self.example(),torch.device('cuda'))


if __name__=='__main__':
    unittest.main(verbosity=2)
