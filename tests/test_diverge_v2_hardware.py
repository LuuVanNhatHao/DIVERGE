"""M25: optional cached real encoders and tiny CPU/CUDA numerical agreement."""
from __future__ import annotations

import os
import unittest
import numpy as np
import torch
from PIL import Image

from diverge_v2_helpers import ROOT
from diverge_v2.config import load
from diverge_v2.geometry import solve
from diverge_v2.model import DIVERGEv2
from diverge_v2.loss import teacher_targets,main_numerator
from bmrga.models.encoders import load_processors
from bmrga.utils.environment import verify_requirements
from bmrga.utils.runtime import init_runtime


class OptionalHardwareTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable/masked; CPU logic tests do not validate AMP or GPU kernels')
    def test_M25_CPU_CUDA_tiny_solver_agreement(self):
        from test_diverge_v2_mathematics import tiny_problem
        cfg,_,_,problem=tiny_problem(batch=2)
        cpu={k:v.detach().float() if isinstance(v,torch.Tensor) else v for k,v in problem.items()}
        gpu={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in cpu.items()}
        options={**cfg['solver'],'policy':'safe_fixed','steps':4}
        with torch.no_grad():a,_=solve(cpu,options);b,_=solve(gpu,options)
        torch.testing.assert_close(a,b.cpu(),atol=2e-5,rtol=2e-5)

    @unittest.skipUnless(os.environ.get('DIVERGE_V2_REAL_ENCODER_PREFLIGHT')=='1' and torch.cuda.is_available(),
        'Explicit researcher opt-in, cached weights, compatible Transformers and CUDA required; never downloads')
    def test_M25_cached_real_two_examples_forward_backward(self):
        cfg,base=load('config/diverge_v2_mirage_news.yaml')
        base['model']['local_files_only']=True
        base['training'].update(num_workers=0,batch_size=2,eval_batch_size=2)
        base['project'].update(output_dir=str(ROOT/'outputs/experiments/mirage_news/diverge_v2'),run_name='cached_encoder_preflight')
        self.assertEqual(verify_requirements(base),[])
        init_runtime(base,'V2 CACHED ENCODER PREFLIGHT')
        tokenizer,processor=load_processors(base)
        text=tokenizer(['Compatibility example one.','Compatibility example two.'],max_length=base['model']['text_max_length'],
            truncation=True,padding='max_length',return_tensors='pt')
        images=[Image.fromarray(np.full((224,224,3),value,dtype=np.uint8)) for value in (64,192)]
        pixels=processor(images=images,return_tensors='pt')['pixel_values']
        data={'input_ids':text['input_ids'].cuda(),'attention_mask':text['attention_mask'].cuda(),
            'pixel_values':pixels.cuda(),'labels':torch.tensor([0,1],device='cuda')}
        model=DIVERGEv2(cfg,base).cuda();model.configure_support([10,10]);model.configure_stage('joint')
        torch.cuda.reset_peak_memory_stats()
        output=model(**{k:data[k] for k in ('input_ids','attention_mask','pixel_values')})
        self.assertEqual(tuple(output['base_modality_logits'].shape),(2,2,2));self.assertEqual(output['delta'].dtype,torch.float32)
        main_numerator(output,data['labels'],teacher_targets(model,data),cfg,legacy_cfg=base).backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        print({'real_pretrained':True,'samples':2,'optimizer_updates':0,'peak_cuda_bytes':torch.cuda.max_memory_allocated()})
