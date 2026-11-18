"""Hardware-policy and startup checks; no pretrained files or GPU are needed."""
from __future__ import annotations

import contextlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from bmrga.utils import environment
from bmrga.utils.runtime import autocast_context,resolve_device,resolve_precision


class AutomaticRuntimeTests(unittest.TestCase):
    def setUp(self):
        environment.clear_preflight_cache()

    def cfg(self,**settings):
        return {'training':{'device':'cpu','precision':'auto'},
                'environment':{'check_on_start':True,'probe_on_start':True,
                               'require_cuda':False,'check_imports':False,
                               'cuda_probe_size':16,
                               'requirements_file':'requirements.txt',**settings},
                'logging':{'tqdm':False,'tqdm_mininterval':0.}}

    def test_cpu_auto_resolves_fp32_and_retains_cpu_smoke_fallback(self):
        cfg=self.cfg()
        cfg['training']['device']='auto'
        with patch('torch.cuda.is_available',return_value=False):
            device=resolve_device(cfg)
        self.assertEqual(device,torch.device('cpu'))
        for precision in ('auto','bf16','fp16','fp32'):
            self.assertEqual(resolve_precision(precision,device),'fp32')
            with autocast_context(precision,device):
                self.assertEqual((torch.ones(2,2)@torch.ones(2,2)).dtype,torch.float32)
        with self.assertRaises(ValueError): resolve_precision('invalid',device)

    def test_auto_cuda_prefers_native_bf16_and_falls_back_to_fp16(self):
        calls=[]
        def supported(*,including_emulation=True):
            calls.append(including_emulation)
            return True
        with patch('torch.cuda.is_bf16_supported',side_effect=supported):
            # A Mock's generic signature takes the compatible no-keyword path.
            self.assertEqual(resolve_precision('auto',torch.device('cuda')),'bf16')
            cfg=self.cfg();cfg['training']['device']='auto'
            with patch('torch.cuda.is_available',return_value=True):
                self.assertEqual(resolve_device(cfg),torch.device('cuda'))
        with patch('torch.cuda.is_bf16_supported',new=supported):
            self.assertEqual(resolve_precision('auto',torch.device('cuda')),'bf16')
        self.assertEqual(calls[-1],False)
        with patch('torch.cuda.is_bf16_supported',return_value=False):
            self.assertEqual(resolve_precision('auto',torch.device('cuda')),'fp16')
            with self.assertRaises(RuntimeError): resolve_precision('bf16',torch.device('cuda'))
            self.assertEqual(resolve_precision('fp32',torch.device('cuda')),'fp32')
        self.assertEqual(self.cfg()['training']['precision'],'auto','Policy resolution must not mutate requested configuration')

    def test_auto_autocast_uses_resolved_cuda_dtype_without_allocating(self):
        for supported,dtype in ((True,torch.bfloat16),(False,torch.float16)):
            with self.subTest(bf16=supported),patch('torch.cuda.is_bf16_supported',return_value=supported), \
                 patch('torch.autocast',return_value=contextlib.nullcontext()) as automatic:
                with autocast_context('auto',torch.device('cuda')):
                    pass
                automatic.assert_called_once_with(device_type='cuda',dtype=dtype)

    def test_preflight_checks_packages_and_hardware_once_without_installing(self):
        with patch.object(environment,'verify_requirements',return_value=[]) as requirements, \
             patch.object(environment,'validate_hardware',return_value={'device':'cpu','cuda_probe':'not_run'}) as hardware, \
             patch('subprocess.run',side_effect=AssertionError('Startup must not install packages')):
            result=environment.preflight(self.cfg())
            cached=environment.preflight(self.cfg())
        self.assertTrue(result['checked'])
        self.assertFalse(result['cached'])
        self.assertTrue(cached['cached'])
        self.assertEqual(result['problems'],[])
        requirements.assert_called_once();hardware.assert_called_once()

    def test_preflight_aggregates_failures_and_still_probes_device(self):
        with patch.object(environment,'verify_requirements',return_value=['transformers: missing']) as requirements, \
             patch.object(environment,'validate_hardware',return_value={'device':'cpu'}) as hardware:
            with self.assertRaisesRegex(RuntimeError,'transformers: missing') as error:
                environment.preflight(self.cfg())
            with self.assertRaises(RuntimeError): environment.preflight(self.cfg())
        self.assertIn('existing Vast Python',str(error.exception))
        self.assertEqual(requirements.call_count,2);self.assertEqual(hardware.call_count,2)

    def test_preflight_can_be_explicitly_disabled_for_isolation_tests(self):
        with patch.object(environment,'verify_requirements') as requirements, \
             patch.object(environment,'validate_hardware') as hardware,self.assertLogs(level='WARNING'):
            result=environment.preflight(self.cfg(check_on_start=False))
        self.assertFalse(result['checked'])
        requirements.assert_not_called();hardware.assert_not_called()

    def test_explicit_cuda_requirement_prevents_a_cpu_deployment_pass(self):
        with patch.object(environment,'verify_requirements',return_value=[]), \
             patch.object(environment,'resolve_device',return_value=torch.device('cpu')), \
             patch.object(environment,'validate_hardware') as hardware:
            with self.assertRaisesRegex(RuntimeError,'CUDA is required'):
                environment.preflight(self.cfg(require_cuda=True))
        hardware.assert_not_called()

    def test_optional_kernel_probe_does_not_disable_package_checks(self):
        with patch.object(environment,'verify_requirements',return_value=[]) as requirements, \
             patch.object(environment,'resolve_device',return_value=torch.device('cpu')), \
             patch.object(environment,'validate_hardware') as hardware:
            result=environment.preflight(self.cfg(probe_on_start=False))
        requirements.assert_called_once();hardware.assert_not_called()
        self.assertEqual(result['hardware']['encoder_precision'],'fp32')
        self.assertEqual(result['hardware']['cuda_probe'],'not_run')

    def test_check_env_reexports_shared_requirement_api_for_existing_callers(self):
        spec=importlib.util.spec_from_file_location('bmrga_check_env_auto_test',ROOT/'scripts'/'check_env.py')
        checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
        self.assertIs(checker.verify_requirements,environment.verify_requirements)
        self.assertIs(checker.importlib,environment.importlib)
        with tempfile.TemporaryDirectory(prefix='.auto-runtime-audit-',dir=ROOT) as directory:
            filename=Path(directory)/'requirements.txt'
            filename.write_text('torch>=999\ntransformers>=999\n',encoding='utf8')
            cfg=self.cfg();cfg['environment']['requirements_file']=str(filename)
            with patch.object(checker.importlib.metadata,'version',return_value='1.0'),self.assertLogs(level='ERROR'):
                failures=checker.verify_requirements(cfg)
        self.assertEqual(len(failures),2)


if __name__=='__main__':
    unittest.main(verbosity=2)
