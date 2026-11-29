"""Final deployment invariants without datasets, pretrained weights or epochs."""
from __future__ import annotations
import ast
import copy
import contextlib
import io
import logging
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
import torch
from packaging.requirements import Requirement

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config,validate_data_paths,validate_training_settings,cpu_threads,num_workers
from bmrga.utils.runtime import init_runtime
from bmrga.engine.checkpoint import environment_identity


class FinalAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.final-audit-',dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.cfg=read_config('config/archive/mirage_news_alignment.yaml')

    def test_config_rejects_log_artifact_collisions_before_entrypoints(self):
        filename=self.root/'config.yaml'
        for section,key,bad in (('logging','log_file','best.pt'),('logging','log_file','../outside.log'),
                                ('environment','log_file','last.pt'),('environment','log_file','../outside.log'),
                                ('data','prepare_log',str(Path(self.cfg['data']['prepared_dir'])/'train.jsonl'))):
            cfg=copy.deepcopy(self.cfg);cfg[section][key]=bad
            filename.write_text(yaml.safe_dump(cfg),encoding='utf8')
            with self.subTest(section=section,bad=bad),self.assertRaises(ValueError): read_config(str(filename))

    def test_runtime_direct_call_cannot_append_to_checkpoints_or_escape(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['project'].update(output_dir=str(self.root),run_name='run')
        run=self.root/'run';run.mkdir()
        sentinel=run/'best.pt';sentinel.write_bytes(b'legitimate existing checkpoint must stay unchanged')
        for phase,section in (('TRAIN','logging'),('ENVIRONMENT_CHECK','environment')):
            for bad in ('best.pt','../outside.log',str(self.root/'absolute.log')):
                cfg[section]['log_file']=bad
                with self.subTest(phase=phase,path=bad),self.assertRaises(ValueError): init_runtime(cfg,phase)
                self.assertEqual(sentinel.read_bytes(),b'legitimate existing checkpoint must stay unchanged')
                self.assertEqual(list(run.iterdir()),[sentinel])
                self.assertFalse((self.root/'outside.log').exists())
                self.assertFalse((self.root/'absolute.log').exists())

    def test_two_persistent_worker_pools_fit_auto_cpu_budget(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['training'].update(num_workers='auto',cpu_threads='auto',worker_pool_budget=2)
        for available in (1,2,4,8,16,32,64):
            with self.subTest(cpus=available),patch('bmrga.utils.config.available_cpus',return_value=available):
                threads=cpu_threads(cfg);workers=num_workers(cfg)
                self.assertGreaterEqual(workers,0)
                self.assertLessEqual(workers,cfg['training']['max_workers'])
                self.assertLessEqual(2*workers+threads,available)
        cfg['training']['num_workers']=3
        self.assertEqual(num_workers(cfg),3,'Explicit worker settings remain an intentional override')
        cfg['training']['worker_pool_budget']=0
        with self.assertRaises(ValueError): validate_training_settings(cfg)

    def test_invalid_encoder_shape_and_trust_settings_fail_in_yaml_loader(self):
        filename=self.root/'config.yaml'
        for key,bad in (('text_max_length',0),('text_max_length',True),('text_max_length',1.5),
                        ('image_size',0),('image_size',False),('image_size',-16),('trust_remote_code','false')):
            cfg=copy.deepcopy(self.cfg);cfg['model'][key]=bad
            filename.write_text(yaml.safe_dump(cfg),encoding='utf8')
            with self.subTest(key=key,value=bad),self.assertRaises(ValueError): read_config(str(filename))

    def test_checkpoint_identity_records_resolved_auto_cpu_resources(self):
        with patch('bmrga.engine.checkpoint.available_cpus',return_value=20), \
             patch('torch.get_num_threads',return_value=4):
            first=environment_identity(torch.device('cpu'))
        with patch('bmrga.engine.checkpoint.available_cpus',return_value=20), \
             patch('torch.get_num_threads',return_value=5):
            changed_threads=environment_identity(torch.device('cpu'))
        with patch('bmrga.engine.checkpoint.available_cpus',return_value=24), \
             patch('torch.get_num_threads',return_value=4):
            changed_capacity=environment_identity(torch.device('cpu'))
        self.assertEqual(first['cpu_threads'],4)
        self.assertEqual(first['cpu_affinity_capacity'],20)
        self.assertNotEqual(first,changed_threads)
        self.assertNotEqual(first,changed_capacity)

    def test_all_executable_entrypoints_reject_zero_or_extra_yaml_arguments(self):
        # Dataset entrypoints take one YAML. Experiment/statistics CLIs have
        # argparse subcommands and are exercised in their own focused suites.
        for name in ('run.py','train.py','evaluate.py','prepare_data.py','check_env.py'):
            filename=ROOT/'scripts'/name
            for arguments in ([],['config/archive/mirage_news_alignment.yaml','extra.yaml']):
                with self.subTest(script=filename.name,args=arguments), \
                     patch.object(sys,'argv',[str(filename),*arguments]), \
                     contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        runpy.run_path(str(filename),run_name='__main__')
                    self.assertIn('Usage:',str(raised.exception))

    def test_production_import_dependencies_and_no_generative_graph_architecture(self):
        requirements={Requirement(line).name.lower().replace('_','-')
                      for line in (ROOT/'requirements.txt').read_text().splitlines()
                      if line.strip() and not line.startswith('#')}
        aliases={'PIL':'pillow','sklearn':'scikit-learn','yaml':'pyyaml'}
        banned={'torch_geometric','dgl','networkx','langchain','llama_cpp','ollama'}
        externals=set()
        for filename in [*(ROOT/'src'/'bmrga').rglob('*.py'),*(ROOT/'scripts').glob('*.py')]:
            source=filename.read_text(encoding='utf8');tree=ast.parse(source,filename=str(filename))
            for node in ast.walk(tree):
                names=[]
                if isinstance(node,ast.Import): names=[alias.name for alias in node.names]
                elif isinstance(node,ast.ImportFrom) and node.level==0 and node.module: names=[node.module]
                for name in names:
                    root=name.split('.')[0]
                    self.assertNotIn(root,banned,str(filename))
                    if root not in sys.stdlib_module_names and root!='bmrga': externals.add(root)
                if isinstance(node,ast.Name):
                    self.assertNotIn(node.id,('AutoModelForCausalLM','AutoModelForSeq2SeqLM','NotImplementedError'),str(filename))
            self.assertTrue(source.strip(),str(filename))
        for name in externals:
            self.assertIn(aliases.get(name,name).lower().replace('_','-'),requirements,name)
        self.assertTrue({'run.py','train.py','evaluate.py','prepare_data.py','check_env.py'}
                        .issubset({path.name for path in (ROOT/'scripts').glob('*.py')}))


if __name__=='__main__':
    unittest.main(verbosity=2)
