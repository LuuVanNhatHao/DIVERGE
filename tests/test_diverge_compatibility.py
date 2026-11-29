"""Byte-compatible canonical model behavior against the preserved source revision."""
from __future__ import annotations
import importlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from bmrga.models.discriminative import DiscriminativeGeometry


class CompatibilityTests(unittest.TestCase):
    def test_shipped_core_state_and_predictions_equal_baseline(self):
        archive=ROOT.parent/'diverge_compatibility_cc84716.zip'
        if archive.is_file():data=archive.read_bytes()
        else:
            result=subprocess.run(['git','-c','safe.directory='+ROOT.as_posix(),'archive','--format=zip','cc84716'],
                cwd=ROOT,capture_output=True)
            if result.returncode:self.skipTest('Preserved cc84716 checkout/archive unavailable; compatibility cannot be inferred')
            data=result.stdout
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix='diverge_compatibility_') as temporary:
            directory=Path(temporary)
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:bundle.extractall(directory)
            namespace='diverge_compatibility_baseline'
            package=types.ModuleType(namespace);package.__path__=[str(directory/'src/bmrga')]
            sys.modules[namespace]=package
            try:
                original=importlib.import_module(namespace+'.models.discriminative').DiscriminativeGeometry
                params=yaml.safe_load((ROOT/'config/mirage_news.yaml').read_text(encoding='utf8'))['geometry']
                for power in (2,4):
                    params['discriminative']['preservation_power']=power
                    for mode in ('bmrga','static','jde_only','no_car','no_preservation','independent','conditional_gating','displacement_matched_gating'):
                        torch.manual_seed(271);old=original(8,2,2,4,params,mode)
                        torch.manual_seed(271);new=DiscriminativeGeometry(8,2,2,4,params,mode)
                        self.assertEqual(list(old.state_dict()),list(new.state_dict()))
                        for name,value in old.state_dict().items():
                            torch.testing.assert_close(value,new.state_dict()[name],atol=0,rtol=0)
                        text=torch.randn(2,8);vision=torch.randn(2,8)
                        before=old(text,vision);after=new(text,vision)
                        for field in ('logits','base_logits','weights_t','weights_v','reliability_t','reliability_v'):
                            torch.testing.assert_close(before[field],after[field],atol=0,rtol=0,msg=f'{mode}/{power}/{field}')
            finally:
                for name in list(sys.modules):
                    if name==namespace or name.startswith(namespace+'.'):sys.modules.pop(name,None)


if __name__=='__main__':unittest.main()
