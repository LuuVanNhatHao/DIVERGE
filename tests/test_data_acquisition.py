"""Tiny ZIP acquisition fixtures: no network, dataset or pretrained downloads."""
import contextlib
import copy
import io
import os
from pathlib import Path
import runpy
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.data.acquisition import acquire_bundle


class DataAcquisitionTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='.data-acquisition-',dir=ROOT/'outputs')
        self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        self.cfg={'download':{'google_drive_file_id':'fixture-id','archive_path':'bundle.zip',
            'extraction_root':'.','allowed_roots':['data'],'chunk_bytes':4,'resume':True,'progress':False}}

    def archive(self,entries=None):
        with zipfile.ZipFile(self.root/'bundle.zip','w') as archive:
            for name,value in (entries or [('data/Mirage-news/a.txt',b'article-a'),('data/MM-Health/b.txt',b'article-b')]):
                archive.writestr(name,value)

    def run_bundle(self,cfg=None):
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            return acquire_bundle(self.cfg if cfg is None else cfg,repo_root=self.root)

    def test_existing_zip_extracts_offline_and_reuses_only_identical_files(self):
        self.archive()
        with patch('bmrga.data.acquisition.importlib.import_module',side_effect=AssertionError('unexpected download')):
            first=self.run_bundle();again=self.run_bundle()
        self.assertEqual((first['extracted'],again['reused']),(2,2))
        self.assertEqual((self.root/'data/Mirage-news/a.txt').read_bytes(),b'article-a')
        self.assertFalse(list(self.root.rglob('*.extracting')))

    def test_zero_argument_entrypoint_is_import_safe_and_cwd_independent(self):
        with patch('bmrga.data.acquisition.acquire_bundle') as acquire:
            runpy.run_path(str(ROOT/'data_unzip.py'));acquire.assert_not_called()
            before=Path.cwd()
            try:
                os.chdir(self.root)
                with patch.object(sys,'argv',['data_unzip.py']):
                    runpy.run_path(str(ROOT/'data_unzip.py'),run_name='__main__')
            finally:os.chdir(before)
        self.assertEqual(acquire.call_count,1)
        self.assertEqual(acquire.call_args.args[0]['download']['google_drive_file_id'],
            '1A91f9_Ne2sP7B5f-u7B5uQ5xcUwDdBsy')

    def test_explicit_download_uses_configured_resume_and_output(self):
        def download(**kwargs):self.archive();return kwargs['output']
        fetch=Mock(side_effect=download)
        with patch.dict(sys.modules,{'gdown':SimpleNamespace(download=fetch)}):result=self.run_bundle()
        fetch.assert_called_once_with(id='fixture-id',output=str(self.root/'bundle.zip'),quiet=True,resume=True)
        self.assertEqual(result['extracted'],2)

    def test_differing_existing_data_is_preserved_before_any_new_extraction(self):
        self.archive([('data/MM-Health/new.txt',b'new'),('data/Mirage-news/a.txt',b'article-a')])
        existing=self.root/'data/Mirage-news/a.txt';existing.parent.mkdir(parents=True);existing.write_bytes(b'changed-a')
        with self.assertRaisesRegex(FileExistsError,'differs'):self.run_bundle()
        self.assertEqual(existing.read_bytes(),b'changed-a')
        self.assertFalse((self.root/'data/MM-Health/new.txt').exists())

    def test_unsafe_members_never_write_outside_data_roots(self):
        for name in ('../escape.txt','/absolute.txt','data/../../escape.txt',
                'data\\..\\..\\escape.txt','C:\\escape.txt','scripts/train.py'):
            with self.subTest(name=name):
                self.archive([(name,b'bad')])
                with self.assertRaises(ValueError):self.run_bundle()
                self.assertFalse((self.root/'data').exists())

    def test_duplicate_and_file_parent_collisions_are_rejected(self):
        for entries in ([('data/a',b'a'),('data/a/child',b'b')],
                [('data/a/child',b'b'),('data/a',b'a')],
                [('data/a',b'a'),('data/./a',b'b')]):
            with self.subTest(entries=entries):
                self.archive(entries)
                with self.assertRaises(ValueError):self.run_bundle()
                self.assertFalse((self.root/'data').exists())

    def test_zip_symlink_and_invalid_archive_are_rejected(self):
        info=zipfile.ZipInfo('data/link');info.create_system=3;info.external_attr=(stat.S_IFLNK|0o777)<<16
        self.archive([(info,b'../outside')])
        with self.assertRaisesRegex(ValueError,'Unsafe'):self.run_bundle()
        (self.root/'bundle.zip').write_bytes(b'<html>quota or incomplete download</html>')
        with self.assertRaisesRegex(ValueError,'complete ZIP'):self.run_bundle()
        self.assertFalse((self.root/'data').exists())

    def test_download_failure_and_unsafe_settings_fail_explicitly(self):
        with patch.dict(sys.modules,{'gdown':SimpleNamespace(download=Mock(return_value=None))}):
            with self.assertRaisesRegex(RuntimeError,'did not produce'):self.run_bundle()
        for field,value in (('archive_path','../outside.zip'),('allowed_roots',['.']),('chunk_bytes',0)):
            cfg=copy.deepcopy(self.cfg);cfg['download'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):self.run_bundle(cfg)


if __name__=='__main__':unittest.main()
