"""One-YAML entrypoint contracts, without training or benchmark reads."""
import contextlib
import copy
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch,Mock
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]


class YamlEntrypointTests(unittest.TestCase):
    def test_every_public_script_rejects_extra_arguments_before_work(self):
        for script in sorted((ROOT/'scripts').glob('*.py'))+[ROOT/'data_unzip.py']:
            with self.subTest(script=script.name),patch.object(sys,'argv',[str(script),'config/archive/mirage_news_alignment.yaml','extra']),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):runpy.run_path(str(script),run_name='__main__')

    def test_legacy_data_helper_import_is_safe_and_dataset_yaml_still_dispatches(self):
        namespace=runpy.run_path(str(ROOT/'data_unzip.py'))
        prepare=Mock(return_value={'scope':'test-only dispatch'})
        with patch('runpy.run_path',return_value={'main':prepare}) as load, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(namespace['main']('config/archive/mm_health_alignment.yaml'),{'scope':'test-only dispatch'})
        load.assert_called_once_with(str(ROOT/'scripts'/'prepare_data.py'))
        prepare.assert_called_once_with('config/archive/mm_health_alignment.yaml')

    def test_scientific_controller_uses_the_same_single_yaml_front_door(self):
        namespace=runpy.run_path(str(ROOT/'scripts'/'experiments.py'))
        with patch('bmrga.experiments.benchmark.run_benchmark',return_value={'status':'mocked_dispatch'}) as run:
            self.assertEqual(namespace['main'](['config/archive/mirage_news_alignment.yaml']),0)
        run.assert_called_once_with('config/archive/mirage_news_alignment.yaml')

    def test_audit_options_and_paths_come_from_yaml(self):
        namespace=runpy.run_path(str(ROOT/'scripts'/'audit_snli_ve.py'))
        cfg=yaml.safe_load((ROOT/'config/snli_ve.yaml').read_text(encoding='utf8'))
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs',prefix='.yaml-audit-') as directory:
            cfg['audit']['output_dir']=str(Path(directory)/'report')
            cfg['audit'].update(batch_size=7,image_samples_per_split=2,processed_jpeg_quality=85)
            report={'total_rows':2,'total_shards':1,'image_filename_disjoint':True,'full_image_verification':{'passed':True}}
            audit=Mock(return_value=report);write=Mock(return_value=Path(cfg['audit']['output_dir']))
            with patch.dict(namespace['main'].__globals__,read_config=lambda _:copy.deepcopy(cfg)), \
                    patch.dict(namespace['main'].__globals__,audit_parquet=audit,write_audit=write),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(namespace['main']('config/snli_ve.yaml'),0)
            self.assertEqual(audit.call_args.kwargs['batch_size'],7)
            self.assertEqual(audit.call_args.kwargs['image_samples_per_split'],2)
            self.assertEqual(audit.call_args.kwargs['processed_jpeg_quality'],85)
            write.assert_called_once_with(report,Path(cfg['audit']['output_dir']))


if __name__=='__main__':unittest.main()
