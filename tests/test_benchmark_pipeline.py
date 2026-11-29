"""The same public dataset-YAML entrypoint and CSV-only analysis on tiny fixtures."""
from __future__ import annotations
import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.utils.config import read_config
from bmrga.experiments.benchmark import run_benchmark,analysis_settings,_analysis
from bmrga.experiments.suite import load_plan
from bmrga.experiments.research_analysis import analyze_research
from test_selective_retention_integration import complete_fixture,csv_write


class BenchmarkPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='.benchmark-contract-',dir=ROOT/'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name).resolve()

    def config(self,dataset='mirage_news'):
        cfg=read_config('config/archive/'+dataset+'_alignment.yaml')
        # These tests exercise the historical generic controller; the new
        # scientific dispatcher has its own data-free orchestration suite.
        scientific=cfg['experiments'].pop('scientific')
        cfg['experiments'].pop('retention',None)
        cfg['training']['checkpoint'].pop('retain_for_science',None)
        cfg['experiments']['cleanup_checkpoints']=True
        for key in ('history_file','validation_predictions_file','verify_frozen_encoders','displacement_matching'):
            cfg['training'].pop(key,None)
        cfg['experiments']['studies']={}
        for name in ('frozen','alternative'):
            cfg['experiments']['studies'][name]={'enabled':False,'analysis_enabled':False,
                'suite_dir':str(self.root/name),'analysis_output_dir':str(self.root/(name+'-analysis')),
                'preset':'custom','variants':{'full':{},'static':{'model.geometry_mode':'static'}},
                'base_overrides':{'model.'+key:value for key,value in scientific['regimes'][name]['model_overrides'].items()}}
        cfg['experiments']['studies']['sensitivity']={'enabled':False,'analysis_enabled':False,
            'suite_dir':str(self.root/'sensitivity'),'analysis_output_dir':str(self.root/'sensitivity-analysis'),
            'preset':'sensitivity','base_overrides':{},'sensitivity_grid':{'model.metric_rank':[8,16]},
            'sensitivity_interactions':[]}
        cfg['experiments'].update(action='configure',suite_dir=str(self.root/'suite'))
        cfg['experiments']['research']['robustness']['reference_suite']=str(self.root/'suite')
        cfg['experiments']['analysis']['output_dir']=str(self.root/'analysis')
        path=self.root/'benchmark.yaml';path.write_text(yaml.safe_dump(cfg),encoding='utf8')
        return cfg,path

    def test_benchmarks_share_one_protocol_and_exact_seed_allocation(self):
        left=read_config('config/archive/mirage_news_alignment.yaml');right=read_config('config/archive/mm_health_alignment.yaml')
        self.assertEqual(set(left['experiments']),set(right['experiments']))
        self.assertEqual(left['experiments']['variants'],right['experiments']['variants'])
        for cfg in (left,right):
            exp=cfg['experiments']
            self.assertEqual(exp['seeds'],[7,13,42,44,46])
            self.assertEqual(sum(5 if name in exp['multiseed_variants'] else 1 for name in exp['variants']),41)
            self.assertTrue(exp['cleanup_checkpoints']);self.assertFalse(cfg['logging']['save_history_csv'])
            self.assertEqual(set(exp['scientific']['regimes']),{'fine_tuned','frozen','alternative'})
            self.assertEqual(exp['scientific']['protocol']['confirmatory_seeds'],[101,211,307,401,503])
        self.assertFalse(list((ROOT/'config').glob('*_v2.yaml')))

    def test_public_run_materializes_protocol_without_recursive_experiment_configs(self):
        cfg,path=self.config()
        with patch.object(sys,'argv',['scripts/run.py',str(path)]), \
             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(str(ROOT/'scripts/run.py'),run_name='__main__')
        _,plan=load_plan(self.root/'suite')
        self.assertEqual(len(plan['runs']),41)
        for entry in plan['runs']:
            generated=read_config(str(self.root/'suite'/entry['config']))
            self.assertNotIn('experiments',generated)
            self.assertTrue(generated['evaluation']['research']['enabled'])
            self.assertTrue(generated['evaluation']['profile']['enabled'])
        self.assertFalse((self.root/'analysis').exists())
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            run_benchmark(path)
        self.assertEqual(load_plan(self.root/'suite')[1]['definition_sha256'],plan['definition_sha256'])

    def test_optional_regimes_are_declared_in_the_same_yaml(self):
        cfg,path=self.config()
        for name in ('frozen','alternative'):
            study=cfg['experiments']['studies'][name]
            study.update(enabled=True,suite_dir=str(self.root/name),analysis_output_dir=str(self.root/(name+'-analysis')))
        path.write_text(yaml.safe_dump(cfg),encoding='utf8')
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):run_benchmark(path)
        _,frozen=load_plan(self.root/'frozen');_,alternative=load_plan(self.root/'alternative')
        f=read_config(str(self.root/'frozen'/frozen['runs'][0]['config']))
        a=read_config(str(self.root/'alternative'/alternative['runs'][0]['config']))
        self.assertTrue(f['model']['freeze_text']);self.assertTrue(f['model']['freeze_vision'])
        self.assertEqual(a['model']['text_id'],'microsoft/deberta-v3-small')
        self.assertEqual(a['model']['vision_id'],'google/siglip-base-patch16-224')
        self.assertEqual(len(a['model']['vision_revision']),40)

    def test_execute_dispatch_is_identical_for_both_benchmarks(self):
        for dataset in ('mirage_news','mm_health'):
            cfg,path=self.config(dataset);cfg['experiments']['action']='execute'
            path.write_text(yaml.safe_dump(cfg),encoding='utf8')
            report={'runs':[{'status':'complete'}]}
            with patch('bmrga.experiments.benchmark.run_experiment_config',return_value=copy.deepcopy(report)) as execute, \
                 patch('bmrga.experiments.benchmark._analysis',return_value={'status':'complete'}) as analyze, \
                 contextlib.redirect_stdout(io.StringIO()):
                result=run_benchmark(path)
            self.assertEqual(execute.call_count,1);self.assertEqual(analyze.call_count,1)
            self.assertEqual(result['analysis']['status'],'complete')
            actual=execute.call_args.kwargs['settings_override']
            self.assertEqual(actual['base_overrides']['evaluation.research'],cfg['experiments']['research'])

    def test_invalid_enabled_study_fails_before_primary_training(self):
        cfg,path=self.config();cfg['experiments']['action']='execute'
        study=cfg['experiments']['studies']['frozen'];study['enabled']=True
        study['suite_dir']=cfg['experiments']['suite_dir']
        path.write_text(yaml.safe_dump(cfg),encoding='utf8')
        with patch('bmrga.experiments.benchmark.run_experiment_config') as execute:
            with self.assertRaisesRegex(ValueError,'disjoint'):run_benchmark(path)
        execute.assert_not_called()

    def test_offline_seed_group_and_curve_analysis_without_weights(self):
        runs=self.root/'runs';summary=[]
        for variant in ('full','static'):
            for seed in (7,13):
                cfg=read_config('config/archive/mirage_news_alignment.yaml')
                cfg['project'].update(output_dir=str(runs),run_name=f'{variant}__seed_{seed}',seed=seed)
                cfg['model']['geometry_mode']='static' if variant=='static' else 'bmrga'
                run=complete_fixture(cfg)
                for path in (run/'best.pt',run/'last.pt'):path.unlink()
                with (run/'evaluation/summary.csv').open(encoding='utf8',newline='') as handle:
                    summary.extend({'variant':variant,**row} for row in csv.DictReader(handle))
        source=self.root/'summary.csv';csv_write(source,summary)
        settings={'summary_csv':str(source),'runs_dir':str(runs),'evaluation_subdir':'evaluation',
            'output_dir':str(self.root/'analysis'),'log_file':'analysis.log',
            'statistics':{'enabled':True,'reference':'full','scopes':['ood_mean'],'metrics':['macro_f1'],
                          'primary_controls':['static'],'confidence':.95},
            'bootstrap':{'enabled':True,'comparisons':[{'reference':'full','control':'static'}],
                'seeds':[7,13],'splits':['test2_bbc_dalle','test3_cnn_dalle','test4_bbc_sdxl','test5_cnn_sdxl'],
                'group_column':'group_pair_sha256','iterations':100,'seed':42,'confidence':.95},
            'curves':{'enabled':True,'bins':2,'threshold_min':.25,'threshold_max':.75,'threshold_steps':2,'classification_digits':4}}
        path=self.root/'analysis.yaml';path.write_text(yaml.safe_dump(settings),encoding='utf8')
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            result=analyze_research(path)
            reused=_analysis(path,settings)
        self.assertEqual(result['status'],'complete');self.assertEqual(reused['status'],'complete')
        self.assertEqual(result['sample_comparisons'],2)
        self.assertTrue((self.root/'analysis/reliability_curve.csv').is_file())
        self.assertTrue((self.root/'analysis/threshold_sensitivity.csv').is_file())
        marker=self.root/'analysis/analysis_manifest.yaml';original=marker.read_bytes()
        manifest=yaml.safe_load(original);manifest['files']={}
        marker.write_text(yaml.safe_dump(manifest),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'artifact inventory'):_analysis(path,settings)
        marker.write_bytes(original)
        prediction=Path(next(iter(result['prediction_sources'])))
        source_bytes=prediction.read_bytes();prediction.write_bytes(source_bytes+b'\n')
        with self.assertRaisesRegex(ValueError,'prediction source changed'):_analysis(path,settings)
        prediction.write_bytes(source_bytes)
        target=self.root/'analysis/seed_statistics.csv';target.write_bytes(target.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'artifact changed'):_analysis(path,settings)


if __name__=='__main__':unittest.main(verbosity=2)
