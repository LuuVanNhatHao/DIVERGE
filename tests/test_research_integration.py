"""Two examples per split, one evaluation, no pretrained downloads or epochs."""
from __future__ import annotations
import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine import evaluation,runner
from bmrga.engine.research_artifacts import verify_research
from bmrga.experiments.retention import archive_checkpoints
from bmrga.models.network import BMRGANet
from bmrga.utils.io import save_torch
import test_evaluation as fixtures
import test_training_engine as training


class ResearchIntegrationTests(unittest.TestCase):
    def test_real_geometry_research_reports_then_safe_retirement(self):
        previous_threads=torch.get_num_threads(); torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,previous_threads)
        source=fixtures.EvaluationTests('runTest'); source.setUp()
        self.addCleanup(source.cleanup)
        cfg,_,checkpoint,run=source.fixture()
        cfg['training']['verify_frozen_encoders']=False  # Historical retirement fixture never executes training/audit.
        cfg['training']['checkpoint'].pop('retain_for_science',None)
        cfg['experiments'].pop('retention',None)
        for field in ('history_file','validation_predictions_file'):cfg['training'].pop(field,None)
        cfg['geometry']['adaptive_inference'].update(enabled=True,max_steps=2)
        research=yaml.safe_load((ROOT/'config/archive/mirage_news_alignment.yaml').read_text(encoding='utf8'))['experiments']['research']
        research['solver']['steps']=[0,1,2]
        research['solver']['profile'].update(batch_size=2,warmup_batches=0,measured_batches=1)
        research['solver']['reference']['options']['max_iterations']=100
        research['robustness']['conditions']=[{'kind':kind,'severity':severity,**({'jpeg_quality':50} if kind=='image_jpeg' else {})}
            for kind,severities in [('text_mask',[0.,.5]),('text_truncate',[0.,.5]),('image_blur',[0.,1.]),('image_noise',[0.,.01]),('image_jpeg',[0.,.5])] for severity in severities]
        cfg['evaluation']['research']=research
        checkpoint['config']=copy.deepcopy(cfg)
        save_torch(run/'best.pt',checkpoint)
        tokenizer,processor=training.TrainingEngineTests.processors(None)
        tokenizer.mask_token='[UNK]'
        def network(settings):
            with patch('bmrga.models.network.DualEncoders',side_effect=lambda _:training.FixtureEncoders(settings['model']['embed_dim'])):
                return BMRGANet(settings)
        stdout,stderr=io.StringIO(),io.StringIO()
        with patch.object(evaluation,'BMRGANet',side_effect=network), \
             patch.object(evaluation,'load_processors',return_value=(tokenizer,processor)), \
             contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
            result=runner.evaluate(cfg)
        self.assertEqual(stdout.getvalue().count('=== TEST classification_report'),5)
        destination=run/'evaluation'; directory=destination/'research'
        manifest=verify_research(destination,cfg,result['manifest']['identity'],result['manifest']['test_fingerprints'])
        self.assertEqual(manifest['status'],'complete')
        self.assertEqual(manifest['relation_reference']['split'],'validation')
        self.assertFalse(manifest['relation_reference']['fit_labels_used'])
        def rows(name):
            with (directory/name).open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))
        predictions=rows('per_sample_predictions.csv')
        for split in cfg['data']['test_splits']:
            full=[row for row in predictions if row['split']==split and row['condition']=='full']
            self.assertEqual(len(full),2)
            shuffled=[row for row in predictions if row['split']==split and row['condition']=='shuffled_relation']
            self.assertEqual(len(shuffled),2)
            self.assertTrue(all(row['id']!=row['relation_donor_id'] for row in shuffled))
        effects=rows('adaptation_effectiveness.csv')
        for row in effects:
            self.assertAlmostEqual(float(row['net_gain_pp']),float(row['delta_accuracy_pp']))
        self.assertTrue(all(row['threshold_certificate_violation']=='False' for row in predictions
            if row.get('threshold_certificate_violation')))
        geometry_rows=rows('geometry_diagnostics.csv')
        self.assertTrue(all(float(row['metric_min_eigenvalue_t'])>0 for row in geometry_rows))
        for condition in ('full','identity_relation','mean_relation','shuffled_relation'):
            self.assertTrue(all(row['stopping_mode']=='adaptive_inference' for row in geometry_rows if row['condition']==condition))
        self.assertTrue(all(row['stopping_mode']=='fixed_budget' for row in geometry_rows if row['condition']=='base'))
        self.assertTrue(all(row['stopping_mode']=='numerical_reference' for row in geometry_rows if row['condition']=='solver_reference'))
        self.assertEqual(len(rows('solver_sweep.csv')),20)
        self.assertTrue(any(row['condition']=='solver_reference' for row in rows('solver_sweep.csv')))
        self.assertTrue(any(row['condition']=='image_noise:auc' for row in rows('robustness_summary.csv')))
        with (destination/'summary.csv').open(encoding='utf8',newline='') as handle:
            summaries=list(csv.DictReader(handle))
        from bmrga.experiments.research_results import write_research_tables
        report_root=run.parent/'research-report';report_root.mkdir()
        # Reporting uses its own config copy; immutable evaluation config stays fixed.
        reporting=copy.deepcopy(cfg)
        reporting['evaluation']['research']['robustness']['reference_suite']=str(report_root/'references-not-yet-ready')
        entry={'id':cfg['project']['run_name'],'variant':'full','seed':42,'run_dir':str(run),'overrides':{}}
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            tables=write_research_tables(report_root,{'definition_sha256':'a'*64},[entry],
                [{'variant':'full',**row} for row in summaries],[entry['id']],reporting)
        self.assertEqual(tables['reference_status'],'waiting_for_declared_reference_predictions')
        self.assertTrue((report_root/research['suite_output_subdir']/'seed_statistics.csv').is_file())
        self.assertTrue((report_root/research['suite_output_subdir']/'robustness_seed_statistics.csv').is_file())
        with (report_root/research['suite_output_subdir']/'dataset_statistics.csv').open(encoding='utf8',newline='') as handle:
            dataset_rows=list(csv.DictReader(handle))
        self.assertEqual([int(row['samples']) for row in dataset_rows[:2]],[2,2])
        disabled=copy.deepcopy(reporting);disabled['evaluation']['research']['statistics']={'enabled':False}
        disabled_root=run.parent/'statistics-disabled';disabled_root.mkdir()
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            write_research_tables(disabled_root,{'definition_sha256':'a'*64},[entry],
                [{'variant':'full',**row} for row in summaries],[entry['id']],disabled)
        self.assertFalse(list(disabled_root.rglob('*seed_statistics*')))
        archive={'config':cfg,'manifest':result['manifest'],'rows':summaries,'profile':None}
        # Tampering with evidence prevents any weight deletion.
        target=directory/'solver_sweep.csv'; original=target.read_bytes(); target.write_bytes(original+b'\n')
        with self.assertRaisesRegex(ValueError,'checksum changed'):
            archive_checkpoints(run,cfg,archive)
        self.assertTrue((run/'best.pt').is_file()); self.assertTrue((run/'last.pt').is_file())
        target.write_bytes(original)
        # Live data verification is the production path, not a fixture bypass.
        receipt=archive_checkpoints(run,cfg,archive)
        self.assertEqual(receipt['status'],'deleted')
        self.assertFalse((run/'best.pt').exists());self.assertFalse((run/'last.pt').exists())
        self.assertIn('evaluation/research/solver_sweep.csv',receipt['retained_files'])
        self.assertIn('research',stderr.getvalue().lower())


if __name__=='__main__':unittest.main(verbosity=2)
