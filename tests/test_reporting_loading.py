"""Normalize real fixture evaluation artifacts; two examples per split, no epochs."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from bmrga.engine import evaluation,runner
from bmrga.engine.research_artifacts import digest
from bmrga.models.network import BMRGANet
from bmrga.reporting import load_evidence
from bmrga.reporting.loading import _validate_variant
from bmrga.reporting.export import _evidence_sha
from bmrga.reporting.validation import validate_bundle
from bmrga.utils.config import read_config
from bmrga.utils.io import save_torch
import test_evaluation as fixtures
import test_training_engine as training


class ReportingLoadingTests(unittest.TestCase):
    def test_verified_probabilities_and_original_counts_are_not_invented(self):
        old_threads=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,old_threads)
        source=fixtures.EvaluationTests('runTest');source.setUp();self.addCleanup(source.cleanup)
        cfg,_,checkpoint,run=source.fixture()
        cfg['project'].update(scientific_framework=True,mechanism_version='reliability_anchor_drift',
            encoder_regime='fine_tuned',variant='full')
        cfg['geometry']['qp_steps']=2
        research=copy.deepcopy(cfg['experiments']['research'])
        for name in ('mechanism','solver','robustness'):research[name]['enabled']=False
        cfg['evaluation']['research']=research
        root=run.parent/'scientific';root.mkdir()
        cfg['experiments']['scientific']['root_dir']=str(root)
        config=root/'fixture.yaml'
        cfg['paper_reporting'].update(source_configs=[str(config)],include_published=False,expected_seeds=[42])
        config.write_text(yaml.safe_dump(cfg),encoding='utf8')
        checkpoint['config']=copy.deepcopy(cfg);save_torch(run/'best.pt',checkpoint)
        tokenizer,processor=training.TrainingEngineTests.processors(None)
        def network(settings):
            with patch('bmrga.models.network.DualEncoders',side_effect=lambda _:training.FixtureEncoders(settings['model']['embed_dim'])):
                return BMRGANet(settings)
        with patch.object(evaluation,'BMRGANet',side_effect=network), \
                patch.object(evaluation,'load_processors',return_value=(tokenizer,processor)), \
                contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            runner.evaluate(cfg)
        entry={'run_id':cfg['project']['run_name'],'variant':'full','seed':42,'status':'complete',
            'run_dir':str(run),'evaluation_dir':str(run/'evaluation'),'overrides':{}}
        manifest={'format_version':1,'dataset':'mirage_news','families':{
            'main':{'status':'complete','runs':[entry]},'mechanism':{'status':'complete','runs':[entry]}}}
        manifest['definition_sha256']=digest(manifest)
        (root/'scientific_family_manifest.yaml').write_text(yaml.safe_dump(manifest),encoding='utf8')
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):bundle=load_evidence(cfg)
        self.assertEqual(len(bundle.records),5)
        self.assertTrue(all(len(record.samples)==2 for record in bundle.records))
        self.assertTrue(all(record.key.mechanism_version=='reliability_anchor_drift' for record in bundle.records))
        self.assertTrue(all(row['retained_count']==2 and row['original_count'] is None for row in bundle.dataset_statistics))
        self.assertEqual(validate_bundle(bundle)['status'],'passed')
        manifest_path=root/'scientific_family_manifest.yaml'
        def write_manifest(value):
            value=copy.deepcopy(value);value.pop('definition_sha256',None)
            value['definition_sha256']=digest(value)
            manifest_path.write_text(yaml.safe_dump(value),encoding='utf8')
        def reload():
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):return load_evidence(cfg)
        bookkeeping=copy.deepcopy(manifest)
        bookkeeping['families']['statistics']={'status':'unexecuted','runs':[]}
        write_manifest(bookkeeping);before=reload()
        bookkeeping['families']['statistics'].update(status='complete',paper_output_dir='fixture-paper',consistency_status='incomplete')
        write_manifest(bookkeeping);after=reload()
        self.assertEqual(_evidence_sha(before),_evidence_sha(after))
        snapshot=next(item for item in after.sources if item['kind']=='scientific_family_snapshot')
        self.assertEqual(snapshot['logical_sha256'],digest(snapshot['snapshot']))
        self.assertNotIn('statistics',snapshot['snapshot']['families'])
        bookkeeping['families']['main']['status']='partial'
        write_manifest(bookkeeping);self.assertNotEqual(_evidence_sha(after),_evidence_sha(reload()))
        manifest_path.write_text(yaml.safe_dump({**bookkeeping,'definition_sha256':'0'*64}),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'checksum'):reload()
        for changes,pattern in (({'variant':'static'},'variant attribution'),
                ({'overrides':{'geometry.qp_steps':3}},'overrides differ')):
            wrong=copy.deepcopy(manifest);wrong['families']['main']['runs'][0].update(changes)
            write_manifest(wrong)
            with self.assertRaisesRegex(ValueError,pattern):reload()
        write_manifest(manifest)
        original=(run/'best.pt').read_bytes();(run/'best.pt').write_bytes(original+b'changed')
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()),self.assertRaisesRegex(ValueError,'checkpoint SHA256'):
            load_evidence(cfg)
        (run/'best.pt').write_bytes(original)
        changed=copy.deepcopy(cfg);changed['paper_reporting']['allowed_mechanism_versions']=['symmetric_legacy']
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()),self.assertRaisesRegex(ValueError,'outside the declared study'):
            load_evidence(changed)

    def test_registered_head_semantics_are_verified_without_constructing_models(self):
        from bmrga.experiments.design import apply_base_overrides
        from bmrga.experiments.scientific import sensitivity_choices
        cfg=read_config('config/archive/mirage_news_alignment.yaml');expected=copy.deepcopy(cfg)
        choices=[('full',{},'main'),('static',cfg['experiments']['variants']['static'],'main'),
            ('capacity_matched_mlp',{'model.fusion_mode':'concat_mlp','model.fusion_hidden_dim':177},'main')]
        sensitivity=dict(sensitivity_choices(expected,cfg['experiments']['scientific']))
        name=next(name for name in sensitivity if name.startswith('preservation_strength_0'))
        choices.append((name,sensitivity[name],'sensitivity'))
        for method,overrides,family in choices:
            with self.subTest(method=method):
                saved=apply_base_overrides(expected,overrides);saved['project']['variant']=method
                saved['model']['cache_dir']='different-runtime-cache'
                entry={'variant':method,'overrides':copy.deepcopy(overrides)}
                _validate_variant(saved,expected,cfg,family,entry)
                saved['geometry']['trust_radius']+=.01
                with self.assertRaisesRegex(ValueError,'saved model, geometry'):
                    _validate_variant(saved,expected,cfg,family,entry)

    def test_development_reference_is_a_separate_non_runtime_document(self):
        document=yaml.safe_load((ROOT/'config/research_objectives.yaml').read_text(encoding='utf8'))
        self.assertTrue(document['not_empirical_measurements'])
        self.assertEqual(document['references']['net_adaptation_gain_pp'],1.37)
        for directory in ('models','engine','reporting'):
            for path in (ROOT/'src'/'bmrga'/directory).glob('*.py'):
                self.assertNotIn('research_objectives.yaml',path.read_text(encoding='utf8'),str(path))


if __name__=='__main__':unittest.main()
