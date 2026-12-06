"""Tiny storage/lifecycle fixtures. Two synthetic pairs; zero optimizer steps."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from diverge_v2_helpers import ROOT,configuration,encoders,batch
from diverge_v2.config import load
from diverge_v2.registry import build_plan
from diverge_v2.model import DIVERGEv2
from diverge_v2 import canonical,checkpoint
from diverge_v2.provenance import (root_of,write_json,write_csv,read_sealed,sealed,file_hash,
    config_identity,bound_source,verify_files)
from diverge_v2.phase_b_retention import (model_storage_layout,estimate_storage_layout,storage_plan,retire)


class StorageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(7)
        scratch=ROOT/'outputs/phase_b_local_tmp';scratch.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(prefix='storage_',dir=scratch);self.addCleanup(self.tmp.cleanup)
        self.cfg,self.base=load('config/diverge_v2_phase_b_compact_mirage_news.yaml')
        self.cfg['output_root']=str(Path(self.tmp.name)/'runs')

    def test_compact_profile_keeps_recipe_and_uses_separate_namespace(self):
        original,_=load('config/diverge_v2_phase_b_mirage_news.yaml')
        for name in ('geometry','evidence','transfer','dynamic','solver','training','roles','calibration','degradation'):
            self.assertEqual(original[name],self.cfg[name])
        self.assertNotEqual(original['protocol_id'],self.cfg['protocol_id'])
        self.assertTrue(self.cfg['phase_b']['retention']['delete_resume_states'])
        self.assertFalse(original['phase_b']['retention']['delete_resume_states'])

    def test_shape_budget_counts_real_optimizer_ownership_and_restores_model(self):
        cfg,base=configuration();model=DIVERGEv2(cfg,base,encoders=encoders(base));model.configure_stage('evidence')
        flags=[p.requires_grad for p in model.parameters()]
        layout=model_storage_layout(model)
        self.assertEqual(model.stage,'evidence');self.assertEqual(flags,[p.requires_grad for p in model.parameters()])
        raw=layout['raw_stage_bytes']
        self.assertEqual(raw['base']['model_bytes'],raw['evidence']['model_bytes'])
        self.assertGreater(raw['base']['optimizer_state_bytes'],raw['evidence']['optimizer_state_bytes'])
        self.assertGreater(layout['stage_bytes']['joint'],layout['bundle_bytes'])

    def test_cached_meta_estimator_never_loads_weights_or_advances_rng(self):
        from transformers import DebertaV2Config,SiglipVisionConfig
        cfg,base=configuration();phase,_=load('config/diverge_v2_phase_b_compact_mirage_news.yaml')
        cfg['phase_b']=phase['phase_b'];plan=build_plan(cfg,base,'development')
        text=DebertaV2Config(vocab_size=32,hidden_size=8,num_hidden_layers=1,num_attention_heads=2,
            intermediate_size=16,max_position_embeddings=16)
        vision=SiglipVisionConfig(hidden_size=8,intermediate_size=16,num_hidden_layers=1,
            num_attention_heads=2,image_size=8,patch_size=4)
        def configuration_for(repo,**options):
            self.assertTrue(options['local_files_only']);self.assertFalse(options['trust_remote_code'])
            return copy.deepcopy(text if 'deberta' in repo else vision)
        before=torch.get_rng_state().clone()
        with patch('transformers.AutoConfig.from_pretrained',side_effect=configuration_for),\
             patch('transformers.AutoModel.from_pretrained',side_effect=AssertionError('Weights must not load')):
            layout=estimate_storage_layout(cfg,base,plan)
        self.assertEqual(layout['status'],'estimated_from_cached_meta_shapes',layout)
        self.assertEqual(len(layout['per_arm']),12)
        self.assertFalse(layout['pretrained_weights_loaded']);self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_missing_cached_configs_keep_conservative_fallback(self):
        plan=build_plan(self.cfg,self.base,'development')
        with patch('transformers.AutoConfig.from_pretrained',side_effect=OSError('not cached')):
            result=estimate_storage_layout(self.cfg,self.base,plan)
        self.assertEqual(result['status'],'historical_conservative_fallback')
        self.assertFalse(result['pretrained_weights_loaded'])

    def test_storage_diagnostic_is_read_only_and_small_files_do_not_lower_fallback(self):
        from tools.diverge_v2_storage import report
        path=root_of(self.cfg)/'development/A6__seed_7/best.pt';path.parent.mkdir(parents=True)
        path.write_bytes(b'fixture')
        before=copy.deepcopy(self.cfg)
        with patch('diverge_v2.config.load',return_value=(self.cfg,self.base)),\
             patch('diverge_v2.phase_b_retention.estimate_storage_layout',return_value={'status':'historical_conservative_fallback','reason':'unit fixture'}):
            result=report('unit.yaml')
        self.assertFalse(result['deletes_files']);self.assertFalse(result['starts_training'])
        self.assertFalse(result['changes_retention_policy']);self.assertEqual(self.cfg,before)
        self.assertEqual(path.read_bytes(),b'fixture')
        self.assertGreaterEqual(result['configured_policy']['per_inference_bundle_bytes'],3_330_000_000)

    def test_budget_protects_whole_cohort_and_uses_observed_lower_bounds(self):
        plan=build_plan(self.cfg,self.base,'development')
        layout={'status':'estimated_from_cached_meta_shapes','bundle_bytes':1_000_000_000,
            'stage_bytes':{'base':3_000_000_000,'evidence':1_000_000_000,'joint':3_000_000_000}}
        fake=type('Disk',(),{'free':90_000_000_000})()
        with patch('diverge_v2.phase_b_retention.shutil.disk_usage',return_value=fake):
            compact=storage_plan(self.cfg,plan,layout=layout)
            keep=copy.deepcopy(self.cfg);keep['phase_b']['retention']['delete_resume_states']=False
            full=storage_plan(keep,plan,layout=layout)
        self.assertEqual(compact['remaining_runs'],24);self.assertEqual(compact['status'],'passed')
        self.assertEqual(full['status'],'blocked_storage')
        self.assertGreater(full['required_free_bytes'],compact['required_free_bytes'])
        path=root_of(self.cfg)/'development/A6__seed_7/evaluation_bundle.pt';path.parent.mkdir(parents=True)
        path.write_bytes(b'fixture')
        small={'status':'estimated_from_cached_meta_shapes','bundle_bytes':1,
            'stage_bytes':{'base':10,'evidence':5,'joint':10}}
        self.assertGreaterEqual(storage_plan(self.cfg,plan,layout=small)['per_inference_bundle_bytes'],7)

    def completed_fixture(self,phase='development',run_id='A6__seed_7'):
        tiny,base=configuration();tiny['phase_b']=copy.deepcopy(self.cfg['phase_b'])
        tiny['output_root']=self.cfg['output_root'];tiny['protocol_id']='compact_fixture';cfg=tiny
        model=DIVERGEv2(cfg,base,encoders=encoders(base));model.configure_support([1,1]);model.configure_stage('joint')
        item={'run_id':run_id,'phase':phase};root=root_of(cfg)/phase/item['run_id']
        binding={'run_id':item['run_id'],'phase':phase,'config_sha256':config_identity(cfg,base),
            'numerical_sha256':bound_source(cfg)['numerical_sha256'],'source_scope':'training'}
        examples=[batch()]
        records=canonical.capture(model,examples,base,torch.device('cpu'),adapt=True,role='development',threshold=.5)
        write_csv(root/'development_predictions.csv',records)
        metadata=canonical.write_bundle(root,model,{'binding':binding,'execution_source_sha256':binding['numerical_sha256'],
            'auxiliary':{'evidence_status':'smoke'}},{'threshold':.5,'epoch':1},cfg,base)
        restored=copy.deepcopy(model);canonical.load_bundle(root,restored,expected_binding=binding,cfg=cfg,base=base)
        actual=canonical.capture(restored,examples,base,torch.device('cpu'),adapt=True,role='development',threshold=.5)
        parity=canonical.parity(records,actual,cfg['phase_b']['parity']);self.assertEqual(parity['status'],'passed')
        write_json(root/'prediction_parity.json',sealed({'bundle_sha256':metadata['sha256'],**parity}))
        # Check the actual cached diagnostic head path on the same two pairs.
        from diverge_v2.diagnostics import _records
        from diverge_v2.loss import unchanged_eval
        with unchanged_eval(restored),torch.no_grad():
            encoded=restored.encode_modalities(**{k:examples[0][k] for k in ('input_ids','attention_mask','pixel_values')})
            output=canonical.classify(restored,encoded,base,adapt=True)
        expected=[{k:v for k,v in row.items() if not k.startswith('base_')} for row in records]
        diagnostic=canonical.parity(expected,_records(expected,output['logits'],.5,'full'),cfg['phase_b']['parity'])
        self.assertEqual(diagnostic['status'],'passed');write_json(root/'diagnostic_prediction_parity.json',sealed(diagnostic))
        paths=[];parent=None
        for stage in ('base','evidence','joint'):
            folder=root if stage=='joint' else root/'stages'/stage
            for name in ('best.pt','last.pt'):
                target=folder/name;checkpoint.save(target,{'evidence_status':'smoke','model':model.state_dict()});paths.append(target)
            sha=file_hash(folder/'best.pt')
            write_json(folder/'stage_completion.json',sealed({'binding':binding,'stage':stage,
                'checkpoint_sha256':sha,'parent_checkpoint_sha256':parent}));parent=sha
        consent=sealed({'response':{'approved':True},'request':{'config_sha256':binding['config_sha256'],
            'training_sha256':binding['numerical_sha256'],'scope':{'run_ids':[item['run_id']],
            'retention':cfg['phase_b']['retention']}}})
        kind='development' if phase=='development' else 'selection'
        approval=root_of(cfg)/'approvals'/(kind+'_unit_fixture.json');write_json(approval,consent)
        completion=checkpoint.completion(root,binding,[p for p in root.rglob('*') if p.suffix in ('.csv','.json')],
            threshold=.5,evidence_status='smoke')
        return cfg,base,item,root,binding,completion,paths,approval,restored,examples,records

    def test_completed_best_and_last_removed_but_reusable_full_bundle_survives(self):
        cfg,base,item,root,binding,complete,paths,_,model,examples,expected=self.completed_fixture()
        result=retire(root,item,cfg,require_test=False)
        self.assertGreater(result['deleted_bytes'],0);self.assertTrue(all(not p.exists() for p in paths))
        self.assertTrue((root/'evaluation_bundle.pt').is_file());verify_files(root,complete['files'])
        canonical.load_bundle(root,model,expected_binding=binding,cfg=cfg,base=base)
        actual=canonical.capture(model,examples,base,torch.device('cpu'),adapt=True,role='development',threshold=.5)
        self.assertEqual(canonical.parity(expected,actual,cfg['phase_b']['parity'])['status'],'passed')
        self.assertEqual(checkpoint.verified_completion(root,binding),complete)
        self.assertEqual(retire(root,item,cfg,require_test=False)['deleted_bytes'],0)

    def test_no_approval_keeps_all_resume_files(self):
        cfg,_,item,root,_,_,paths,approval,*_=self.completed_fixture();approval.unlink()
        with self.assertRaisesRegex(ValueError,'approval'):retire(root,item,cfg,require_test=False)
        self.assertTrue(all(p.exists() for p in paths))

    def test_active_run_keeps_best_and_last(self):
        cfg,_,item,root,_,complete,paths,*_=self.completed_fixture()
        write_json(root/'completion.json',sealed({**{k:v for k,v in complete.items() if k!='sha256'},'status':'running'}))
        with self.assertRaisesRegex(ValueError,'unfinished'):retire(root,item,cfg,require_test=False)
        self.assertTrue(all(p.exists() for p in paths))

    def test_unfinished_stage_dependency_keeps_best_and_last(self):
        cfg,_,item,root,_,complete,paths,*_=self.completed_fixture()
        marker=root/'stage_completion.json';stage=read_sealed(marker)
        write_json(marker,sealed({**{k:v for k,v in stage.items() if k!='sha256'},'parent_checkpoint_sha256':'wrong-parent'}))
        inventory={**complete['files'],'stage_completion.json':file_hash(marker)}
        write_json(root/'completion.json',sealed({**{k:v for k,v in complete.items() if k!='sha256'},'files':inventory}))
        with self.assertRaisesRegex(ValueError,'dependency'):retire(root,item,cfg,require_test=False)
        self.assertTrue(all(p.exists() for p in paths))

    def test_corrupt_inference_bundle_keeps_all_resume_files(self):
        cfg,_,item,root,_,_,paths,*_=self.completed_fixture()
        with (root/'evaluation_bundle.pt').open('ab') as stream:stream.write(b'corrupt')
        with self.assertRaisesRegex(ValueError,'checksum'):retire(root,item,cfg,require_test=False)
        self.assertTrue(all(p.exists() for p in paths))


if __name__=='__main__':unittest.main()
