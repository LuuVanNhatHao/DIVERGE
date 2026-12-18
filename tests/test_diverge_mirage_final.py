"""Bounded two-sample tensor checks; no pretrained model or optimizer update."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import torch
from tools.diverge_core.common import ROOT, sealed, write_json, read_sealed
from diverge_mirage_final import protocol as p, execution as e
from diverge_mirage_final.data_restore import extract_mirage
from diverge_v2.canonical import capture, state_hash
from diverge_v2.provenance import write_csv


class MirageFinalTests(unittest.TestCase):
    def setUp(self):
        parent=ROOT/'outputs/tmp_mirage_final'; parent.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=parent); self.folder=Path(self.tmp.name).resolve()
        if not self.folder.is_relative_to(parent.resolve()): raise ValueError('Bounded temporary fixture must remain on D:')

    def tearDown(self): self.tmp.cleanup()

    def test_01_plan_exactly_25_fixed_models_without_data_or_encoders(self):
        result=p.plan('config/diverge_mirage_final.yaml')
        self.assertEqual(len(result['runs']),25); self.assertEqual(len({r['run_id'] for r in result['runs']}),25)
        self.assertFalse(result['historical_65_and_45_runs_rerun']); self.assertFalse(result['official_test_opened'])
        self.assertEqual(result['runs'][0]['run_id'],'PR__seed_7')
        spec=p.load('config/diverge_mirage_final.yaml'); spec['arms']+=['EVIDENCE_ONLY']
        fake=self.folder/'job.yaml'; fake.write_text(json.dumps(spec),encoding='utf-8')
        with self.assertRaises(ValueError): p.load(fake)

    def test_02_consent_requires_exact_request_and_explicit_acceptance(self):
        good={'accept':True,'request_sha256':'expected','researcher':'luuvannhathao','rationale':'fixed restoration'}
        for change in ({'accept':False},{'request_sha256':'other'},{'researcher':''}):
            with self.assertRaises(ValueError): p.consent({**good,**change},'expected','mirage_final_test_consent')
        self.assertTrue(p.consent(good,'expected','mirage_final_test_consent')['official_test_authorized'])
        self.assertFalse(p.consent(good,'expected','mirage_final_training_consent')['official_test_authorized'])

    def test_03_missing_test_consent_stops_before_dataset_or_model(self):
        cfg={'output_root':self.folder.relative_to(ROOT).as_posix(),'protocol_id':'experiment'}
        values=({},cfg,{},None,None,{})
        root=e.root_of(cfg); root.mkdir(parents=True)
        request=sealed({'models':25}); write_json(root/'evaluation_request.json',request)
        with patch.object(p,'remote_only'),patch.object(p,'registered',return_value=values),patch.object(e,'request',return_value=request),\
             patch.object(p,'roles') as roles,patch.object(e,'official_dataset') as official,patch.object(e,'loaded') as loaded:
            with self.assertRaises(FileNotFoundError): e.phase('unused',official=True)
            roles.assert_not_called(); official.assert_not_called(); loaded.assert_not_called()

    def test_04_numerical_coverage_and_original_derivative_gate_cannot_be_bypassed(self):
        good={'iterative_models':15,'cases':240,'derivative_failures':0,'acceptance_criteria_weakened':False}
        e.numerical_gate(good,15,240)
        for change in ({'cases':239},{'iterative_models':14},{'derivative_failures':1},{'acceptance_criteria_weakened':True}):
            with self.assertRaises(ValueError): e.numerical_gate({**good,**change},15,240)

    def test_05_two_sample_real_PR_native_matched_parity_no_test_fit_and_resume(self):
        from test_diverge_external import tiny,batch
        cfg,base,model=tiny('PR'); cfg=copy.deepcopy(cfg)
        cfg.update(output_root=self.folder.relative_to(ROOT).as_posix(),protocol_id='fixture')
        spec={'panel_seed':2026,'panel_epoch':0,'views':['clean','stress']}; reg={'sha256':'registry'}
        values=(spec,cfg,base,{}, {},reg); item={'arm':'PR','seed':7,'run_id':'PR__seed_7'}
        model.eval(); before=state_hash(model.state_dict()); meta={'threshold':.5}; done={'sha256':'complete','state_sha256':before}
        raw=batch(); batches=[{**raw,'view':[v]*2} for v in ('clean','stress')]
        expected=capture(model,batches,base,torch.device('cpu'),adapt=True,role='development',threshold=.5)
        write_csv(e.run_root(values,item)/'development_predictions.csv',expected)
        class Role:
            def __len__(self): return 2
        group={i:'group-'+i for i in raw['id']}
        with patch.object(e,'role_loader',return_value=batches),patch.object(e,'group_ids',return_value=group),patch.object(e,'archive') as archive:
            proof=e.evaluate_panel(values,item,Role(),'development',model,base,torch.device('cpu'),meta,done)
            archive.assert_called_once(); self.assertEqual(proof['native_state_sha256'],before)
            with patch.object(e,'choose_threshold',side_effect=AssertionError('Never fit on official data')):
                test=e.evaluate_panel(values,item,Role(),'test2_bbc_dalle',model,base,torch.device('cpu'),meta,done,{'sha256':'consent'})
            with patch.object(model,'forward',side_effect=AssertionError('Completed panel must resume without a forward')):
                resumed=e.evaluate_panel(values,item,Role(),'test2_bbc_dalle',model,base,torch.device('cpu'),meta,done,{'sha256':'consent'})
        self.assertEqual(test['sha256'],resumed['sha256']); self.assertEqual(state_hash(model.state_dict()),before)
        self.assertEqual(read_sealed(e.root_of(cfg)/'test2_bbc_dalle'/item['run_id']/'parity.json')['matched']['status'],'passed')

    def test_06_four_OOD_splits_exclude_ID_and_require_all_seeds(self):
        rows=[]
        for seed in p.SEEDS:
            for role,score in zip(p.SPLITS,[.01,.7,.8,.9,1.]):
                rows.append({'seed':seed,'arm':'PR','condition':'native','threshold_mode':'selection_refit','view':'clean','role':role,'macro_f1':score})
        values=e.seed_scores(rows,'PR','native','clean','OOD_mean_four_splits')
        self.assertTrue(all(abs(x-.85)<1e-12 for x in values.values()))
        with self.assertRaises(ValueError): e.seed_scores(rows[:-1],'PR','native','clean','OOD_mean_four_splits')

    def test_07_restore_only_Mirage_preserves_Health_and_existing_files(self):
        archive=self.folder/'data.zip'
        with zipfile.ZipFile(archive,'w') as z:
            z.writestr('data/Mirage-news/tiny.txt','two samples'); z.writestr('data/MM-Health/untouched.txt','health')
        result=extract_mirage(archive,self.folder)
        self.assertEqual(result['restored_files'],1); self.assertFalse((self.folder/'data/MM-Health').exists())
        self.assertEqual(extract_mirage(archive,self.folder)['identical_files_reused'],1)
        (self.folder/'data/Mirage-news/tiny.txt').write_text('changed',encoding='utf-8')
        with self.assertRaises(FileExistsError): extract_mirage(archive,self.folder)
        unsafe=self.folder/'bad.zip'
        with zipfile.ZipFile(unsafe,'w') as z: z.writestr('../escape','unsafe')
        with self.assertRaises(ValueError): extract_mirage(unsafe,self.folder)

    def test_08_export_whitelist_excludes_training_weights_and_runtime(self):
        for name in ('reports/summary.json','test2_bbc_dalle/PR__seed_7/native_predictions.csv',
                     'runs/PR__seed_7/evaluation_bundle.pt','development/PR__seed_7/cache/tiny.pt','test2_bbc_dalle/PR__seed_7/runtime/log.json'):
            file=self.folder/name; file.parent.mkdir(parents=True,exist_ok=True); file.write_text('{}',encoding='utf-8')
        for name in ('registration.json','training_approval.json','data_roles.json','training_verification.json','evaluation_request.json','evaluation_approval.json'):
            (self.folder/name).write_text('{}',encoding='utf-8')
        files=e.export_files(self.folder)
        self.assertIn('reports/summary.json',files); self.assertFalse(any(n.endswith('.pt') or '/runtime/' in n or n.startswith('runs/') for n in files))

    def test_09_mocked_25_snapshot_reporting_retains_failure_flags_and_exports(self):
        # Registry rows are metadata, not 25 actual local model runs. Only the same
        # two synthetic IDs exist; no encoder, optimizer or reference solve runs.
        cfg={'output_root':self.folder.relative_to(ROOT).as_posix(),'protocol_id':'report_fixture'}
        root=e.root_of(cfg); root.mkdir(parents=True)
        reg={'sha256':'registry','parent_recipe_lock_sha256':'lock','source':{'files':{}},
            'runs':[{'run_id':f'{a}__seed_{s}','arm':a,'seed':s} for s in p.SEEDS for a in p.ARMS]}
        values=({'test_status':'exploratory_previously_inspected_benchmarks'},cfg,{}, {},{},reg)
        for name in ('registration.json','training_approval.json','data_roles.json','training_verification.json','evaluation_request.json','evaluation_approval.json'):
            (root/name).write_text('{}',encoding='utf-8')
        def receipt(folder,reg):
            if folder.name=='numerical': return {'cases':240,'qualified_references':239,'derivative_failures':0}
            if folder.name in [r['run_id'] for r in reg['runs']]:
                return {'sha256':'receipt_'+folder.name,'source_completion_sha256':folder.name,'native_state_sha256':'state','test_approval_sha256':'consent'}
            return {'snapshots':{r['run_id']:'receipt_'+r['run_id'] for r in reg['runs']}}
        def settings(file):
            if file.name=='matching.json': return {'qualified':False,'scope':'unqualified fixture'}
            return {'conditions':{n:{'selection_refit':.5,'PR_shared':.5,'fixed_05':.5} for n in ('native','matched')},'base_threshold':.5}
        raw=[{'id':str(i),'target':i,'view':'clean',**{f'{pre}_{c}':float(i==c) for pre in ('prob','logit','base_prob','base_logit') for c in (0,1)}} for i in (0,1)]
        def measure(rows,reference,settings,*,item,condition,role):
            return [{'arm':item['arm'],'seed':item['seed'],'condition':condition,'role':role,'view':v,'threshold_mode':mode,
                'macro_f1':.99 if role==p.SPLITS[0] else .9 if item['arm']=='PR' else .85}
                for mode in settings for v in ('clean','stress','mean_views')]
        with patch.object(p,'registered',return_value=values),patch.object(p,'receipt',side_effect=receipt),patch.object(p,'save_receipt'),\
             patch.object(e,'require_authorization',return_value={'sha256':'consent'}),patch.object(e,'training_proof'),\
             patch.object(e,'completed',side_effect=lambda values,item:{'sha256':item['run_id'],'state_sha256':'state'}),\
             patch.object(e,'read_sealed',side_effect=settings),patch.object(e,'read_csv',return_value=raw),\
             patch.object(e.saved_metrics,'check'),patch.object(e.saved_metrics,'measure',side_effect=measure):
            summary=e.verify_report('unused'); exported=e.export('unused')
        self.assertTrue(summary['native_outputs_verified']); self.assertFalse(summary['REMOTE_EXPERIMENT_VERIFIED'])
        self.assertEqual(summary['qualified_references'],239); self.assertEqual(summary['matching_qualified'],0)
        self.assertFalse(exported['checkpoints_included']); self.assertFalse(exported['training_directories_included'])
        with zipfile.ZipFile(exported['zip']) as z:
            self.assertTrue(any(n.endswith('reports/scores.csv') for n in z.namelist()))
            self.assertFalse(any(n.endswith('.pt') for n in z.namelist()))

    def test_10_original_workspace_setting_is_installed_before_CUDA_preflight(self):
        cfg={'protocol_id':'parent','output_root':'outputs/parent'}
        base={'data':{},'model':{},'training':{'cublas_workspace_config':':4096:8'}}; native={'kind':'geometry'}
        records={'registration.json':{'expanded_model_config':cfg,'reference_data_config':{},'reference_model_config':{},
            'reference_training_config':base['training']},'recipe_lock.json':{'candidate':{'variant':native}}}
        with patch('diverge_closure.protocol.load',return_value=({},cfg,base,native)),\
             patch('diverge_confirmatory.protocol.load',return_value={}),\
             patch('diverge_confirmatory.protocol.parent_evidence',return_value=(records,{})),\
             patch.dict(os.environ,{},clear=False):
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
            values=p.context('config/diverge_mirage_final.yaml')
            self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'],':4096:8')
            self.assertEqual(values[1]['protocol_id'],'mirage_final_pr_25_v1')


if __name__=='__main__': unittest.main()
