"""65-run registry and continuation guards; metadata and two-pair archives only."""
from __future__ import annotations
import contextlib
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from diverge_v2_helpers import ROOT
from diverge_v2 import phase_b,registry
from diverge_v2.config import load
from diverge_v2.provenance import (root_of,sealed,read_sealed,write_json,write_csv,file_hash,
    config_identity,source_manifest,digest)
from diverge_v2.phase_b_retention import storage_plan,retention_policy,retire,available_bundle
from tools import diverge_v2_phase_b as launcher

AMENDMENT='exact_a2_reference'


class CoreAmendmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg,self.base=load('config/diverge_v2_phase_b_compact_mirage_news.yaml')
        scratch=ROOT/'outputs/phase_b_local_tmp';scratch.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(prefix='core65_',dir=scratch)
        self.addCleanup(temporary.cleanup);self.cfg['output_root']=temporary.name

    def test_65_unique_runs_exact_reference_and_complete_primary_family(self):
        arms=registry.development_arms(self.cfg)
        plan=registry.build_plan(self.cfg,self.base,'core',candidate=arms['A7'],approved_b11=True,
            approved_extras=[],core_amendment=AMENDMENT)
        self.assertEqual(plan['run_count'],65);self.assertEqual(len(plan['arms']),13)
        self.assertEqual(plan['aliases'],{});self.assertEqual(plan['seed_roster'],[7,13,42,44,46])
        self.assertEqual(plan['arms']['B_A2_reference'],arms['A2'])
        self.assertEqual(plan['arms']['B11'],arms['A6'])
        self.assertEqual(plan['arms']['B8'],arms['A7'])
        self.assertEqual(plan['arms']['B4']['transfer'],'directed')
        self.assertEqual(plan['arms']['B4']['coupling'],'conditional')
        self.assertNotEqual(plan['arms']['B4'],plan['arms']['B_A2_reference'])
        self.assertTrue(plan['reference_is_fresh_core_training'])
        self.assertFalse(plan['reference_reuses_development_weights'])

    def test_pending_65_report_includes_reference_without_inventing_results(self):
        from diverge_v2.reporting import report
        from diverge_v2.provenance import read_csv
        plan=registry.build_plan(self.cfg,self.base,'core',candidate=registry.development_arms(self.cfg)['A7'],
            approved_b11=True,approved_extras=[],core_amendment=AMENDMENT)
        plan.update(evidence_status='smoke',selection_lock_sha256=None,role_policy=self.cfg['roles'],
            training_budget=self.cfg['training'],config_sha256=config_identity(self.cfg,self.base),
            numerical_sha256=source_manifest()['training_sha256'],
            comparison_families={'primary':self.cfg['statistics']['primary_core_controls']+['B11','B_A2_reference'],
                'matched_controls':['B9','B10'],'coupling':['B11']})
        result=report(self.cfg,self.base,'core',fixture_plan=sealed(plan));directory=Path(result['directory'])
        self.assertEqual(result['consistency']['measured_test_runs'],0);self.assertFalse(result['consistency']['G7_passed'])
        self.assertEqual(len(read_csv(directory/'Table_T2.csv')),13)
        self.assertTrue(any(row.get('arm')=='B_A2_reference' for row in read_csv(directory/'Table_S1.csv')))
        self.assertFalse(any(row.get('mean') or row.get('macro_f1') for row in read_csv(directory/'Table_T2.csv')))

    def test_original_plans_remain_24_55_60_and_development_identity_preserved(self):
        cfg,base=load('config/diverge_v2_phase_b_compact_mirage_news.yaml')
        original=registry.register(cfg,base,'development',persist=False)
        self.assertEqual(original['sha256'],'9cc39074cfc97ab25eae359ba922bba463c275f10b13238761d9a5e3d6a78ac9')
        self.assertEqual(original['run_count'],24)
        for included,count in ((False,55),(True,60)):
            plan=registry.build_plan(self.cfg,self.base,'core',candidate=registry.development_arms(self.cfg)['A7'],
                approved_b11=included,approved_extras=[])
            self.assertEqual(plan['run_count'],count);self.assertNotIn('B_A2_reference',plan['arms'])

    def test_invalid_candidate_b11_or_phase_cannot_activate_amendment(self):
        arms=registry.development_arms(self.cfg)
        for candidate,b11 in ((arms['A6'],True),(arms['A7'],False)):
            with self.assertRaises(ValueError):registry.build_plan(self.cfg,self.base,'core',candidate=candidate,
                approved_b11=b11,approved_extras=[],core_amendment=AMENDMENT)
        for phase in ('development','external'):
            with self.assertRaises(ValueError):registry.build_plan(self.cfg,self.base,phase,
                candidate=arms['A7'],approved_b11=True,approved_extras=[],core_amendment=AMENDMENT)

    def test_continuation_is_exact_and_training_source_stays_original(self):
        transition=read_sealed(ROOT/'docs/verification/diverge_v2_phase_b_65_source_transition.json')
        proof=phase_b.evaluation_continuation(transition['origin']['evaluation_sha256'])
        self.assertTrue(proof['numerical_dependencies_identical'])
        self.assertFalse(proof['remote_numerical_verification_reexecuted'])
        self.assertEqual(source_manifest()['training_sha256'],
            '8379f0675555613b49b61cd4de493ec343c0a5b326aa6eb1f416e2d1c6695c00')
        self.assertEqual(set(proof['changed_files']),{'src/diverge_v2/phase_b.py','src/diverge_v2/registry.py',
            'src/diverge_v2/cli.py','src/diverge_v2/phase_b_retention.py'})
        self.assertIsNone(phase_b.evaluation_continuation(source_manifest()['evaluation_sha256']))

    def test_unknown_historical_source_and_changed_training_or_matching_fail(self):
        transition=read_sealed(ROOT/'docs/verification/diverge_v2_phase_b_65_source_transition.json')
        origin=transition['origin']['evaluation_sha256']
        with self.assertRaises(ValueError):phase_b.evaluation_continuation('3d7e653739b373332c7e84849af36d40adb2cb44fe748415d895acdd55a62a7c')
        for group,name in (('training_files','src/diverge_v2/training.py'),('evaluation_files','src/diverge_v2/matching.py')):
            altered=copy.deepcopy(source_manifest());altered[group][name]='0'*64
            with patch.object(phase_b,'source_manifest',return_value=altered),self.assertRaises(ValueError):
                phase_b.evaluation_continuation(origin)

    def test_protected_preexisting_callable_inventory_cannot_be_omitted(self):
        transition=read_sealed(ROOT/'docs/verification/diverge_v2_phase_b_65_source_transition.json')
        changed=copy.deepcopy(transition);changed['protected_callables'].pop('src/diverge_v2/phase_b_retention.py:available_bundle')
        with patch.object(phase_b,'read_sealed',return_value=changed),self.assertRaisesRegex(ValueError,'callable inventory'):
            phase_b.evaluation_continuation(transition['origin']['evaluation_sha256'])

    def test_missing_source_identity_never_uses_a_generic_continuation(self):
        for value in (None,'','unknown'):
            with self.subTest(source=value),self.assertRaises(ValueError):phase_b._development_evaluation_source(value)

    def remote_receipts(self):
        root=root_of(self.cfg);roles=sealed({'unit_fixture':True,'samples':[]});write_json(root/'data_roles.json',roles)
        input_file=root/'unit_inputs.json';write_json(input_file,{'unit_fixture':True,'items':[0,1]})
        plan=registry.register(self.cfg,self.base,'development')
        origin=read_sealed(ROOT/'docs/verification/diverge_v2_phase_b_65_source_transition.json')['origin']['evaluation_sha256']
        common={'source_sha256':origin,'config_sha256':config_identity(self.cfg,self.base),'roles_sha256':roles['sha256']}
        membership=sealed({**common,'kind':'unit_membership_fixture','status':'passed_with_coverage_limitations',
            'material_overlap_count':0,'cross_role_group_count':0,'input_files':{str(input_file):file_hash(input_file)},
            'near_duplicate_coverage':'bounded_candidates','zero_global_leakage_claimed':False})
        numerical=sealed({**common,'kind':'unit_numerical_fixture','derivative_failures':0,'cases':2,
            'current_development_evidence':True,'phase':'development','covered_run_ids':[
                r['run_id'] for r in plan['runs'] if r['variant']['kind']=='geometry'],
            'input_root':str(root),'input_files':{input_file.name:file_hash(input_file)},
            'qualified_references':1,'status':'unqualified_cases_preserved'})
        for folder,record in (('membership_audit',membership),('numerical_verification',numerical)):
            path=root/folder/'unit_receipt.json';write_json(path,record)
            write_json(path.parent/'latest.json',{'path':path.relative_to(root).as_posix()})
        return plan,input_file,root/'numerical_verification/unit_receipt.json'

    def test_old_remote_receipts_continue_without_relabeling_reference_or_coverage(self):
        plan,_,path=self.remote_receipts();before=file_hash(path)
        gates=phase_b.remote_development_gates(self.cfg,self.base,plan)
        self.assertTrue(all(g['status']=='pass' for g in gates.values()))
        self.assertIn('original_source_sha256',gates['numerics'])
        self.assertFalse(gates['numerics']['numerical_verification_reexecuted'])
        self.assertEqual(file_hash(path),before)
        self.assertEqual(read_sealed(path)['qualified_references'],1)
        self.assertEqual(read_sealed(path)['status'],'unqualified_cases_preserved')

    def test_continuation_never_bypasses_input_hash_or_derivative_failures(self):
        plan,input_file,path=self.remote_receipts();record=read_sealed(path)
        changed={k:v for k,v in record.items() if k!='sha256'};changed['derivative_failures']=1
        write_json(path,sealed(changed))
        self.assertEqual(phase_b.remote_development_gates(self.cfg,self.base,plan)['numerics']['status'],'fail')
        write_json(path,record);write_json(input_file,{'unit_fixture':'changed'})
        self.assertTrue(all(g['status']=='fail' for g in phase_b.remote_development_gates(self.cfg,self.base,plan).values()))

    def test_development_matching_can_continue_but_wrong_origin_cannot(self):
        root=root_of(self.cfg);roles=sealed({'unit_fixture':True});write_json(root/'data_roles.json',roles)
        plan=registry.register(self.cfg,self.base,'development');records={}
        for arm in ('A6','A10'):
            item=next(r for r in plan['runs'] if r['arm']==arm and r['seed']==7)
            run=root/'development'/item['run_id'];run.mkdir(parents=True)
            binding={'plan_sha256':plan['sha256'],'run_id':item['run_id'],'variant_sha256':item['numerical_recipe_sha256'],
                'seed':7,'config_sha256':plan['config_sha256'],'numerical_sha256':plan['numerical_sha256'],
                'phase':'development','roles_sha256':roles['sha256']}
            complete=sealed({'binding':binding,'files':{},'evidence_status':'measured','qualified_transfer':True,'threshold':.5,
                'unit_fixture':True});write_json(run/'completion.json',complete)
            for name in ('prediction_parity.json','diagnostic_prediction_parity.json'):
                write_json(run/name,sealed({'status':'passed','decision_disagreements':0,'unit_fixture':True}))
            (run/'evaluation_bundle.pt').write_bytes(b'UNIT METADATA ARCHIVE; no model tensors')
            write_json(run/'evaluation_bundle.json',sealed({'binding':binding,'threshold':.5,
                'bundle_file_sha256':file_hash(run/'evaluation_bundle.pt')}))
            records[arm]=(item,run,complete)
        reference={'unit_fixture':True,'dose':1};write_json(records['A6'][1]/'diagnostics/development_reference.json',reference)
        origin=read_sealed(ROOT/'docs/verification/diverge_v2_phase_b_65_source_transition.json')['origin']['evaluation_sha256']
        matching=sealed({'completion_sha256':records['A10'][2]['sha256'],'reference_sha256':digest(reference),
            'matching_source_sha256':origin,'qualified':False,'status':'outside_tolerance'})
        path=records['A10'][1]/'matching/matching.json';write_json(path,matching)
        self.assertEqual(phase_b.qualify_run(records['A10'][1],plan,records['A10'][0]),records['A10'][2])
        self.assertEqual(read_sealed(path),matching)
        write_json(path,sealed({**{k:v for k,v in matching.items() if k!='sha256'},'matching_source_sha256':'unknown'}))
        with self.assertRaises(ValueError):phase_b.qualify_run(records['A10'][1],plan,records['A10'][0])

    @contextlib.contextmanager
    def qualified_selection_fixture(self,archive_root=None):
        root=root_of(self.cfg);plan=registry.register(self.cfg,self.base,'development')
        write_json(root/'data_roles.json',sealed({'unit_fixture':True,'samples':[]}))
        completions={}
        for item in plan['runs']:
            run=root/'development'/item['run_id'];score=.99 if item['arm']=='A2' else .989 if item['arm']=='A7' else .98
            complete=sealed({'unit_fixture':True,'qualified_transfer':item['arm']!='A1'})
            write_json(run/'completion.json',complete);completions[item['run_id']]=complete
            write_json(run/'selected_development.json',{'score':{'mean_macro_f1':score,'worst_view_macro_f1':score-.001,
                'views':{'clean':{'macro_f1':score+.001},'stress':{'macro_f1':score-.001}}}})
        gates={'membership':{'status':'pass','unit_fixture':True},'numerics':{'status':'pass','unit_fixture':True}}
        with patch.object(phase_b,'qualify_run',side_effect=lambda path,p,item:completions[item['run_id']]),\
             patch.object(phase_b,'remote_development_gates',return_value=gates):
            result=phase_b.prepare_selection(self.cfg,self.base,'A7',AMENDMENT,archive_root)
            yield root,plan,result

    def approve_fixture(self):
        return phase_b.approve_core_amendment(self.cfg,self.base,'UNIT FIXTURE',
            'UNIT: approve the prospective A7/A6/exact-A2 scope and continuation; no real experiment',True)

    def test_approval_template_cannot_authorize_core_or_fall_back_to_old_request(self):
        with self.qualified_selection_fixture() as (root,_,result):
            self.assertFalse((root/'selection_lock.json').exists())
            self.assertTrue(result['approval']['request']['scope']['selection_policy_deviation'])
            self.assertEqual(result['evidence']['recommendation'],'A2')
            with self.assertRaises(ValueError):phase_b.approve_core_amendment(self.cfg,self.base,'UNIT','UNIT',False)
            with self.assertRaises(ValueError):phase_b.freeze(self.cfg,self.base,'A7',core_amendment=AMENDMENT)
            self.assertFalse((root/'selection_lock.json').exists())

    def test_real_approval_freezes_65_and_preserves_all_development_records(self):
        with self.qualified_selection_fixture() as (root,_,result):
            before={str(p):file_hash(p) for p in (root/'development').rglob('*.json')}
            self.approve_fixture();lock=phase_b.freeze(self.cfg,self.base,'A7',core_amendment=AMENDMENT)
            plan=registry.register(self.cfg,self.base,'core')
            self.assertEqual(plan['run_count'],65);self.assertEqual(lock['candidate'],'A7')
            self.assertFalse(lock['agrees_with_registered_tie_rule']);self.assertTrue(lock['selection_policy_deviation'])
            self.assertEqual(lock['registered_development_recommendation'],'A2')
            self.assertIn('B_A2_reference',lock['comparison_families']['primary'])
            self.assertEqual(len(lock['comparison_families']['primary']),12)
            self.assertFalse(lock['official_test_authorized'])
            self.assertEqual(before,{str(p):file_hash(p) for p in (root/'development').rglob('*.json')})
            with patch('diverge_v2.controller.execute',return_value={'runs':[]}) as execute:
                phase_b.execute(self.cfg,self.base,'core',core_amendment=AMENDMENT,resume=True)
            self.assertTrue(execute.call_args.kwargs['resume'])
            with self.assertRaises(FileNotFoundError):phase_b.require_evaluation(self.cfg,plan,plan['runs'][0])

    def test_old_sixty_run_lock_is_not_overwritten_or_reinterpreted(self):
        root=root_of(self.cfg);path=root/'selection_lock.json';write_json(path,sealed({'candidate':'A7','unit_existing_60_lock':True}))
        before=file_hash(path)
        with self.assertRaisesRegex(ValueError,'existing immutable core lock'):
            phase_b.prepare_selection(self.cfg,self.base,'A7',AMENDMENT)
        self.assertEqual(file_hash(path),before)
        with patch('diverge_v2.controller.execute',side_effect=AssertionError('No dispatch')):
            with self.assertRaises(ValueError):phase_b.execute(self.cfg,self.base,'core',core_amendment=AMENDMENT)

    def test_tampered_primary_family_or_reference_policy_rejected(self):
        with self.qualified_selection_fixture() as (_,_,_):
            self.approve_fixture();lock=phase_b.freeze(self.cfg,self.base,'A7',core_amendment=AMENDMENT)
            for field,value in (('core_amendment','unknown'),('comparison_families',{'primary':[]}),
                    ('registered_development_recommendation','A7'),('selection_policy_deviation',False),
                    ('proposed_run_count',60)):
                changed=copy.deepcopy(lock);changed[field]=value
                with self.assertRaises(ValueError):phase_b.require_core_amendment(self.cfg,self.base,changed)

    def test_archive_is_proposed_in_scope_without_changing_development_config(self):
        archive=Path(self.cfg['output_root'])/'archive';archive.mkdir();before=copy.deepcopy(self.cfg)
        with self.qualified_selection_fixture(str(archive)) as (_,_,result):
            scope=result['approval']['request']['scope'];self.assertEqual(scope['core_storage_policy']['archive_root'],str(archive.resolve()))
            self.assertIsNone(scope['retention']['archive_root'])
            self.approve_fixture();lock=phase_b.freeze(self.cfg,self.base,'A7',core_amendment=AMENDMENT)
            plan=registry.register(self.cfg,self.base,'core')
            self.assertEqual(retention_policy(self.cfg,plan),lock['core_storage_policy'])
            self.assertEqual(retention_policy(self.cfg,{'phase':'development'}),before['phase_b']['retention'])
            self.assertEqual(self.cfg,before)
            self.assertEqual(retention_policy(self.cfg,plan)['archive_root'],str(archive.resolve()))

    def test_storage_preview_covers_65_and_never_creates_approval_or_model_weights(self):
        layout={'status':'estimated_from_cached_meta_shapes','bundle_bytes':1_000_000_000,
            'stage_bytes':{'base':3_000_000_000,'evidence':1_000_000_000,'joint':3_000_000_000}}
        with patch('diverge_v2.phase_b_retention.estimate_storage_layout',return_value=layout):
            result=phase_b.storage_preview(self.cfg,self.base,'A7',AMENDMENT)
        self.assertEqual(result['proposed_run_count'],65);self.assertEqual(result['storage']['remaining_runs'],65)
        self.assertFalse(result['approval_created']);self.assertFalse(result['starts_training']);self.assertFalse(result['deletes_files'])
        self.assertFalse((root_of(self.cfg)/'selection_lock.json').exists())
        with self.assertRaises(ValueError):phase_b.storage_preview(self.cfg,self.base,'A7',AMENDMENT,'not_absolute')

    def test_metadata_export_excludes_checkpoints_raw_predictions_and_frozen_tensors(self):
        with self.qualified_selection_fixture() as (root,_,_):
            for name in ('best.pt','evaluation_bundle.pt','development_predictions.csv','diagnostics/frozen_problems.npz','diagnostics/predictions.csv'):
                path=root/'development/A7__seed_7'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'UNIT EXCLUDED PAYLOAD')
            write_csv(root/'development/A7__seed_7/diagnostics/solver.csv',[{'unit_fixture':1}])
            result=phase_b.export_development_review(self.cfg,self.base)
            with zipfile.ZipFile(result['archive']) as archive:
                names=archive.namelist();self.assertIn('selection_evidence.json',names)
                self.assertIn('development/A7__seed_7/diagnostics/solver.csv',names)
                self.assertFalse(any(name.endswith(('.pt','.npz')) or 'predictions.csv' in name for name in names))
                self.assertTrue(json.loads(archive.read('EXPORT_SCOPE.json'))['metadata_only_not_full_experiment_export'])
            self.assertEqual(result['archive_sha256'],phase_b.export_development_review(self.cfg,self.base)['archive_sha256'])

    def test_yaml_jobs_and_closed_remote_export_guard(self):
        jobs=ROOT/'config/diverge_v2_phase_b_jobs'
        with patch.dict('os.environ',{'PHASE_B_CONFIG':'config/diverge_v2_phase_b_compact_mirage_news.yaml',
                'PHASE_B_RESEARCHER':'UNIT FIXTURE','PHASE_B_CORE_ARCHIVE_ROOT':'unit_archive'}):
            for name in ('prepare_core_65','plan_core_65','freeze_core_65','preflight_core_65','train_core_65','storage_core_65'):
                argv=launcher.arguments(jobs/(name+'.yaml'));self.assertIn('--core-amendment',argv)
                self.assertIn(AMENDMENT,argv);self.assertNotIn('--accept',argv)
            approve=launcher.arguments(jobs/'approve_core_65.yaml');self.assertNotIn('--accept',approve)
        from diverge_v2.cli import main
        with self.assertRaisesRegex(ValueError,'remote-only'):
            main(['export-development-review','--config','config/diverge_v2_phase_b_compact_mirage_news.yaml'])

    def test_archived_core_bundle_reloads_after_all_six_resume_files_are_removed(self):
        from test_diverge_phase_b_storage import StorageTests
        from diverge_v2 import canonical
        cfg,base,item,run,binding,_,paths,approval,model,examples,expected=StorageTests.completed_fixture(self,
            phase='core',run_id='B8__seed_7')
        archive=Path(self.cfg['output_root'])/'verified_core_archive';archive.mkdir()
        policy={**cfg['phase_b']['retention'],'archive_root':str(archive.resolve())}
        original=read_sealed(approval);scope={**original['request']['scope'],'core_storage_policy':policy}
        consent=sealed({'response':original['response'],'request':{**original['request'],'scope':scope}})
        write_json(approval,consent)
        lock=sealed({'core_amendment':AMENDMENT,'core_storage_policy':policy,'approval_sha256':consent['sha256'],
            'config_sha256':binding['config_sha256']})
        write_json(root_of(cfg)/'approvals'/('selection_'+consent['sha256']+'.json'),consent)
        write_json(root_of(cfg)/'selection_lock.json',lock)
        result=retire(run,item,cfg,require_test=True)
        self.assertTrue(all(not path.exists() for path in paths));self.assertFalse((run/'evaluation_bundle.pt').exists())
        self.assertTrue(available_bundle(run).is_relative_to(archive));self.assertTrue(result['inference_bundle_preserved'])
        canonical.load_bundle(run,model,expected_binding=binding,cfg=cfg,base=base)
        import torch
        actual=canonical.capture(model,examples,base,torch.device('cpu'),adapt=True,role='development',threshold=.5)
        self.assertEqual(canonical.parity(expected,actual,cfg['phase_b']['parity'])['status'],'passed')


if __name__=='__main__':unittest.main()
