"""Two synthetic pairs, four view observations, batch two, no optimizer updates."""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch
from diverge_v2.provenance import ROOT,sealed,write_json,write_csv,read_csv,read_sealed,file_hash,digest
from diverge_pts import protocol as p,panel as a,metrics as m,workflow as w,reporting as r


def fixtures():
    from test_diverge_direction import tiny,ready
    from diverge_v2_helpers import batch,encoders
    from diverge_direction.model import RecipientModel
    from diverge_direction.protocol import arms
    cfg,base=tiny();cfg['solver']['steps']=10
    torch.manual_seed(111);clean=batch();clean['view']=['clean','clean']
    stress={k:v.clone() if isinstance(v,torch.Tensor) else list(v) for k,v in clean.items()}
    stress['pixel_values']=stress['pixel_values']*.9;stress['view']=['stress','stress']
    class Loader:
        dataset=SimpleNamespace(split='train',role='development')
        def __iter__(self):return iter([clean,stress])
        def __len__(self):return 2
    def model(variant):
        torch.manual_seed(12)
        return ready(RecipientModel(cfg,base,variant,encoders=encoders(base)))
    return cfg,base,Loader(),model,arms(cfg)


class PTSContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);path=ROOT/'outputs/tmp_pts';path.mkdir(parents=True,exist_ok=True);tempfile.tempdir=str(path)

    def test_registry_and_source_closures_preserved(self):
        from diverge_direction.protocol import load,extension_source
        from diverge_refinement.protocol import source_identity
        study,_,_=load('config/diverge_direction_45_study.yaml')
        self.assertEqual(extension_source(study)['sha256'],'9d58adbaca3230c865bee8d6f76359b0712ec4266caf337fde0045aecc3ca492')
        prior=json.loads((ROOT/'docs/verification/diverge_refinement_local.json').read_text())['execution_source']
        self.assertEqual(source_identity({}),prior)
        self.assertEqual(len(p.policies()),8);self.assertEqual({x['recipient'] for x in p.policies()},{'vision'})
        self.assertEqual({x['coupling'] for x in p.policies()},{'none'})

    def test_canonical_hook_parity_and_state_are_preserved(self):
        cfg,base,loader,factory,variants=fixtures();model=factory(variants['D8'])
        state={k:v.clone() for k,v in model.state_dict().items()};before=a.versions(model)
        encoded,native=a.encode_canonical(model,loader,base,torch.device('cpu'),.6)
        policy=next(x for x in p.policies() if x['policy_id']=='D8_native')
        output=a.frozen_forward(model,encoded,base,policy,{})
        actual=a.prediction_rows(native,output,.6,'native')
        self.assertEqual(a.native_parity(native,actual,cfg,'fp32')['status'],'passed')
        self.assertEqual(len(native),4);self.assertFalse(model.encoders._forward_hooks)
        self.assertEqual(a.versions(model),before)
        for name,value in model.state_dict().items():torch.testing.assert_close(value,state[name],rtol=0,atol=0)

    def test_official_loader_rejected_and_hook_removed_on_failure(self):
        cfg,base,loader,factory,variants=fixtures();model=factory(variants['D8'])
        loader.dataset=SimpleNamespace(split='test',role='development')
        with self.assertRaises(ValueError):a.encode_canonical(model,loader,base,torch.device('cpu'),.5)
        loader.dataset=SimpleNamespace(split='train',role='development')
        with patch('diverge_pts.panel.capture',side_effect=RuntimeError('fixture interruption')):
            with self.assertRaises(RuntimeError):a.encode_canonical(model,loader,base,torch.device('cpu'),.5)
        self.assertFalse(model.encoders._forward_hooks)

    def test_panel_input_changes_and_missing_views_fail_closed(self):
        rows=[{'id':str(i),'view':v,'role':'development','input_sha256':str(i)+v,'target':i} for i in range(2) for v in ['clean','stress']]
        binding=sealed({'fixture':True});spec={'panel_seed':2026,'panel_epoch':0,'views':['clean','stress']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a.lock_panel(rows,root,binding,spec)
            changed=copy.deepcopy(rows);changed[0]['input_sha256']='different'
            with self.assertRaises(ValueError):a.lock_panel(changed,root,binding,spec)
            with self.assertRaises(ValueError):a.lock_panel(rows[:-1],root,binding,spec)
            changed=copy.deepcopy(rows);changed[0]['target']=1-int(changed[0]['target'])
            with self.assertRaises(ValueError):a.lock_panel(changed,root,binding,spec)

    def test_common_threshold_is_not_replaced_by_policy_refit(self):
        cfg,base,loader,factory,variants=fixtures();model=factory(variants['D8'])
        encoded,raw=a.encode_canonical(model,loader,base,torch.device('cpu'),.6)
        thresholds=m.threshold_specs(raw,.6,.8,base,metric_control=True)
        self.assertEqual({x['mode']:x['threshold'] for x in thresholds if x['mode']!='policy_refit'},
                         {'source_D8':.6,'fixed_05':.5,'source_model':.8})
        result=m.measure(raw,thresholds,base['data']['labels'],reference_base=m.baseline_rows(raw))
        self.assertEqual(len(result),8)
        for row in result:
            if row['common_operating_point']:self.assertIn('ref_CC',row)
            else:self.assertNotIn('ref_CC',row)
        for view in ['clean','stress']:
            self.assertEqual(len({row['nll'] for row in result if row['view']==view}),1)
        with self.assertRaises(ValueError):m.threshold_specs([{**x,'role':'test'} for x in raw],.6,.8,base)

    def test_corrupt_decisions_and_metrics_are_detected(self):
        cfg,base,loader,factory,variants=fixtures();model=factory(variants['D8'])
        _,raw=a.encode_canonical(model,loader,base,torch.device('cpu'),.6)
        r.check_predictions(raw,.6,cfg)
        wrong=copy.deepcopy(raw);wrong[0]['prediction']=1-int(wrong[0]['prediction'])
        with self.assertRaises(ValueError):r.check_predictions(wrong,.6,cfg)
        with self.assertRaises(ValueError):r.compare_rows([{'threshold_mode':'x','view':'clean','macro_f1':.8}],
                                                       [{'threshold_mode':'x','view':'clean','macro_f1':'.9'}])

    def test_pts0_pipeline_and_raw_verification_on_four_observations(self):
        cfg,base,loader,factory,variants=fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);origin=root/'original';mrv=root/'mrv';dest=root/'pts'
            write_json(origin/'data_roles.json',sealed({'fixture':'roles'}))
            binding=sealed({'fixture':True,'roles_file_sha256':file_hash(origin/'data_roles.json'),
                            'source_grouping_status':'fixture_groups','execution_source':{}})
            write_json(dest/'pts0_registration.json',binding)
            plan={'runs':[{'run_id':f'{arm}__seed_{seed}','arm':arm,'seed':seed,'variant':variants[arm]}
                          for arm in ['D8','D4','D5'] for seed in p.SEEDS]}
            fit_rows=[{'id':'fixture-a'},{'id':'fixture-b'}];fit_hash=digest(sorted(x['id'] for x in fit_rows))
            for item in plan['runs']:
                run=origin/'core'/item['run_id']
                threshold=.6 if item['arm']=='D8' else .8
                meta=sealed({'threshold':threshold,'precision':'fp32','selected_epoch':2,
                             'binding':{'seed':item['seed']},'state_sha256':'tiny-fixture-state'})
                write_json(run/'evaluation_bundle.json',meta)
                controls={name:{'qualified':True,'fit_role':'fit','fit_ids_sha256':fit_hash,
                               'indices':indices,'coefficient':[0.]*len(indices)} for name,indices in [('bias_only',[2]),('scalar_margin',[0,1,2])]}
                write_json(run/'diagnostics/development_reference.json',{'bias_controls':controls})
                files={name:file_hash(run/name) for name in ['evaluation_bundle.json','diagnostics/development_reference.json']}
                write_json(run/'completion.json',sealed({'binding':meta['binding'],'files':files}))
            p.save_receipt(dest/'inventory',binding,{'status':'ready','missing_required_bundles':[],
                'D8_pre_joint_checkpoint_candidates':0})
            spec={'panel_seed':2026,'panel_epoch':0,'views':['clean','stress']}
            mrv_receipts={'matching':{'qualified':0,'required':10},'numerics':{'unqualified_after_same_settings_retry':24}}
            ctx=(spec,None,cfg,base,origin,mrv,dest,plan,None,mrv_receipts,binding)
            roles={'development':SimpleNamespace(role='development',split='train'),'fit':SimpleNamespace(rows=fit_rows)}
            @contextmanager
            def loaded(item,*args):
                run=origin/'core'/item['run_id']
                yield factory(item['variant']),base,torch.device('cpu'),read_sealed(run/'evaluation_bundle.json'),read_sealed(run/'completion.json')
            with patch.object(w,'context',return_value=ctx),patch.object(r,'context',return_value=ctx),\
                 patch('diverge_refinement.development.dataset',return_value=roles),\
                 patch('diverge_refinement.development.loaded',side_effect=loaded),\
                 patch('diverge_v2.data.role_loader',return_value=loader):
                result=w.evaluate('fixture');self.assertEqual(result['policy_evaluations'],50)
                verified=r.verify('fixture');self.assertEqual(verified['metric_rows_verified'],320)
                self.assertTrue(verified['REMOTE_PTS0_VERIFIED'])
                # Mock receipt success is fixture evidence, never real remote verification.
                report=r.report('fixture');self.assertFalse(report['summary']['phase_c_authorized'])
                self.assertFalse(report['summary']['fresh_pts1_pilot_authorized'])
                self.assertFalse(report['summary']['stage_before_after_comparison_executed'])
                self.assertEqual(w.evaluate('fixture')['sha256'],result['sha256'])
                self.assertEqual(r.verify('fixture')['sha256'],verified['sha256'])
                table=read_csv(dest/'reports/threshold_comparison.csv');self.assertEqual(len(table),32)
                contrasts=read_csv(dest/'reports/fixed_threshold_contrasts.csv');self.assertEqual(len(contrasts),14)
                exported=r.export('fixture')
                self.assertFalse(exported['checkpoints_included'])
                self.assertEqual(r.export('fixture')['zip_sha256'],exported['zip_sha256'])
                import zipfile
                with zipfile.ZipFile(exported['results_only_zip']) as archive:
                    self.assertFalse(any(name.startswith('runtime/') or name.endswith('.pt') for name in archive.namelist()))
                # Corruption after completion cannot silently qualify on resume.
                bad=dest/'runs/D8__seed_7/predictions/base.csv';bad.write_text('corrupted',encoding='utf-8')
                with self.assertRaises(ValueError):r.report('fixture')

    def test_inventory_reports_candidates_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);origin=root/'old';dest=root/'pts';run=origin/'core/D8__seed_7'
            binding=sealed({'fixture':True});source_binding={'plan_sha256':'known'}
            meta=sealed({'binding':source_binding,'bundle_file_sha256':'expected','selected_epoch':2,'threshold':.6})
            write_json(run/'evaluation_bundle.json',meta)
            for stage in ['base','evidence']:
                write_json(run/f'stages/{stage}/stage_completion.json',sealed({'binding':source_binding,'best_epoch':1,'checkpoint_sha256':'candidate-expected'}))
            complete=sealed({'binding':source_binding,'files':{p.relative_to(run).as_posix():file_hash(p) for p in run.rglob('*.json')}})
            write_json(run/'completion.json',complete)
            write_json(origin/'reports/latest.json',{'path':'reports/revision/report_index.json'})
            write_json(origin/'reports/revision/provenance.json',{'completed_training':{'D8__seed_7':complete['sha256']}})
            (run/'evaluation_bundle.pt').write_bytes(b'not-loaded-fixture')
            (run/'stages/evidence/best.pt').write_bytes(b'unverified-candidate')
            plan={'sha256':'known','runs':[{'run_id':'D8__seed_7','arm':'D8','seed':7}]}
            ctx=(None,None,None,{},origin,None,dest,plan,None,{},binding)
            with patch.object(w,'context',return_value=ctx),patch('torch.load',side_effect=AssertionError('inventory loaded weights')),\
                 patch('bmrga.utils.runtime.progress',side_effect=lambda items,*a,**k:items):
                result=w.inventory('fixture')
            self.assertEqual(result['status'],'ready');self.assertEqual(result['D8_pre_joint_checkpoint_candidates'],1)
            self.assertFalse(result['pre_joint_comparison_executed'])
            rows=read_csv(dest/'inventory/snapshots.csv')
            self.assertTrue(all(r['content_verified_now']=='False' for r in rows))
            self.assertIn('absent_not_reconstructed',{r.get('status') for r in rows})

    def test_training_phase_c_and_freeze_actions_rejected(self):
        from tools.diverge_pts import arguments
        with tempfile.TemporaryDirectory() as tmp:
            for action in ['train','freeze','authorize','phase_c','finish_all']:
                path=Path(tmp)/'bad.yaml';path.write_text('action: '+action+'\nspecification: config/diverge_pts0.yaml\n',encoding='utf-8')
                with self.assertRaises(ValueError):arguments(path)
